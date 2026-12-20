"""Fine-tunable token encoding, batched training, and checkpoint inference."""

from dataclasses import asdict
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .data import Labels, batches, evaluate, offsets
from .model import Config, HEATS


class Text(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.tiny = encoder == "tiny"
        if self.tiny:
            self.dim = 32
            self.embedding = nn.Embedding(8192, self.dim, padding_idx=0)
            self.rnn = nn.GRU(self.dim, self.dim // 2, batch_first=True, bidirectional=True)
        else:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(encoder, use_fast=True)
            if not self.tokenizer.is_fast:
                raise ValueError("编码器须提供能返回 offset_mapping 的 fast tokenizer")
            self.backbone = AutoModel.from_pretrained(encoder)
            self.dim = self.backbone.config.hidden_size

    def forward(self, texts, bounds, device):
        if self.tiny:
            ids = [torch.tensor([1 + ord(c) % 8191 for c in text], device=device) for text in texts]
            vectors = self.embedding(pad_sequence(ids, batch_first=True))
            packed = nn.utils.rnn.pack_padded_sequence(vectors, list(map(len, texts)),
                                                      batch_first=True, enforce_sorted=False)
            x, _ = nn.utils.rnn.pad_packed_sequence(self.rnn(packed)[0], batch_first=True)
            if all(len(b) == len(t) for b, t in zip(bounds, texts)):
                return x
            return pad_sequence([torch.stack([v[a:b].mean(0) for a, b in spans])
                                 for v, spans in zip(x, bounds)], batch_first=True)

        encoded = self.tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors="pt")
        token = encoded.pop("offset_mapping")
        if token.size(1) > getattr(self.backbone.config, "max_position_embeddings", 512):
            raise ValueError("文本超过编码器长度，请先切分为较短单元")
        # Ignore specials and pad. Overlapping subwords are mean-pooled per word/character.
        raw = pad_sequence([torch.tensor(s) for s in bounds], batch_first=True)
        align = ((raw[:, :, None, 0] < token[:, None, :, 1])
                 & (raw[:, :, None, 1] > token[:, None, :, 0])
                 & (token[:, None, :, 1] > token[:, None, :, 0]))
        x = self.backbone(**encoded.to(device)).last_hidden_state
        weight = align.to(x)
        return (weight / weight.sum(-1, keepdim=True).clamp_min(1)) @ x


class Extractor(nn.Module):
    def __init__(self, config, labels, priors):
        super().__init__()
        self.labels = labels
        self.config = config
        self.text = Text(config.encoder)
        self.model = HEATS(config, self.text.dim, priors)

    def forward(self, rows):
        cfg = self.config
        device = self.model.priors.device
        bounds = [offsets(row) for row in rows]
        lengths = torch.tensor(list(map(len, bounds)), device=device)
        text = self.text([r["text"] for r in rows], bounds, device)
        mask = torch.arange(text.size(1), device=device) < lengths[:, None]
        valid = torch.zeros(len(rows), 1 + cfg.max_regions, dtype=torch.bool)
        images = torch.zeros(*valid.shape, cfg.vision_dim)
        phrases = text.new_zeros(len(rows), cfg.max_regions, self.text.dim)
        names, indices = [], []
        for i, row in enumerate(rows):
            vision = row.get("vision")
            if not vision:
                continue
            images[i, 0] = torch.as_tensor(vision["global"]).reshape(cfg.vision_dim)
            valid[i, 0] = True
            for j, pair in enumerate(vision.get("regions", [])[:cfg.max_regions]):
                if not pair["phrase"].strip():
                    raise ValueError("区域必须带有非空短语")
                images[i, j + 1] = torch.as_tensor(pair["feature"]).reshape(cfg.vision_dim)
                valid[i, j + 1] = True
                names.append(pair["phrase"])
                indices.append((i, j))
        if names:
            vec = self.text(names, [[(0, len(name))] for name in names], device)
            a, b = zip(*indices)
            phrases[list(a), list(b)] = vec[:, 0]
        if not images.isfinite().all():
            raise ValueError("图像向量含非有限值")
        return self.model(text, mask, phrases, images.to(device), valid.to(device)), mask, bounds

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=asdict(self.config), labels=asdict(self.labels),
                        weights=self.state_dict()), path)


class Predictor:
    """Pass a Vision instance only for trusted local image paths."""

    def __init__(self, checkpoint_path, device="cpu", vision=None, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("阈值必须介于 0 和 1")
        self.vision = vision
        self.threshold = threshold
        if isinstance(checkpoint_path, Extractor):
            self.network = checkpoint_path
        else:
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.network = Extractor(Config(**saved["config"]), Labels(**saved["labels"]),
                                     saved["weights"]["model.priors"])
            self.network.load_state_dict(saved["weights"])
        self.network.to(device).eval()

    @torch.no_grad()
    def __call__(self, rows):
        if not rows:
            return []
        features = [self.vision(row) if self.vision and not row.get("vision")
                    else row for row in rows]
        (entities, relations, _), _, bounds = self.network(features)
        return [self.network.labels.decode(row, spans, e, r, self.threshold)
                for row, spans, e, r in zip(rows, bounds, entities, relations)]

    def predict(self, unit):
        return self([unit])[0]


def train(rows, dev, checkpoint, config, *, domain=True, epochs=60, batch_size=12,
          lr=2e-5, device="cpu", seed=42, warmup=5):
    if not rows or not dev or epochs < 1 or batch_size < 1:
        raise ValueError("训练、验证数据不能为空，训练轮数和批大小须为正")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    labels, priors = Labels.estimate(rows, domain)
    network = Extractor(config, labels, priors).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0)
    steps = math.ceil(len(rows) / batch_size)
    warm_steps = min(warmup, epochs) * steps

    def schedule(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        progress = (step - warm_steps) / max(1, steps * epochs - warm_steps)
        return (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    best = -1
    for epoch in range(epochs):
        network.train()
        total = 0.0
        for batch in batches(rng.sample(rows, len(rows)), batch_size):
            optimizer.zero_grad(set_to_none=True)
            predictions, mask, bounds = network(batch)
            gold = labels.targets(batch, bounds, device)
            loss = network.model.loss(predictions, gold, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 0.25, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        metrics = evaluate(Predictor(network, device), dev, batch_size)
        score = metrics["entity"]["f1"] + metrics["quintuple"]["f1"]
        if score > best:
            network.save(checkpoint)
            best = score
        yield dict(epoch=epoch + 1, loss=total / steps, best_sum_f1=best, dev=metrics)
