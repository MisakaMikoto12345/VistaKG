"""HEATS, equations 3.2–3.35. All masks are True on valid positions."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class Config:
    encoder: str = "hfl/chinese-roberta-wwm-ext"
    vision_dim: int = 768
    hidden: int = 300
    heads: int = 12
    prefix_heads: int = 6
    depth: int = 5
    embed_dim: int = 128
    radius: float = 2.3
    cross: float = 0.7
    intra: float = 1.2
    alpha: float = 0.1
    beta: float = 0.05
    alignment: float = 0.1
    dropout: float = 0.1
    image_dropout: float = 0.3
    max_regions: int = 3

    @classmethod
    def tiny(cls, **changes):
        return cls(encoder="tiny", hidden=32, heads=4, prefix_heads=4,
                   depth=1, embed_dim=16, **changes)


def expmap(v: Tensor) -> Tensor:
    """Spatial coordinates on the upper Lorentz sheet, c = 1."""
    norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    return v * (norm.sinh() / norm)


def logmap(x: Tensor) -> Tensor:
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    return x * (norm.asinh() / norm)


def cone(parent: Tensor, child: Tensor, eta: float) -> Tensor:
    """Angle excess at parent (3.7, 3.8, 3.13), with bounded inverse trig."""
    r = parent.norm(dim=-1).clamp_min(1e-6)
    p0 = (1 + r.square()).sqrt()
    q0 = (1 + child.square().sum(-1)).sqrt()
    inner = (parent * child).sum(-1) - p0 * q0
    denom = r * (inner.square() - 1).clamp_min(1e-7).sqrt()
    cosine = (q0 + inner * p0) / denom
    exterior = cosine.clamp(-1 + 1e-6, 1 - 1e-6).acos()
    aperture = (0.2 / r).clamp(max=1 - 1e-6).asin()
    return F.relu(exterior - eta * aperture)


class Projection(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        self.proj = nn.Linear(dim, config.embed_dim, bias=False)
        self.kappa = nn.Parameter(torch.zeros(()))
        self.radius = config.radius

    def forward(self, features):
        z = self.proj(features).float()
        clip = (self.radius / z.norm(dim=-1, keepdim=True).clamp_min(1e-7)).clamp(max=1)
        return expmap(z * clip * self.kappa.clamp(max=0).exp())


def hierarchy(words, pictures, valid, config):
    """First slot is always the sentence / whole image. Remaining slots are paired."""
    sentence, phrase = words[:, :1], words[:, 1:]
    image, region = pictures[:, :1], pictures[:, 1:]
    whole = cone(sentence, image, config.cross).squeeze(1)
    local = (cone(phrase, region, config.cross) + cone(region, image, config.intra)
             + cone(phrase, sentence, config.intra))
    n = valid[:, 1:].sum(1)
    summed = local.masked_fill(~valid[:, 1:], 0).sum(1) / n.clamp_min(1)
    loss = torch.where(n > 0, (whole + summed) / 4, whole)
    return loss.masked_fill(~valid[:, 0], 0).sum() / valid[:, 0].sum().clamp_min(1)


class AttentionBlock(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.attention = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.dropout = nn.Dropout(p)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(p), nn.Linear(4*d, d))

    def forward(self, q, memory, mask):
        v, _ = self.attention(q, memory, memory, key_padding_mask=~mask, need_weights=False)
        x = self.norm1(q + self.dropout(v))
        return self.norm2(x + self.dropout(self.ff(x)))


class Channel(nn.Module):
    """One task-specific contextualizer, gate and table-filling head."""

    def __init__(self, config, labels):
        super().__init__()
        d, p = config.hidden, config.dropout
        self.first = AttentionBlock(d, config.heads, p)
        self.second = AttentionBlock(d, config.heads, p)
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.context = nn.Linear(2*d, d)
        self.pair = nn.Linear(3*d, d)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(p), nn.Linear(d, labels))
        # Sparse labels. Avoid the combinatorial expansion of untrained tables.
        nn.init.constant_(self.out[-1].bias, -2.0)
        self.p = p

    def forward(self, x, mask, evidence, valid, blocks):
        base = self.second(x, self.first(x, x, mask), mask)
        h = base
        memory_mask = torch.cat((valid, mask), 1)
        for block in blocks:
            h = block(h, torch.cat((evidence, h), 1), memory_mask)
        h = base + self.gate.tanh() * (h - base) * valid[:, :1, None]
        ctx = self.context(torch.cat((x, h), -1)).tanh()
        ctx = ctx.masked_fill(~mask[..., None], -torch.inf).amax(1)
        # Split the linear transform to avoid a [B,N,N,3D] concatenation.
        w = F.dropout(self.pair.weight, self.p, self.training)
        a, b, c = w.chunk(3, dim=1)
        left = F.linear(h, a) + F.linear(ctx, c, self.pair.bias)[:, None]
        return self.out(left[:, :, None] + F.linear(h, b)[:, None, :])


def calibrate(entity, relation, pairs, priors, alpha, beta):
    """Directional entity → relation → entity transfer. Reverse path stops gradients."""
    heads, tails = priors
    spans = pairs.triu()[..., None]
    pairs = pairs[..., None]
    entity = entity.masked_fill(~spans, -1e4)
    starts = entity.sigmoid().amax(2)
    ph = (starts @ heads).clamp(0, 1)
    pt = (starts @ tails).clamp(0, 1)
    joint = ph[:, :, None] * pt[:, None, :]
    relation = ((1-alpha)*relation + alpha*torch.logit(joint, eps=1e-6)).masked_fill(~pairs, -1e4)
    p = relation.detach().sigmoid()
    types = (p.amax(2) @ heads.T + p.amax(1) @ tails.T) / 2
    entity = (1-beta)*entity + beta*torch.logit(types, eps=1e-6)[:, :, None]
    return entity.masked_fill(~spans, -1e4), relation


class HEATS(nn.Module):
    def __init__(self, config: Config, text_dim: int, priors: Tensor):
        super().__init__()
        self.config = config
        self.register_buffer("priors", priors)
        self.text_projection = Projection(text_dim, config)
        self.image_projection = Projection(config.vision_dim, config)
        self.to_memory = nn.Linear(config.embed_dim, config.hidden)
        self.split = nn.Linear(text_dim, config.hidden * 2)
        self.shared = nn.ModuleList(AttentionBlock(config.hidden, config.prefix_heads, config.dropout)
                                    for _ in range(config.depth))
        self.ner = Channel(config, priors.size(1))
        self.re = Channel(config, priors.size(2))

    def forward(self, text, mask, phrases, images, valid):
        cfg = self.config
        if self.training and cfg.image_dropout:
            valid = valid & (torch.rand(len(text), 1, device=text.device) >= cfg.image_dropout)
        sentence = (text * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None]
        words = self.text_projection(torch.cat((sentence, phrases), 1))
        pictures = self.image_projection(images)
        alignment = hierarchy(words, pictures, valid, cfg)
        memory = self.to_memory(logmap(pictures))
        a, b = self.split(text).chunk(2, dim=-1)
        entity = self.ner(a, mask, memory, valid, self.shared)
        relation = self.re(b, mask, memory, valid, self.shared)
        pairs = mask[:, :, None] & mask[:, None, :]
        e, r = calibrate(entity, relation, pairs, self.priors, cfg.alpha, cfg.beta)
        return e, r, alignment

    def loss(self, predictions, targets, mask):
        entity, relation, alignment = predictions
        pairs = mask[:, :, None] & mask[:, None, :]
        spans = pairs.triu()
        ner = F.binary_cross_entropy_with_logits(entity[spans], targets[0][spans])
        re = F.binary_cross_entropy_with_logits(relation[pairs], targets[1][pairs])
        return ner + re + self.config.alignment * alignment
