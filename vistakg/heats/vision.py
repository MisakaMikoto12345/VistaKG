"""Optional offline visual preprocessing. No downloads or image access at import."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch


def noun_phrases(tree, delimiter):
    """Collect the lowest NP constituents only, retaining document order."""
    if not tree.children:
        return []
    nested = [p for child in tree.children for p in noun_phrases(child, delimiter)]
    if nested or tree.label != "NP":
        return nested
    return [delimiter.join(tree.leaf_labels())]


class Grounder:
    """Single-phrase queries, optional local translation, one best box per query."""

    def __init__(self, model, device="cpu", language="zh-hans", translator=None, stanza_dir=None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.language = language
        self.stanza_dir = stanza_dir
        self.nlp = None
        self.processor = AutoProcessor.from_pretrained(model)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(model).to(device).eval()
        self.translator = None
        if translator:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self.translator = AutoModelForSeq2SeqLM.from_pretrained(translator).to(device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(translator)
            # SentencePiece builds for Windows may reject a Unicode model path.
            if not callable(self.tokenizer) and Path(translator).is_dir():
                with TemporaryDirectory() as tmp:
                    for name in ("config.json", "source.spm", "target.spm", "vocab.json",
                                 "special_tokens_map.json", "tokenizer_config.json"):
                        path = Path(translator, name)
                        if path.is_file():
                            shutil.copyfile(path, Path(tmp, name))
                    self.tokenizer = AutoTokenizer.from_pretrained(tmp)
            if not callable(self.tokenizer):
                raise ValueError("无法载入翻译分词器，请确认模型文件完整并尝试纯英文路径")

    def extract(self, text):
        if not self.nlp:
            import stanza
            opts = {"dir": self.stanza_dir, "download_method": None} if self.stanza_dir else {}
            self.nlp = stanza.Pipeline(self.language, processors="tokenize,pos,constituency", **opts,
                                       use_gpu=str(self.device).startswith("cuda"))
        delimiter = "" if self.language.startswith("zh") else " "
        return [p for sentence in self.nlp(text).sentences
                for p in noun_phrases(sentence.constituency, delimiter)]

    @torch.no_grad()
    def __call__(self, row, image):
        phrases = row["phrases"] if "phrases" in row else self.extract(row["text"])
        phrases = list(dict.fromkeys(p.strip() for p in phrases if p.strip()
                                     and not p.startswith(("@", "http"))))
        if not phrases:
            return []
        queries = phrases
        if self.translator is not None:
            encoded = self.tokenizer(phrases, padding=True, return_tensors="pt").to(self.device)
            output = self.translator.generate(**encoded, max_new_tokens=64)
            queries = self.tokenizer.batch_decode(output, skip_special_tokens=True)
        boxes = []
        for phrase, query in zip(phrases, queries):
            query = query.lower().strip().rstrip(".") + "."
            inputs = self.processor(images=image, text=query, return_tensors="pt").to(self.device)
            result = self.detector(**inputs)
            scores = result.logits[0].sigmoid().amax(-1)
            best = scores.argmax()
            cx, cy, width, height = result.pred_boxes[0, best].tolist()
            xyxy = [(cx-width/2)*image.width, (cy-height/2)*image.height,
                    (cx+width/2)*image.width, (cy+height/2)*image.height]
            boxes.append(dict(phrase=phrase, box=xyxy, score=float(scores[best])))
        return boxes


class Vision:
    """SigLIP2 patch mean for the image and pooled features for accepted crops."""

    def __init__(self, model="google/siglip2-base-patch16-256", device="cpu", *,
                 grounder=None, image_root=None, max_regions=3, min_score=0.0):
        from transformers import AutoImageProcessor, AutoModel
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.encoder = AutoModel.from_pretrained(model).vision_model.to(device).eval()
        self.grounder = grounder
        self.root = Path(image_root).resolve() if image_root is not None else None
        self.max_regions = max_regions
        self.min_score = min_score

    def _crops(self, row, image):
        boxes = row.get("boxes")
        if boxes is None:
            boxes = self.grounder(row, image) if self.grounder else []
        crops = []
        for item in sorted(boxes, key=lambda b: b.get("score", 1.0), reverse=True):
            if len(crops) >= self.max_regions:
                break
            if item.get("score", 1.0) < self.min_score:
                continue
            x, y, right, bottom = map(round, item["box"])
            box = [max(0, x), max(0, y), min(image.width, right), min(image.height, bottom)]
            if box[2] - box[0] >= 2 and box[3] - box[1] >= 2 and item["phrase"].strip():
                crops.append(({**item, "box": box}, image.crop(box)))
        return crops

    @torch.no_grad()
    def __call__(self, row):
        from PIL import Image, ImageOps
        image_name = row.get("image_file") or row.get("image")
        if not image_name or "://" in str(image_name):
            return row
        path = Path(image_name)
        if self.root is not None:
            path = (self.root / path).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("图片路径超出指定目录")
        with Image.open(path) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
        crops = self._crops(row, image)
        pictures = [image] + [crop for _, crop in crops]
        pixels = self.processor(images=pictures, return_tensors="pt").to(self.device)
        # The underlying SigLIP2 tower names its patch mask attention_mask.
        mask = pixels.pop("pixel_attention_mask", None)
        if mask is not None:
            pixels["attention_mask"] = mask
        output = self.encoder(**pixels)
        patches = output.last_hidden_state[0]
        if mask is not None:
            patches = patches[mask[0].bool()]
        regions = [{**item, "feature": output.pooler_output[i + 1].tolist()}
                   for i, (item, _) in enumerate(crops)]
        return {**row, "vision": {"global": patches.mean(0).tolist(), "regions": regions}}
