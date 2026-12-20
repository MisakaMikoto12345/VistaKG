"""Local CLIP input pipeline and bridge to the history graph."""

from pathlib import Path
from random import Random

from .rank import Linker


def encode(entities, mentions, *, model, image_root=".", batch=32, device="cpu",
           enhance=None, sample=4000, seed=42):
    """Read local assets only. 'enhance' explicitly opts into text generation."""
    from PIL import Image
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model, local_files_only=True, use_fast=False)
    clip = AutoModel.from_pretrained(model, local_files_only=True).eval().to(device)
    root = Path(image_root).resolve()
    es, ms = [dict(e) for e in entities], [dict(m) for m in mentions]
    if enhance:
        for row in ms + Random(seed).sample(es, min(sample, len(es))):
            row["semantic"] = enhance.describe(row)
    limit = clip.config.text_config.max_position_embeddings

    def load_image(filename):
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image must be inside image_root")
        with Image.open(path) as image:
            return image.convert("RGB")

    def assign(rows, key, values):
        if not rows:
            return
        if key == "image_vector":
            inputs = processor(images=values, return_tensors="pt")
            predict = clip.get_image_features
        else:
            inputs = processor(text=values, padding=True, truncation=True, max_length=limit,
                               return_tensors="pt")
            predict = clip.get_text_features
        with torch.no_grad():
            inputs = inputs.to(device)
            if key != "image_vector" and clip.config.model_type == "chinese_clip":
                # Chinese-CLIP uses the CLS state directly and has no BERT pooler.
                features = clip.text_projection(clip.text_model(**inputs)[0][:, 0])
            else:
                features = predict(**inputs)
            for row, vec in zip(rows, features.cpu().tolist(), strict=True):
                row[key] = vec

    all_rows = es + ms
    for i in range(0, len(all_rows), batch):
        rows = all_rows[i:i+batch]
        for row in rows:
            for key in ("text_vector", "image_vector", "semantic_vector", "group_text", "group_image"):
                row.pop(key, None)
        assign(rows, "text_vector",
               [r["name"] + " " + (r.get("context") or r.get("description") or "") for r in rows])
        sem = [r for r in rows if r.get("semantic")]
        assign(sem, "semantic_vector", [r["semantic"] for r in sem])
        # URLs are metadata only. Explicit image_file takes priority.
        photos = [r for r in rows if r.get("image_file") or
                  (r.get("image") and "://" not in r["image"])]
        assign(photos, "image_vector",
               [load_image(r.get("image_file") or r["image"]) for r in photos])
    return es, ms


def prepare_linker(entities, units, *, model, image_root=".", epochs=20, device="cpu",
                   enhance=None, judge=None, seed=42, use_faiss=False):
    """Build the chapter 5 linker from HEATS spans and KB entries."""
    from .learn import distill

    mentions = []
    for unit in units:
        for span in unit.get("entities", []):
            if span["type"] == "TIME" or "kb_id" in span:
                continue
            mentions.append(dict(name=unit["text"][span["start"]:span["end"]],
                                 type=span["type"], context=unit["text"], unit_id=unit.get("id"),
                                 image_file=unit.get("image_file"), image=unit.get("image")))
    if not mentions or not entities:
        return Linker(entities, judge=judge, seed=seed)
    es, ms = encode(entities, mentions, model=model, image_root=image_root,
                    device=device, enhance=enhance, seed=seed)
    es, ms = distill(es, ms, epochs=epochs, device=device, seed=seed)
    return Linker(es, mentions=ms, judge=judge, seed=seed, use_faiss=use_faiss)
