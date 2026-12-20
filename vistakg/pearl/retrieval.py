"""Optional FAISS exact inner-product search across the eight dense channels."""

import faiss
import numpy as np

from .rank import FIELDS, PAIRS


def _vectors(rows, field, dim):
    values = np.zeros((len(rows), dim), dtype=np.float32)
    for i, row in enumerate(rows):
        if row.get(field) is not None:
            v = np.asarray(row[field], dtype=np.float32)
            if v.shape != (dim,):
                raise ValueError(f"Expected {dim} components in {field}")
            values[i] = v
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite component in {field}")
    faiss.normalize_L2(values)
    return values


class FaissIndex:
    """Two query modalities share each target index. Score the union exactly."""

    def __init__(self, entities):
        if any(e.get("text_vector") is None for e in entities):
            raise ValueError("FAISS needs a text_vector for each entity")
        self.size = len(entities)
        self.dim = len(entities[0]["text_vector"])
        if self.dim < 1:
            raise ValueError("Empty text_vector")
        self.indexes = {}
        for key in FIELDS:
            index = faiss.IndexFlatIP(self.dim)
            for i in range(0, self.size, 4096):
                index.add(_vectors(entities[i:i+4096], key, self.dim))
            self.indexes[key] = index

    def candidates(self, mention, k, extra):
        if mention.get("text_vector") is None:
            raise ValueError("FAISS needs a text_vector for each mention")
        q = {f: _vectors([mention], f, self.dim) for f in FIELDS}
        candidates = set(extra)
        for a, b in PAIRS:
            _, hits = self.indexes[b].search(q[a], min(k, self.size))
            candidates.update(hits[0].tolist())

        # A top-k list supplies only one score per pair. Reconstruct the selected
        # vectors to recover all eight similarities, including negative scores.
        ids = np.asarray(sorted(candidates), dtype=np.int64)
        vectors = {key: index.reconstruct_batch(ids) for key, index in self.indexes.items()}
        channels = [(vectors[b] @ q[a][0]).tolist() for a, b in PAIRS]
        images = vectors["image_vector"].any(axis=1).tolist()
        has_image = bool(q["image_vector"].any())
        for pos, entity_id in enumerate(ids.tolist()):
            yield entity_id, [c[pos] for c in channels], has_image, images[pos]
