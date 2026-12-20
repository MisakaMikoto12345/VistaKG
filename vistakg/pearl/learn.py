"""Shared PPR neighborhoods and one-way text-to-image distillation."""

from collections import defaultdict
from heapq import nlargest

import torch
from torch import nn
import torch.nn.functional as F

from .rank import FIELDS, PAIRS


def _matrix(rows, key, d, device="cpu"):
    values = [torch.as_tensor(r[key], dtype=torch.float32) if r.get(key) is not None
              else torch.zeros(d) for r in rows]
    x = torch.stack(values).to(device)
    if x.shape != (len(rows), d) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid {key}, expected finite vectors of length {d}")
    return F.normalize(x, dim=1)


class Index:
    """Vectorized exact inner products on normalized vectors."""

    def __init__(self, rows):
        self.dim = len(next(e["text_vector"] for e in rows if e.get("text_vector") is not None))
        self.store = {key: _matrix(rows, key, self.dim) for key in FIELDS}
        self.images = self.store["image_vector"].any(1).tolist()

    def scores(self, mention):
        q = {key: _matrix([mention], key, self.dim)[0] for key in FIELDS}
        return ([(self.store[b] @ q[a]).tolist() for a, b in PAIRS],
                bool(q["image_vector"].any()), self.images)


def neighborhoods(text, image, semantic, n_mentions, *, ridge=1., block=256):
    """Only materialize at most block × candidate_count similarities at a time."""
    n = len(text)
    m = n_mentions
    graph = [set() for _ in range(n)]
    available = semantic.any(dim=1)
    paired = available[:m]
    # Solve for the semantic -> original map on paired mentions, without labels.
    mapped = torch.zeros_like(text)
    if paired.any():
        a, b = semantic[:m][paired], text[:m][paired]
        gram = a.T @ a + ridge * torch.eye(a.shape[1], device=text.device)
        mapped = F.normalize(semantic @ torch.linalg.solve(gram, a.T @ b))

    def connect(left, right, k, scorer, same=False):
        size = min(k, len(right) - int(same))
        if size <= 0:
            return
        for offset in range(0, len(left), block):
            src = left[offset:offset+block]
            scores = scorer(src, right)
            if same:
                scores[:, offset:offset+len(src)].fill_diagonal_(-torch.inf)
            dst = right[scores.topk(size, dim=-1).indices]
            for u, row in zip(src.tolist(), dst.tolist()):
                graph[u].update(row)
                for v in row:
                    graph[v].add(u)

    mentions = torch.arange(m, device=text.device)
    entities = torch.arange(m, n, device=text.device)

    def cross(i, j):
        return text[i] @ text[j].T + .5 * (image[i] @ image[j].T) + mapped[i] @ text[j].T

    def intra(i, j):
        return text[i] @ text[j].T

    connect(mentions, entities, 50, cross)
    connect(entities[available[m:]], mentions, 10, lambda i, j: mapped[i] @ text[j].T)
    connect(mentions, mentions, 5, intra, same=True)
    connect(entities, entities, 10, intra, same=True)
    return graph


def subgraphs(graph, size=10, steps=3, damping=.85):
    """Truncated personalized PageRank. Root occupies position 0 in both views."""
    k = min(size, len(graph))
    indices, matrices = [], []
    for root in range(len(graph)):
        mass = {root: 1.}
        for _ in range(steps):
            nxt = defaultdict(float, {root: 1 - damping})
            for node, value in mass.items():
                neighbors = graph[node] or {node}
                delta = value * damping / len(neighbors)
                for other in neighbors:
                    nxt[other] += delta
            mass = dict(nlargest(k*2, nxt.items(), key=lambda pair: pair[1]))
        mass.pop(root, None)
        chosen = [root, *nlargest(k-1, mass, key=mass.get)]
        # Include self-loops. Padding has no incident edges, even to itself.
        nodes = chosen + [-1] * (k - len(chosen))
        indices.append(nodes)
        matrices.append([[float(a >= 0 and (a == b or b in graph[a]))
                          for b in nodes] for a in nodes])
    adj = torch.tensor(matrices)
    scale = adj.sum(-1).clamp_min(1).rsqrt()
    return torch.tensor(indices), scale.unsqueeze(1)*adj*scale.unsqueeze(2)


class Encoder(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.first = nn.Linear(dim, hidden)
        self.second = nn.Linear(hidden, dim)
        self.norm1 = nn.BatchNorm1d(hidden)
        self.norm2 = nn.BatchNorm1d(dim)

    def forward(self, x, adj):
        def layer(data, projection, norm):
            y = projection(adj @ data)
            return norm(y.flatten(0, 1)).reshape_as(y)

        hidden = F.relu(layer(x, self.first, self.norm1))
        z = x + layer(hidden, self.second, self.norm2)
        valid = adj.sum(-1, keepdim=True).gt(0)
        summary = (valid * z).sum(1) / valid.sum(1)
        return z[:, 0], summary


def contrast(h, summary, targets, mask, *, margin=.5, temperature=.1):
    # A cyclic negative assignment prevents self-pairing.
    order = torch.randperm(len(h), device=h.device)
    negative = torch.empty_like(order)
    negative[order] = order.roll(1)

    def similarity(a, b):
        return torch.sigmoid((a*b).sum(-1))

    positive = similarity(h, summary)
    neg_node = similarity(h[negative], summary)
    neg_context = similarity(h, summary[negative])
    structure = (F.relu(margin - positive + neg_node)
                 + F.relu(margin - positive + neg_context)).mean()
    if mask.sum() < 2:
        return structure
    scores = F.normalize(h[mask]) @ F.normalize(targets[mask]).T
    return structure + F.cross_entropy(scores/temperature,
                                       torch.arange(len(scores), device=h.device))


def distill(entities, mentions, *, epochs=20, hidden=512, batch=256, lr=.001,
            seed=42, device="cpu"):
    """Return enriched copies in the same (entities, mentions) order as input."""
    if not entities or not mentions or epochs < 1 or batch < 2:
        raise ValueError("Need nonempty entities and mentions, epochs >= 1 and batch >= 2")
    torch.manual_seed(seed)
    rows = list(mentions) + list(entities)
    if any(r.get("text_vector") is None for r in rows):
        raise ValueError("Distillation needs text_vector for every node")
    d = len(rows[0]["text_vector"])
    txt, img, sem = [_matrix(rows, key, d, device)
                     for key in ("text_vector", "image_vector", "semantic_vector")]
    if not txt.any(dim=1).all():
        raise ValueError("Text embeddings cannot be zero")
    graph = neighborhoods(txt, img, sem, len(mentions), block=batch)
    nodes, adj = [x.to(device) for x in subgraphs(graph)]

    def fit(x, target, mask):
        net = Encoder(d, hidden).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)

        def encode(idx):
            return net(x[nodes[idx].clamp_min(0)], adj[idx])

        for _ in range(epochs):
            for idx in torch.randperm(len(x), device=device).split(batch):
                if len(idx) < 2:
                    continue
                h, summaries = encode(idx)
                loss = contrast(h, summaries, target[idx], mask[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        net.eval().requires_grad_(False)
        with torch.no_grad():
            return torch.cat([encode(i)[0] for i in torch.arange(len(x), device=device).split(batch)])

    teacher = fit(txt, sem, sem.any(1))
    student = fit(img, teacher, img.any(1)) if img.any() else torch.zeros_like(teacher)
    # Prevent learned offsets from creating visual evidence in an image-free subgraph.
    visible = (img.any(1)[nodes.clamp_min(0)] & (nodes >= 0)).any(1)
    student[~visible] = 0
    result = [dict(r, group_text=t, group_image=v)
              for r, t, v in zip(rows, teacher.tolist(), student.tolist())]
    return result[len(mentions):], result[:len(mentions)]
