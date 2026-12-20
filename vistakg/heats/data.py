"""Offset-preserving input, schema estimation and strict five-tuple evaluation."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path

import torch


def read(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or not row.get("text", "").strip():
                    raise ValueError(f"{path}:{number} 缺少有效 text")
                yield row


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def offsets(row):
    text = row["text"]
    if not text.strip():
        raise ValueError("文本为空")
    if "tokens" not in row:
        return [(i, i + 1) for i in range(len(text))]
    result = []
    pos = 0
    for token in row["tokens"]:
        start = text.find(token, pos)
        if not token or start < 0 or text[pos:start].strip():
            raise ValueError(f"tokens 与原文不一致，位置 {pos}")
        pos = start + len(token)
        result.append((start, pos))
    if text[pos:].strip():
        raise ValueError("tokens 缺失尾部词")
    return result


def annotations(row):
    entities = [(e["start"], e["end"], e["type"]) for e in row["entities"]]
    for start, end, _ in entities:
        if not 0 <= start < end <= len(row["text"]):
            raise ValueError(f"无效实体区间 [{start}, {end})")
    relations = []
    for r in row["relations"]:
        head, tail = r["head"], r["tail"]
        if not (0 <= head < len(entities) and 0 <= tail < len(entities)):
            raise ValueError("关系索引越界")
        relations.append((entities[head], r["type"], entities[tail]))
    return entities, relations


@dataclass
class Labels:
    entities: list[str]
    relations: list[str]

    @classmethod
    def estimate(cls, rows, domain):
        """Counts from the training split only. Domain smoothing adds one allowed example."""
        if domain:
            from ..graph import ENTITY_TYPES, RELATIONS
            labels = cls(list(ENTITY_TYPES), list(RELATIONS))
        else:
            labels = cls(sorted({e["type"] for row in rows for e in row["entities"]}),
                         sorted({r["type"] for row in rows for r in row["relations"]}))
        if not labels.entities or not labels.relations:
            raise ValueError("训练集应至少有一种实体和关系")
        counts = torch.zeros(2, len(labels.entities), len(labels.relations))
        if domain:
            for j, roles in enumerate(RELATIONS.values()):
                for role, types in enumerate(roles):
                    for t in types:
                        counts[role, labels.entities.index(t), j] = 1
        for row in rows:
            for head, name, tail in annotations(row)[1]:
                j = labels.relations.index(name)
                for role, t in enumerate((head[2], tail[2])):
                    i = labels.entities.index(t)
                    if domain and t not in RELATIONS[name][role]:
                        raise ValueError(f"标注不满足类型约束 {head[2]} {name} {tail[2]}")
                    counts[role, i, j] += 1
        return labels, counts / counts.sum(-1, keepdim=True).clamp_min(1)

    def targets(self, rows, bounds, device):
        shape = (len(rows), max(map(len, bounds)), max(map(len, bounds)))
        e = torch.zeros(*shape, len(self.entities))
        r = torch.zeros(*shape, len(self.relations))
        for k, (row, spans) in enumerate(zip(rows, bounds)):
            start = {x: i for i, (x, _) in enumerate(spans)}
            end = {y: i for i, (_, y) in enumerate(spans)}
            entities, relations = annotations(row)
            for a, b, label in entities:
                if a not in start or b not in end:
                    raise ValueError("实体边界应与 tokens 对齐")
                e[k, start[a], end[b], self.entities.index(label)] = 1
            for head, name, tail in relations:
                r[k, start[head[0]], start[tail[0]], self.relations.index(name)] = 1
        return e.to(device), r.to(device)

    def decode(self, row, spans, entity, relation, threshold=0.5):
        """One start cell may map to several nested typed spans."""
        n = len(spans)
        by_start = defaultdict(list)
        entities, relations = [], []
        for i, j, label in (entity[:n, :n].sigmoid() >= threshold).nonzero().tolist():
            a, b = spans[i][0], spans[j][1]
            if not row["text"][a:b].strip():
                continue
            by_start[i].append(len(entities))
            entities.append(dict(text=row["text"][a:b], start=a, end=b, type=self.entities[label]))
        for i, j, label in (relation[:n, :n].sigmoid() >= threshold).nonzero().tolist():
            if len(relations) + len(by_start[i]) * len(by_start[j]) > 100000:
                raise ValueError("单条预测超过十万组关系，请检查模型训练情况及阈值")
            for head in by_start[i]:
                for tail in by_start[j]:
                    relations.append(dict(head=head, tail=tail, type=self.relations[label]))
        return {**row, "entities": entities, "relations": relations}


def evaluate(predictor, rows, batch_size=8):
    counts = torch.zeros(2, 3, dtype=torch.long)
    seen = 0
    for batch in batches(rows, batch_size):
        for row, output in zip(batch, predictor(batch), strict=True):
            seen += 1
            for i, (gold, pred) in enumerate(zip(annotations(row), annotations(output))):
                gold, pred = set(gold), set(pred)
                counts[i] += torch.tensor([len(pred & gold), len(pred), len(gold)])
    if not seen:
        raise ValueError("评估数据为空")
    return {key: dict(precision=tp / max(1, pred), recall=tp / max(1, gold),
                      f1=2 * tp / max(1, pred + gold), correct=tp, predicted=pred, gold=gold)
            for key, (tp, pred, gold) in zip(("entity", "quintuple"), counts.tolist())}
