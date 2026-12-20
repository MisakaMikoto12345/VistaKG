"""Identity resolution, type voting and evidence-preserving triple fusion."""
from collections import Counter
from hashlib import sha256
import json
from unicodedata import normalize

from .prepare import infer_period
from .schema import ENTITY_TYPES, RELATIONS


def _key(prefix, *parts):
    row = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return prefix + sha256(row.encode()).hexdigest()[:24]


def _resolve(entity, unit, refs, linker):
    start, end, kind = entity["start"], entity["end"], entity["type"]
    if kind not in ENTITY_TYPES:
        raise ValueError(f"Unknown entity type {kind!r} in {unit['id']}")
    if not (type(start) is int and type(end) is int and 0 <= start < end <= len(unit["text"])):
        raise ValueError(f"Invalid span [{start}, {end}) in {unit['id']}")
    name = unit["text"][start:end]
    if not name.strip() or entity.get("text", name) != name:
        raise ValueError(f"Span text mismatch in {unit['id']}: {name!r}")
    canonical = entity.get("canonical") or name
    kb_id = entity.get("kb_id")
    trace = {}
    method = "provided" if "kb_id" in entity else "unlinked"
    if kind == "TIME":
        kb_id, canonical, method = None, name, "time"
    elif "kb_id" not in entity and linker is not None:
        result = linker.link(name, kind, unit["text"], image_vector=unit.get("image_vector"),
                             unit_id=unit["id"])
        kb_id = result["id"]
        canonical = result.get("name") or canonical
        method = result.get("method", "pearl")
        if unit.get("trace"):
            # Keep the top three and the linked record when outside the top three.
            trace["candidates"] = [
                {k: c[k] for k in ("id", "name", "score", "evidence")}
                for rank, c in enumerate(result.get("candidates", []))
                if rank < 3 or c["id"] == kb_id
            ]
    if kb_id:
        canonical = refs.get(kb_id, {}).get("name") or canonical
        identity = _key("n", "KB", kb_id)
    elif kind == "TIME":
        identity = _key("n", "TIME", name)
    else:
        canonical = normalize("NFKC", canonical).strip() or name
        identity = _key("n", "NIL", kind, canonical)
    return {"id": identity, "kb_id": kb_id or None, "canonical": canonical, "name": name,
            "type": kind, "start": start, "end": end, "method": method, **trace}


def _new_node(m, ref):
    node = {"id": m["id"], "kb_id": m["kb_id"], "name": m["canonical"],
            "description": ref.get("description") or ref.get("intro") or "",
            "image": ref.get("image") or "", "aliases": set(ref.get("aliases") or ()),
            "mentions": set(), "periods": set(), "votes": Counter()}
    for key in ("birth", "death", "intro"):
        if ref.get(key):
            node[key] = ref[key]
    return node


def _finalize(node):
    counts = node.pop("votes")
    # If predictions tie, each relation will be checked using its own mention.
    tied = sorted(t for t, count in counts.items() if count == max(counts.values()))
    node.update(type=tied[0], types=tied, mention_count=sum(counts.values()))
    node["aliases"].update(node["mentions"])
    node["aliases"].discard(node["name"])
    for key in ("periods", "mentions", "aliases"):
        node[key] = sorted(node[key])


def _effective_type(nodes, mention):
    types = nodes[mention["id"]]["types"]
    return types[0] if len(types) == 1 else mention["type"]


def _reason(head, tail, relation, nodes):
    if relation not in RELATIONS:
        return "unknown_relation"
    sources, targets = RELATIONS[relation]
    if _effective_type(nodes, head) not in sources or _effective_type(nodes, tail) not in targets:
        return "type_mismatch"
    if head["id"] == tail["id"]:
        return "self_loop"
    return None


def _evidence(unit, period, index):
    return {"unit_id": unit["id"], "period": period, "relation_index": index,
            **{k: unit.get(k) or "" for k in ("text", "url", "image", "title", "article_id")},
            **({"extractor": unit["extractor"]} if unit.get("extractor") else {})}


def _assemble(nodes, edges, rejected, count):
    evidence_count = sum(len(edge["evidence"]) for edge in edges)
    return {"nodes": nodes, "edges": edges, "rejected": rejected,
            "stats": {"nodes": len(nodes), "edges": len(edges), "units": count,
                      "evidence": evidence_count, "merged": evidence_count - len(edges),
                      "rejected": len(rejected)}}


def build_graph(units, kb=(), linker=None):
    """Build a snapshot. Repeated IDs are rejected; use the CLI state store for revisions.

    Input spans are half-open Python character offsets. The type vote is taken
    over all mentions, including those that do not participate in any relation.
    """
    refs = {r["id"]: r for r in kb}
    seen, nodes, records = set(), {}, []
    for unit in units:
        uid = unit["id"]
        if not uid or uid in seen:
            raise ValueError(f"Missing or duplicate unit id: {uid!r}")
        seen.add(uid)
        period = unit.get("period") or infer_period(unit["text"])
        mentions = []
        for entity in unit["entities"]:
            m = _resolve(entity, unit, refs, linker)
            mentions.append(m)
            if m["id"] not in nodes:
                nodes[m["id"]] = _new_node(m, refs.get(m["kb_id"], {}))
            node = nodes[m["id"]]
            node["mentions"].add(m["name"])
            node["votes"][m["type"]] += 1
            node["periods"].add(period)
        if unit.get("relations"):
            records.append((unit, period, mentions))

    for node in nodes.values():
        _finalize(node)

    edges, rejected, valid_nodes = {}, [], set()
    for unit, period, mentions in records:
        for index, relation in enumerate(unit["relations"]):
            left, right, label = relation["head"], relation["tail"], relation["type"]
            evidence = _evidence(unit, period, index)
            if not all(type(i) is int and 0 <= i < len(mentions) for i in (left, right)):
                rejected.append({**evidence, "relation": label, "head": left, "tail": right,
                                 "reason": "invalid_endpoint"})
                continue
            head, tail = mentions[left], mentions[right]
            evidence.update(head=head, tail=tail)
            if "score" in relation:
                evidence["score"] = relation["score"]
            reason = _reason(head, tail, label, nodes)
            if reason:
                rejected.append({**evidence, "relation": label, "reason": reason})
                continue
            source, target = head["id"], tail["id"]
            valid_nodes.update((source, target))
            eid = _key("e", source, label, target)
            if eid not in edges:
                edges[eid] = {"id": eid, "source": source, "target": target,
                              "relation": label, "evidence": []}
            edges[eid]["evidence"].append(evidence)

    return _assemble([v for k, v in nodes.items() if k in valid_nodes],
                     list(edges.values()), rejected, len(seen))
