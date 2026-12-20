"""Graph exchange and optional Neo4j snapshot writes."""
import json
from collections import defaultdict
from pathlib import Path

from .fusion import _assemble
from .schema import ENTITY_TYPES, PERIODS, RELATIONS


def load_graph(path):
    """Read VistaKG snapshots and older exports with three parallel arrays."""
    with Path(path).open(encoding="utf-8-sig") as f:
        graph = json.load(f)
    if "evidence" not in graph:
        return graph

    periods = defaultdict(set)
    surfaces = defaultdict(set)
    seen = set()
    edges = {}
    for edge in graph["edges"]:
        eid = edge["edge_id"]
        edges[eid] = {"id": eid, "source": edge["source"], "target": edge["target"],
                      "relation": edge["relation"], "evidence": []}
    for row in graph["evidence"]:
        edge = edges[row["edge_id"]]
        item = {k: row.get(k, "") for k in ("unit_id", "article_id", "url", "title", "text",
                                           "relation_index", "evidence_id", "image_input")}
        period = row.get("period") or PERIODS[-1]
        if period == "创立和大革命时期":
            period = PERIODS[1]
        item.update(image=row.get("image_url") or "", period=period)
        for side, nid in (("head", edge["source"]), ("tail", edge["target"])):
            mention = {field: row.get(f"{side}_{field}") for field in ("start", "end", "type")}
            mention.update(name=row[f"{side}_surface"], id=nid)
            item[side] = mention
            periods[nid].add(period)
            surfaces[nid].add(mention["name"])
        seen.add(item["unit_id"])
        edge["evidence"].append(item)
    nodes = []
    for row in graph["nodes"]:
        nid = row["node_id"]
        types = row["entity_type"].split("|")
        aliases = sorted({s.strip() for s in row.get("aliases", "").split("|")
                          if s.strip() and s.strip() != row["label"]})
        nodes.append({"id": nid, "type": types[0], "types": types, "name": row["label"],
                      "aliases": aliases, "mentions": sorted(surfaces[nid]),
                      "kb_id": row.get("qid") or None, "description": row.get("description", ""),
                      "image": row.get("image_url", ""), "periods": sorted(periods[nid])})
    return _assemble(nodes, list(edges.values()), [], len(seen))


def _batches(rows, size=500):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def _merge(tx, groups, query):
    for label, rows in groups.items():
        for batch in _batches(rows):
            tx.run(query(label), rows=batch).consume()


def _write_snapshot(tx, nodes, edges):
    # Labels are closed schema literals, never arbitrary values from a file.
    remove = "".join(":" + t for t in ENTITY_TYPES)
    _merge(tx, nodes, lambda label: f"""
        UNWIND $rows AS row
        MERGE (n:VistaEntity {{id:row.id}})
        REMOVE n{remove}
        SET n += row, n:{label}
    """)
    _merge(tx, edges, lambda label: f"""
        UNWIND $rows AS row
        MATCH (a:VistaEntity {{id:row.source}}), (b:VistaEntity {{id:row.target}})
        MERGE (a)-[r:`{label}` {{id:row.id}}]->(b)
        SET r += row
    """)


def write_neo4j(graph, uri, user, password, database="neo4j"):
    """Upsert a complete snapshot; never delete unmatched nodes or edges."""
    from neo4j import GraphDatabase

    nodes, edges = defaultdict(list), defaultdict(list)
    ids = {n["id"] for n in graph["nodes"]}
    for node in graph["nodes"]:
        if node["type"] not in ENTITY_TYPES:
            raise ValueError("Invalid node type")
        nodes[node["type"]].append(node)
    for edge in graph["edges"]:
        if edge["relation"] not in RELATIONS or {edge["source"], edge["target"]} - ids:
            raise ValueError("Invalid edge")
        rows = edge["evidence"]
        props = {k: edge[k] for k in ("id", "source", "target")}
        props["evidence"] = [json.dumps(e, ensure_ascii=False) for e in rows]
        props["periods"] = sorted({e["period"] for e in rows})
        props["unit_ids"] = [e["unit_id"] for e in rows]
        props["urls"] = [e["url"] for e in rows]
        props["texts"] = [e["text"] for e in rows]
        props["images"] = [e["image"] for e in rows]
        edges[edge["relation"]].append(props)
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database=database) as session:
            session.run("CREATE CONSTRAINT vista_id IF NOT EXISTS "
                        "FOR (n:VistaEntity) REQUIRE n.id IS UNIQUE").consume()
            session.execute_write(_write_snapshot, nodes, edges)
