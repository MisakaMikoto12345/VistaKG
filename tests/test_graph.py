import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vistakg.graph import (ENTITY_TYPES, PERIODS, RELATIONS, build_graph, build_reference,
                           load_graph, prepare_articles)
from vistakg.graph.__main__ import main
from vistakg.graph.split import has_image, partition
from vistakg.graph.storage import _write_snapshot
from vistakg.pearl import Linker


@pytest.fixture
def workdir():
    with TemporaryDirectory() as directory:
        yield Path(directory)


def unit(uid="u1", kind="PER", relation="参与"):
    return {"id": uid, "text": "小林参加大会。", "url": "https://example.org/a",
            "entities": [{"start": 0, "end": 2, "type": kind},
                         {"start": 4, "end": 6, "type": "EVT"}],
            "relations": [{"head": 0, "tail": 1, "type": relation}]}


def test_article_splitting_caption_and_dedup():
    html = """<title>史料</title><nav>跳过</nav><article><script>skip</script>
        <p>1935年。会议召开。</p><figure><img src="/1.jpg" alt="合影纪念照片">
        <figcaption>当天照片</figcaption></figure><img src="/1.jpg">
        <img src="/2.jpg" alt="交通地图"></article>"""
    page = {"url": "https://example.org/a", "html": html}
    body, caption = prepare_articles([page, {**page, "url": page["url"] + "#fragment"}])
    assert body["text"] == "1935年。会议召开。"
    assert body["period"] == PERIODS[2]
    assert caption["text"] == "合影纪念照片"
    assert caption["title"] == "史料"
    assert caption["image"] == "https://example.org/1.jpg"
    assert body["id"] != caption["id"]


def test_reference_index_exact_first(workdir):
    rows = [{"name": f"林{i}", "id": str(i), "redirects": ["小林"], "type": "PER"}
            for i in range(5)]
    rows += [{"name": "小林", "id": "Q", "type": "PER"},
             {"name": "小林", "id": "00", "kind": "disambiguation", "type": "PER"}]
    path = workdir / "wiki.sqlite"
    hits = list(build_reference(rows, ["小林", "小林"], path))
    assert [r["id"] for r in hits] == ["Q", "0", "1", "2"]
    assert list(build_reference(None, ["林2"], path)) == [hits[3]]


def test_link_and_merge():
    kb = [{"name": "林先生", "id": "P", "type": "PER", "aliases": ["小林"],
           "image": "person.jpg", "birth": "1910"}]
    newer = {**unit("u2"), "image": "meeting.jpg", "period": PERIODS[1]}
    graph = build_graph([unit(), newer], kb, Linker(kb))
    assert len(graph["edges"]) == 1
    assert len(graph["edges"][0]["evidence"]) == 2
    row = graph["edges"][0]["evidence"][1]
    assert row["head"]["name"] == "小林"
    assert row["image"] == "meeting.jpg"
    person = graph["nodes"][0]
    assert person["image"] == "person.jpg" and person["birth"] == "1910"
    assert person["name"] == "林先生" and person["aliases"] == ["小林"]
    assert len(person["periods"]) == 2 and person["mention_count"] == 2


def test_majority_tie_and_type_check():
    rows = [unit("a"), unit("b", "DOC"), unit("c")]
    for row in rows:
        row["entities"][0].update(kb_id="Q1")
    tied = build_graph(rows[:2])
    assert tied["rejected"][0]["reason"] == "type_mismatch"
    assert tied["nodes"][0]["types"] == ["DOC", "PER"]
    majority = build_graph(rows)
    assert not majority["rejected"]
    assert majority["nodes"][0]["type"] == "PER"
    assert majority["edges"][0]["evidence"][1]["head"]["type"] == "DOC"


def test_invalid_edges_and_self_loop():
    row = unit(kind="ORG")
    row["relations"] = [{"head": 0, "type": "隶属", "tail": 0},
                        {"head": 0, "type": "位于", "tail": 1},
                        {"head": 0, "type": "未知", "tail": 1},
                        {"head": -1, "type": "参与", "tail": 1}]
    graph = build_graph([row])
    assert graph["nodes"] == graph["edges"] == []
    assert [r["reason"] for r in graph["rejected"]] == [
        "self_loop", "type_mismatch", "unknown_relation", "invalid_endpoint"]
    with pytest.raises(ValueError):
        build_graph([row, row])
    row["entities"][0]["end"] = 999
    with pytest.raises(ValueError):
        build_graph([row])


def test_time_identity_and_schema():
    assert len(ENTITY_TYPES) == 7 and len(RELATIONS) == 14
    row = unit()
    row.update(text="大会在1935年举行。",
               entities=[dict(start=0, end=2, type="EVT"),
                         dict(start=3, end=8, type="TIME", canonical="过去", kb_id="Q1")],
               relations=[dict(head=0, tail=1, type="发生时间")])
    target = build_graph([row])["nodes"][1]
    assert target["name"] == "1935年" and target["kb_id"] is None


def test_revisions_replay_and_rollback(workdir):
    source, result, state = [workdir / s for s in ("units.jsonl", "out.json", "state.db")]

    def apply(row):
        source.write_text(json.dumps(row), encoding="utf-8")
        main(["build", str(source), "-o", str(result), "--state", str(state)])
        return load_graph(result)

    original = apply(unit())
    assert apply(unit()) == original
    assert apply(unit("u2"))["stats"]["evidence"] == 2
    assert apply(unit(relation="领导"))["stats"]["edges"] == 2
    with pytest.raises(ValueError):
        apply({**unit(), "text": ""})
    last = apply({"id": "u2", "deleted": True})
    assert last["stats"]["edges"] == 1 and last["edges"][0]["relation"] == "领导"


def test_legacy_export_drops_local_paths(workdir):
    data = {"nodes": [dict(node_id="x", entity_type="PER|ORG", label="小林", aliases="甲 | 乙"),
                      dict(node_id="y", entity_type="EVT", label="大会")],
            "edges": [dict(edge_id="e", source="x", relation="参与", target="y")],
            "evidence": [dict(edge_id="e", unit_id="u", head_surface="小林", tail_surface="大会",
                              image_path="private.png", image_url="https://example.org/photo")]}
    path = workdir / "legacy.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    graph = load_graph(path)
    assert graph["nodes"][0]["aliases"] == ["乙", "甲"]
    assert graph["stats"]["evidence"] == 1
    assert "private.png" not in str(graph)


def test_cypher_parameters():
    class Tx:
        def __init__(self):
            self.calls = []

        def run(self, query, rows):
            self.calls.append((query, rows))
            return self

        def consume(self):
            pass

    tx = Tx()
    _write_snapshot(tx, {"PER": [{"id": "x", "name": "小林"}]}, {"参与": [{"id": "e"}]})
    assert len(tx.calls) == 2
    assert "小林" not in tx.calls[0][0]
    assert "MERGE" in tx.calls[1][0]


def test_stratified_sample_exact_and_reproducible():
    rows = [dict(id=str(i), text=f"句子{i}", period=PERIODS[i % 2],
                 image_usable=bool(i % 4 >= 2)) for i in range(100)]
    rows += [dict(id="bad", text=" "), dict(id="dup", text=" 句 子 ０ ")]
    sampled, discard = partition(rows, count=20, seed=17)
    assert discard == [{"id": "bad", "reason": "empty"},
                       {"id": "dup", "reason": "duplicate", "retained": "0"}]
    assert sampled == partition(rows, count=20, seed=17)[0]
    assert sampled != partition(rows, count=20, seed=18)[0]
    for period in PERIODS[:2]:
        for image in (True, False):
            assert sum(r["period"] == period and has_image(r) == image
                       for r in sampled["sample"]) == 5


def test_split_sizes_disjoint_and_exact():
    rows = [dict(id=str(i), text=f"文本{i}", period=PERIODS[i % 8],
                 image_usable=i % 3 == 1) for i in range(1885)]
    parts, rejected = partition(rows)
    assert not rejected
    assert [len(x) for x in parts.values()] == [1501, 190, 194]
    assert len({r["id"] for part in parts.values() for r in part}) == len(rows)
    reduced, _ = partition(rows[:50])
    assert [len(x) for x in reduced.values()] == [40, 5, 5]
    with pytest.raises(ValueError):
        partition(rows[:10], sizes=(1, 2, 3))


def test_image_availability(workdir):
    (workdir / "image.jpg").write_bytes(b"data")
    assert has_image({"image_file": "image.jpg"}, workdir)
    assert not has_image({"image_file": "missing.jpg"}, workdir)
    assert not has_image({"image": "https://example.org/photo.jpg"}, workdir)
    assert not has_image({"image_usable": False, "image_file": "image.jpg"}, workdir)
