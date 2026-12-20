import json
import sys

import pytest

from vistakg.pearl import Chat, Linker, evaluate, evidence


def test_lexical_nil_and_time():
    kb = [dict(id="q1", name="第一图书馆", aliases=["一图"], type="ORG")]
    linker = Linker(kb)
    assert linker.link("一图", "ORG")["id"] == "q1"
    assert linker.link("一图", "LOC")["id"] is None
    assert linker.link("第一图书", "ORG")["id"] is None
    assert linker.link("１９３９年", "TIME")["name"] == "１９３９年"
    assert Linker([]).link("x", "PER")["id"] is None
    with pytest.raises(ValueError):
        Linker(kb + kb)


def test_evidence_order_and_nine_channels():
    assert evidence([1, 0, 0, .5, 0, 0, 0, 0], .2, True, False)[8:] == [
        .2, 1.5/8, 1, .5, 1, 0,
    ]
    a, b = [1., 0.], [0., 1.]
    query = dict(name="Z", text_vector=a, image_vector=b, group_text=b, group_image=a)
    kb = [dict(id="i", name="X", text_vector=a, image_vector=b),
          dict(id="g", name="Y", text_vector=b, group_text=b, group_image=a),
          dict(id="l", name="Z", text_vector=b)]
    ranked = Linker(kb, k=1).rank(query)
    f = {x["id"]: x["evidence"] for x in ranked}
    assert set(f) == {"i", "g", "l"}
    assert f["i"][:4] == [1, 0, 0, 1]
    assert f["g"][4:8] == [1, 0, 0, 1]
    assert f["l"][-2:] == [1, 0]
    assert all(len(vector) == 14 for vector in f.values())


def test_trigger_shuffle_and_invalid_answer(monkeypatch):
    kb = [dict(id="a", name="abcd"), dict(id="b", name="abcz")]
    ms = [dict(name="abc"), dict(name="abcd")]
    class Fake:
        def choose(self, row, options, *, allow_nil):
            assert not allow_nil
            assert {x["id"] for x in options} == {"a", "b"}
            return "b"

    link = Linker(kb, judge=Fake())
    out = link.cascade(ms)
    assert [row["method"] for row in out] == ["stage2", "stage1"]
    assert [row["id"] for row in out] == ["b", "a"]
    assert evaluate(out, ["b", "missing"])["MRR@20"] == .5
    monkeypatch.setattr(link.judge, "choose", lambda *args, **kwargs: "invalid")
    assert link.cascade(ms)[0]["id"] == "a"


def test_faiss_union_matches_exact_scoring():
    pytest.importorskip("faiss")
    from vistakg.pearl.rank import PAIRS

    a, b = [2., 0.], [0., 3.]
    query = dict(name="Z", text_vector=a, image_vector=b, group_text=b, group_image=a)
    # Each channel has a distinct nearest neighbor, followed by the lexical hit
    # and one name-supplemented candidate with negative text similarity.
    kb = []
    for i, (source, target) in enumerate(PAIRS):
        row = dict(id=i, name=str(i), text_vector=[-1., -1.])
        row[target] = query[source]
        kb.append(row)
    kb.extend(dict(id=i, name=name, text_vector=[-1., -1.])
              for i, name in enumerate(["Z", "extra", "unused"], 8))
    baseline = Linker(kb, k=1).rank(query, supplement=[9])
    ranked = Linker(kb, k=1, use_faiss=True).rank(query, supplement=[9])
    assert {r["id"] for r in ranked} == set(range(10))
    expected = {r["id"]: r for r in baseline}
    for row in ranked:
        target = expected[row["id"]]
        assert row["evidence"] == pytest.approx(target["evidence"], abs=1e-6)
        assert row["score"] == pytest.approx(target["score"], abs=1e-6)
    assert len(Linker(kb, use_faiss=True).rank(query)) == len(kb)


def test_open_set_supplement_and_response_validation(monkeypatch):
    judge = Chat("http://localhost/chat", "tiny")
    kb = [dict(id=i, name=f"a{i:02d}") for i in range(30)]
    kb.append(dict(id="extra", name="Target"))
    link = Linker(kb, judge=judge)
    reply = {}
    monkeypatch.setattr(judge, "_call", lambda *args: {"name": "Target", **reply})
    row = link.link("a00", "PER")
    assert len(row["candidates"]) == 21
    assert row["id"] == "extra"
    reply["choice"] = 0
    assert link.link("a00", "PER")["id"] is None
    reply["choice"] = 1
    assert link.link("a00", "PER")["id"] == 0


def test_cli(tmp_path, monkeypatch, capsys):
    from vistakg.pearl.__main__ import main

    kb, ms, out = [tmp_path / f"{name}.jsonl" for name in ("kb", "ms", "out")]
    kb.write_text('{"name":"abc","id":"e"}\n', encoding="utf-8")
    ms.write_text('{"name":"abc","gold_id":"e"}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pearl", str(kb), str(ms), "--output", str(out)])
    main()
    assert json.loads(capsys.readouterr().out)["Hit@1"] == 1.
    assert json.loads(out.read_text(encoding="utf-8"))["id"] == "e"


def test_shared_graph_and_distillation():
    torch = pytest.importorskip("torch")
    from vistakg.pearl.learn import distill, neighborhoods, subgraphs

    x = torch.eye(6)
    graph = neighborhoods(x, x, x, 2, block=2)
    assert all(i not in row and all(i in graph[j] for j in row)
               for i, row in enumerate(graph))
    roots, adj = subgraphs(graph)
    assert torch.equal(roots[:, 0], torch.arange(6))
    assert torch.allclose(adj, adj.transpose(1, 2))

    entries = [dict(id=i, name=str(i), text_vector=v, semantic_vector=v,
                    image_vector=v if i % 2 else None) for i, v in enumerate(x.tolist())]
    es, ms = distill(entries[2:], entries[:2], epochs=1, hidden=8)
    assert all(torch.isfinite(torch.tensor(r["group_text"])).all() for r in es+ms)
    assert any(ms[0]["group_image"])  # missing image can borrow neighbor signals
    assert Linker(es).rank(ms[0])
    for e in entries:
        e.pop("image_vector")
    es, ms = distill(entries[2:], entries[:2], epochs=1, hidden=8)
    assert not any(ms[0]["group_image"])


def test_local_chinese_clip_to_graph(tmp_path):
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from PIL import Image
    from vistakg.graph import build_graph
    from vistakg.pearl import prepare_linker

    dim = dict(hidden_size=16, intermediate_size=32, num_attention_heads=2,
               num_hidden_layers=1)
    cfg = tf.ChineseCLIPConfig(text_config=dict(dim, vocab_size=10),
                               vision_config=dict(dim, image_size=16, patch_size=8),
                               projection_dim=8)
    tf.ChineseCLIPModel(cfg).save_pretrained(tmp_path)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n甲\n乙\n", encoding="utf-8")
    processor = tf.ChineseCLIPProcessor(
        image_processor=tf.ChineseCLIPImageProcessor(size={"height": 16, "width": 16},
                                                     crop_size=16),
        tokenizer=tf.BertTokenizer(vocab_file=str(vocab)),
    )
    processor.save_pretrained(tmp_path)
    Image.new("RGB", (16, 16), "red").save(tmp_path/"a.png")
    kb = [dict(id="q", name="甲", type="PER", image_file="a.png", semantic="甲")]
    units = [dict(id="m", text="甲乙", image="a.png",
                  entities=[dict(start=0, end=1, type="PER"), dict(start=1, end=2, type="ORG")],
                  relations=[dict(head=0, tail=1, type="隶属")])]
    linker = prepare_linker(kb, units, model=tmp_path, image_root=tmp_path, epochs=1)
    match = linker.link("甲", "PER", "甲乙", unit_id="m")
    assert match["candidates"][0]["evidence"][-2:] == [1, 1]
    graph = build_graph(units, kb, linker)
    assert any(n["kb_id"] == "q" for n in graph["nodes"])
