import bz2
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from vistakg.graph.wiki import extract, main


def claim(value):
    return [{"mainsnak": {"datavalue": {"value": value}}}]


def item(qid, category, title):
    return {"id": qid, "claims": {"P31": claim({"id": category})},
            "sitelinks": {"zhwiki": {"title": title}}}


def test_redirect_and_claims():
    pages = """<mediawiki xmlns="urn:test">
    <page><title>小林</title><ns>0</ns><redirect title="林老师#生平"/></page>
    <page><title>林老师</title><revision><text>#REDIRECT [[林某]]</text></revision></page>
    <page><title>林某</title><revision><text>{{信息框|a={{示例}}}}
    '''林某'''，[[示例市|本市]]人。&lt;ref&gt;注释&lt;/ref&gt;
==生平==
    不应收录</text></revision></page></mediawiki>"""
    entry = item("Q9", "Q5", "林某")
    entry.update(aliases={"zh": [{"value": "林先生"}]}, labels={"zh": {"value": "林某"}})
    entry["claims"].update(P18=claim("Photo A.jpg"),
                           P569=claim({"time": "+1900-01-01T00:00:00Z", "precision": 9}))
    data = [entry, item("Q11", "Q4167410", "林某"), item("Q12", "Q5", "他人")]
    with TemporaryDirectory() as d:
        xml, dump, names, result = (Path(d) / n for n in ("p.xml.bz2", "w.json.gz", "q", "out"))
        xml.write_bytes(bz2.compress(pages.encode()))
        dump.write_bytes(gzip.compress(("[\n" + ",\n".join(map(json.dumps, data)) + "\n]").encode()))
        names.write_text("小林\n", "utf-8")
        main([str(xml), str(dump), "--names", str(names), "-o", str(result)])
        row = json.loads(result.read_text("utf-8"))
        assert row["id"] == "Q9" and row["type"] == "PER"
        assert row["birth"] == "1900" and row["image"].endswith("Photo%20A.jpg")
        assert row["intro"] == "林某，本市人。"
        assert {"林先生", "小林", "林老师"}.issubset(row["aliases"])


def test_override_exclusions_and_image_fallback():
    with TemporaryDirectory() as d:
        pages, data = Path(d) / "p", Path(d) / "d"
        pages.write_text("<mediawiki><page><title>示例大会</title><revision><text>"
                         "{{info\n|image=demo.png\n}}\n简介。</text></revision></page></mediawiki>", "utf-8")
        rows = [item("Q1", "Q99", "示例大会"), item("Q2", "Q13442814", "示例大会")]
        data.write_text(json.dumps(rows), "utf-8")
        assert not list(extract(pages, data, ["示例大会"]))
        hit, = extract(pages, data, ["示例大会"], {"Q99": "EVT", "Q2": "ORG"})
        assert hit["type"] == "EVT" and hit["image"].endswith("demo.png")
        assert hit["description"] == "简介。"
        with pytest.raises(ValueError):
            list(extract(pages, data, ["示例大会"], {"Q1": "bad"}))
