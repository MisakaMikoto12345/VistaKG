"""Check CLI, static bundle and HTTP UI against the same fixture."""
from http.client import HTTPConnection
import json
from threading import Thread
import sys

import pytest

from vistakg.__main__ import main, parser
from vistakg.graph import ENTITY_TYPES, RELATIONS
from vistakg.pipeline import sample, FIXTURES
from vistakg.server import WEB, create_server


def test_browser_fixture_and_trace():
    stored = (WEB / "sample.js").read_text(encoding="utf-8").strip()
    graph = json.loads(stored.removeprefix("window.SAMPLE = ").removesuffix(";"))
    # Python 3.12 changed float summation. Ignore last-bit score differences.
    def rounded(x):
        if isinstance(x, float):
            return round(x, 10)
        if isinstance(x, list):
            return [rounded(i) for i in x]
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        return x

    assert rounded(graph) == rounded(sample())
    assert graph["stats"] == dict(nodes=19, edges=21, evidence=23, rejected=0, merged=2, units=19)
    assert {n["type"] for n in graph["nodes"]} == set(ENTITY_TYPES)
    for edge in graph["edges"]:
        assert edge["relation"] in RELATIONS
        for row in edge["evidence"]:
            for endpoint in (row["head"], row["tail"]):
                assert row["text"][endpoint["start"]:endpoint["end"]] == endpoint["name"]
                if endpoint["type"] != "TIME":
                    assert len(endpoint["candidates"][0]["evidence"]) == 14


def test_cli_annotated(monkeypatch, tmp_path):
    src = FIXTURES / "units.jsonl"
    path = tmp_path / "test" / "graph.json"
    monkeypatch.setattr(sys, "argv", ["vistakg", "run", str(src), "-o", str(path),
                                     "--annotated", "--trace"])
    main()
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["stats"] == sample()["stats"]
    assert result["edges"][0]["evidence"][0]["extractor"] == "输入标注"


@pytest.fixture
def ui():
    options = parser().parse_args(["serve", "--port", "0"])
    with create_server(options) as srv:
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        client = HTTPConnection(*srv.server_address, timeout=5)
        try:
            yield client
        finally:
            client.close()
            srv.shutdown()
            thread.join()


def test_server(ui):
    ui.request("GET", "/")
    assert b"VistaKG" in ui.getresponse().read()
    headers = {"Origin": f"http://127.0.0.1:{ui.port}", "Content-Type": "application/json"}
    ui.request("POST", "/api/analyze", json.dumps({"text": "刘飞参加了长征。\n刘飞参加了红军长征。"}), headers)
    graph = json.load(ui.getresponse())
    assert graph["stats"]["edges"] == 1
    assert graph["stats"]["merged"] == 1
    assert graph["edges"][0]["evidence"][0]["extractor"] == "规则基线"
    ui.request("POST", "/api/analyze", json.dumps({"text": "长征", "photo": "YQ=="}), headers)
    assert ui.getresponse().status == 400


def test_server_is_local(ui):
    ui.request("GET", "/../pipeline.py")
    assert ui.getresponse().status == 404
    ui.request("POST", "/api/analyze", b"{}", {"Origin": "https://example.org"})
    assert ui.getresponse().status == 403
    ui.request("GET", "/api/config", headers={"Host": "example.org"})
    assert ui.getresponse().status == 403
