"""Local-only UI. No directory serving, URL fetching or remote inference."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

from .graph import build_graph, load_graph
from .pearl import Linker
from .pipeline import make_predictor, read_rows

WEB = Path(__file__).parent / "web"
MIME = {".html": "text/html", ".css": "text/css", ".svg": "image/svg+xml", ".js": "text/javascript"}


def analyze(data, kb, predictor, vision):
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise ValueError("请输入文本")
    lines = [t.strip() for t in data["text"].splitlines() if t.strip()]
    if not lines or len(lines) > 32 or any(len(t) > 180 for t in lines):
        raise ValueError("请输入 1 至 32 行，每行最多 180 个字符")
    photo = data.get("photo")
    url = data.get("url", "")
    if not isinstance(url, str) or (url and urlsplit(url).scheme not in ("http", "https")):
        raise ValueError("仅支持 http 或 https 来源网址")
    with TemporaryDirectory() as tmp:
        path = ""
        if photo:
            if not vision or not isinstance(photo, str) or len(lines) != 1:
                raise ValueError("视觉模式每次接收一条图文")
            from PIL import Image
            path = Path(tmp) / "image"
            path.write_bytes(base64.b64decode(photo, validate=True))
            with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as img:
                if img.width * img.height > 16_000_000:
                    raise ValueError("图片超过 1600 万像素")
                img.verify()
        units = []
        for i, text in enumerate(lines):
            result = predictor.predict(dict(id=f"local-{i+1}", title="本地输入",
                                            text=text, url=url, image=str(path)))
            result["image"] = ""
            result.update(trace=True, extractor="规则基线" if not hasattr(predictor, "network") else "HEATS")
            units.append(result)
    return build_graph(units, kb, Linker(kb))


def create_server(options):
    kb = list(read_rows(options.kb))
    predictor = make_predictor(options, kb)
    graph = load_graph(options.graph) if options.graph else None
    lock = Lock()
    config = dict(model="HEATS" if options.checkpoint else "规则基线",
                  vision=bool(options.vision), custom=bool(options.graph))
    assets = {"/"+p.name: p for p in WEB.iterdir() if p.suffix in MIME}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", code=200):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime+"; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                             "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def check_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self.check_host():
                return self.reply({}, code=403)
            route = urlsplit(self.path).path
            if route == "/api/config":
                return self.reply(config)
            if route == "/api/graph":
                return self.reply(graph)
            file = assets.get("/index.html" if route == "/" else route)
            if file:
                return self.reply(file.read_bytes(), MIME[file.suffix])
            self.reply({}, code=404)

        def do_POST(self):
            if not self.check_host() or self.headers.get("Origin") != "http://"+self.headers["Host"]:
                return self.reply({}, code=403)
            if self.path != "/api/analyze" or self.headers.get_content_type() != "application/json":
                return self.reply({}, code=400)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 6_000_000:
                    return self.reply({"error": "输入过大或为空"}, code=413)
                data = json.loads(self.rfile.read(n))
                with lock:
                    result = analyze(data, kb, predictor, config["vision"])
            except ValueError as exc:
                return self.reply({"error": str(exc)}, code=400)
            except Exception:
                return self.reply({"error": "处理失败，请检查图片、文本长度和模型配置。"}, code=422)
            self.reply(result)

    return ThreadingHTTPServer(("127.0.0.1", options.port), Handler)


def serve(options):
    with create_server(options) as server:
        print(f"VistaKG   http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
