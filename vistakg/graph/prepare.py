"""Deterministic, network-free conversion of archived articles into text units."""
import hashlib
import re
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit

from .schema import PERIODS


def infer_period(text, section=""):
    """Approximate period tagging. An explicit period on the article takes priority."""
    anchors = (
        (0, r"五四运动|新文化运动|辛亥革命"),
        (1, r"中共一大|国民革命军|北伐战争|大革命时期"),
        (2, r"长征|土地革命|遵义会议|秋收起义|南昌起义|井冈山会师"),
        (3, r"抗日战争|八路军|新四军|抗战|百团大战|卢沟桥事变"),
        (4, r"解放战争|渡江战役|辽沈战役|淮海战役|平津战役"),
        (5, r"开国大典|抗美援朝|社会主义改造|第一个五年计划"),
        (6, r"纪念活动|纪念馆|传承|缅怀"),
    )
    for source in (text, section):
        m = re.search(r"(?<!\d)(18\d{2}|19\d{2}|20\d{2})年", source)
        if m:
            year = int(m.group(1))
            # Avoid guessing a finer boundary from the year alone if cues exist.
            if year not in {1921, 1927, 1937, 1945, 1949}:
                return PERIODS[sum(year >= start for start in (1921, 1927, 1937, 1945, 1949, 1979))]
        for i, pattern in anchors:
            if re.search(pattern, source):
                return PERIODS[i]
        if m:
            return PERIODS[sum(year >= start for start in (1921, 1927, 1937, 1945, 1949, 1979))]
    return PERIODS[-1]


class _ArticleParser(HTMLParser):
    """Prefer article/main text. Never load linked resources."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.title = []
        self.line = []
        self.images = []
        self.captions = set()
        self.in_caption = False
        self.in_title = False
        self.depth = 0
        self.skipped = 0

    def flush(self):
        text = "".join(self.line).strip()
        if text:
            if self.in_caption:
                self.captions.add(len(self.parts))
            self.parts.append((text, self.depth))
        self.line.clear()

    def handle_starttag(self, tag, attrs):
        if tag in {"nav", "script", "style", "footer", "noscript", "aside"}:
            self.skipped += 1
        if self.skipped:
            return
        if tag == "title":
            self.in_title = True
        if tag in {"article", "main", "p", "figure", "figcaption", "br", "div", "h1"}:
            self.flush()
        if tag in {"article", "main"}:
            self.depth += 1
        if tag == "figcaption":
            self.in_caption = True
        if tag == "img":
            a = dict(attrs)
            self.images.append((len(self.parts), self.depth, a.get("data-src") or a.get("src"),
                                a.get("alt") or ""))

    def handle_endtag(self, tag):
        if tag in {"nav", "script", "style", "footer", "noscript", "aside"}:
            self.skipped = max(0, self.skipped - 1)
        if self.skipped:
            return
        if tag == "title":
            self.in_title = False
        if tag in {"article", "main", "p", "figure", "figcaption", "div", "h1"}:
            self.flush()
        if tag in {"article", "main"}:
            self.depth = max(0, self.depth - 1)
        if tag == "figcaption":
            self.in_caption = False

    def handle_data(self, data):
        if not self.skipped:
            (self.title if self.in_title else self.line).append(data)


def parse_html(html, url=""):
    parser = _ArticleParser()
    parser.feed(html)
    parser.close()
    parser.flush()
    depth = max([d for _, d in parser.parts] + [d for _, d, *_ in parser.images] + [0])
    pictures = []
    for index, level, src, alt in parser.images:
        if not src or level != depth:
            continue
        nearby = [parser.parts[i][0] for i in (index, index - 1)
                  if 0 <= i < len(parser.parts) and parser.parts[i][1] == depth]
        explanation = next((v for v in nearby if 4 <= len(v) <= 100), "")
        pictures.append({"url": urljoin(url, src), "alt": alt, "caption": explanation})
    return {"title": "".join(parser.title).strip(), "url": url, "images": pictures,
            "text": "\n".join(t for i, (t, level) in enumerate(parser.parts)
                              if level == depth and i not in parser.captions)}


def _split(text, minimum=35, maximum=180):
    pending = ""
    for sentence in re.split(r"(?<=[。；;！？])|[\r\n]+", text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if pending and len(pending) + len(sentence) > maximum:
            yield pending
            pending = ""
        pending += sentence
        while len(pending) >= minimum:
            yield pending[:maximum]
            pending = pending[maximum:]
    if pending:
        yield pending


def prepare_articles(articles):
    """Yield one unit per text segment or valid caption, deduplicated within this run."""
    pages, pictures = set(), set()
    for article in articles:
        url = urldefrag(article.get("url", "")).url
        if "html" in article:
            article = {**parse_html(article["html"], url), **article}
        key = url or article.get("id") or article["text"]
        if key in pages:
            continue
        pages.add(key)
        uid = article.get("id") or hashlib.sha256(key.encode()).hexdigest()[:20]

        def record(suffix, text, image=""):
            return {"id": f"{uid}-{suffix}", "article_id": uid, "title": article.get("title", ""),
                    "url": url, "text": text, "image": image,
                    "period": article.get("period") or infer_period(text, article.get("section", ""))}

        for i, text in enumerate(_split(article.get("text", ""))):
            yield record(f"t{i}", text)
        for picture in article.get("images", []):
            if not picture.get("url") or picture.get("relevant") is False:
                continue
            image = urldefrag(urljoin(url, picture["url"])).url
            if image in pictures or urlsplit(image).scheme not in ("", "http", "https"):
                continue
            caption = next((str(picture[k]).strip() for k in ("alt", "caption", "paragraph")
                            if picture.get(k) and len(str(picture[k]).strip()) >= 4), "")
            if not caption or re.search(r"地图|封面|统计表|二维码|网站标识|^点击", caption):
                continue
            pictures.add(image)
            row = record("i" + hashlib.sha256(image.encode()).hexdigest()[:16], caption, image)
            if picture.get("image_file"):
                row["image_file"] = picture["image_file"]
            yield row
