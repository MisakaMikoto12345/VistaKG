"""Extract a small local reference KB from Chinese Wikipedia and Wikidata dumps."""
import argparse
import bz2
from collections import defaultdict
import gzip
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import quote
from xml.etree import ElementTree as ET

from .__main__ import dump_rows
from .reference import _name, build_reference
from .schema import ENTITY_TYPES

# Conservative direct instance-of mapping. Extra classes may be supplied via --types.
TYPES = {
    "Q5": "PER", "Q43229": "ORG", "Q7278": "ORG", "Q4830453": "ORG",
    "Q1656682": "EVT", "Q178561": "EVT", "Q515": "LOC", "Q6256": "LOC",
    "Q571": "DOC", "Q47461344": "DOC",
}
EXCLUDED = {"Q13442814", "Q4167836", "Q4167410", "Q3331189"}
LANGS = ("zh-hans", "zh-cn", "zh", "zh-hant", "zh-tw", "zh-hk")


def _stream(path, mode):
    path = Path(path)
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix.lower(), open)
    return opener(path, mode, **({"encoding": "utf-8-sig"} if "t" in mode else {}))


def _pages(path):
    with _stream(path, "rb") as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or page.tag.rsplit("}", 1)[-1] != "page":
                continue
            if page.findtext("{*}ns", "0") == "0":
                title = page.findtext("{*}title", "")
                redirect = page.find("{*}redirect")
                target = redirect.get("title", "") if redirect is not None else ""
                text = page.findtext("{*}revision/{*}text") or page.findtext(
                    "{*}revision/{*}slots/{*}slot/{*}text", "")
                if not target and text.lstrip().startswith("#"):
                    match = re.match(r"\s*#(?:REDIRECT|重定向|重新導向)\s*\[\[([^\]]+)", text, re.I)
                    if match:
                        target = match[1]
                if title:
                    yield title, target.split("#", 1)[0], text
            page.clear()
            root.clear()


def _items(path):
    """Official one-item-per-line JSON array, JSONL, or compact array fixtures."""
    with _stream(path, "rt") as stream:
        for line in stream:
            text = line.strip().rstrip(",")
            if not text or text in ("[", "]"):
                continue
            row = json.loads(text)
            if isinstance(row, list):
                yield from row
            else:
                yield row


def _values(item, prop):
    statements = (item.get("claims") or {}).get(prop, ())
    for rank in ("preferred", "normal"):
        for statement in statements:
            if statement.get("rank", "normal") == rank:
                data = statement.get("mainsnak", {}).get("datavalue", {})
                if "value" in data:
                    yield data["value"]


def _date(value):
    if not isinstance(value, dict) or value.get("precision", 0) < 9:
        return ""
    date = value.get("time", "").split("T", 1)[0].lstrip("+")
    if not re.fullmatch(r"-?\d{4,}-\d{2}-\d{2}", date):
        return ""
    return date.rsplit("-", 2)[0] if value["precision"] == 9 else (
        date.rsplit("-", 1)[0] if value["precision"] == 10 else date)


def _lead(text):
    """Lightweight best-effort cleanup, intentionally no template expansion."""
    text = text.split("\n==", 1)[0]
    text = re.sub(r"<!--.*?-->|<ref\b[^>]*?/>|<ref\b.*?</ref>", "", text, flags=re.I | re.S)
    for _ in range(10):
        shorter = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if text == shorter:
            break
        text = shorter
    text = re.sub(r"\[\[(?:File|Image|Category|文件|檔案|分类|分類):[^\n]*?\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[(?:[^][|]*\|)?([^][]*)\]\]", r"\1", text)
    text = re.sub(r"<[^>]+>|'{2,}", "", text)
    return " ".join(unescape(text).split())[:320]


def _image(filename):
    return "https://commons.wikimedia.org/wiki/Special:FilePath/" + quote(filename, safe="")


def _attributes(item, overrides):
    classes = [v.get("id") for v in _values(item, "P31") if isinstance(v, dict)]
    if EXCLUDED.intersection(classes):
        return None
    kind = overrides.get(item["id"]) or next((overrides[c] for c in classes if c in overrides), None)
    kind = kind or next((TYPES[c] for c in classes if c in TYPES), None)
    if not kind:
        return None
    attrs = {"id": item["id"], "type": kind}
    photo = next(_values(item, "P18"), None)
    if isinstance(photo, str) and photo:
        attrs["image"] = _image(photo)
    if kind == "PER":
        for key, prop in (("birth", "P569"), ("death", "P570")):
            date = _date(next(_values(item, prop), None))
            if date:
                attrs[key] = date
    return attrs


def extract(pages, wikidata, names, overrides=None):
    """Resolve input names through redirects, sitelinks and Chinese aliases."""
    overrides = overrides or {}
    if any(not re.fullmatch(r"Q[1-9]\d*", k) or v not in ENTITY_TYPES or v == "TIME"
           for k, v in overrides.items()):
        raise ValueError("Type overrides must map Q identifiers to non-time entity types")
    names = list(dict.fromkeys(n.strip() for n in names if n.strip()))
    requested = {_name(n) for n in names}
    if not requested:
        raise ValueError("Empty name list")
    redirects = {_name(title): _name(target) for title, target, _ in _pages(pages) if target}
    by_title = defaultdict(set)
    for name in names:
        current = _name(name)
        visited = set()
        while current in redirects and current not in visited:
            visited.add(current)
            current = redirects[current]
        if current not in visited:
            by_title[current].add(name)
    # Add directly linked redirects to the matched Chinese titles.
    for alias, target in redirects.items():
        if target in by_title:
            by_title[target].add(alias)
    del redirects

    matches = defaultdict(list)
    for item in _items(wikidata):
        if not re.fullmatch(r"Q[1-9]\d*", item.get("id", "")):
            continue
        title = (item.get("sitelinks") or {}).get("zhwiki", {}).get("title", "")
        labels_by_lang = item.get("labels") or {}
        aliases_by_lang = item.get("aliases") or {}
        if not title and not labels_by_lang and not aliases_by_lang:
            continue
        key = _name(title)
        labels = [labels_by_lang[lang]["value"] for lang in LANGS if lang in labels_by_lang]
        aliases = [a["value"] for lang in LANGS for a in aliases_by_lang.get(lang, [])]
        if key not in by_title and not any(_name(a) in requested for a in labels + aliases):
            continue
        row = _attributes(item, overrides)
        if not row:
            continue
        name = labels[0] if labels else title
        if not name:
            continue
        other = set(labels + aliases + [title]) | by_title.get(key, set())
        desc = next((item["descriptions"][lang]["value"] for lang in LANGS
                     if lang in item.get("descriptions", {})), "")
        row.update(name=name, aliases=sorted(other - {"", name}), description=desc)
        matches[key].append(row)

    remaining = set(matches) - {""}
    if remaining:
        for title, redirect, text in _pages(pages):
            key = _name(title)
            if redirect or key not in remaining:
                continue
            lead = _lead(text)
            image = re.search(
                r"(?im)^\s*\|\s*(?:image|图片|圖像|图像)\s*=\s*"
                r"([^{}\[\]|\n<>]+?\.(?:jpe?g|png|gif|svg|webp))\s*$", text)
            for row in matches[key]:
                row["intro"] = lead
                if not row["description"]:
                    row["description"] = lead
                if image:
                    row.setdefault("image", _image(image[1].strip()))
            remaining.remove(key)
            if not remaining:
                break
    yield from build_reference((r for rows in matches.values() for r in rows), names)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m vistakg.graph.wiki")
    parser.add_argument("pages", type=Path, help="中文维基百科 pages-articles XML")
    parser.add_argument("wikidata", type=Path, help="Wikidata 逐行 JSON 转储")
    parser.add_argument("--names", type=Path, required=True, help="每行一个名称")
    parser.add_argument("--types", type=Path, help="条目或 P31 类别编号至类型代号的 JSON 对象")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {p.resolve() for p in (args.pages, args.wikidata, args.names, args.types) if p}:
        parser.error("输出文件不能覆盖输入")
    overrides = json.loads(args.types.read_text("utf-8-sig")) if args.types else {}
    names = args.names.read_text("utf-8-sig").splitlines()
    dump_rows(extract(args.pages, args.wikidata, names, overrides), args.output)


if __name__ == "__main__":
    main()
