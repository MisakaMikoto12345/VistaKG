"""Connect HEATS predictions to PEARL and the evidence graph."""
import json
from pathlib import Path
import re

from .graph import build_graph, RELATIONS
from .pearl import Linker, Chat, prepare_linker

FIXTURES = Path(__file__).parent / "fixtures"


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n} 需要 JSON 对象")
            yield row


def sample():
    kb = list(read_rows(FIXTURES / "entities.jsonl"))
    rows = (dict(row, trace=True, extractor="教学标注")
            for row in read_rows(FIXTURES / "units.jsonl"))
    return build_graph(rows, kb, Linker(kb))


# A conservative offline baseline for typed sentences, independent of HEATS.
VERBS = {
    "参与": "参加|参与|出席|经历", "隶属": "加入|担任|任职于|隶属|编入",
    "领导": "指挥|领导|主持|创建", "发生时间": "发生在|召开于|成立于|发生于",
    "发生地点": "在|发生在|召开于|发生于", "位于": "驻扎|抵达|到达|位于|驻",
    "出生于": "生于|出生", "逝世于": "牺牲|逝世", "改编为": "改编为|改称|更名为",
    "交往": "会见|致电|任命", "子事件": "是|属于", "提出": "提出|确立",
    "发表": "发表|题写|通过|制定", "体现": "体现|展现",
}


class Baseline:
    """Longest match over supplied names followed by local verb patterns."""
    def __init__(self, kb):
        names = {n: e["type"] for e in kb for n in [e["name"], *e.get("aliases", [])] if n}
        self.names = names
        choices = [re.escape(s) for s in sorted(names, key=len, reverse=True)]
        self.pattern = re.compile("|".join([r"\d{4}年(?:\d{1,2}月(?:\d{1,2}日)?)?", *choices]))

    def predict(self, row):
        text = row["text"]
        entities = [dict(start=m.start(), end=m.end(), text=m[0],
                         type=self.names.get(m[0], "TIME")) for m in self.pattern.finditer(text)]
        relations = []
        for i, (a, b) in enumerate(zip(entities, entities[1:])):
            between = text[a["end"]:b["start"]]
            if len(between) > 10 or re.search(r"[。；！？\n]", between):
                continue
            for label, pattern in VERBS.items():
                heads, tails = RELATIONS[label]
                if a["type"] in heads and b["type"] in tails and re.search(pattern, between):
                    relations.append(dict(head=i, tail=i+1, type=label))
                    break
            else:
                if a["type"] == "TIME" and b["type"] == "EVT":
                    relations.append(dict(head=i+1, tail=i, type="发生时间"))
        return {**row, "entities": entities, "relations": relations}


def make_predictor(options, kb):
    if not options.checkpoint:
        if options.vision:
            raise ValueError("--vision 需要 --checkpoint")
        return Baseline(kb)
    from .heats import Predictor, Vision

    vision = (Vision(options.vision, device=options.device,
                     image_root=getattr(options, "image_root", None)) if options.vision else None)
    return Predictor(options.checkpoint, device=options.device, vision=vision)


def run(options):
    """Local JSONL pipeline. External model calls require explicit flags."""
    kb = list(read_rows(options.kb))
    predictor = make_predictor(options, kb) if not options.annotated else None
    root = Path(options.image_root).resolve()
    units = []
    for row in read_rows(options.input):
        if predictor:
            original = row.get("image", "")
            image = row.get("image_file") or (original if "://" not in original else "")
            image_path = (root / image).resolve()
            if not image_path.is_relative_to(root):
                raise ValueError("图片路径超出 --image-root")
            if options.vision and image and not image_path.is_file():
                raise FileNotFoundError(image_path)
            row = predictor.predict({**row, "image": str(image_path) if image else ""})
            row["image"] = original
        row["trace"] = options.trace
        row["extractor"] = ("输入标注" if options.annotated else
                            "HEATS" if options.checkpoint else "规则基线")
        units.append(row)
    judge = Chat.from_env() if options.judge else None
    if (options.enhance or options.faiss) and not options.clip:
        raise ValueError("--enhance 和 --faiss 需要 --clip")
    if options.clip:
        linker = prepare_linker(kb, units, model=options.clip, image_root=root,
                                device=options.device, epochs=options.epochs, judge=judge,
                                use_faiss=options.faiss,
                                enhance=Chat.from_env("ENHANCE") if options.enhance else None)
    else:
        linker = Linker(kb, judge=judge)
    return build_graph(units, kb, linker)
