"""python -m vistakg.pearl --help"""

import argparse
import json
from pathlib import Path

from . import Chat, Linker, encode, evaluate


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="PEARL evidence retrieval and entity linking")
    parser.add_argument("entities", type=Path, help="KB JSONL")
    parser.add_argument("mentions", type=Path, help="mention JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="local CLIP or Chinese-CLIP model directory")
    parser.add_argument("--image-root", type=Path, default=Path("."))
    parser.add_argument("--enhance", action="store_true", help="send text to PEARL_ENHANCE_URL")
    parser.add_argument("--judge", action="store_true", help="send text to PEARL_JUDGE_URL")
    parser.add_argument("--distill", action="store_true", help="learn two GCN views")
    parser.add_argument("--faiss", action="store_true", help="use FAISS exact dense retrieval")
    parser.add_argument("--save-features", type=Path, help="cache entity and mention JSONL")
    parser.add_argument("--domain", action="store_true", help="open-set history protocol")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=250)
    parser.add_argument("--beta", type=float, default=.3)
    args = parser.parse_args()
    if args.enhance and not args.model:
        parser.error("--enhance requires --model")
    outputs = [args.output]
    if args.save_features:
        outputs.extend(args.save_features/name for name in ("entities.jsonl", "mentions.jsonl"))
    paths = [p.resolve() for p in [*outputs, args.entities, args.mentions]]
    if len(set(paths)) != len(paths):
        parser.error("Choose distinct input and output files")
    entities, mentions = read(args.entities), read(args.mentions)
    judge = Chat.from_env() if args.judge else None
    if args.model:
        entities, mentions = encode(
            entities, mentions, model=args.model, image_root=args.image_root,
            device=args.device, seed=args.seed,
            enhance=Chat.from_env("ENHANCE") if args.enhance else None,
        )
    if args.distill:
        from .learn import distill
        entities, mentions = distill(entities, mentions, epochs=args.epochs,
                                     device=args.device, seed=args.seed)
    if args.save_features:
        write(outputs[1], entities)
        write(outputs[2], mentions)
    linker = Linker(entities, mentions=mentions, k=args.k, judge=judge, seed=args.seed,
                    use_faiss=args.faiss)
    if args.domain:
        rows = [linker.link(m["name"], m["type"], m.get("context", ""),
                            unit_id=m.get("unit_id")) for m in mentions]
    else:
        rows = linker.cascade(mentions, beta=args.beta)
        if mentions and all("gold_id" in m for m in mentions):
            print(json.dumps(evaluate(rows, [m["gold_id"] for m in mentions])))
    write(args.output, (dict(row, mention_id=m.get("id", i))
                        for i, (row, m) in enumerate(zip(rows, mentions))))


if __name__ == "__main__":
    main()
