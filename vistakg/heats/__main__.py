"""Command line interface. Large inference files are processed one minibatch at a time."""

import argparse
import json
from pathlib import Path

import torch

from . import Config, Grounder, Predictor, Vision, evaluate, train
from .data import batches, read


def parser():
    p = argparse.ArgumentParser(prog="python -m vistakg.heats")
    commands = p.add_subparsers(dest="action", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    shared.add_argument("--threads", type=int, default=4)

    fit = commands.add_parser("train", parents=[shared])
    fit.add_argument("train")
    fit.add_argument("dev")
    fit.add_argument("checkpoint")
    fit.add_argument("--epochs", type=int, default=60)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--batch-size", type=int)
    fit.add_argument("--lr", type=float)
    fit.add_argument("--vision-dim", type=int, default=768)
    fit.add_argument("--generic", action="store_true", help="从训练集推断标签空间")
    fit.add_argument("--tiny", action="store_true", help="离线轻量编码器，用于流程检查")
    fit.add_argument("--encoder")
    fit.add_argument("--image-dropout", type=float)
    fit.add_argument("--alpha", type=float, default=0.1)
    fit.add_argument("--beta", type=float, default=0.05)
    fit.add_argument("--alignment", type=float, default=0.1)
    for action in ("predict", "evaluate"):
        pred = commands.add_parser(action, parents=[shared])
        pred.add_argument("checkpoint")
        pred.add_argument("input")
        if action == "predict":
            pred.add_argument("output")
        pred.add_argument("--batch-size", type=int, default=8)
        pred.add_argument("--threshold", type=float, default=0.5)

    prep = commands.add_parser("prepare", parents=[shared])
    prep.add_argument("input")
    prep.add_argument("output")
    prep.add_argument("--image-root", default=".")
    prep.add_argument("--model", default="google/siglip2-base-patch16-256")
    prep.add_argument("--detector", help="Grounding DINO 编码器名称或路径")
    prep.add_argument("--language", default="zh-hans")
    prep.add_argument("--stanza-dir", help="Stanza 本地资源目录，指定后禁用自动下载")
    prep.add_argument("--translate", help="短语翻译模型名称或路径")
    prep.add_argument("--min-score", type=float, default=0.0)
    return p


def emit(rows, args):
    target = Path(args.output)
    if target.resolve() == Path(args.input).resolve():
        raise ValueError("须为结果指定独立文件")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            if args.action == "predict":
                row.pop("vision", None)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def main():
    p = parser()
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if getattr(args, "batch_size", None) is not None and args.batch_size < 1:
        p.error("批大小须为正")
    if args.action == "train":
        dropout = args.image_dropout
        if dropout is None:
            dropout = 0.0 if args.generic else 0.3
        if not all(0 <= x <= 1 for x in (dropout, args.alpha, args.beta)):
            p.error("丢弃率和类型转移系数均应介于 0 和 1")
        config = (Config.tiny if args.tiny else Config)(
            vision_dim=args.vision_dim, image_dropout=dropout, alpha=args.alpha,
            beta=args.beta, alignment=args.alignment)
        if not args.tiny:
            if args.encoder:
                config.encoder = args.encoder
            elif args.generic:
                config.encoder = "microsoft/deberta-v3-base"
        history = train(list(read(args.train)), list(read(args.dev)), args.checkpoint, config,
                        domain=not args.generic, epochs=args.epochs, seed=args.seed,
                        batch_size=args.batch_size or (16 if args.generic else 12),
                        lr=args.lr or (1e-3 if args.tiny else 2e-5), device=args.device)
        for metrics in history:
            print(json.dumps(metrics), flush=True)
    elif args.action == "prepare":
        if args.translate and not args.detector:
            p.error("--translate 需要 --detector")
        locate = (Grounder(args.detector, args.device, args.language, args.translate, args.stanza_dir)
                  if args.detector else None)
        encode = Vision(args.model, args.device, grounder=locate,
                        image_root=args.image_root, min_score=args.min_score)
        emit(map(encode, read(args.input)), args)
    else:
        predict = Predictor(args.checkpoint, args.device, threshold=args.threshold)
        rows = read(args.input)
        if args.action == "evaluate":
            print(json.dumps(evaluate(predict, rows, args.batch_size), indent=2))
        else:
            emit((row for batch in batches(rows, args.batch_size) for row in predict(batch)), args)


if __name__ == "__main__":
    main()
