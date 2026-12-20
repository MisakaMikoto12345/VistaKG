"""Entry point for the combined pipeline and local graph explorer."""
import argparse
import json
from pathlib import Path

from .pipeline import FIXTURES, run, sample


def parser():
    cli = argparse.ArgumentParser(prog="vistakg")
    cmds = cli.add_subparsers(dest="command", required=True)
    example = cmds.add_parser("demo", help="从内置标注和参考库生成示例图谱")
    example.add_argument("-o", "--output", default="sample.json")
    serve = cmds.add_parser("serve", help="启动图谱界面")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--graph", help="本地 graph.json 路径")
    flow = cmds.add_parser("run", help="抽取、链接、融合与校验")
    flow.add_argument("input", help="每行一条文本单元的 JSONL")
    flow.add_argument("-o", "--output", required=True)
    flow.add_argument("--annotated", action="store_true", help="直接采用输入的实体、关系标注")
    flow.add_argument("--trace", action="store_true", help="保留候选与 14 维证据供界面检查")
    flow.add_argument("--image-root", default=".")
    flow.add_argument("--clip", help="本地 CLIP / Chinese-CLIP 模型目录")
    flow.add_argument("--faiss", action="store_true", help="对 CLIP 特征使用 FAISS 检索")
    flow.add_argument("--epochs", type=int, default=20, help="PEARL 蒸馏轮数")
    flow.add_argument("--judge", action="store_true", help="允许将上下文和候选发送到裁决服务")
    flow.add_argument("--enhance", action="store_true", help="允许将提及和参考条目发送到增强服务")
    for cmd in (flow, serve):
        cmd.add_argument("--kb", default=FIXTURES / "entities.jsonl", help="参考实体 JSONL")
        cmd.add_argument("--checkpoint", help="VistaKG HEATS 权重，省略时使用规则基线")
        cmd.add_argument("--vision", help="本地 SigLIP2 目录")
        cmd.add_argument("--device", default="cpu")
    return cli


def main():
    args = parser().parse_args()
    if args.command == "serve":
        from .server import serve
        serve(args)
        return
    if args.command == "run" and args.annotated and (args.checkpoint or args.vision):
        parser().error("--annotated 与模型推理互斥")
    target = Path(args.output)
    if args.command == "run" and target.resolve() in {
        Path(args.input).resolve(), Path(args.kb).resolve(),
        Path(args.checkpoint).resolve() if args.checkpoint else None
    }:
        parser().error("输出路径不能覆盖输入、参考库或权重")
    graph = sample() if args.command == "demo" else run(args)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(graph["stats"]))


if __name__ == "__main__":
    main()
