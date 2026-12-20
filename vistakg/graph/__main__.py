"""Chapter 5 graph pipeline. All external services require explicit CLI options."""
import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from . import build_graph, build_reference, load_graph, prepare_articles, write_neo4j


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}, line {i}: {exc}") from exc


def dump_rows(rows, path):
    """Keep the last complete snapshot on parse or conversion failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with out:
            for row in rows:
                json.dump(row, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                out.write("\n")
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)


@contextmanager
def revisions(path, rows):
    """Upsert extraction units transactionally and replay to handle type-vote changes."""
    if not path:
        yield rows
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS vista_units (id TEXT PRIMARY KEY, data TEXT)")
        for row in rows:
            if not row.get("id"):
                raise ValueError("Missing unit identifier")
            if row.get("deleted") is True:
                db.execute("DELETE FROM vista_units WHERE id=?", (row["id"],))
            else:
                db.execute("INSERT OR REPLACE INTO vista_units VALUES(?,?)",
                           (row["id"], json.dumps(row, ensure_ascii=False)))
        yield (json.loads(row[0]) for row in db.execute("SELECT data FROM vista_units ORDER BY id"))


def construct(args, units):
    from ..pearl import Chat, Linker, prepare_linker

    kb = list(read_rows(args.kb)) if args.kb else []
    judge = Chat.from_env() if args.judge else None
    if args.clip:
        units = list(units)
        linker = prepare_linker(kb, units, model=args.clip, image_root=args.image_root,
                                epochs=args.epochs, device=args.device, judge=judge,
                                use_faiss=args.faiss,
                                enhance=Chat.from_env("ENHANCE") if args.enhance else None)
    else:
        linker = Linker(kb, judge=judge) if kb else None
    return build_graph(units, kb, linker)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m vistakg.graph")
    subs = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", type=Path)
    common.add_argument("-o", "--output", type=Path, required=True)
    subs.add_parser("prepare", parents=[common], help="按文章和图题切分 JSONL")
    kb = subs.add_parser("kb", parents=[common], help="根据名称清单筛选百科条目")
    kb.add_argument("--names", type=Path, required=True, help="每行一个名称")
    kb.add_argument("--index", type=Path, help="SQLite 索引，已有索引将重建")
    kb.add_argument("--reuse", action="store_true", help="只查询已有索引，忽略百科输入")
    build = subs.add_parser("build", parents=[common], help="融合抽取结果并生成图谱")
    build.add_argument("--kb", type=Path)
    build.add_argument("--state", type=Path, help="保存和更新抽取单元的 SQLite 数据库")
    build.add_argument("--clip", help="本地 CLIP 模型目录，开启多模态编码和蒸馏")
    build.add_argument("--faiss", action="store_true", help="使用 FAISS 检索")
    build.add_argument("--image-root", type=Path, default=Path("."))
    build.add_argument("--epochs", type=int, default=20)
    build.add_argument("--device", default="cpu")
    build.add_argument("--judge", action="store_true", help="将提及与候选文本发给指定的裁决服务")
    build.add_argument("--enhance", action="store_true", help="将文本发给指定的语义增强服务")
    subs.add_parser("convert", parents=[common], help="导入节点、边、证据分表的 JSON")
    neo = subs.add_parser("neo4j", help="向 Neo4j 写入图谱，密码来自 NEO4J_PASSWORD")
    neo.add_argument("input", type=Path)
    neo.add_argument("--uri", default="bolt://localhost:7687")
    neo.add_argument("--user", default="neo4j")
    neo.add_argument("--database", default="neo4j")
    args = parser.parse_args(argv)
    files = [p.resolve() for p in vars(args).values() if isinstance(p, Path)]
    if len(files) != len(set(files)):
        parser.error("输入、输出、状态数据库和索引须使用不同路径")
    if args.command == "prepare":
        dump_rows(prepare_articles(read_rows(args.input)), args.output)
    elif args.command == "kb":
        if args.reuse and (not args.index or not args.index.is_file()):
            parser.error("--reuse 需要已有的 --index 文件")
        records = None if args.reuse else read_rows(args.input)
        with args.names.open(encoding="utf-8-sig") as stream:
            names = (name.strip() for name in stream if name.strip())
            dump_rows(build_reference(records, names, args.index or ":memory:"), args.output)
    elif args.command == "build":
        if (args.clip or args.judge) and not args.kb:
            parser.error("--clip 和 --judge 需要 --kb")
        if (args.enhance or args.faiss) and not args.clip:
            parser.error("--enhance 和 --faiss 需要 --clip")
        with revisions(args.state, read_rows(args.input)) as units:
            graph = construct(args, units)
            dump_rows([graph], args.output)
            print(json.dumps(graph["stats"]))
    elif args.command == "convert":
        dump_rows([load_graph(args.input)], args.output)
    else:
        write_neo4j(load_graph(args.input), args.uri, args.user,
                    os.environ["NEO4J_PASSWORD"], args.database)


if __name__ == "__main__":
    main()
