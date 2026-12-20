"""Deterministic Chapter 5 sampling before annotation and partition after review."""
import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
import unicodedata

from .__main__ import dump_rows, read_rows
from .prepare import infer_period


def has_image(row, image_root=None):
    """An explicit human/decoder decision takes precedence over file presence."""
    if "image_usable" in row:
        if type(row["image_usable"]) is not bool:
            raise ValueError("image_usable must be true or false")
        return row["image_usable"]
    filename = row.get("image_file") or row.get("image")
    if not filename:
        return False
    if image_root is None:
        return True
    if "://" in filename:
        return False
    root = Path(image_root).resolve()
    path = (root / filename).resolve()
    return path.is_relative_to(root) and path.is_file() and path.stat().st_size > 0


def _strata(rows, image_root):
    # Keep the first valid occurrence. Revisions belong in the state database.
    unique, ids, discarded = {}, set(), []
    groups = defaultdict(list)
    for row in rows:
        uid = row["id"]
        if not uid or uid in ids:
            raise ValueError(f"Missing or repeated unit ID: {uid!r}")
        ids.add(uid)
        text = row["text"]
        key = "".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not key:
            discarded.append({"id": uid, "reason": "empty"})
        elif key in unique:
            discarded.append({"id": uid, "reason": "duplicate", "retained": unique[key]})
        else:
            unique[key] = uid
            period = row.get("period") or infer_period(text)
            groups[period, has_image(row, image_root)].append(row)
    return groups, discarded


def _allocate(sizes, count, rng):
    """Largest remainders with seeded tie-breaking and exact integer arithmetic."""
    total = sum(sizes)
    if not 0 <= count <= total:
        raise ValueError(f"Requested {count} out of {total} unique records")
    if not total:
        return [0] * len(sizes)
    shares = [divmod(n * count, total) for n in sizes]
    values = [q for q, _ in shares]
    ranked = sorted(range(len(sizes)), key=lambda i: (shares[i][1], rng.random()), reverse=True)
    for i in ranked[:count - sum(values)]:
        values[i] += 1
    return values


def _take(groups, count, rng):
    keys = sorted(groups)
    output = []
    for key, n in zip(keys, _allocate([len(groups[k]) for k in keys], count, rng), strict=True):
        group = groups[key]
        output.extend(group.pop() for _ in range(n))
    rng.shuffle(output)
    return output


def partition(rows, *, count=None, sizes=None, seed=42, image_root=None):
    """Return ({sample} or {train, dev, test}, discarded) without editing input.

    A count requests a sample of up to that many unique units. Otherwise split
    the complete reviewed set. Eligibility checks never change source offsets.
    """
    if count is not None and sizes is not None:
        raise ValueError("Specify a sample count or partition sizes, not both")
    groups, discarded = _strata(rows, image_root)
    total = sum(map(len, groups.values()))
    if not total:
        raise ValueError("No valid units")
    rng = Random(seed)
    for key in sorted(groups):
        rng.shuffle(groups[key])
    if count is not None:
        if type(count) is not int or count < 1:
            raise ValueError("Sample count must be a positive integer")
        return {"sample": _take(groups, min(count, total), rng)}, discarded
    if sizes is None:
        held = max(1, (total + 5) // 10) if total >= 3 else 0
        sizes = (1501, 190, 194) if total == 1885 else (total - 2 * held, held, held)
    if len(sizes) != 3 or any(type(n) is not int or n < 0 for n in sizes) or sum(sizes) != total:
        raise ValueError(f"Expected three nonnegative split sizes summing to {total}")
    parts = {label: _take(groups, n, rng)
             for label, n in zip(("train", "dev", "test"), sizes, strict=True)}
    return parts, discarded


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m vistakg.graph.split")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", type=Path)
    common.add_argument("--image-root", type=Path)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("-o", "--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sample = sub.add_parser("sample", parents=[common], help="按时期和配图分层抽样")
    sample.add_argument("--count", type=int, default=2000)
    split = sub.add_parser("split", parents=[common], help="划分训练、验证及测试集")
    split.add_argument("--sizes", type=int, nargs=3, metavar=("TRAIN", "DEV", "TEST"))
    args = parser.parse_args(argv)
    result, dropped = partition(read_rows(args.input), count=getattr(args, "count", None),
                                sizes=getattr(args, "sizes", None), seed=args.seed,
                                image_root=args.image_root)
    if args.action == "sample":
        targets = {"sample": args.output, "discarded": args.output.with_suffix(".discarded.jsonl")}
    else:
        targets = {name: args.output / f"{name}.jsonl" for name in (*result, "discarded")}
    if args.input.resolve() in {p.resolve() for p in targets.values()}:
        parser.error("输出路径与输入文件重合")
    for name, rows in {**result, "discarded": dropped}.items():
        dump_rows(rows, targets[name])
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
