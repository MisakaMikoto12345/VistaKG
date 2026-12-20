"""Build a local name index over normalized encyclopedia records."""
from contextlib import closing
import sqlite3
import json
from unicodedata import normalize

from .schema import ENTITY_TYPES


def _name(text):
    return normalize("NFKC", text).strip().casefold().replace("_", " ")


def build_reference(records, names, index=":memory:"):
    """Index encyclopedia rows, yielding up to four hits per query before ID dedup.

    A row contains id, name, type, optional aliases, redirects, description,
    intro, image, birth, death and kind. Pass records=None to reuse an index.
    """
    with closing(sqlite3.connect(index)) as db:
        if records is not None:
            with db:
                db.execute("BEGIN")
                db.execute("DROP TABLE IF EXISTS vista_names")
                db.execute("DROP TABLE IF EXISTS vista_records")
                db.execute("CREATE TABLE vista_records (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
                db.execute("""CREATE TABLE vista_names
                    (name TEXT, id TEXT, exact INTEGER, PRIMARY KEY (name, id)) WITHOUT ROWID""")
                for row in records:
                    if row.get("kind") in {"category", "disambiguation", "edition",
                                            "scholarly_article", "分类目录页", "消歧页", "学术论文", "书籍版本"}:
                        continue
                    if row.get("type") not in ENTITY_TYPES or row["type"] == "TIME":
                        continue
                    aliases = set(row.get("aliases", [])) | set(row.get("redirects", []))
                    aliases.discard(row["name"])
                    data = {k: row[k] for k in ("id", "name", "type", "description", "intro",
                                                "image", "image_file", "birth", "death") if k in row}
                    data["aliases"] = sorted(aliases)
                    db.execute("INSERT INTO vista_records VALUES(?,?)",
                               (row["id"], json.dumps(data, ensure_ascii=False)))
                    nameset = {_name(a): 0 for a in aliases if a.strip()}
                    nameset[_name(row["name"])] = 1
                    db.executemany("INSERT INTO vista_names VALUES(?,?,?)",
                                   ((n, row["id"], exact) for n, exact in nameset.items()))
        seen = set()
        for name in names:
            rows = db.execute("""SELECT id, data FROM vista_names JOIN vista_records USING(id)
                                 WHERE name=? ORDER BY exact DESC, id LIMIT 4""", (_name(name),))
            for identity, data in rows:
                if identity not in seen:
                    seen.add(identity)
                    yield json.loads(data)
