"""PEARL evidence fusion and the two decision protocols. No required dependencies."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from heapq import nlargest
from math import isfinite, sqrt
from random import Random
from unicodedata import normalize

FIELDS = ("text_vector", "image_vector", "group_text", "group_image")
PAIRS = tuple((a, b) for i in (0, 2) for a in FIELDS[i:i+2] for b in FIELDS[i:i+2])
WEIGHTS = (.20, .05, .05, .10, .10, .02, .02, .05, .30, .05, .05, .01, 0., 0.)


def _key(s):
    return "".join(c for c in normalize("NFKC", s).casefold() if c.isalnum())


def _grams(s):
    s = _key(s)
    bag = Counter(s)
    bag.update(s[i:i+2] for i in range(len(s)-1))
    scale = sqrt(sum(n*n for n in bag.values())) or 1.
    return {k: v / scale for k, v in bag.items()}


def _unit(v):
    if v is None:
        return ()
    values = tuple(map(float, v))
    length = sqrt(sum(x*x for x in values))
    if not isfinite(length):
        raise ValueError("Embedding contains a non-finite component")
    return tuple(x/length for x in values) if length else ()


def _cosine(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True)) if a and b else 0.


def evidence(similarities, lexical, mention_image, entity_image):
    """Order: TT, TV, VT, VV for both views, lexical score and five statistics."""
    if len(similarities) != 8:
        raise ValueError("Expected eight modality similarities")
    first, second = nlargest(2, similarities)
    return [*similarities, lexical, sum(similarities)/8, first, first-second,
            int(mention_image), int(entity_image)]


def _identity(row):
    return row["name"], row.get("type", ""), row.get("context", ""), row.get("unit_id")


class Linker:
    """Use rank for closed-set MEL, link for history-domain identity resolution."""

    def __init__(self, entities, *, mentions=(), k=250, judge=None, seed=42, use_faiss=False):
        if k < 1:
            raise ValueError("Each retrieval channel needs k >= 1")
        self.k = k
        self.judge = judge
        self.random = Random(seed)
        self.entities = list(entities)
        self.by_id = {e["id"]: e for e in self.entities}
        if len(self.by_id) != len(self.entities) or None in self.by_id:
            raise ValueError("Each KB entry must have its own non-null id")
        self.mentions = {_identity(m): m for m in mentions}
        self.names = defaultdict(list)
        self.lexicon = defaultdict(set)
        self.grams = []
        for i, e in enumerate(self.entities):
            for name in dict.fromkeys([e["name"], *(e.get("aliases") or [])]):
                if _key(name):
                    self.names[_key(name)].append(i)
            for c in e["name"]:
                self.lexicon[c].add(i)
            if not use_faiss:
                self.grams.append(_grams(e["name"] + " " + (e.get("description") or "")))

        self.faiss = None
        if use_faiss and self.entities:
            try:
                from .retrieval import FaissIndex
            except ImportError as exc:
                raise ImportError("Install vistakg[faiss] before using --faiss") from exc
            self.faiss = FaissIndex(self.entities)
            return
        if any(e.get("text_vector") is not None for e in self.entities):
            try:
                from .learn import Index
            except ImportError:  # precomputed vectors also work without PyTorch
                pass
            else:
                self.index = Index(self.entities)
                return
        self.index = None
        self.vectors = [{f: _unit(e.get(f)) for f in FIELDS} for e in self.entities]

    def _scores(self, mention):
        if self.index is not None:
            channels, has_image, images = self.index.scores(mention)
        else:
            q = {f: _unit(mention.get(f)) for f in FIELDS}
            channels = [[_cosine(q[a], v[b]) for v in self.vectors] for a, b in PAIRS]
            has_image = bool(q["image_vector"])
            images = [bool(v["image_vector"]) for v in self.vectors]
        # Only TT has a lexical-context fallback. Never invent a visual embedding.
        if mention.get("text_vector") is None or not any(
            e.get("text_vector") is not None for e in self.entities
        ):
            bag = _grams(mention["name"] + " " + mention.get("context", ""))
            channels[0] = [sum(count * bag.get(g, 0.) for g, count in row.items())
                           for row in self.grams]
        return channels, has_image, images

    def _candidates(self, mention, indices):
        if self.faiss is not None:
            yield from self.faiss.candidates(mention, self.k, indices)
            return
        channels, has_image, images = self._scores(mention)
        for channel in channels:
            indices.update(nlargest(self.k, range(len(channel)), key=channel.__getitem__))
        for i in sorted(indices):
            yield i, [s[i] for s in channels], has_image, images[i]

    def rank(self, mention, *, supplement=()):
        """Exact top-k per channel. All scores use the original mention name."""
        n = len(self.entities)
        lexical = [0.] * n
        name = mention["name"]
        shared = set().union(*(self.lexicon[c] for c in name))
        for i in shared:
            lexical[i] = SequenceMatcher(None, name, self.entities[i]["name"],
                                         autojunk=False).ratio()
        indices = set(supplement)
        indices.update(nlargest(self.k, range(n), key=lexical.__getitem__))
        results = []
        for i, similarities, has_image, entity_image in self._candidates(mention, indices):
            row = self.entities[i]
            f = evidence(similarities, lexical[i], has_image, entity_image)
            score = sum(x*w for x, w in zip(f, WEIGHTS, strict=True))
            results.append(dict(id=row["id"], name=row["name"], type=row.get("type", ""),
                                score=score + (.05 if f[8] >= .95 else 0.), evidence=f))
        results.sort(key=lambda x: -x["score"])
        if len(results) >= 2:
            a, b = results[:2]
            if a["score"]-b["score"] < .005 and b["evidence"][8]-a["evidence"][8] > .2:
                results[:2] = [b, a]
        return results

    def cascade(self, mentions, *, beta=.3):
        """Closed-set protocol. Strict quantile gating leaves ties at threshold alone."""
        if not 0 <= beta <= 1:
            raise ValueError("beta must lie in [0, 1]")
        mentions = list(mentions)
        ranked = [self.rank(m)[:20] for m in mentions]
        gaps = [abs(r[0]["score"] - r[1]["score"]) if len(r) > 1 else None for r in ranked]
        sample = sorted(x for x in gaps if x is not None)
        threshold = 0.
        if sample:
            p = beta * (len(sample)-1)
            i = int(p)
            threshold = sample[i] + (p-i)*(sample[min(i+1, len(sample)-1)]-sample[i])
        out = []
        for m, r, gap in zip(mentions, ranked, gaps):
            trigger = gap is not None and gap < threshold
            method = "stage1"
            if trigger and self.judge:
                options = [self.by_id[x["id"]] for x in r[:5]]
                self.random.shuffle(options)
                choice = self.judge.choose(m, options, allow_nil=False)
                if choice in [e["id"] for e in options]:
                    r.sort(key=lambda x: x["id"] != choice)
                    method = "stage2"
            out.append(dict(name=m["name"], id=r[0]["id"] if r else None, method=method,
                            trigger=trigger, gap=gap, candidates=r))
        return out

    def link(self, name, type, context="", *, unit_id=None, image_vector=None, text_vector=None,
             group_text=None, group_image=None):
        """Open-set protocol. Without an adjudicator only accept known name variants."""
        if type == "TIME":
            return dict(id=None, name=name, candidates=[], method="time")
        key = (name, type, context)
        m = dict(self.mentions.get((*key, unit_id), self.mentions.get((*key, None), {})))
        m.update(name=name, type=type, context=context)
        for field, vector in zip(FIELDS, (text_vector, image_vector, group_text, group_image)):
            if vector is not None:
                m[field] = vector
        canonical = (self.judge.canonical(m) if self.judge else None) or name
        extra = sorted(self.names.get(_key(canonical), []),
                       key=lambda i: self.entities[i]["name"] != canonical)[:5]
        ranked = self.rank(m, supplement=extra)
        added = {self.entities[i]["id"] for i in extra}
        options = ranked[:20] + [x for x in ranked[20:] if x["id"] in added]
        match = next((x for x in options if x["id"] in added
                      and x["type"] in ("", type)), None)
        found = match["id"] if match else None
        method = "alias" if match else "nil"
        if self.judge and options:
            rows = [self.by_id[x["id"]] for x in options]
            choice = self.judge.choose({**m, "canonical": canonical}, rows, allow_nil=True)
            if choice is None or choice in [r["id"] for r in rows]:
                found, method = choice, "llm"
        return dict(id=found, name=self.by_id[found]["name"] if found is not None else canonical,
                    candidates=options, method=method)


def evaluate(results, gold):
    """Fractions, including misses in the denominator."""
    ranks = [next((i for i, x in enumerate(row["candidates"][:20], 1)
                   if x["id"] == target), 21) for row, target in zip(results, gold, strict=True)]
    if not ranks:
        raise ValueError("Empty test set")
    return {**{f"Hit@{k}": sum(i <= k for i in ranks)/len(ranks) for k in (1, 3, 5, 10, 20)},
            "MRR@20": sum(1/i for i in ranks if i <= 20)/len(ranks)}
