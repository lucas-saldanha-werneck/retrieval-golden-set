import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = list(docs)
        self.toks = {i: tokenize(t) for i, t in docs.items()}
        self.k1, self.b = k1, b
        self.avg = sum(len(t) for t in self.toks.values()) / max(len(self.toks), 1)
        df = Counter()
        for t in self.toks.values():
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank(self, query):
        q = tokenize(query)
        scored = []
        for i in self.ids:
            tf = Counter(self.toks[i])
            norm = self.k1 * (1 - self.b + self.b * len(self.toks[i]) / (self.avg or 1))
            s = sum(
                self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + norm)
                for w in q
                if w in tf
            )
            scored.append((s, i))
        return _order(scored)


def _grams(text, n=3):
    out = []
    for w in tokenize(text):
        w = f"^{w}$"
        out += [w[j : j + n] for j in range(max(len(w) - n + 1, 1))]
    return out


class CharNgram:
    """Lexical stand-in for a dense retriever. NOT a neural embedding."""

    def __init__(self, docs):
        self.ids = list(docs)
        counts = {i: Counter(_grams(t)) for i, t in docs.items()}
        df = Counter()
        for c in counts.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {g: math.log(1 + n / d) for g, d in df.items()}
        self.vec = {i: self._w(c) for i, c in counts.items()}

    def _w(self, c):
        v = {g: f * self.idf.get(g, 0) for g, f in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def rank(self, query):
        q = self._w(Counter(_grams(query)))
        scored = [(sum(w * self.vec[i].get(g, 0) for g, w in q.items()), i) for i in self.ids]
        return _order(scored)


def _order(scored):
    # Higher score first; ties broken by id so results are deterministic.
    scored.sort(key=lambda p: (-p[0], p[1]))
    return [i for s, i in scored]


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion over several ranked id lists."""
    score = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1):
            score[i] += 1.0 / (k + pos)
    return [i for i, _ in sorted(score.items(), key=lambda p: (-p[1], p[0]))]
