import argparse
import json
import sys

from .metrics import mrr_at_k, recall_at_k
from .retrievers import BM25, CharNgram, rrf


def load(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    docs = {d["id"]: d["text"] for d in data["docs"]}
    for q in data["questions"]:
        missing = set(q["relevant"]) - set(docs)
        if missing:
            raise ValueError(f"question {q['q']!r} points to unknown docs: {sorted(missing)}")
    return docs, data["questions"]


def evaluate(docs, questions, k=3):
    bm, ng = BM25(docs), CharNgram(docs)
    systems = {
        "bm25": lambda q: bm.rank(q),
        "char-ngram": lambda q: ng.rank(q),
        "hybrid-rrf": lambda q: rrf([bm.rank(q), ng.rank(q)]),
    }
    report = {}
    for name, fn in systems.items():
        rec = mrr = 0.0
        misses = []
        for q in questions:
            ranked = fn(q["q"])
            r = recall_at_k(ranked, q["relevant"], k)
            rec += r
            mrr += mrr_at_k(ranked, q["relevant"], k)
            if r == 0:
                misses.append(q["q"])
        n = len(questions)
        report[name] = {"recall": rec / n, "mrr": mrr / n, "misses": misses}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare BM25, char n-gram and RRF on a golden set.")
    p.add_argument("dataset", help="JSON file with docs and questions")
    p.add_argument("-k", type=int, default=3)
    a = p.parse_args(argv)
    docs, qs = load(a.dataset)
    rep = evaluate(docs, qs, a.k)
    print(f"{len(docs)} docs, {len(qs)} questions, k={a.k}")
    print(f"{'system':<12} Recall@{a.k}  MRR@{a.k}")
    for name, r in rep.items():
        print(f"{name:<12} {r['recall']:.2f}      {r['mrr']:.2f}")
    for name, r in rep.items():
        for m in r["misses"]:
            print(f"  miss [{name}]: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
