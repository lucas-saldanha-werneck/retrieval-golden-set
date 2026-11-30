import json
import pathlib

import pytest

from ragbench.cli import evaluate, load, main
from ragbench.metrics import mrr_at_k, recall_at_k
from ragbench.retrievers import BM25, CharNgram, rrf

DATA = pathlib.Path(__file__).parent.parent / "data" / "example.json"


def test_recall_and_mrr():
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 3) == 0.5
    assert recall_at_k(["a"], [], 3) == 0.0
    assert mrr_at_k(["a", "b", "c"], ["c"], 3) == pytest.approx(1 / 3)
    assert mrr_at_k(["a", "b", "c"], ["c"], 2) == 0.0


def test_bm25_prefers_matching_doc():
    docs = {"x": "cats and dogs", "y": "quarterly tax report"}
    assert BM25(docs).rank("tax report")[0] == "y"


def test_char_ngram_matches_word_variants():
    docs = {"x": "renewed every year", "y": "meeting rooms"}
    assert CharNgram(docs).rank("renewal")[0] == "x"


def test_bm25_misses_word_variants():
    docs = {"x": "renewed every year", "y": "meeting rooms"}
    # No shared token: both scores are 0, so the tie-break (id order) decides.
    assert BM25(docs).rank("renewal") == ["x", "y"]
    docs2 = {"a": "meeting rooms", "b": "renewed every year"}
    assert BM25(docs2).rank("renewal")[0] == "a"


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "a", "c"]])[:2] == ["a", "b"]
    assert rrf([["a", "b"], ["c", "b"]])[0] == "b"


def test_rrf_deterministic():
    r = [["a", "b"], ["b", "a"]]
    assert rrf(r) == rrf(r) == ["a", "b"]


def test_example_dataset_loads_and_evaluates():
    docs, qs = load(DATA)
    rep = evaluate(docs, qs, 3)
    assert set(rep) == {"bm25", "char-ngram", "hybrid-rrf"}
    for r in rep.values():
        assert 0 <= r["recall"] <= 1 and 0 <= r["mrr"] <= 1
    assert rep["char-ngram"]["recall"] > rep["bm25"]["recall"]


def test_hybrid_not_worse_than_bm25():
    docs, qs = load(DATA)
    rep = evaluate(docs, qs, 3)
    assert rep["hybrid-rrf"]["recall"] >= rep["bm25"]["recall"]


def test_unknown_doc_in_golden_set_is_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"docs": [{"id": "a", "text": "x"}], "questions": [{"q": "x", "relevant": ["nope"]}]}))
    with pytest.raises(ValueError):
        load(p)


def test_cli_prints_table(capsys):
    assert main([str(DATA)]) == 0
    out = capsys.readouterr().out
    assert "hybrid-rrf" in out and "Recall@3" in out
