# retrieval-golden-set

Independent demo, not affiliated with BairesDev.

A small Python tool that scores retrieval for a RAG pipeline. You give it a JSON file with documents and a golden set of questions. It runs three retrievers on them and prints Recall@k and MRR@k for each:

- `bm25`: classic keyword ranking.
- `char-ngram`: TF-IDF over character trigrams. It is a lexical stand-in for a dense retriever, **not** a neural embedding.
- `hybrid-rrf`: the two rankings fused with Reciprocal Rank Fusion (k=60).

It also lists the questions each system missed, which is the part I find most useful when tuning chunking or fusion.

No dependencies. Python 3.9+.

## Run

```
python -m ragbench data/example.json -k 3
```

Output on the bundled example (12 invented HR-policy snippets, 12 questions):

```
system       Recall@3  MRR@3
bm25         0.67      0.53
char-ngram   0.83      0.79
hybrid-rrf   0.83      0.74
```

To use your own data, copy the shape of `data/example.json`: a `docs` list of `{id, text}` and a `questions` list of `{q, relevant: [ids]}`.

## Test

```
pip install pytest
python -m pytest -q
```

CI runs the same command (`.github/workflows/test.yml`).

## What was tested

- Recall@k, MRR@k and RRF on small hand-checked inputs.
- BM25 ranks an exact-term match first, and misses a word variant ("renewal" vs "renewed") that the character n-gram retriever catches.
- The bundled dataset loads, all three systems run, and char-ngram beats BM25 on Recall@3.
- A golden set that points to an unknown document id is rejected.
- The CLI prints the table. All tests run offline, 10 tests, in about 0.03 s.

## What was not tested

- Real embeddings, a vector database, a cross-encoder reranker or an LLM. None are used here.
- Real or large data. The example is 12 invented snippets, so the numbers show how the tool behaves, not how any retriever performs in general.
- Other languages, long documents, chunking strategies and RAGAS-style answer metrics (faithfulness, groundedness). Only retrieval is scored.
- Python versions other than the one in CI (3.12) and my local one.

## Finding on the example data

Hybrid fusion did not beat the better single retriever here: Recall@3 is equal (0.83) and MRR@3 is lower (0.74 vs 0.79). Two questions ("What equipment do I get when I join?", "Can I fly business class on long trips?") fail in all three systems, because they share almost no characters with the answer. Only a real embedding model could fix those.
