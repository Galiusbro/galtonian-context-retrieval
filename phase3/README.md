# Phase 3: RAG Integration & Comparative Evaluation

Phase 3 focuses on the practical validation of GCR in a Retrieval-Augmented Generation pipeline and on comparison against strong baselines. This directory contains the scaffolding for:

1. Preparing datasets and embeddings.
2. Running multiple retrievers (BM25, dense top-k, GCR, hybrid).
3. Collecting retrieval / generation metrics and reporting in a reproducible way.

## Architecture

```
phase3/
  configs/
    nq_smoke.yaml          # example configuration for NaturalQuestions
    hotpot_smoke.yaml      # example for HotpotQA
  data.py                  # dataset loading/normalization (JSONL or HF cache)
  retrievers.py            # interfaces and implementations (GCR, BM25, Dense, Hybrid)
  graph_loader.py          # helper utilities for building/loading GCR graphs
  metrics.py               # recall@k, NDCG, precision, coverage, latency
  eval_runner.py           # main experiment-run scenario
  generative.py            # stubs for answer generation/evaluation (Optional)
  scripts/
    prepare_nq_sample.py   # preparation of a local NaturalQuestions sample
  README.md                # this description
```

### Data flow
1. **data.py** loads a dataset, normalizes the schema (`question`, `answers`, `documents` or `corpus`), splits documents into spans, and returns an `EvaluationBatch`.
2. **retrievers.py** provides a unified `Retriever` interface with a `retrieve(batch, top_k) → List[RetrievedContext]` method. Implementations:
   - `BM25Retriever` (via rank_bm25, or Pyserini if available).
   - `DenseRetriever` (via a SentenceTransformers/HF embedder, expects local embeddings).
   - `GCRRetriever` (uses the `gcr` package and the graph from `graph_loader.py`).
   - `HybridRetriever` (combines several base retrievers and aggregates the weights).
3. **eval_runner.py** reads a YAML config, initializes the dataset and the selected retrievers, runs them, calls `metrics.py` to compute the metrics, and saves the results (JSON + CSV) to `phase3/results/<run_id>/`.

## Requirements

- Python ≥ 3.9.
- The `gcr` package installed (local module from the repo root).
- BM25 / Dense retrievers require third-party libraries (`rank_bm25`, `faiss`, `sentence_transformers`). `requirements-phase3.txt` will list the recommended packages; installation is at the user's discretion.
- Datasets must be prepared locally (JSONL or `datasets` cache); no network access is assumed.

## Next steps

1. **Code implementation** (retriever interfaces, metrics, runner).
2. **Data preparation**: scripts for downloading/preprocessing NaturalQuestions, HotpotQA, ELI5.
   - NaturalQuestions: use `phase3/scripts/prepare_nq_sample.py` to produce the JSONL:
     ```bash
     python phase3/scripts/prepare_nq_sample.py \
         --input ~/datasets/nq/simplified-nq-train.jsonl.gz \
         --output phase3/data/nq_sample.jsonl \
         --sample-size 500 \
         --seed 13
     ```
     After generation, compute the embeddings (`phase3/embeddings/`) and build the GCR graph (`phase3/graphs/`) so that the `phase3/configs/nq_smoke.yaml` config works.
3. **Comparative experiments**: run eval_runner with the configurations, collect metrics, produce the report and tables for the paper/README.
