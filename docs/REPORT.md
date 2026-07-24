# GCR Project Report

Compact summary of the five-phase study. Canonical numbers and methodology live in [PAPER_EN.md](PAPER_EN.md); every figure below regenerates from the commands in the repository README.

## Headline results (HotpotQA sample: 50 queries, 500-doc pooled corpus)

| Retriever | Recall@20 | NDCG@10 | Latency (50 q) |
|-----------|-----------|---------|----------------|
| Dense top-k (MiniLM) | **0.92** | **0.83** | ~0 s |
| Hybrid BM25+Dense | **0.95** | 0.78 | 0.05 s |
| BM25 | 0.87 | 0.67 | 0.04 s |
| GCR-short (N=200, steps=16) | 0.82 ± 0.01 | 0.58 | 3.2 s |
| GCR-boosted (N=200, steps=32) | 0.78 ± 0.01 | 0.53 | 5.8 s |

GCR rows: mean ± std over 5 seeds. Bootstrap 95% CIs in `phase3/results/hotpotqa_benchmark/bootstrap_ci.json`.

## What held up

- **Adaptive context sizing on real data:** with the cap lifted, μ+1σ selects 51–69 documents per query (median 61, vs a 100 cap) at unchanged recall@20 — the mechanism's core promise, demonstrated.
- **Stability:** GCR variance across 5 seeds is small (±0.01 recall@20).
- **Interpretability tooling:** per-query activation landscapes and retriever comparisons work end-to-end.

## What did not hold up (reported plainly)

- **Dense top-k — GCR's own anchor operation — beats every walk configuration.** The walk loses information; the shorter it is, the less it loses (r(steps, recall@20) = −0.97).
- **The activation distribution is heavy-tailed, not normal**, and KS distance grows with N. The μ+kσ rule stands as a dispersion-based cutoff, not a CLT consequence.
- **Energy decay (γ) is inert in every practical regime** (binds only past ~135 steps, where recall has already collapsed to 0.14–0.17).
- **On this small corpus, ablations show start-node locality does most of the recall work** — even a uniform random walk matches recall@20 at 32 steps; guided transitions affect only ranking, modestly.

## Recommended configurations

- Quality-focused GCR: **N=200, steps=16, γ=0.95, jump=0.05, threshold_k=0.3** (recall@20 0.82 ± 0.01, ~64 ms/query).
- Context-budget mode: same, threshold_k=1.0 with top_k=100 — per-query 51–69 documents at unchanged recall@20.
- If you just need retrieval quality on a corpus of this size: use dense top-k or the normalized BM25+dense hybrid.

## Limitations

50 queries (wide CIs), 500-document pooled corpus, hyperparameters explored on the evaluation set, single embedding model, retrieval-only metrics. See paper §6.
