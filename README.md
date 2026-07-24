# GCR — Galtonian Context Retrieval

**Adaptive, interpretable retrieval for RAG: replace static top-k with a stochastic particle process over a semantic graph.**

[![CI](https://github.com/Galiusbro/galtonian-context-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/Galiusbro/galtonian-context-retrieval/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standard RAG retrieval asks for a fixed number of passages no matter what the question looks like. A two-hop question gets the same k as a lookup. **GCR reframes retrieval as stochastic dynamics:** particles launched near the query wander over a cosine-kNN graph, lose energy, and deposit activation. Everything that rises above an adaptive **μ + kσ** threshold becomes the context — wide for exploratory questions, tight for focused ones, with distribution statistics (μ, σ, skewness, kurtosis) available for every single query as an interpretability artifact.

The name honors Galton's bean machine: many random trajectories, one legible distribution.

![Activation landscape on a multi-hop HotpotQA question](phase5/figures/hotpot_example.png)

## The method in four lines

1. Build a graph: nodes are passages, edges connect k-nearest neighbours in embedding space, weighted by cosine similarity.
2. Launch N particles from the nodes most similar to the query. Transitions follow
   `P(i→j) ∝ exp((α·sim(q, vⱼ) + β·wᵢⱼ) / T)` — a tug-of-war between query pull (α) and graph structure (β).
3. Energy decays each step (`E ← γE`); particles die below ε. Each visit deposits activation.
4. Select every node with activation ≥ **μ + kσ**. Context size adapts to the query; the activation histogram explains the selection.

## Honest results (HotpotQA sample: 50 queries, 500-doc pooled corpus)

| Retriever | Recall@20 (95% CI) | NDCG@10 | Coverage | Latency (50 q) |
|-----------|--------------------|---------|----------|----------------|
| Random | 0.08 | 0.03 | 0.16 | 0.00s |
| BM25 | 0.87 [0.80, 0.93] | 0.67 | 0.98 | 0.04s |
| **Dense top-k** | **0.92** [0.87, 0.97] | **0.83** | **1.00** | **0.00s** |
| **Hybrid BM25+Dense** | **0.95** [0.90, 0.99] | 0.78 | **1.00** | 0.05s |
| GCR-fast (N=100, steps=32) | 0.77 ± 0.01 | 0.51 | 0.98 | 2.85s |
| GCR-boosted (N=200, steps=32) | 0.78 ± 0.01 | 0.53 | 0.98 | 5.75s |
| GCR-short (N=200, steps=16) | 0.82 ± 0.01 [0.77, 0.91] | 0.58 | 0.98 | 3.19s |

GCR rows: mean ± std over 5 simulation seeds; brackets: bootstrap 95% CIs over queries.

The honest headline: **plain dense top-k — GCR's own start operation — wins this benchmark**, and the shorter the stochastic walk, the less it loses (Pearson r(steps, recall@20) = −0.97). We report that plainly instead of hiding the baseline. What the particle process does deliver, verified on real data:

- **Adaptive context sizing.** With the cap lifted, the μ+1σ threshold trims context from 100 to a per-query 51–69 documents (median 61) at **unchanged recall@20** — a per-query context budget, not a fixed k.
- **Interpretability.** Every query yields an activation distribution (μ, σ, skewness, landscape plots) that explains the selection — score lists can't do that.
- **A clean negative result.** Ablations show that on a small pooled corpus, start-node locality does most of the recall work; whether guided walks add value at corpus scale is the stated open question.

Full numbers, methodology, and limitations: **[paper draft (EN)](docs/PAPER_EN.md)** · [RU version](docs/PAPER_RU.md) · [project report](docs/REPORT.md).

## Try the core library in 30 seconds

```bash
git clone https://github.com/Galiusbro/galtonian-context-retrieval.git && cd galtonian-context-retrieval
python -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib pytest
pytest tests/ -q          # 6 smoke tests on the core library
```

```python
import numpy as np
from gcr.graph import build_synthetic_graph
from gcr.query import make_query
from gcr.simulation import SimulationConfig, run_simulation
from gcr.analysis import summarize_activation, evaluate_thresholds

graph = build_synthetic_graph(n_clusters=4, cluster_size=25, dim=16, k_neighbors=6,
                              cluster_spread=0.35, bridge_frac=0.2, noise_frac=0.1, seed=42)
query = make_query(graph, np.random.default_rng(0))

result = run_simulation(graph, SimulationConfig(n_particles=200, max_steps=32), query)
print(summarize_activation(result.activation))          # mu, sigma, KS distance, Q-Q R²
for e in evaluate_thresholds(result.activation, graph.clusters, query.anchor_cluster, [0.5, 1.0]):
    print(f"mu+{e.k}sigma -> context={e.context_size}, recall={e.recall:.2f}")
```

For the full pipeline (datasets, baselines, ablations): `pip install -r requirements.txt`.

## What's in the repo

The project is organised as five validation phases — each phase had to earn the next one:

| Phase | Question it answers | Key artifacts |
|---|---|---|
| [phase0](phase0/) | Does the mechanism work at all? | interactive micro-graph prototype |
| [phase1](phase1/) | What does the activation distribution look like? | Q–Q plots, KS, Shapiro–Wilk on synthetic graphs (verdict: heavy-tailed, not normal) |
| [phase2](phase2/) | Is it stable across seeds? Do thresholds adapt? | multi-seed characterization, simple-vs-complex structures |
| [phase3](phase3/) | Does it survive contact with real RAG? | eval runner: Random / BM25 / Dense / Hybrid / GCR, multi-seed, bootstrap CIs |
| [phase4](phase4/) | Which components matter, at what cost? | automated ablations, step-count sweep, γ-binding check |
| [phase5](phase5/) | Can a human see why? | activation-landscape visualizer, retriever comparison |

`gcr/` is the shared library (graph, simulation, statistics — pure NumPy). `data/` and `graphs/` ship small synthetic samples so phases run out of the box.

## Reproducing the paper numbers

All commands run from the repo root (the HotpotQA sample and its embeddings are included):

```bash
pip install -r requirements.txt

# Main benchmark: all baselines + GCR (5 seeds each), ~1 min on a laptop
python -m phase3.eval_runner phase3/configs/hotpotqa_benchmark.yaml

# Bootstrap 95% CIs over queries
python -m phase3.bootstrap_ci phase3/results/hotpotqa_benchmark \
    --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl

# Adaptive context sizing (cap lifted to 100)
python -m phase3.eval_runner phase3/configs/hotpotqa_adaptive_k05.yaml
python -m phase3.eval_runner phase3/configs/hotpotqa_adaptive_k10.yaml

# Ablations (deltas vs the full model) + step-count sweep + gamma-binding check
python -m phase4.run_ablations --config phase3/configs/hotpotqa_ablation_base.yaml \
    --gcr-name gcr_boosted --output-dir phase4/results/ablations
python -m phase4.run_efficiency --config phase3/configs/hotpotqa_ablation_base.yaml \
    --gcr-name gcr_boosted --particles 50 100 200 400 --max-steps 16 32 64 \
    --random-jumps 0.05 --gamma 0.95 --output phase4/results/efficiency_runs.json
python -m phase4.gamma_check

# Interpretability figure
python -m phase5.visualize_activation \
    --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl \
    --graph graphs/hotpotqa_graph_sample.npz \
    --mapping graphs/hotpotqa_graph_mapping.json \
    --particles 200 --max-steps 16 --random-jump 0.05 \
    --output phase5/figures/hotpot_example.png
```

The full HotpotQA dump (~700 MB) is not committed; `phase3/scripts/` regenerates samples and embeddings from the public dataset.

## Future work

Corpus-scale evaluation with ANN prefiltering (locality stops being sufficient there — the honest open question), tuned-baseline comparison with a held-out split, activation statistics as reranking / context-budget signals for generation, and a theory of the observed heavy-tailed activation. See [paper §6](docs/PAPER_EN.md).

## Citation

```bibtex
@misc{santaev2025gcr,
  author = {Santaev, Ayaal},
  title  = {Galtonian Context Retrieval: Adaptive Context Selection with Stochastic Activation},
  year   = {2025},
  url    = {https://github.com/Galiusbro/galtonian-context-retrieval}
}
```

## License

[MIT](LICENSE)
