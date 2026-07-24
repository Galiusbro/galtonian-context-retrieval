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

## Honest results (HotpotQA sample)

| Retriever | Recall@20 | NDCG@10 | Coverage | Latency |
|-----------|-----------|---------|----------|---------|
| BM25 | **0.87** | **0.79** | 0.98 | **0.04s** |
| GCR-fast (N=100, steps=32) | 0.78 | 0.52 | 0.98 | 3.06s |
| GCR-boosted (N=200, steps=32, jump=0.05) | 0.80 | 0.63 | 0.98 | 6.09s |

BM25 still wins this benchmark on raw recall and is two orders of magnitude faster — this repo does not claim otherwise. What GCR contributes is **adaptive context sizing** (verified on synthetic structures: μ+0.5σ cut context >2× while losing <5% recall) and **per-query interpretability** that score lists cannot provide. The ablation study backs the design: removing graph structure (pure random walk) costs −0.14 recall and −0.22 coverage; `max_steps` anti-correlates with recall at −0.98 (long walks overfit to noise).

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
print(summarize_activation(result.activation))          # mu, sigma, KS, Q-Q R², bell score
for e in evaluate_thresholds(result.activation, graph.clusters, query.anchor_cluster, [0.5, 1.0]):
    print(f"mu+{e.k}sigma -> context={e.context_size}, recall={e.recall:.2f}")
```

For the full pipeline (datasets, baselines, ablations): `pip install -r requirements.txt`.

## What's in the repo

The project is organised as five validation phases — each phase had to earn the next one:

| Phase | Question it answers | Key artifacts |
|---|---|---|
| [phase0](phase0/) | Does the mechanism work at all? | interactive micro-graph prototype |
| [phase1](phase1/) | Is the activation distribution well-behaved? | Q–Q plots, KS, Shapiro–Wilk on synthetic graphs |
| [phase2](phase2/) | Does CLT hold? Do thresholds adapt? | multi-seed validation, simple-vs-complex structures |
| [phase3](phase3/) | Does it survive contact with real RAG? | eval runner: Random / BM25 / Dense / GCR / Hybrid on HotpotQA |
| [phase4](phase4/) | Which components matter, at what cost? | automated ablations, efficiency sweeps, Pearson analysis |
| [phase5](phase5/) | Can a human see why? | activation-landscape visualizer, retriever comparison |

`gcr/` is the shared library (graph, simulation, statistics — pure NumPy). `data/` and `graphs/` ship small synthetic samples so phases run out of the box.

## Reproducing the paper numbers

```bash
pip install -r requirements.txt

# Retrieval benchmark (HotpotQA sample is included in phase3/data/)
python phase3/eval_runner.py phase3/configs/hotpotqa_fast.yaml

# Ablations + efficiency sweep
python phase4/run_ablations.py --config phase3/configs/hotpotqa_fast.yaml \
    --gcr-name gcr_fast --output-dir phase4/results/ablations
python phase4/run_efficiency.py --config phase3/configs/hotpotqa_fast.yaml \
    --gcr-name gcr_fast --output phase4/results/efficiency_summary.json

# Interpretability figures
python phase5/visualize_activation.py \
    --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl \
    --example-id <ID> --graph graphs/hotpotqa_graph_sample.npz \
    --mapping graphs/hotpotqa_graph_mapping.json \
    --output phase5/figures/example.png
```

The full HotpotQA dump (~700 MB) is not committed; `phase3/scripts/` regenerates samples and embeddings from the public dataset.

## Future work

Hybrid BM25+GCR fusion for tail documents, ANN prefiltering (FAISS/HNSW) for million-node graphs, activation-aware reranking signals, and stability studies across seeds. See [paper §6](docs/PAPER_EN.md) for the discussion.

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
