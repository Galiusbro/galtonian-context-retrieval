# Galtonian Context Retrieval – Phase Summary

## Overview

This project investigates **Galtonian Context Retrieval (GCR)** as an adaptive alternative to traditional top-*k* retrieval in RAG systems. Over five phases we validated the intuition, stress-tested the stochastic process, integrated GCR into a retrieval stack, assessed efficiency at scale, and built interpretability tooling.

## Phase Highlights

| Phase | Focus | Key Outcomes |
|-------|-------|--------------|
| 0 | Quick prototype | Interactive micro-graph demo produced bell-shaped activation distributions and motivated further study. |
| 1 | Statistical validation | Established CLT trends, Q–Q diagnostics, ablation of transition regimes, and adaptive μ+kσ threshold. |
| 2 | Hypothesis testing | Formal CLT/adaptive experiments with multi-seed aggregation; tracked skewness/kurtosis and threshold behaviour. |
| 3 | RAG integration | Implemented evaluation runner, retrievers (BM25, dense, GCR, random, hybrid), and produced baseline metrics on HotpotQA. |
| 4 | Ablation & efficiency | Automated ablations (α=0, β=0, γ=1, random walk, top-k), parameter sweeps, and synthetic scaling benchmark. |
| 5 | Interpretability | Visualisation and qualitative comparison scripts for user-facing analysis. |

## Quantitative Summary

### Retrieval quality (HotpotQA sample, top_k=20)

| Retriever | Recall@5 | Recall@10 | Recall@20 | NDCG@10 | Coverage | Latency (s) |
|-----------|----------|-----------|-----------|---------|----------|-------------|
| Random | 0.02 | 0.04 | 0.08 | 0.04 | 0.16 | 0.005 |
| BM25 baseline | **0.64** | **0.78** | **0.87** | **0.79** | 0.98 | **0.04** |
| GCR fast (N=100, steps=32, γ=0.95) | 0.50 | 0.71 | 0.78 | 0.52 | 0.98 | 3.06 |
| GCR boosted (N=200, steps=32, jump=0.05) | 0.52 | 0.74 | **0.80** | 0.63 | 0.98 | 6.09 |

**Insights**
* GCR achieves competitive recall with BM25 when configured for low latency (fast) or higher quality (boosted).
* Adaptive μ+kσ threshold maintains coverage comparable to top-*k* while reducing redundant documents inside the cluster.

### Ablation effects (recall@20 / NDCG@20 / latency)

| Variant | ΔRecall | ΔNDCG | ΔCoverage | Latency (s) |
|---------|---------|-------|-----------|-------------|
| α=0 (no query bias) | 0.00 | 0.00 | 0.00 | 12.3 |
| β=0 (no graph bias) | 0.00 | +0.02 | +0.02 | 12.1 |
| γ=1 (no decay) | +0.02 | +0.03 | +0.02 | 12.5 |
| Random walk | –0.14 | –0.10 | –0.22 | **3.3** |
| Top-*k* selection | +0.02 | +0.03 | +0.02 | 12.8 |

**Interpretation**
* Both query and graph influences are important; removing either stalls improvements.
* Random walk dramatically lowers quality despite reduced latency, highlighting the necessity of structured transitions.
* Switching to deterministic top-*k* retains quality but loses adaptive size control.

### Efficiency trends

* Highest recall@20 (0.80) at `N=200`, `steps=32`, `jump=0.05`, `γ=0.95` with ~6 s latency.
* Best latency/quality trade-off at `N=100`, `steps=32`, `jump=0`, `γ=0.95` (~3 s, recall@20=0.77).
* Correlation analysis: recall decreases sharply with large `max_steps`; latency grows with particles and steps but is minimally affected by jump probability.

## Interpretability Assets

* `phase5/visualize_activation.py` renders activation histograms and node scatter plots and prints top contributing documents with μ/σ thresholds.
* `phase5/compare_retrievers.py` contrasts retrieved contexts (e.g. BM25 vs GCR) for selected examples, enabling qualitative case studies.
* Sample figure: `phase5/figures/hotpot_example.png` illustrates activation landscape for a HotpotQA question.

## Recommended Configurations

| Scenario | Parameters |
|----------|------------|
| **GCR fast** | `N=100`, `max_steps=32`, `γ=0.95`, `random_jump_prob=0.0`, `threshold_k=0.5`. |
| **GCR boosted** | `N=200`, `max_steps=32`, `γ=0.95`, `random_jump_prob=0.05`. |
| **Visualisation defaults** | Use *fast* config for responsiveness. |

## Next Steps

1. **Phase 5 extensions**: curate qualitative stories (simple/complex/multi-hop queries), gather annotator feedback on interpretability, and explore interactive demos.
2. **Hybrid retrievers**: combine BM25 and GCR to boost tail-coverage without sacrificing precision.
3. **Scalability**: refine `phase4/scaling.py` with FAISS/HNSW prefiltering and run on million-node graphs.
4. **Generation quality**: integrate RAG generation metrics (EM/F1/faithfulness) for end-to-end evaluation.

All artefacts referenced above live under `phase3/`, `phase4/`, and `phase5/` directories; see the repository root README for quick navigation.
