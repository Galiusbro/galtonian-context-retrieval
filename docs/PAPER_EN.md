# Galtonian Context Retrieval: Adaptive Context Selection with Stochastic Activation

## Abstract

Retrieval-Augmented Generation (RAG) pipelines still rely heavily on static top-*k* selection, which ignores query complexity and hides the rationale behind document choice. We present **Galtonian Context Retrieval (GCR)** — a stochastic activation process that simulates particles over a semantic graph and selects context using an adaptive μ+kσ threshold. Five incremental phases validate the approach: prototyping, statistical characterization, RAG integration, ablation/efficiency studies, and interpretability tooling.

We report results honestly. On a 50-query HotpotQA sample with a 500-document pooled corpus, plain dense top-*k* over the same embeddings outperforms every GCR configuration (recall@20 = 0.92 vs 0.82 ± 0.01 for the best GCR; BM25 reaches 0.87), and a normalized BM25+dense hybrid reaches 0.95. The particle process, which starts from the dense anchor, currently loses information relative to that anchor — and the shorter the walk, the smaller the loss (Pearson r(max_steps, recall@20) = −0.97). What GCR does deliver is **per-query adaptive context sizing** — with the μ+1σ threshold the context shrinks from a 100-document cap to a per-query 51–69 documents at unchanged recall@20 — and **distributional interpretability** (per-query activation statistics and landscapes) that score lists do not provide. We release the full toolkit: graph construction, multi-seed benchmarks with bootstrap confidence intervals, automated ablations, and visual analysis.

## 1 Introduction

Large language models grounded in retrieval typically request a fixed number of passages, irrespective of query scope. This design creates **rigidity** (the context does not adjust to the exploratory needs of a multi-hop question) and **opacity** (auditors cannot explain why a document was selected). We reframe retrieval as a **stochastic activation process** on a graph: particles launched near the query propagate across semantically connected nodes, lose energy, and deposit activation mass. Nodes exceeding μ+kσ form the context.

This paper is also an exercise in honest negative-result reporting: the stochastic walk does not (yet) beat the dense ranking it starts from. We quantify when and why, and identify the two properties the mechanism does contribute — adaptive context budgets and interpretable selection.

## 2 Related Work

**Top-*k* retrieval** remains mainstream for BM25, dense retrieval, and rerankers. Adaptive alternatives (waterfall retrieval, rerank sampling) still rely on crisp cut-offs.

**Graph-based retrieval** and **random walks** inspire our design but typically use stationary distributions or fixed-length paths. We integrate transition bias (α, β), energy decay (γ), and a dispersion-based threshold.

**Interpretability in retrieval** is usually limited to score inspection; few works expose distributional properties of the selection process or visualize activation landscapes.

## 3 Galtonian Context Retrieval

### 3.1 Graph construction

Nodes correspond to document fragments; edges connect the *k*-nearest neighbours in embedding space, weighted by cosine similarity. Synthetic graphs are symmetrized; real-data graphs built by `phase3/scripts/build_hotpotqa_graph.py` keep directed kNN adjacency. A mapping `node_id → doc_id` links nodes back to documents.

### 3.2 Stochastic dynamics

Each particle starts uniformly from the top-*k* nodes most similar to the query (computed once per query). Transition probability combines query similarity (α) and structural weight (β) with temperature \(T\):
\[
P(i \rightarrow j) \propto \exp\left(\frac{\alpha\, \text{sim}(q, v_j) + \beta\, w_{ij}}{T}\right).
\]
With probability `random_jump_prob` a step instead hops to a uniformly random neighbour (a local exploration kick, not a global teleport). Energy decays as \(E_{t+1} = \gamma E_t\); a particle stops when \(E_t < \varepsilon\) or after `max_steps`. We record activation counts \(A_i\).

**When does γ bind?** With ε = 10⁻³, energy reaches the stopping threshold after ~135 steps at γ = 0.95 and ~342 at γ = 0.98. All practical configurations in this study use `max_steps` ≤ 64, so **the energy-decay stop never fires in the reported benchmarks** — γ is inert there, and we say so explicitly (§5.4 measures the one regime where it does bind).

### 3.3 Adaptive selection

After emitting *N* particles the context is \(\mathcal{C} = \{ i \mid A_i \ge \mu + k\sigma \}\). We motivate μ+kσ as a **robust dispersion-based cutoff**, *not* via normality: the empirical activation distribution is right-skewed and heavy-tailed (§5.1), and normality tests reject it decisively. The threshold still yields the desired behaviour — queries triggering wide activation produce more context, focused queries less — because it keys on the distribution's own location and spread.

## 4 Experimental Framework

Five phases, each with runnable artifacts:

1. **Phase 0 (prototype):** interactive micro-graph simulation.
2. **Phase 1 (statistics):** synthetic graphs with controlled clusters; distribution diagnostics (KS distance, Shapiro–Wilk, Q–Q R², skewness, kurtosis).
3. **Phase 2 (multi-seed characterization):** distributional behaviour across *N* and seeds; threshold analysis on "simple" vs "complex" cluster structures.
4. **Phase 3 (RAG integration):** evaluation runner with Random, BM25, Dense, Hybrid, and GCR retrievers; multi-seed support; bootstrap CIs.
5. **Phase 4 (ablation & efficiency):** automated ablations, parameter sweeps, and a dedicated γ-binding experiment.
6. **Phase 5 (interpretability):** activation-landscape visualization and retriever comparison.

**Setup disclosure (HotpotQA benchmark).** 50 questions; pooled corpus of 500 passages (each question contributes its 10 HotpotQA candidate paragraphs, 2 of which are gold); embeddings: `all-MiniLM-L6-v2` (384-d), precomputed for queries and documents; graph: directed cosine-kNN over the pooled corpus. GCR rows report **mean ± std over 5 simulation seeds** (7/17/27/37/47); deterministic baselines are single-run. `latency` is total wall-time for all 50 queries on a laptop-class CPU (divide by 50 for per-query cost). Bootstrap 95% CIs (10,000 resamples over queries, seed-7 runs) accompany the point estimates. GCR hyperparameters were explored on these same 50 queries (no held-out split) — a small-sample limitation we flag rather than hide; baselines run at library defaults.

## 5 Results

### 5.1 Statistical characterization (Phases 1 & 2)

* **The activation distribution is not normal and does not normalize with scale.** Mean KS distance to a fitted normal *rises* from 0.139 at N=100 to 0.163 at N=2000 (phase 2 aggregate); Shapiro–Wilk rejects normality decisively on phase-1 runs (p ≈ 10⁻³²); skewness reaches 2.8 and excess kurtosis 10.3 in our sweeps. The distribution is right-skewed with a heavy tail — consistent with preferential revisiting of well-connected regions.
* **The μ+kσ threshold still adapts.** On multi-seed phase-2 synthetic graphs, moving k from 0 to 0.5 shrinks context ×1.74 on "complex" structures at a **20.1% recall cost** — a real trade-off, not a free lunch (an earlier single-seed run suggesting <5% did not replicate). The real-data adaptive result (§5.5) is more favourable.

### 5.2 RAG evaluation (Phase 3, HotpotQA sample)

| Retriever | Config | Recall@5 | Recall@20 | NDCG@10 | Coverage | Latency (50 q) |
|-----------|--------|----------|-----------|---------|----------|----------------|
| Random | — | 0.02 | 0.08 | 0.03 | 0.16 | 0.00 s |
| BM25 | k1=1.2, b=0.75 | 0.64 | 0.87 [0.80, 0.93] | 0.67 | 0.98 | 0.04 s |
| **Dense top-k** | MiniLM cosine | **0.77** | **0.92** [0.87, 0.97] | **0.83** | **1.00** | **0.00 s** |
| **Hybrid BM25+Dense** | min-max norm, equal weights | 0.76 | **0.95** [0.90, 0.99] | 0.78 | **1.00** | 0.05 s |
| GCR-fast | N=100, steps=32, γ=0.98 | 0.57 ± 0.06 | 0.77 ± 0.01 [0.68, 0.83] | 0.51 ± 0.05 | 0.98 | 2.85 s |
| GCR-boosted | N=200, steps=32, γ=0.95 | 0.61 ± 0.04 | 0.78 ± 0.01 [0.69, 0.84] | 0.53 ± 0.02 | 0.98 | 5.75 s |
| GCR-short | N=200, steps=16, γ=0.95 | 0.75 ± 0.02 | 0.82 ± 0.01 [0.77, 0.91] | 0.58 ± 0.06 | 0.98 | 3.19 s |

Square brackets: bootstrap 95% CIs over queries (seed-7 run). Observations:

* **Dense top-k dominates this benchmark** — and it is exactly GCR's own start-node operation. The walk that follows currently loses information relative to its anchor. On a 500-document pooled corpus with strong local structure, this is perhaps unsurprising; it is nevertheless the headline fact.
* **Shorter walks lose less.** GCR-short (16 steps) is the best particle configuration and is statistically indistinguishable from BM25 (overlapping CIs), at ~64 ms/query.
* **The hybrid is a practical free win** for recall@20 (0.95) — score-normalized union of BM25 and dense captures each method's misses.
* With n = 50 queries the CIs are wide; GCR-fast vs GCR-boosted differences are noise, and even BM25 vs GCR-short is not significant at this sample size.

### 5.3 Ablation study (Phase 4)

Base: GCR-boosted (N=200, steps=32), single seed, deltas vs the **full model**:

| Variant | Recall@20 | ΔRecall@20 | NDCG@10 | Latency |
|---------|-----------|------------|---------|---------|
| Full model | 0.77 | — | 0.520 | 5.7 s |
| α=0 (no query pull) | 0.77 | 0.00 | 0.533 | 5.7 s |
| β=0 (no graph weight) | 0.76 | −0.01 | 0.535 | 5.9 s |
| γ=1 (no decay) | 0.77 | 0.00 | 0.520 (identical) | 5.5 s |
| Random walk (α=β=0, jump=1) | 0.77 | 0.00 | 0.495 | **1.3 s** |
| Deterministic top-k selection | 0.77 | 0.00 | 0.520 | 5.7 s |

At 32 steps on this corpus, **start-node locality does almost all the recall work**: even a uniform random walk matches recall@20, because each query's 10-paragraph candidate pool forms a tight neighbourhood. Guided transitions (α, β) affect ranking (NDCG) modestly; γ=1 is bit-identical to the full model, confirming the decay analysis in §3.2. These are honest small-corpus effects — component contributions should be re-examined at corpus scales where locality is not almost-sufficient.

### 5.4 Efficiency and the step-count effect (Phase 4)

Sweep over N ∈ {50, 100, 200, 400} × steps ∈ {16, 32, 64} (jump=0.05, γ=0.95, single seed):

* **Walk length is the dominant factor:** Pearson r(steps, recall@20) = **−0.97**, r(steps, NDCG@10) = −0.95. At 64 steps recall collapses to 0.52–0.59; at 16 steps every N reaches 0.82–0.84.
* Particles help little (r = +0.15 to recall) and cost linearly (r = +0.73 to latency).
* Best configurations: N=200, steps=16 (recall@20 = 0.84, 2.9 s) and N=400, steps=16 (NDCG@10 = 0.64, 5.9 s).
* **γ-binding check:** in the one regime where energy decay actually stops particles (N=100, steps=160), recall has already collapsed (0.14 at γ=0.95 vs 0.17 at γ=1.0) and γ merely saves ~17% latency. Energy decay is a compute-saver in a regime one should not occupy, not a quality mechanism.

### 5.5 Adaptive context sizing on real data (new)

With the top-k cap lifted to 100, the threshold — not the cap — decides context size (5 seeds):

| Config | Avg context | Per-query spread (seed 7) | Recall@20 | Coverage |
|--------|-------------|---------------------------|-----------|----------|
| BM25 (fixed) | 100.0 | — | 0.87 | 1.00 |
| GCR, μ+0.5σ | 97.9 ± 0.5 | 77–100 (cap-bound) | 0.78 | 0.98 |
| GCR, μ+1.0σ | **61.5 ± 0.6** | **51–69, median 61** | 0.78 | 0.98 |

At k = 1.0 the threshold genuinely fires per query: context shrinks ~40% below the cap, varies by query (51–69), and recall@20 is unchanged relative to k = 0.5. This is the first real-data demonstration of the mechanism's selling point. (At the standard top_k=20 evaluation setting the cap binds first and contexts are constant — earlier drafts overclaimed here.)

### 5.6 Interpretability (Phase 5)

`phase5/visualize_activation.py` renders per-query activation landscapes. For the example shown in the repository figure (N=200, steps=16): μ = 6.8, σ = 7.3, 6% of nodes untouched, max activation 71 — a right-skewed landscape whose top region is the selected context. The comparison script juxtaposes BM25 vs GCR context lists with gold-document markers; in several multi-hop cases GCR surfaces bridging passages that BM25 ranks lower.

## 6 Discussion

**What the study establishes.** (1) On a small pooled corpus, plain dense top-k — GCR's own anchor operation — is the strongest retriever, and every step of stochastic walking away from it loses precision; (2) the μ+kσ threshold delivers genuine per-query adaptive context budgets on real data at unchanged recall; (3) the activation distribution is heavy-tailed, so dispersion-based (not normality-based) justifications are the correct framing; (4) energy decay is inert in all practical regimes.

**Why the walk loses here.** Each query's candidates form a tight 10-document neighbourhood; the dense anchor already ranks them nearly optimally, and diffusion mostly redistributes mass away from gold documents. Whether guided walks add value on corpora where the answer set is *not* a local neighbourhood (cross-cluster multi-hop at scale) is precisely the open question this small benchmark cannot answer.

**Limitations.** n = 50 queries (wide CIs); 500-document corpus; GCR hyperparameters explored on the evaluation queries (no held-out split); single embedding model; retrieval-only metrics (no end-to-end generation quality).

**Future directions.** (1) Corpus scale: ANN prefiltering and million-node graphs, where locality stops being sufficient; (2) tuned-baseline comparison with a proper validation/test split; (3) using activation statistics as reranking or context-budget signals for generation; (4) a theory of the observed heavy-tailed activation (preferential-revisit processes), replacing the earlier CLT framing.

## 7 Conclusion

GCR reframes retrieval as stochastic activation with a dispersion-based adaptive threshold. A five-phase, fully reproducible study shows the mechanism's costs plainly — the walk currently underperforms its dense anchor on a small benchmark — and its two real contributions: per-query adaptive context sizing at unchanged recall, and interpretable, statistically described selection. We release the complete toolkit (multi-seed benchmarks, bootstrap CIs, ablations, γ-binding analysis, visual tooling) so both the negative and positive results can be re-run in minutes.
