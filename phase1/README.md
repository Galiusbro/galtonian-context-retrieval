# Phase 1: Analytical Validation of GCR

Phase 1 extends the Phase 0 prototype with a reusable toolkit (`gcr/`) that runs the statistical experiments from `docs/plan.md`. The focus is on validating the normality, stability, and robustness of the activation distribution.

## Structure

- `gcr/graph.py` — generation of synthetic graphs with bridges and noise.
- `gcr/simulation.py` — stochastic particle process supporting softmax/linear/random transitions and jump transitions.
- `gcr/analysis.py` — computation of KS, Q–Q R², Shapiro–Wilk, σ-band coverage, adaptive thresholds.
- `gcr/experiments.py` — Phase 1 scenarios (convergence, controls, mixing, graph_sweep, etc.).
- `prototype.py` — CLI wrapper.
- `results/` — JSON/PNG artifacts of the runs (created automatically).

## Quick start

```bash
# Full set of Phase 1 experiments
python prototype.py --experiment all

# Base experiment only, with a Q-Q plot
python prototype.py --experiment base

# Examples of individual scenarios
python prototype.py --experiment convergence
python prototype.py --experiment mixing
python prototype.py --experiment multiseed
```

Useful flags:
- `--random-jump-prob`, `--gamma`, `--max-steps` — control trajectory depth/randomization.
- `--particle-grid`, `--alpha-grid`, `--gamma-grid`, ... — custom grids for sweeps.
- `--graph-k-values`, `--graph-spread-values` — study the influence of graph topology.
- `--multiseed-count` — how many seeds to run for stability.
- `--output-dir phase1/results` — directory for results.
- `--no-plots` — disable saving Q-Q plots.

## Implemented Phase 1 requirements

- **Q–Q analysis + R²** (plots + linear fit).
- **Kolmogorov–Smirnov distance** and **Shapiro–Wilk** (if `scipy` is available).
- **Adaptive thresholds** `μ + kσ`, `k ∈ [-0.5, 1.5]`, with precision/recall against the "ground-truth" cluster.
- **Control experiments**: random transitions, linear weights, no decay, fixed trajectories.
- **Convergence in N**: N = {50,100,200,500,1000,2000}.
- **Parameter grid** α, β, T, γ.
- **Mixing sweep**: γ ∈ {0.9,0.95,0.99}, random jumps, max_steps ∈ {64,96,128}.
- **Graph sweep**: k and cluster spread.
- **Multi-seed**: aggregation of metrics across multiple seeds.
- **Complex graphs**: dense bridges + noise (parameters are configurable).

All scenarios print a short report to the console and save statistics to JSON (with additional PNGs for the Q-Q plots).

## Key artifacts

- `base.json`, `qq_plot_base.png`
- `convergence/convergence.json`
- `parameter_grid/parameter_grid.json`
- `controls/controls.json`
- `mixing/mixing.json`
- `graph_sweep/graph_sweep.json`
- `multiseed/multiseed.json`

## Next steps

The collected metrics pave the way for Phase 2:
- select "stable" configurations (by KS/R²) based on mixing/grid/multiseed,
- integrate GCR into a RAG pipeline and compare against baselines (BM25, dense, rerank),
- measure the impact of the adaptive threshold on recall/latency in real tasks.
