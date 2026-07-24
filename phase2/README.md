# Phase 2: Theoretical Validation

The goal of Phase 2 is to test hypotheses H1/H2 from `docs/plan.md`:

1. **CLT behaviour (H1)**: as the number of particles `N` grows, the activation distribution approaches a normal one.
2. **Adaptive threshold (H2)**: the `μ + kσ` rule dynamically adjusts the context size without recall loss compared to a fixed top-k.

## How to run

```bash
# Full set of phase experiments
python phase2/prototype.py --experiment all

# CLT hypothesis only (the N grid and number of seeds can be tuned)
python phase2/prototype.py --experiment clt --particle-grid 50,100,200,500 --seeds-per-n 5

# Adaptive threshold only (simple/complex graphs)
python phase2/prototype.py --experiment adaptive --seeds-per-scenario 8
```

### Main arguments

- `--particle-grid` — values of `N` for the CLT experiment.
- `--seeds-per-n` — how many seeds to run for each `N`.
- `--threshold-grid` — values of `k` in μ+kσ (default `[-0.5..1.5]` with step 0.25).
- `--seeds-per-scenario` — number of seeds for each scenario of the adaptive experiment.
- `--simple-*` / `--complex-*` — generation parameters for the "simple" and "complex" graphs.

Results are written to `phase2/results/`:

- `clt/clt_hypothesis.json` — aggregated metrics (KS/R²/skew/kurtosis), `KS vs 1/sqrt(N)` trends.
- `adaptive/adaptive_hypothesis.json` — comparison of the `k=0.5` threshold against the baseline `k=0`, context-size ratio, and recall loss for simple/complex graphs.

## What is tested

### H1 — Central Limit Behaviour
- Mean KS and Q-Q R² across several seeds for each `N`.
- A sketch of how `KS` and `Q-Q R²` depend on `1/√N` (slope, intercept, and correlation are saved).
- Additional shape metrics: skewness/kurtosis, to capture heavy tails.

### H2 — Adaptive Threshold
- Comparison of a "simple" graph (k=6, weak bridges) and a "complex" graph (k=12, bridges+noise).
- Aggregated precision/recall/context-size for each `k`.
- Context-size ratio at `k=0.5` between the scenarios and the recall delta relative to `k=0`.

## Next steps

- If the KS trends do not meet the criterion D<0.08 for N≥500, the mixing mechanisms will require further investigation (γ variations, random jumps, trajectory resets).
- Based on `adaptive_hypothesis.json`, select configurations where growing query complexity → ≥2× context increase with recall loss <5%, and use them in Phase 3 for RAG integration.
