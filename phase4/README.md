# Phase 4: Ablations, Efficiency, Scaling

Phase 4 tests the robustness and performance of GCR:

1. **Ablations** — disable individual components and compare against the base configuration (α=0, β=0, γ=1, top-k instead of μ+kσ, etc.).  
2. **Efficiency** — measure latency and coverage across different values of `N`, `max_steps`, `random_jump_prob`, subgraph prefilter.  
3. **Scaling** — runs on synthetic/scaled-up graphs (up to 10⁶ nodes), recording throughput and latency.

## Scripts

- `run_ablations.py` — automates the ablation suite on top of the Phase 3 configurations.  
  ```bash
  python phase4/run_ablations.py \
      --config phase3/configs/hotpotqa_optimized.yaml \
      --gcr-name gcr_optimized \
      --output-dir phase4/results/ablations
  ```
  The script creates subdirectories `phase4/results/ablations/<variant>/` with `summary.json`.

- `run_efficiency.py` — sweep over GCR parameters (number of particles, depth, random jumps).  
  ```bash
  python phase4/run_efficiency.py \
      --config phase3/configs/hotpotqa_optimized.yaml \
      --gcr-name gcr_optimized \
      --particles 200 400 800 \
      --max-steps 64 96 128 \
      --output phase4/results/efficiency_summary.json
  ```

- `scaling.py` (stub) — generates scaled-up synthetic graphs and measures throughput (needs adaptation to the specific setup: FAISS/HNSW, batching, etc.).

## Next steps

1. Pick a reference dataset (e.g., a HotpotQA sample) and run the ablations/efficiency experiments to show the contribution of each GCR component.  
2. For scaling, prepare synthetic cases (e.g., based on the Phase 2 generator) and run `scaling.py`, recording queries/sec, memory growth, and latency.  
3. Collect the results in `phase4/results/` and add them to the shared `RESULTS.md`.
