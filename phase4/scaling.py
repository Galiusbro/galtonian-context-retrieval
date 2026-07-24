#!/usr/bin/env python3
"""Synthetic scaling experiments for GCR.

This script is a scaffold: it generates synthetic graphs of increasing size
using Phase 2 utilities and measures throughput for a fixed number of queries.
Adapt it to your hardware (e.g., FAISS/HNSW prefilter, multiprocessing).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from gcr.graph import build_synthetic_graph
from gcr.query import make_query
from gcr.simulation import SimulationConfig, run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic scaling benchmark (Phase 4).")
    parser.add_argument("--output", type=Path, default=Path("phase4/results/scaling.json"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[5000, 20000, 50000])
    parser.add_argument("--queries", type=int, default=50, help="How many random queries per graph.")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    config = SimulationConfig(
        n_particles=400,
        max_steps=96,
        alpha=0.3,
        beta=0.5,
        temperature=1.1,
        gamma=0.95,
        random_jump_prob=0.05,
        seed=args.seed,
    )

    payload: List[Dict[str, float]] = []
    rng = np.random.default_rng(args.seed)

    for size in args.sizes:
        graph = build_synthetic_graph(
            n_clusters=max(size // 500, 8),
            cluster_size=size // max(size // 500, 8),
            dim=16,
            k_neighbors=20,
            cluster_spread=0.5,
            bridge_frac=0.1,
            noise_frac=0.1,
            seed=args.seed,
        )
        start = time.perf_counter()
        for _ in range(args.queries):
            query = make_query(graph, rng)
            run_simulation(graph, config, query)
        elapsed = time.perf_counter() - start
        payload.append(
            {
                "nodes": graph.n_nodes,
                "queries": args.queries,
                "elapsed_sec": elapsed,
                "qps": args.queries / elapsed if elapsed > 0 else 0.0,
            }
        )
        print(f"[Phase4] size={graph.n_nodes}, elapsed={elapsed:.2f}s, qps={payload[-1]['qps']:.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase4] Wrote scaling summary → {args.output}")


if __name__ == "__main__":
    main()
