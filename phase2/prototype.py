#!/usr/bin/env python3
"""Phase 2 runner: theoretical validation of GCR hypotheses."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gcr import SimulationConfig
from phase2.experiments import run_adaptive_hypothesis, run_clt_hypothesis


def _parse_float_sequence(value: str) -> Sequence[float]:
    return tuple(float(x.strip()) for x in value.split(",") if x.strip())


def _parse_int_sequence(value: str) -> Sequence[int]:
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def run_suite(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = SimulationConfig(
        n_particles=args.particles,
        max_steps=args.max_steps,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
        gamma=args.gamma,
        epsilon=args.epsilon,
        start_top_k=args.start_top_k,
        random_jump_prob=args.random_jump_prob,
        seed=args.seed,
    )

    if args.experiment in ("clt", "all"):
        run_clt_hypothesis(
            graph_seed=args.seed,
            base_config=base_config,
            output_dir=output_dir / "clt",
            particle_grid=args.particle_grid,
            seeds_per_n=args.seeds_per_n,
            threshold_k_values=args.threshold_grid,
        )

    if args.experiment in ("adaptive", "all"):
        scenarios: Tuple[Tuple[str, dict], ...] = (
            (
                "simple_graph",
                {
                    "n_clusters": args.simple_clusters,
                    "cluster_size": args.simple_cluster_size,
                    "dim": args.dim,
                    "k_neighbors": args.simple_k,
                    "cluster_spread": args.simple_spread,
                    "bridge_frac": args.simple_bridge_frac,
                    "noise_frac": args.simple_noise_frac,
                },
            ),
            (
                "complex_graph",
                {
                    "n_clusters": args.complex_clusters,
                    "cluster_size": args.complex_cluster_size,
                    "dim": args.dim,
                    "k_neighbors": args.complex_k,
                    "cluster_spread": args.complex_spread,
                    "bridge_frac": args.complex_bridge_frac,
                    "noise_frac": args.complex_noise_frac,
                },
            ),
        )
        run_adaptive_hypothesis(
            base_config=base_config,
            base_seed=args.seed,
            output_dir=output_dir / "adaptive",
            threshold_grid=args.threshold_grid,
            scenario_defs=scenarios,
            seeds_per_scenario=args.seeds_per_scenario,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 GCR experiments")
    parser.add_argument(
        "--experiment",
        choices=["clt", "adaptive", "all"],
        default="all",
        help="Which experiment to run.",
    )
    parser.add_argument("--dim", type=int, default=10, help="Embedding dimensionality.")
    parser.add_argument("--particles", type=int, default=500, help="Default particle count (base config).")
    parser.add_argument("--max-steps", type=int, default=128, help="Maximum steps per particle.")
    parser.add_argument("--alpha", type=float, default=0.3, help="Query relevance weight.")
    parser.add_argument("--beta", type=float, default=0.5, help="Structural weight.")
    parser.add_argument("--temperature", type=float, default=1.1, help="Softmax temperature.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Energy decay factor.")
    parser.add_argument("--epsilon", type=float, default=1e-3, help="Energy cutoff.")
    parser.add_argument("--start-top-k", type=int, default=5, help="Start nodes top-k.")
    parser.add_argument("--random-jump-prob", type=float, default=0.05, help="Random jump probability.")
    parser.add_argument("--seed", type=int, default=21, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="phase2/results",
        help="Directory for JSON outputs.",
    )

    parser.add_argument(
        "--particle-grid",
        type=_parse_int_sequence,
        default=(50, 100, 200, 500, 1000, 2000),
        help="Comma-separated particle counts for CLT experiment.",
    )
    parser.add_argument(
        "--seeds-per-n",
        type=int,
        default=5,
        help="How many seeds to run per N in CLT experiment.",
    )
    parser.add_argument(
        "--threshold-grid",
        type=_parse_float_sequence,
        default=tuple(np.arange(-0.5, 1.75, 0.25)),
        help="k values for adaptive threshold evaluations.",
    )

    parser.add_argument(
        "--seeds-per-scenario",
        type=int,
        default=5,
        help="How many seeds per scenario for adaptive experiment.",
    )

    parser.add_argument("--simple-clusters", type=int, default=8)
    parser.add_argument("--simple-cluster-size", type=int, default=120)
    parser.add_argument("--simple-k", type=int, default=6)
    parser.add_argument("--simple-spread", type=float, default=0.35)
    parser.add_argument("--simple-bridge-frac", type=float, default=0.05)
    parser.add_argument("--simple-noise-frac", type=float, default=0.05)

    parser.add_argument("--complex-clusters", type=int, default=8)
    parser.add_argument("--complex-cluster-size", type=int, default=160)
    parser.add_argument("--complex-k", type=int, default=12)
    parser.add_argument("--complex-spread", type=float, default=0.55)
    parser.add_argument("--complex-bridge-frac", type=float, default=0.2)
    parser.add_argument("--complex-noise-frac", type=float, default=0.25)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()
