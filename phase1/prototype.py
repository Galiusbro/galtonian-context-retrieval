#!/usr/bin/env python3
"""Phase 1 command-line runner for Galtonian Context Retrieval (GCR)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gcr import (
    SimulationConfig,
    build_synthetic_graph,
    make_query,
    run_adaptive_threshold_experiment,
    run_base_experiment,
    run_complex_graph_experiment,
    run_convergence_experiment,
    run_control_experiments,
    run_graph_sweep_experiment,
    run_mixing_experiment,
    run_multiseed_experiment,
    run_parameter_grid,
)


def _parse_float_sequence(value: str) -> Sequence[float]:
    return tuple(float(x.strip()) for x in value.split(",") if x.strip())


def _parse_int_sequence(value: str) -> Sequence[int]:
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def run_suite(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = build_synthetic_graph(
        n_clusters=args.clusters,
        cluster_size=args.cluster_size,
        dim=args.dim,
        k_neighbors=args.k,
        cluster_spread=args.spread,
        bridge_frac=args.bridge_frac,
        noise_frac=args.noise_frac,
        seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)
    query = make_query(graph, rng)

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

    experiments_to_run: Iterable[str]
    if args.experiment == "all":
        experiments_to_run = (
            "base",
            "convergence",
            "grid",
            "threshold",
            "controls",
            "mixing",
            "graph_sweep",
            "complex",
            "multiseed",
        )
    else:
        experiments_to_run = (args.experiment,)

    for name in experiments_to_run:
        if name == "base":
            run_base_experiment(graph, base_config, query, output_dir, save_plots=not args.no_plots)
        elif name == "convergence":
            run_convergence_experiment(
                graph,
                base_config,
                query,
                output_dir / "convergence",
                particle_grid=args.particle_grid,
            )
        elif name == "grid":
            run_parameter_grid(
                graph,
                base_config,
                query,
                output_dir / "parameter_grid",
                alpha_values=args.alpha_grid,
                beta_values=args.beta_grid,
                temperature_values=args.temperature_grid,
                gamma_values=args.gamma_grid,
            )
        elif name == "threshold":
            run_adaptive_threshold_experiment(
                graph,
                base_config,
                query,
                output_dir / "adaptive_threshold",
                k_values=args.threshold_grid,
            )
        elif name == "controls":
            run_control_experiments(
                graph,
                base_config,
                query,
                output_dir / "controls",
            )
        elif name == "mixing":
            run_mixing_experiment(
                graph,
                base_config,
                query,
                output_dir / "mixing",
                gamma_grid=args.mixing_gamma_grid,
                jump_grid=args.mixing_jump_grid,
                step_grid=args.mixing_step_grid,
            )
        elif name == "graph_sweep":
            run_graph_sweep_experiment(
                base_config,
                args.seed,
                output_dir / "graph_sweep",
                k_values=args.graph_k_values,
                spread_values=args.graph_spread_values,
            )
        elif name == "complex":
            run_complex_graph_experiment(
                base_config,
                args.seed + 1,
                output_dir / "complex_graph",
                graph_kwargs={
                    "n_clusters": args.complex_clusters,
                    "cluster_size": args.complex_cluster_size,
                    "dim": args.dim,
                    "k_neighbors": args.complex_k,
                    "cluster_spread": args.complex_spread,
                    "bridge_frac": args.complex_bridge_frac,
                    "noise_frac": args.complex_noise_frac,
                },
            )
        elif name == "multiseed":
            seeds = range(args.seed, args.seed + args.multiseed_count)
            run_multiseed_experiment(
                graph,
                base_config,
                query_seed=args.seed,
                output_dir=output_dir / "multiseed",
                seeds=seeds,
            )
        else:
            raise ValueError(f"Unknown experiment '{name}'")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 GCR analytic experiments")
    parser.add_argument(
        "--experiment",
        choices=[
            "base",
            "convergence",
            "grid",
            "threshold",
            "controls",
            "mixing",
            "graph_sweep",
            "complex",
            "multiseed",
            "all",
        ],
        default="all",
        help="Which experiment to run.",
    )
    parser.add_argument("--clusters", type=int, default=8, help="Number of clusters.")
    parser.add_argument(
        "--cluster-size", type=int, default=120, help="Nodes per cluster."
    )
    parser.add_argument("--dim", type=int, default=10, help="Embedding dimensionality.")
    parser.add_argument("--k", type=int, default=10, help="k in k-NN graph.")
    parser.add_argument("--spread", type=float, default=0.45, help="Cluster spread.")
    parser.add_argument(
        "--bridge-frac",
        type=float,
        default=0.12,
        help="Fraction of neighbors replaced by inter-cluster bridges.",
    )
    parser.add_argument(
        "--noise-frac",
        type=float,
        default=0.12,
        help="Fraction of neighbors replaced by random noise edges.",
    )
    parser.add_argument("--particles", type=int, default=500, help="Particles N.")
    parser.add_argument("--max-steps", type=int, default=96, help="Maximum steps per particle.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Query relevance weight.")
    parser.add_argument("--beta", type=float, default=0.5, help="Structural weight.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Energy decay factor.")
    parser.add_argument("--epsilon", type=float, default=1e-3, help="Energy cutoff.")
    parser.add_argument("--start-top-k", type=int, default=5, help="Start nodes top-k.")
    parser.add_argument("--random-jump-prob", type=float, default=0.05, help="Random jump probability.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="phase1/results",
        help="Directory for JSON summaries and plots.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable creation of diagnostic plots (useful for remote runs).",
    )

    # Advanced grids.
    parser.add_argument(
        "--particle-grid",
        type=_parse_int_sequence,
        default=(50, 100, 200, 500, 1000, 2000),
        help="Comma-separated particle counts for convergence experiment.",
    )
    parser.add_argument(
        "--alpha-grid",
        type=_parse_float_sequence,
        default=(0.3, 0.5, 0.7),
        help="Values for α in parameter grid.",
    )
    parser.add_argument(
        "--beta-grid",
        type=_parse_float_sequence,
        default=(0.3, 0.5, 0.7),
        help="Values for β in parameter grid.",
    )
    parser.add_argument(
        "--temperature-grid",
        type=_parse_float_sequence,
        default=(0.6, 0.8, 1.0, 1.2),
        help="Temperatures in parameter grid.",
    )
    parser.add_argument(
        "--gamma-grid",
        type=_parse_float_sequence,
        default=(0.8, 0.9, 0.95, 0.99),
        help="Gamma values in parameter grid.",
    )
    parser.add_argument(
        "--threshold-grid",
        type=_parse_float_sequence,
        default=tuple(np.arange(-0.5, 1.75, 0.25)),
        help="k values for adaptive threshold experiment.",
    )
    parser.add_argument(
        "--mixing-gamma-grid",
        type=_parse_float_sequence,
        default=(0.9, 0.95, 0.99),
        help="Gamma values for mixing experiment.",
    )
    parser.add_argument(
        "--mixing-jump-grid",
        type=_parse_float_sequence,
        default=(0.0, 0.05, 0.1),
        help="Random jump probabilities for mixing experiment.",
    )
    parser.add_argument(
        "--mixing-step-grid",
        type=_parse_int_sequence,
        default=(64, 96, 128),
        help="Max steps grid for mixing experiment.",
    )
    parser.add_argument(
        "--graph-k-values",
        type=_parse_int_sequence,
        default=(6, 8, 12),
        help="k values for graph sweep experiment.",
    )
    parser.add_argument(
        "--graph-spread-values",
        type=_parse_float_sequence,
        default=(0.35, 0.45, 0.6),
        help="Cluster spread values for graph sweep experiment.",
    )
    parser.add_argument(
        "--multiseed-count",
        type=int,
        default=5,
        help="How many seeds to run in multiseed experiment.",
    )

    # Complex graph overrides.
    parser.add_argument("--complex-clusters", type=int, default=8)
    parser.add_argument("--complex-cluster-size", type=int, default=160)
    parser.add_argument("--complex-k", type=int, default=14)
    parser.add_argument("--complex-spread", type=float, default=0.5)
    parser.add_argument("--complex-bridge-frac", type=float, default=0.2)
    parser.add_argument("--complex-noise-frac", type=float, default=0.25)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()
