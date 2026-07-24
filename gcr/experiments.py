from __future__ import annotations

import dataclasses
import itertools
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .analysis import (
    DistributionDiagnostics,
    ThresholdEvaluation,
    activation_summary_dict,
    dump_json,
    evaluate_thresholds,
    print_distribution_report,
    save_qq_plot,
    summarize_activation,
)
from .graph import Graph, build_synthetic_graph
from .query import Query, make_query
from .simulation import SimulationConfig, run_simulation


def run_base_experiment(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
    save_plots: bool,
) -> Dict[str, object]:
    sim_result = run_simulation(graph, base_config, query)
    diagnostics = summarize_activation(sim_result.activation)
    thresholds = evaluate_thresholds(
        sim_result.activation,
        graph.clusters,
        query.anchor_cluster,
        np.arange(0.0, 1.25, 0.25),
    )
    print_distribution_report("base", diagnostics, thresholds, sim_result.duration_sec)

    if save_plots:
        qq_path = output_dir / "qq_plot_base.png"
        saved = save_qq_plot(
            sim_result.activation,
            qq_path,
            title="Phase 1 Base Experiment Q-Q Plot",
        )
        if saved:
            print(f"Saved Q-Q plot → {saved}")

    summary = activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec)
    dump_json(output_dir / "base.json", summary)
    return summary


def run_convergence_experiment(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
    particle_grid: Sequence[int] = (50, 100, 200, 500, 1000, 2000),
) -> List[Dict[str, object]]:
    print("\n📈 Convergence experiment (varying N)")
    results: List[Dict[str, object]] = []

    for particles in particle_grid:
        config = dataclasses.replace(base_config, n_particles=particles)
        sim_result = run_simulation(graph, config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(-0.5, 1.75, 0.25),
        )
        print_distribution_report(
            f"N={particles}",
            diagnostics,
            thresholds,
            sim_result.duration_sec,
        )
        results.append(
            {
                "n_particles": particles,
                **activation_summary_dict(
                    diagnostics,
                    thresholds,
                    sim_result.duration_sec,
                ),
            }
        )

    dump_json(output_dir / "convergence.json", results)
    return results


def run_parameter_grid(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
    alpha_values: Sequence[float] = (0.3, 0.5, 0.7),
    beta_values: Sequence[float] = (0.3, 0.5, 0.7),
    temperature_values: Sequence[float] = (0.6, 0.8, 1.0, 1.2),
    gamma_values: Sequence[float] = (0.8, 0.9, 0.95, 0.99),
) -> List[Dict[str, object]]:
    print("\n🧮 Parameter grid experiment (α/β/T/γ)")
    grid_results: List[Dict[str, object]] = []
    for alpha, beta, temp, gamma in itertools.product(
        alpha_values, beta_values, temperature_values, gamma_values
    ):
        if alpha + beta < 0.4 or alpha + beta > 1.6:
            continue
        config = dataclasses.replace(
            base_config,
            alpha=alpha,
            beta=beta,
            temperature=temp,
            gamma=gamma,
        )
        sim_result = run_simulation(graph, config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(0.0, 1.25, 0.25),
        )
        grid_results.append(
            {
                "alpha": alpha,
                "beta": beta,
                "temperature": temp,
                "gamma": gamma,
                **activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec),
            }
        )

    dump_json(output_dir / "parameter_grid.json", grid_results)

    top_configs = sorted(
        grid_results,
        key=lambda item: item["ks_distance"] if item["ks_distance"] is not None else 99.0,
    )[:5]
    print("\nTop-5 configs by KS distance:")
    for cfg in top_configs:
        print(
            f"  α={cfg['alpha']:.2f}, β={cfg['beta']:.2f}, T={cfg['temperature']:.2f}, "
            f"γ={cfg['gamma']:.2f}, KS={cfg['ks_distance']:.4f}, R²={cfg['qq_r2']:.4f}"
        )

    return grid_results


def run_adaptive_threshold_experiment(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
    k_values: Sequence[float] = np.arange(-0.5, 1.75, 0.25),
) -> Dict[str, object]:
    print("\n📏 Adaptive threshold sweep (μ + kσ)")
    sim_result = run_simulation(graph, base_config, query)
    diagnostics = summarize_activation(sim_result.activation)
    thresholds = evaluate_thresholds(
        sim_result.activation,
        graph.clusters,
        query.anchor_cluster,
        k_values,
    )
    print_distribution_report(
        "adaptive_threshold", diagnostics, thresholds, sim_result.duration_sec
    )

    summary = activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec)
    dump_json(output_dir / "adaptive_threshold.json", summary)
    return summary


def run_control_experiments(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
) -> List[Dict[str, object]]:
    print("\n🧪 Control experiments")
    experiments = {
        "random_transitions": dataclasses.replace(
            base_config, alpha=0.0, beta=0.0, transition_mode="random", random_jump_prob=0.0
        ),
        "linear_weights": dataclasses.replace(
            base_config, transition_mode="linear"
        ),
        "no_decay": dataclasses.replace(base_config, gamma=1.0, random_jump_prob=0.0),
        "fixed_trajectory": dataclasses.replace(
            base_config, fixed_trajectory=True, store_paths=True, random_jump_prob=0.0
        ),
    }

    control_results: List[Dict[str, object]] = []
    for name, config in experiments.items():
        sim_result = run_simulation(graph, config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(0.0, 1.25, 0.25),
        )
        print_distribution_report(name, diagnostics, thresholds, sim_result.duration_sec)
        control_results.append(
            {
                "experiment": name,
                **activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec),
                "paths_sample": sim_result.stored_paths,
            }
        )

    dump_json(output_dir / "controls.json", control_results)
    return control_results


def run_complex_graph_experiment(
    base_config: SimulationConfig,
    seed: int,
    output_dir: Path,
    graph_kwargs: Dict[str, object] | None = None,
) -> Dict[str, object]:
    print("\n🌉 Complex graph robustness experiment")
    graph_kwargs = graph_kwargs or {}
    graph = build_synthetic_graph(
        n_clusters=graph_kwargs.get("n_clusters", 8),
        cluster_size=graph_kwargs.get("cluster_size", 120),
        dim=graph_kwargs.get("dim", 10),
        k_neighbors=graph_kwargs.get("k_neighbors", 12),
        cluster_spread=graph_kwargs.get("cluster_spread", 0.45),
        bridge_frac=graph_kwargs.get("bridge_frac", 0.15),
        noise_frac=graph_kwargs.get("noise_frac", 0.2),
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    query = make_query(graph, rng)
    sim_result = run_simulation(graph, base_config, query)
    diagnostics = summarize_activation(sim_result.activation)
    thresholds = evaluate_thresholds(
        sim_result.activation,
        graph.clusters,
        query.anchor_cluster,
        np.arange(0.0, 1.25, 0.25),
    )
    print_distribution_report(
        "complex_graph", diagnostics, thresholds, sim_result.duration_sec
    )

    summary = activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec)
    dump_json(output_dir / "complex_graph.json", summary)
    return summary


def run_mixing_experiment(
    graph: Graph,
    base_config: SimulationConfig,
    query: Query,
    output_dir: Path,
    gamma_grid: Sequence[float] = (0.9, 0.95, 0.99),
    jump_grid: Sequence[float] = (0.0, 0.05, 0.1),
    step_grid: Sequence[int] = (64, 96, 128),
) -> List[Dict[str, object]]:
    print("\n🔁 Mixing experiment (γ, random jumps, max_steps)")
    results: List[Dict[str, object]] = []
    for gamma, jump, max_steps in itertools.product(gamma_grid, jump_grid, step_grid):
        config = dataclasses.replace(
            base_config,
            gamma=gamma,
            random_jump_prob=jump,
            max_steps=max_steps,
        )
        sim_result = run_simulation(graph, config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(0.0, 1.25, 0.25),
        )
        label = f"gamma={gamma}, jump={jump}, steps={max_steps}"
        print_distribution_report(label, diagnostics, thresholds, sim_result.duration_sec)
        results.append(
            {
                "gamma": gamma,
                "random_jump_prob": jump,
                "max_steps": max_steps,
                **activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec),
            }
        )

    dump_json(output_dir / "mixing.json", results)
    return results


def run_multiseed_experiment(
    graph: Graph,
    base_config: SimulationConfig,
    query_seed: int,
    output_dir: Path,
    seeds: Sequence[int],
) -> Dict[str, object]:
    print("\n🎲 Multi-seed stability experiment")
    summaries: List[Dict[str, object]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed + query_seed)
        query = make_query(graph, rng)
        config = dataclasses.replace(base_config, seed=seed)
        sim_result = run_simulation(graph, config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(0.0, 1.25, 0.25),
        )
        summaries.append(
            {
                "seed": seed,
                **activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec),
            }
        )

    aggregate = {
        "mean_ks": statistics.mean(
            s["ks_distance"] for s in summaries if s["ks_distance"] is not None
        ),
        "std_ks": statistics.pstdev(
            s["ks_distance"] for s in summaries if s["ks_distance"] is not None
        ),
        "mean_precision_k1": statistics.mean(
            s["thresholds"][4]["precision"]  # k=1.0 entry
            for s in summaries
            if s["thresholds"][4]["precision"] is not None
        ),
        "runs": summaries,
    }

    dump_json(output_dir / "multiseed.json", aggregate)
    return aggregate


def run_graph_sweep_experiment(
    base_config: SimulationConfig,
    base_seed: int,
    output_dir: Path,
    k_values: Sequence[int] = (6, 8, 12),
    spread_values: Sequence[float] = (0.35, 0.45, 0.6),
) -> List[Dict[str, object]]:
    print("\n🌐 Graph sweep experiment (k, cluster spread)")
    results: List[Dict[str, object]] = []

    for k_neighbors, spread in itertools.product(k_values, spread_values):
        graph = build_synthetic_graph(
            n_clusters=8,
            cluster_size=120,
            dim=10,
            k_neighbors=k_neighbors,
            cluster_spread=spread,
            bridge_frac=0.1,
            noise_frac=0.1,
            seed=base_seed,
        )
        rng = np.random.default_rng(base_seed)
        query = make_query(graph, rng)
        sim_result = run_simulation(graph, base_config, query)
        diagnostics = summarize_activation(sim_result.activation)
        thresholds = evaluate_thresholds(
            sim_result.activation,
            graph.clusters,
            query.anchor_cluster,
            np.arange(0.0, 1.25, 0.25),
        )
        label = f"k={k_neighbors}, spread={spread}"
        print_distribution_report(label, diagnostics, thresholds, sim_result.duration_sec)
        results.append(
            {
                "k_neighbors": k_neighbors,
                "cluster_spread": spread,
                **activation_summary_dict(diagnostics, thresholds, sim_result.duration_sec),
            }
        )

    dump_json(output_dir / "graph_sweep.json", results)
    return results
