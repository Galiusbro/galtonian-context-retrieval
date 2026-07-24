from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np

from gcr import (
    SimulationConfig,
    SimulationResult,
    ThresholdEvaluation,
    build_synthetic_graph,
    evaluate_thresholds,
    make_query,
    print_distribution_report,
    run_simulation,
    summarize_activation,
)


def _aggregate_threshold_runs(
    runs: Sequence[Sequence[ThresholdEvaluation]],
) -> Dict[float, Dict[str, float]]:
    """Aggregate context/recall/precision statistics for each k across multiple runs."""

    accumulator: Dict[float, MutableMapping[str, List[float]]] = {}
    for run in runs:
        for entry in run:
            stats = accumulator.setdefault(
                entry.k,
                {"context": [], "recall": [], "precision": []},
            )
            stats["context"].append(float(entry.context_size))
            if entry.recall is not None:
                stats["recall"].append(float(entry.recall))
            if entry.precision is not None:
                stats["precision"].append(float(entry.precision))

    summary: Dict[float, Dict[str, float]] = {}
    for k, series in accumulator.items():
        context_series = np.array(series["context"], dtype=float)
        recall_series = np.array(series["recall"], dtype=float) if series["recall"] else np.array([], dtype=float)
        precision_series = (
            np.array(series["precision"], dtype=float) if series["precision"] else np.array([], dtype=float)
        )
        summary[k] = {
            "context_mean": float(context_series.mean()) if context_series.size else math.nan,
            "context_std": float(context_series.std()) if context_series.size else math.nan,
            "recall_mean": float(recall_series.mean()) if recall_series.size else math.nan,
            "recall_std": float(recall_series.std()) if recall_series.size else math.nan,
            "precision_mean": float(precision_series.mean()) if precision_series.size else math.nan,
            "precision_std": float(precision_series.std()) if precision_series.size else math.nan,
        }
    return summary


def _collect_run_summary(
    sim_result: SimulationResult,
    thresholds: List[ThresholdEvaluation],
) -> Dict[str, object]:
    diagnostics = summarize_activation(sim_result.activation)
    return {
        "config": sim_result.config.identifier(),
        "ks_distance": diagnostics.ks_distance,
        "qq_r2": diagnostics.qq_r2,
        "skewness": diagnostics.skewness,
        "kurtosis": diagnostics.kurtosis,
        "mean": diagnostics.mean,
        "std": diagnostics.std,
        "thresholds": [
            {
                "k": t.k,
                "context_size": t.context_size,
                "recall": t.recall,
                "precision": t.precision,
            }
            for t in thresholds
        ],
    }


def run_clt_hypothesis(
    graph_seed: int,
    base_config: SimulationConfig,
    output_dir: Path,
    particle_grid: Sequence[int],
    seeds_per_n: int,
    threshold_k_values: Sequence[float],
) -> Dict[str, object]:
    """Validate H1: KS and Q-Q R² trend to normality when N grows."""

    graph = build_synthetic_graph(
        n_clusters=8,
        cluster_size=140,
        dim=10,
        k_neighbors=10,
        cluster_spread=0.45,
        bridge_frac=0.12,
        noise_frac=0.12,
        seed=graph_seed,
    )
    rng = np.random.default_rng(graph_seed)
    query = make_query(graph, rng)

    aggregated_rows: List[Dict[str, object]] = []
    ks_means: List[float] = []
    qq_means: List[float] = []
    n_values: List[int] = []

    output_dir.mkdir(parents=True, exist_ok=True)

    for n_particles in particle_grid:
        per_seed_runs: List[Dict[str, object]] = []
        threshold_runs: List[List[ThresholdEvaluation]] = []

        print(f"\n🔬 CLT hypothesis: N={n_particles}")
        for offset in range(seeds_per_n):
            seed = graph_seed + offset * 17 + n_particles
            config = dataclasses.replace(base_config, n_particles=n_particles, seed=seed)
            sim_result = run_simulation(graph, config, query)
            thresholds = evaluate_thresholds(
                sim_result.activation,
                graph.clusters,
                query.anchor_cluster,
                threshold_k_values,
            )
            diagnostics = summarize_activation(sim_result.activation)
            print_distribution_report(
                f"N={n_particles} seed={seed}",
                diagnostics,
                thresholds,
                sim_result.duration_sec,
            )
            per_seed_runs.append(_collect_run_summary(sim_result, thresholds))
            threshold_runs.append(thresholds)

        thresholds_aggregate = _aggregate_threshold_runs(threshold_runs)
        ks_series = [run["ks_distance"] for run in per_seed_runs if run["ks_distance"] is not None]
        qq_series = [run["qq_r2"] for run in per_seed_runs if run["qq_r2"] is not None]
        skew_series = [run["skewness"] for run in per_seed_runs if run["skewness"] is not None]
        kurt_series = [run["kurtosis"] for run in per_seed_runs if run["kurtosis"] is not None]

        ks_mean = float(np.mean(ks_series)) if ks_series else math.nan
        qq_mean = float(np.mean(qq_series)) if qq_series else math.nan

        aggregated_rows.append(
            {
                "n_particles": n_particles,
                "ks_mean": ks_mean,
                "ks_std": float(np.std(ks_series)) if ks_series else math.nan,
                "qq_r2_mean": qq_mean,
                "qq_r2_std": float(np.std(qq_series)) if qq_series else math.nan,
                "skewness_mean": float(np.mean(skew_series)) if skew_series else math.nan,
                "kurtosis_mean": float(np.mean(kurt_series)) if kurt_series else math.nan,
                "thresholds": {
                    f"{k:.2f}": stats for k, stats in sorted(thresholds_aggregate.items())
                },
                "runs": per_seed_runs,
            }
        )

        if not math.isnan(ks_mean):
            ks_means.append(ks_mean)
            n_values.append(n_particles)
        if not math.isnan(qq_mean):
            qq_means.append(qq_mean)

    trend_summary: Dict[str, Dict[str, float]] = {}
    if n_values and ks_means:
        inverse_sqrt_n = np.array([1.0 / math.sqrt(n) for n in n_values])
        ks_array = np.array(ks_means)
        slope, intercept = np.polyfit(inverse_sqrt_n, ks_array, 1)
        corr = float(np.corrcoef(inverse_sqrt_n, ks_array)[0, 1])
        trend_summary["ks_vs_inverse_sqrt_n"] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "correlation": corr,
        }
    if n_values and qq_means:
        inverse_sqrt_n = np.array([1.0 / math.sqrt(n) for n in n_values])
        qq_array = np.array(qq_means)
        slope, intercept = np.polyfit(inverse_sqrt_n, qq_array, 1)
        corr = float(np.corrcoef(inverse_sqrt_n, qq_array)[0, 1])
        trend_summary["qq_vs_inverse_sqrt_n"] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "correlation": corr,
        }

    payload = {
        "particle_grid": list(particle_grid),
        "seeds_per_n": seeds_per_n,
        "aggregate": aggregated_rows,
        "trend": trend_summary,
    }
    (output_dir / "clt_hypothesis.json").write_text(
        _json_dumps(payload),
        encoding="utf-8",
    )
    return payload


def run_adaptive_hypothesis(
    base_config: SimulationConfig,
    base_seed: int,
    output_dir: Path,
    threshold_grid: Sequence[float],
    scenario_defs: Sequence[Tuple[str, Mapping[str, object]]],
    seeds_per_scenario: int,
) -> Dict[str, object]:
    """Validate H2: adaptive μ+kσ threshold vs fixed context size."""

    results: Dict[str, object] = {}
    summaries_for_comparison: Dict[str, Dict[str, float]] = {}

    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario_name, graph_kwargs in scenario_defs:
        graph = build_synthetic_graph(
            seed=base_seed,
            **graph_kwargs,
        )

        scenario_runs: List[Dict[str, object]] = []
        threshold_runs: List[List[ThresholdEvaluation]] = []

        print(f"\n🧭 Adaptive hypothesis scenario: {scenario_name}")

        for offset in range(seeds_per_scenario):
            rng = np.random.default_rng(base_seed + 101 * offset)
            query = make_query(graph, rng)
            config = dataclasses.replace(base_config, seed=base_seed + offset * 17)
            sim_result = run_simulation(graph, config, query)
            thresholds = evaluate_thresholds(
                sim_result.activation,
                graph.clusters,
                query.anchor_cluster,
                threshold_grid,
            )
            diagnostics = summarize_activation(sim_result.activation)
            print_distribution_report(
                f"{scenario_name} seed={base_seed + offset * 17}",
                diagnostics,
                thresholds,
                sim_result.duration_sec,
            )
            scenario_runs.append(_collect_run_summary(sim_result, thresholds))
            threshold_runs.append(thresholds)

        thresholds_aggregate = _aggregate_threshold_runs(threshold_runs)
        baseline = thresholds_aggregate.get(0.0)
        target = thresholds_aggregate.get(0.5)
        if baseline and target:
            size_ratio = (
                target["context_mean"] / baseline["context_mean"]
                if baseline["context_mean"] else math.nan
            )
            recall_drop = (
                baseline["recall_mean"] - target["recall_mean"]
                if not math.isnan(baseline["recall_mean"]) and not math.isnan(target["recall_mean"])
                else math.nan
            )
        else:
            size_ratio = math.nan
            recall_drop = math.nan

        scenario_payload = {
            "thresholds": {f"{k:.2f}": stats for k, stats in sorted(thresholds_aggregate.items())},
            "runs": scenario_runs,
            "size_ratio_k0_to_k05": size_ratio,
            "recall_drop_k0_to_k05": recall_drop,
        }
        results[scenario_name] = scenario_payload
        summaries_for_comparison[scenario_name] = {
            "baseline_size": baseline["context_mean"] if baseline else math.nan,
            "target_size": target["context_mean"] if target else math.nan,
            "baseline_recall": baseline["recall_mean"] if baseline else math.nan,
            "target_recall": target["recall_mean"] if target else math.nan,
        }

    if len(summaries_for_comparison) >= 2:
        scenario_names = list(summaries_for_comparison)
        base_name = scenario_names[0]
        compare_name = scenario_names[1]
        base_metrics = summaries_for_comparison[base_name]
        compare_metrics = summaries_for_comparison[compare_name]
        if (
            base_metrics["target_size"] is not None
            and compare_metrics["target_size"] is not None
            and base_metrics["target_size"] not in (0.0, math.nan)
        ):
            size_ratio = compare_metrics["target_size"] / base_metrics["target_size"]
        else:
            size_ratio = math.nan
        if (
            compare_metrics["target_recall"] is not None
            and base_metrics["baseline_recall"] is not None
        ):
            recall_delta = compare_metrics["target_recall"] - compare_metrics["baseline_recall"]
        else:
            recall_delta = math.nan
        results["comparison"] = {
            "reference": base_name,
            "candidate": compare_name,
            "context_size_ratio_k0_5": size_ratio,
            "recall_delta_candidate_k0_5_vs_candidate_k0": recall_delta,
        }

    payload = {
        "scenarios": results,
        "threshold_grid": list(threshold_grid),
        "seeds_per_scenario": seeds_per_scenario,
    }
    (output_dir / "adaptive_hypothesis.json").write_text(
        _json_dumps(payload),
        encoding="utf-8",
    )
    return payload


def _json_dumps(payload: Dict[str, object]) -> str:
    import json

    return json.dumps(payload, indent=2)
