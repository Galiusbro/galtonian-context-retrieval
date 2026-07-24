from __future__ import annotations

import dataclasses
import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

NormalDist = statistics.NormalDist


@dataclasses.dataclass
class ThresholdEvaluation:
    k: float
    threshold: float
    context_size: int
    recall: Optional[float]
    precision: Optional[float]


@dataclasses.dataclass
class DistributionDiagnostics:
    mean: float
    std: float
    median: float
    zero_fraction: float
    ks_distance: Optional[float]
    shapiro_p_value: Optional[float]
    qq_r2: Optional[float]
    bell_score: Optional[float]
    within_sigma: Dict[str, float]
    skewness: Optional[float]
    kurtosis: Optional[float]


def _compute_empirical_stats(data: np.ndarray) -> tuple[float, float, float]:
    return float(np.mean(data)), float(np.std(data)), float(np.median(data))


def _compute_shape_stats(data: np.ndarray) -> tuple[Optional[float], Optional[float]]:
    if data.size == 0:
        return None, None
    mean = float(np.mean(data))
    std = float(np.std(data))
    if std == 0.0:
        return None, None
    normalized = (data - mean) / std
    skewness = float(np.mean(normalized ** 3))
    kurtosis = float(np.mean(normalized ** 4) - 3.0)
    return skewness, kurtosis


def _compute_ks_distance(normalized_data: np.ndarray) -> float:
    sorted_vals = np.sort(normalized_data)
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    nd = NormalDist(mu=0.0, sigma=1.0)
    cdfs = np.array([nd.cdf(x) for x in sorted_vals])
    empirical = np.arange(1, n + 1) / n
    return float(np.max(np.abs(cdfs - empirical)))


def _compute_qq_r2(normalized_data: np.ndarray) -> float:
    nd = NormalDist()
    n = len(normalized_data)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theoretical = np.array([nd.inv_cdf(p) for p in probs])
    observed = np.sort(normalized_data)

    slope, intercept = np.polyfit(theoretical, observed, 1)
    fitted = slope * theoretical + intercept

    ss_res = np.sum((observed - fitted) ** 2)
    ss_tot = np.sum((observed - observed.mean()) ** 2)
    if ss_tot == 0.0:
        return 1.0
    return float(1.0 - ss_res / ss_tot)


def _bell_curve_metrics(activation: np.ndarray) -> tuple[Optional[float], Dict[str, float]]:
    activated = activation[activation > 0]
    if len(activated) == 0:
        return None, {"within_1sigma": 0.0, "within_2sigma": 0.0, "within_3sigma": 0.0}
    mu = float(np.mean(activated))
    sigma = float(np.std(activated))
    if sigma == 0.0:
        return None, {
            "within_1sigma": 100.0,
            "within_2sigma": 100.0,
            "within_3sigma": 100.0,
        }

    deviations = np.abs(activated - mu)
    within = {
        "within_1sigma": float(np.mean(deviations <= sigma) * 100.0),
        "within_2sigma": float(np.mean(deviations <= 2 * sigma) * 100.0),
        "within_3sigma": float(np.mean(deviations <= 3 * sigma) * 100.0),
    }

    expected = np.array([68.0, 95.0])
    observed = np.array([within["within_1sigma"], within["within_2sigma"]])
    bell_score = float(np.mean(observed / expected))
    return bell_score, within


def _shapiro_p_value(data: np.ndarray) -> Optional[float]:
    try:
        from scipy import stats  # type: ignore
    except Exception:
        return None

    if len(data) < 3:
        return None
    try:
        _, p_value = stats.shapiro(data.astype(float))
        return float(p_value)
    except Exception:
        return None


def summarize_activation(activation: np.ndarray) -> DistributionDiagnostics:
    mean, std, median = _compute_empirical_stats(activation)
    zero_fraction = float(np.mean(activation == 0.0))

    non_zero = activation[activation > 0]
    if len(non_zero) < 5:
        return DistributionDiagnostics(
            mean=mean,
            std=std,
            median=median,
            zero_fraction=zero_fraction,
            ks_distance=None,
            shapiro_p_value=None,
            qq_r2=None,
            bell_score=None,
            within_sigma={"within_1sigma": 0.0, "within_2sigma": 0.0, "within_3sigma": 0.0},
            skewness=None,
            kurtosis=None,
        )

    normalized = (non_zero - non_zero.mean()) / (non_zero.std() or 1.0)
    ks_distance = _compute_ks_distance(normalized)
    qq_r2 = _compute_qq_r2(normalized)
    shapiro = _shapiro_p_value(non_zero)
    bell_score, within = _bell_curve_metrics(activation)
    skewness, kurtosis = _compute_shape_stats(non_zero)

    return DistributionDiagnostics(
        mean=mean,
        std=std,
        median=median,
        zero_fraction=zero_fraction,
        ks_distance=ks_distance,
        shapiro_p_value=shapiro,
        qq_r2=qq_r2,
        bell_score=bell_score,
        within_sigma=within,
        skewness=skewness,
        kurtosis=kurtosis,
    )


def evaluate_thresholds(
    activation: np.ndarray,
    clusters: np.ndarray,
    anchor_cluster: int,
    k_values: Sequence[float],
) -> List[ThresholdEvaluation]:
    mu = float(np.mean(activation))
    sigma = float(np.std(activation))
    relevant_mask = clusters == anchor_cluster
    relevant_total = int(np.sum(relevant_mask))
    results: List[ThresholdEvaluation] = []

    for k in k_values:
        threshold = mu + k * sigma
        selected_indices = np.where(activation >= threshold)[0]
        context_size = len(selected_indices)

        if context_size == 0 or relevant_total == 0:
            results.append(
                ThresholdEvaluation(
                    k=float(k),
                    threshold=threshold,
                    context_size=context_size,
                    recall=None,
                    precision=None,
                )
            )
            continue

        true_positive = int(np.sum(relevant_mask[selected_indices]))
        recall = true_positive / relevant_total
        precision = true_positive / context_size if context_size else None

        results.append(
            ThresholdEvaluation(
                k=float(k),
                threshold=threshold,
                context_size=context_size,
                recall=recall,
                precision=precision,
            )
        )

    return results


def save_qq_plot(
    activation: np.ndarray,
    output_path: Path,
    title: str,
) -> Optional[str]:
    non_zero = activation[activation > 0]
    if len(non_zero) < 5:
        return None

    normalized = (non_zero - non_zero.mean()) / (non_zero.std() or 1.0)
    nd = NormalDist()
    n = len(normalized)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theoretical = np.array([nd.inv_cdf(p) for p in probs])
    observed = np.sort(normalized)

    slope, intercept = np.polyfit(theoretical, observed, 1)
    fitted = slope * theoretical + intercept

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(theoretical, observed, s=12, c="#6aaedf", label="Observed quantiles")
    ax.plot(theoretical, fitted, color="#f1793f", label="Linear fit")

    ax.set_title(title)
    ax.set_xlabel("Theoretical quantiles (N(0,1))")
    ax.set_ylabel("Observed quantiles (normalized activation)")
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return str(output_path)


def activation_summary_dict(
    diagnostics: DistributionDiagnostics,
    thresholds: List[ThresholdEvaluation],
    duration_sec: float,
) -> Dict[str, object]:
    return {
        "mean": diagnostics.mean,
        "std": diagnostics.std,
        "median": diagnostics.median,
        "zero_fraction": diagnostics.zero_fraction,
        "ks_distance": diagnostics.ks_distance,
        "shapiro_p_value": diagnostics.shapiro_p_value,
        "qq_r2": diagnostics.qq_r2,
        "bell_score": diagnostics.bell_score,
        "within_sigma": diagnostics.within_sigma,
        "skewness": diagnostics.skewness,
        "kurtosis": diagnostics.kurtosis,
        "thresholds": [
            {
                "k": t.k,
                "threshold": t.threshold,
                "context_size": t.context_size,
                "recall": t.recall,
                "precision": t.precision,
            }
            for t in thresholds
        ],
        "simulation_time_sec": duration_sec,
    }


def dump_json(path: Path, payload: Dict[str, object] | List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def print_distribution_report(
    name: str,
    diagnostics: DistributionDiagnostics,
    thresholds: List[ThresholdEvaluation],
    duration_sec: float,
) -> None:
    print(f"\n===== {name} =====")
    print(
        f"μ={diagnostics.mean:.3f}, σ={diagnostics.std:.3f}, median={diagnostics.median:.3f}, "
        f"zero_fraction={diagnostics.zero_fraction:.2%}"
    )
    if diagnostics.ks_distance is not None:
        print(f"KS distance to normal: {diagnostics.ks_distance:.4f}")
    if diagnostics.qq_r2 is not None:
        print(f"Q-Q R²: {diagnostics.qq_r2:.4f}")
    if diagnostics.shapiro_p_value is not None:
        indicator = "✓" if diagnostics.shapiro_p_value > 0.05 else "✗"
        print(f"Shapiro–Wilk p-value: {diagnostics.shapiro_p_value:.4f} {indicator}")
    if diagnostics.skewness is not None and diagnostics.kurtosis is not None:
        print(f"Skewness={diagnostics.skewness:.4f}, Kurtosis={diagnostics.kurtosis:.4f}")
    if diagnostics.bell_score is not None:
        print(
            "Bell score≈{:.3f} (σ-coverage: 1σ={:.1f}%, 2σ={:.1f}%, 3σ={:.1f}%)".format(
                diagnostics.bell_score,
                diagnostics.within_sigma["within_1sigma"],
                diagnostics.within_sigma["within_2sigma"],
                diagnostics.within_sigma["within_3sigma"],
            )
        )
    print(f"Simulation runtime: {duration_sec:.2f}s")
    for t in thresholds:
        print(
            f"  k={t.k:+.2f}: size={t.context_size:4d}, threshold={t.threshold:8.2f}, "
            f"recall={t.recall if t.recall is not None else '—':>4}, "
            f"precision={t.precision if t.precision is not None else '—':>4}"
        )
