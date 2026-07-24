#!/usr/bin/env python3
"""Analyze Phase 4 ablation and efficiency results."""

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def analyze_ablations(ablations_path: Path) -> Dict[str, object]:
    """Analyze ablation results."""
    with ablations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Extract GCR metrics for each ablation
    results = {}
    baseline_metrics = None
    
    for variant, variant_data in data.items():
        retrievers = variant_data["retrievers"]
        gcr_metrics = None
        
        for retriever in retrievers:
            if retriever["name"] == "gcr_optimized":
                gcr_metrics = retriever["metrics"]
                break
        
        if gcr_metrics:
            results[variant] = {
                "recall@20": gcr_metrics["recall@20"],
                "ndcg@20": gcr_metrics["ndcg@20"],
                "coverage_rate": gcr_metrics["coverage_rate"],
                "latency_sec": gcr_metrics["latency_sec"],
                "precision@20": gcr_metrics["precision@20"]
            }
            
            # Use the first variant as baseline (should be the original)
            if baseline_metrics is None:
                baseline_metrics = gcr_metrics
    
    # Calculate relative performance
    if baseline_metrics:
        baseline_recall = baseline_metrics["recall@20"]
        baseline_ndcg = baseline_metrics["ndcg@20"]
        baseline_coverage = baseline_metrics["coverage_rate"]
        
        for variant in results:
            results[variant]["recall_delta"] = results[variant]["recall@20"] - baseline_recall
            results[variant]["ndcg_delta"] = results[variant]["ndcg@20"] - baseline_ndcg
            results[variant]["coverage_delta"] = results[variant]["coverage_rate"] - baseline_coverage
    
    return results


def analyze_efficiency(efficiency_path: Path) -> pd.DataFrame:
    """Analyze efficiency sweep results."""
    with efficiency_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    rows = []
    for entry in data:
        particles = entry["particles"]
        max_steps = entry["max_steps"]
        random_jump = entry["random_jump_prob"]
        gamma = entry["gamma"]
        
        # Extract GCR metrics
        gcr_metrics = None
        for retriever in entry["results"]["retrievers"]:
            if retriever["name"] == "gcr_optimized":
                gcr_metrics = retriever["metrics"]
                break
        
        if gcr_metrics:
            rows.append({
                "particles": particles,
                "max_steps": max_steps,
                "random_jump": random_jump,
                "gamma": gamma,
                "recall@20": gcr_metrics["recall@20"],
                "ndcg@20": gcr_metrics["ndcg@20"],
                "coverage_rate": gcr_metrics["coverage_rate"],
                "latency_sec": gcr_metrics["latency_sec"],
                "precision@20": gcr_metrics["precision@20"]
            })
    
    return pd.DataFrame(rows)


def main():
    ablations_path = Path("phase4/results/ablations/ablations_summary.json")
    efficiency_path = Path("phase4/results/efficiency_summary.json")
    
    print("=== PHASE 4 ANALYSIS ===\n")
    
    # Analyze ablations
    print("1. ABLATION ANALYSIS")
    print("=" * 50)
    ablations = analyze_ablations(ablations_path)
    
    print(f"{'Variant':<15} {'Recall@20':<10} {'NDCG@20':<10} {'Coverage':<10} {'Latency':<10} {'ΔRecall':<10} {'ΔNDCG':<10}")
    print("-" * 90)
    
    for variant, metrics in ablations.items():
        print(f"{variant:<15} {metrics['recall@20']:<10.3f} {metrics['ndcg@20']:<10.3f} {metrics['coverage_rate']:<10.3f} {metrics['latency_sec']:<10.1f} {metrics['recall_delta']:<10.3f} {metrics['ndcg_delta']:<10.3f}")
    
    print("\n2. EFFICIENCY ANALYSIS")
    print("=" * 50)
    
    df = analyze_efficiency(efficiency_path)
    
    # Find best configurations
    best_recall = df.loc[df['recall@20'].idxmax()]
    best_ndcg = df.loc[df['ndcg@20'].idxmax()]
    best_speed = df.loc[df['latency_sec'].idxmin()]
    
    print(f"Best Recall@20: {best_recall['recall@20']:.3f} (N={best_recall['particles']}, steps={best_recall['max_steps']}, jump={best_recall['random_jump']}, γ={best_recall['gamma']})")
    print(f"Best NDCG@20: {best_ndcg['ndcg@20']:.3f} (N={best_ndcg['particles']}, steps={best_ndcg['max_steps']}, jump={best_ndcg['random_jump']}, γ={best_ndcg['gamma']})")
    print(f"Fastest: {best_speed['latency_sec']:.1f}s (N={best_speed['particles']}, steps={best_speed['max_steps']}, jump={best_speed['random_jump']}, γ={best_speed['gamma']})")
    
    # Correlation analysis
    print(f"\n3. CORRELATION ANALYSIS")
    print("=" * 50)
    corr_matrix = df[['particles', 'max_steps', 'random_jump', 'gamma', 'recall@20', 'ndcg@20', 'latency_sec']].corr()
    print("Correlation with Recall@20:")
    print(corr_matrix['recall@20'].sort_values(ascending=False))
    
    print("\nCorrelation with Latency:")
    print(corr_matrix['latency_sec'].sort_values(ascending=True))
    
    # Save detailed results
    output_path = Path("phase4/results/analysis_summary.json")
    analysis_results = {
        "ablations": ablations,
        "efficiency_summary": {
            "best_recall": best_recall.to_dict(),
            "best_ndcg": best_ndcg.to_dict(),
            "best_speed": best_speed.to_dict(),
            "correlations": {
                "recall_correlations": corr_matrix['recall@20'].to_dict(),
                "latency_correlations": corr_matrix['latency_sec'].to_dict()
            }
        }
    }
    
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(analysis_results, f, indent=2, default=str)
    
    print(f"\nDetailed analysis saved to: {output_path}")


if __name__ == "__main__":
    main()
