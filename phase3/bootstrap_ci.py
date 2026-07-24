"""Bootstrap confidence intervals over per-query retrieval metrics.

With only 50 evaluation queries, point differences between retrievers can
easily be noise. This script recomputes per-query metrics from the
``*_retrieval.json`` dumps and reports percentile-bootstrap 95% CIs.

Run from repo root:
    python -m phase3.bootstrap_ci phase3/results/hotpotqa_benchmark \
        --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import data


def _per_query_metrics(example, retrieved_ids: List[str], k: int) -> Dict[str, float]:
    positives = set(example.positive_doc_ids)
    top = retrieved_ids[:k]
    hits = [1.0 if doc_id in positives else 0.0 for doc_id in top]
    recall = sum(1 for d in set(top) if d in positives) / max(len(positives), 1)
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(hits))
    ideal = min(k, len(positives))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"recall": recall, "ndcg": ndcg}


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = rng.choice(values, size=(n_boot, n), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap CIs for phase3 retrieval runs")
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=20, help="Cutoff for recall (ndcg uses 10)")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    dataset = data.load_dataset_from_jsonl(args.dataset)
    examples = {ex.example_id: ex for ex in dataset.examples}

    report = {}
    for dump in sorted(args.results_dir.glob("*_retrieval.json")):
        name = dump.name.replace("_retrieval.json", "")
        rows = json.loads(dump.read_text(encoding="utf-8"))
        recalls, ndcgs = [], []
        for row in rows:
            ex = examples.get(row["example_id"])
            if ex is None:
                continue
            ids = [r["doc_id"] for r in row["retrieved"]]
            recalls.append(_per_query_metrics(ex, ids, args.k)["recall"])
            ndcgs.append(_per_query_metrics(ex, ids, 10)["ndcg"])

        r_mean, r_lo, r_hi = bootstrap_ci(np.array(recalls), args.n_boot)
        n_mean, n_lo, n_hi = bootstrap_ci(np.array(ndcgs), args.n_boot)
        report[name] = {
            f"recall@{args.k}": {"mean": r_mean, "ci95": [r_lo, r_hi]},
            "ndcg@10": {"mean": n_mean, "ci95": [n_lo, n_hi]},
            "n_queries": len(recalls),
        }
        print(
            f"{name:22} recall@{args.k} {r_mean:.3f} [{r_lo:.3f}, {r_hi:.3f}]   "
            f"ndcg@10 {n_mean:.3f} [{n_lo:.3f}, {n_hi:.3f}]"
        )

    out_path = args.results_dir / "bootstrap_ci.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
