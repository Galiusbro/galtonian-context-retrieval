"""Does energy decay (gamma) ever bind?

With epsilon=1e-3, energy crosses the death threshold after
~135 steps at gamma=0.95 and ~342 at gamma=0.98. Every benchmark
run uses max_steps <= 96, so gamma never binds there. This script
runs the one regime where it does (max_steps=200) and records the
effect on quality and latency.

Run from repo root: python -m phase4.gamma_check
"""
from __future__ import annotations

import json
from pathlib import Path

from phase3 import data
from phase3.eval_runner import build_retriever, _evaluate_once

CONFIG = dict(
    graph_path="graphs/hotpotqa_graph_sample.npz",
    mapping_path="graphs/hotpotqa_graph_mapping.json",
    particles=100, max_steps=160, alpha=0.2, beta=0.8,
    temperature=1.5, threshold_k=0.3, random_jump_prob=0.05, min_contexts=5,
)
SEEDS = [7]


def main() -> None:
    dataset = data.load_dataset_from_jsonl(Path("phase3/data/hotpotqa_sample_with_embeddings.jsonl"))
    out = {}
    for gamma in (0.95, 1.0):
        per_seed = []
        for seed in SEEDS:
            entry = {"type": "gcr", "name": f"gcr_g{gamma}", "params": {**CONFIG, "gamma": gamma, "seed": seed}}
            retriever = build_retriever(entry, dataset.corpus)
            metrics, _ = _evaluate_once(retriever, dataset, batch_size=8, top_k=20, ks=[5, 10, 20])
            per_seed.append(metrics)
        out[str(gamma)] = {
            "recall@20_mean": sum(m["recall@20"] for m in per_seed) / len(per_seed),
            "ndcg@10_mean": sum(m["ndcg@10"] for m in per_seed) / len(per_seed),
            "latency_mean": sum(m["latency_sec"] for m in per_seed) / len(per_seed),
            "per_seed": per_seed,
        }
    Path("phase4/results").mkdir(parents=True, exist_ok=True)
    Path("phase4/results/gamma_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
