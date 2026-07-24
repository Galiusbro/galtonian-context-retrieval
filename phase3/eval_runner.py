from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

try:
    import yaml  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    raise RuntimeError("PyYAML is required for phase3 eval runner. Install with `pip install pyyaml`.") from exc

import numpy as np

from gcr.simulation import SimulationConfig

from . import data
from .graph_loader import load_graph_from_npz
from .metrics import evaluate_retrieval, metrics_to_dict
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    GCRRetriever,
    HybridRetriever,
    RandomRetriever,
    Retriever,
)


def build_retriever(entry: Dict[str, object], corpus: data.Corpus) -> Retriever:
    retr_type = entry["type"]
    name = entry.get("name", retr_type)
    params = entry.get("params", {}) or {}

    if retr_type == "random":
        retriever = RandomRetriever(seed=int(params.get("seed", 0)))
    elif retr_type == "bm25":
        retriever = BM25Retriever(
            k1=float(params.get("k1", 1.2)),
            b=float(params.get("b", 0.75)),
        )
    elif retr_type == "dense":
        if "graph_path" in params:
            # Reuse the GCR graph artifact: node embeddings + node->doc mapping.
            artifacts = load_graph_from_npz(
                graph_path=Path(params["graph_path"]),
                mapping_path=Path(params["mapping_path"]),
            )
            doc_embeddings = artifacts.graph.embeddings
            doc_ids = [artifacts.node_to_doc[i] for i in range(len(artifacts.node_to_doc))]
        else:
            doc_embeddings = np.load(Path(params["doc_embeddings"]))
            with Path(params["doc_ids"]).open("r", encoding="utf-8") as fp:
                doc_ids = [line.strip() for line in fp]

        if "query_encoder_module" in params:
            raise NotImplementedError(
                "Dynamic import of query encoder is not implemented. Provide query embeddings in dataset."
            )

        retriever = DenseRetriever(
            doc_embeddings=doc_embeddings,
            doc_ids=doc_ids,
            query_encoder=lambda x: (_ for _ in ()).throw(
                RuntimeError("query_encoder not provided; dataset must contain query embeddings.")
            ),
        )
    elif retr_type == "gcr":
        artifacts = load_graph_from_npz(
            graph_path=Path(params["graph_path"]),
            mapping_path=Path(params["mapping_path"]),
        )
        config = SimulationConfig(
            n_particles=int(params.get("particles", 500)),
            max_steps=int(params.get("max_steps", 128)),
            alpha=float(params.get("alpha", 0.3)),
            beta=float(params.get("beta", 0.5)),
            temperature=float(params.get("temperature", 1.1)),
            gamma=float(params.get("gamma", 0.95)),
            epsilon=float(params.get("epsilon", 1e-3)),
            start_top_k=int(params.get("start_top_k", 5)),
            random_jump_prob=float(params.get("random_jump_prob", 0.05)),
            seed=int(params.get("seed", 7)),
        )
        retriever = GCRRetriever(
            graph=artifacts.graph,
            node_to_doc=artifacts.node_to_doc,
            simulation_config=config,
            threshold_k=float(params.get("threshold_k", 0.5)),
            min_contexts=int(params.get("min_contexts", 5)),
            max_nodes=int(params["max_nodes"]) if params.get("max_nodes") is not None else None,
        )
    elif retr_type == "hybrid":
        components = [
            build_retriever(component, corpus) for component in params.get("components", [])
        ]
        weights = params.get("weights")
        retriever = HybridRetriever(
            retrievers=components,
            weights=weights,
        )
    else:
        raise ValueError(f"Unknown retriever type: {retr_type}")

    retriever.name = name  # type: ignore[attr-defined]
    retriever.prepare(corpus)
    return retriever


def _evaluate_once(
    retriever: Retriever,
    dataset,
    batch_size: int,
    top_k: int,
    ks: List[int],
):
    start_time = time.perf_counter()
    all_results: List[List] = []
    for batch in dataset.batches(batch_size):
        contexts = retriever.retrieve(batch, top_k=top_k)
        all_results.extend(contexts)
    elapsed = time.perf_counter() - start_time

    metrics_dict = metrics_to_dict(evaluate_retrieval(dataset.examples, all_results, ks))
    metrics_dict["latency_sec"] = elapsed
    return metrics_dict, all_results


def _aggregate_seed_metrics(per_seed: List[Dict[str, float]]):
    keys = per_seed[0].keys()
    mean = {k: float(np.mean([m[k] for m in per_seed])) for k in keys}
    std = {k: float(np.std([m[k] for m in per_seed])) for k in keys}
    return mean, std


def run_evaluation(config_path: Path) -> Dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dataset_cfg = config["dataset"]
    dataset_path = Path(dataset_cfg["path"])
    dataset = data.load_dataset_from_jsonl(dataset_path)
    batch_size = int(dataset_cfg.get("batch_size", 16))
    top_k = int(dataset_cfg.get("top_k", 20))

    metrics_cfg = config.get("metrics", {})
    ks = metrics_cfg.get("ks", [5, 10, 20])

    output_dir = Path(config.get("output_dir", "phase3/results/run"))
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "dataset": dataset_cfg,
        "retrievers": [],
    }

    for entry in config["retrievers"]:
        params = entry.get("params", {}) or {}
        seeds = params.get("seeds")

        if seeds and entry["type"] == "gcr":
            # Multi-seed evaluation: rebuild the retriever per seed and
            # report mean ± std instead of a single-run point estimate.
            per_seed_metrics: List[Dict[str, float]] = []
            all_results: List[List] = []
            for seed_idx, seed in enumerate(seeds):
                seed_entry = dict(entry)
                seed_entry["params"] = {**params, "seed": int(seed)}
                seed_entry["params"].pop("seeds", None)
                retriever = build_retriever(seed_entry, dataset.corpus)
                metrics_dict, seed_results = _evaluate_once(
                    retriever, dataset, batch_size, top_k, ks
                )
                per_seed_metrics.append(metrics_dict)
                if seed_idx == 0:
                    all_results = seed_results

            mean_metrics, std_metrics = _aggregate_seed_metrics(per_seed_metrics)
            retr_summary = {
                "name": entry.get("name", entry["type"]),
                "metrics": mean_metrics,
                "metrics_std": std_metrics,
                "seeds": [int(s) for s in seeds],
                "per_seed": per_seed_metrics,
            }
        else:
            retriever = build_retriever(entry, dataset.corpus)
            metrics_dict, all_results = _evaluate_once(
                retriever, dataset, batch_size, top_k, ks
            )
            retr_summary = {
                "name": getattr(retriever, "name", retriever.__class__.__name__),
                "metrics": metrics_dict,
            }

        summary["retrievers"].append(retr_summary)

        retrieval_output = []
        for example, contexts in zip(dataset.examples, all_results):
            retrieval_output.append(
                {
                    "example_id": example.example_id,
                    "retrieved": [
                        {
                            "doc_id": ctx.doc_id,
                            "score": ctx.score,
                            "metadata": ctx.metadata,
                        }
                        for ctx in contexts
                    ],
                }
            )

        result_path = output_dir / f"{retr_summary['name']}_retrieval.json"
        result_path.write_text(json.dumps(retrieval_output, indent=2), encoding="utf-8")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 evaluation runner")
    parser.add_argument("config", type=Path, help="Path to YAML config.")
    args = parser.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
