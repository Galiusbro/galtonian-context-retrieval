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


def run_evaluation(config_path: Path) -> Dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dataset_cfg = config["dataset"]
    dataset_path = Path(dataset_cfg["path"])
    dataset = data.load_dataset_from_jsonl(dataset_path)
    batch_size = int(dataset_cfg.get("batch_size", 16))
    top_k = int(dataset_cfg.get("top_k", 20))

    metrics_cfg = config.get("metrics", {})
    ks = metrics_cfg.get("ks", [5, 10, 20])

    retrievers_cfg = config["retrievers"]
    retrievers: List[Retriever] = [
        build_retriever(entry, dataset.corpus) for entry in retrievers_cfg
    ]

    output_dir = Path(config.get("output_dir", "phase3/results/run"))
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "dataset": dataset_cfg,
        "retrievers": [],
    }

    for retriever in retrievers:
        start_time = time.perf_counter()
        all_results: List[List] = []
        for batch in dataset.batches(batch_size):
            contexts = retriever.retrieve(batch, top_k=top_k)
            all_results.extend(contexts)
        elapsed = time.perf_counter() - start_time

        metrics = evaluate_retrieval(dataset.examples, all_results, ks)
        metrics_dict = metrics_to_dict(metrics)
        metrics_dict["latency_sec"] = elapsed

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
