#!/usr/bin/env python3
"""Visualize GCR activation landscape for a single query.

Example:
    python phase5/visualize_activation.py \
        --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl \
        --example-id 5a7a06935542990198eaf050 \
        --graph graphs/hotpot_graph.npz \
        --mapping graphs/hotpot_mapping.json \
        --output phase5/figures/hotpot_example.png \
        --particles 100 --max-steps 32 --gamma 0.95 --random-jump 0.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

from gcr.query import Query
from gcr.simulation import SimulationConfig, run_simulation
from phase3 import data
from phase3.graph_loader import load_graph_from_npz


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0.0:
        return vec
    return vec / norm


def select_example(dataset: data.EvaluationDataset, example_id: Optional[str]) -> data.EvaluationExample:
    if example_id is None:
        return dataset.examples[0]
    for example in dataset.examples:
        if example.example_id == example_id:
            return example
    raise ValueError(f"Example id '{example_id}' not found in dataset.")


def plot_activation(
    positions: np.ndarray,
    activation: np.ndarray,
    output_path: Path,
    mu: float,
    sigma: float,
    example_id: str,
) -> None:
    non_zero = activation[activation > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(non_zero, bins=40, color="#3c78d8", alpha=0.85)
    axes[0].set_title("Activation histogram (non-zero nodes)")
    axes[0].set_xlabel("Activation")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(mu, color="red", linestyle="--", label=f"μ={mu:.2f}")
    axes[0].axvline(mu + sigma, color="orange", linestyle=":", label=f"μ+σ={mu+sigma:.2f}")
    axes[0].legend()

    scatter = axes[1].scatter(
        positions[:, 0],
        positions[:, 1],
        c=activation,
        cmap="viridis",
        s=30,
        alpha=0.9,
    )
    axes[1].set_title("Activation scatter")
    axes[1].set_axis_off()
    fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04, label="Activation")

    fig.suptitle(f"GCR activation landscape — example {example_id}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Phase5] Activation plot saved → {output_path}")


def print_top_nodes(
    activation: np.ndarray,
    node_to_doc: dict,
    corpus: data.Corpus,
    positives: set,
    mu: float,
    sigma: float,
    top_k: int,
) -> None:
    sorted_indices = np.argsort(activation)[::-1][:top_k]
    print("\nTop nodes by activation:")
    for rank, idx in enumerate(sorted_indices, start=1):
        score = activation[idx]
        doc_id = node_to_doc.get(int(idx))
        if doc_id is None:
            continue
        doc = corpus.get(doc_id)
        snippet = (doc.text[:200] + "...") if doc and len(doc.text) > 200 else (doc.text if doc else "")
        marker = "✓" if doc_id in positives else " "
        status = ">" if score >= mu + sigma else " "
        print(f"{rank:2d}. [{marker}]{doc_id} (score={score:.1f}, above μ+σ? {status})")
        if snippet:
            print(f"    {snippet}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GCR activation landscape for one example.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to Phase 3 dataset JSONL.")
    parser.add_argument("--example-id", type=str, help="Example id to visualize (default: first).")
    parser.add_argument("--graph", type=Path, required=True, help="Path to GCR graph NPZ.")
    parser.add_argument("--mapping", type=Path, required=True, help="Path to node→doc mapping JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path.")
    parser.add_argument("--particles", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--random-jump", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument("--top-nodes", type=int, default=10)
    args = parser.parse_args()

    dataset = data.load_dataset_from_jsonl(args.dataset)
    example = select_example(dataset, args.example_id)
    if example.query_embedding is None:
        raise ValueError("Dataset example lacks 'query_embedding'; please precompute embeddings before visualization.")

    artifacts = load_graph_from_npz(args.graph, args.mapping)

    query_vec = normalize(np.asarray(example.query_embedding, dtype=np.float32))
    anchor = int(np.argmax(artifacts.graph.embeddings @ query_vec))
    query = Query(vector=query_vec, anchor_node=anchor, anchor_cluster=int(artifacts.graph.clusters[anchor]))

    config = SimulationConfig(
        n_particles=args.particles,
        max_steps=args.max_steps,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
        gamma=args.gamma,
        random_jump_prob=args.random_jump,
        start_top_k=5,
        seed=42,
    )

    print(f"[Phase5] Running simulation for example {example.example_id}")
    sim_result = run_simulation(artifacts.graph, config, query)
    activation = sim_result.activation
    mu = float(np.mean(activation))
    sigma = float(np.std(activation))

    plot_activation(
        positions=artifacts.graph.positions,
        activation=activation,
        output_path=args.output,
        mu=mu,
        sigma=sigma,
        example_id=example.example_id,
    )
    print_top_nodes(
        activation,
        artifacts.node_to_doc,
        dataset.corpus,
        positives=set(example.positive_doc_ids),
        mu=mu,
        sigma=sigma,
        top_k=args.top_nodes,
    )


if __name__ == "__main__":
    main()
