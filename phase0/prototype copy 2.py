#!/usr/bin/env python3
"""Phase 0 prototype for Galtonian Context Retrieval (GCR).

This script generates a synthetic micro-graph and runs the stochastic
particle-based activation process described in docs/plan.md (Фаза 0).
It renders the evolving activation histogram alongside the graph layout
so the "колоколообразная" форма распределения видна вживую.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection


@dataclasses.dataclass
class Graph:
    positions: np.ndarray  # shape (n_nodes, 2)
    embeddings: np.ndarray  # shape (n_nodes, dim)
    adjacency: List[np.ndarray]  # neighbors indices per node
    weights: List[np.ndarray]  # edge weights aligned with adjacency

    def __post_init__(self) -> None:
        if len(self.adjacency) != len(self.weights):
            raise ValueError("Adjacency and weight lists must match in length.")


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def build_micro_graph(
    n_clusters: int,
    cluster_size: int,
    dim: int,
    k_neighbors: int,
    cluster_spread: float,
    seed: int,
) -> Graph:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 3.0, size=(n_clusters, dim))
    embeddings = []
    positions = []
    for idx in range(n_clusters):
        cluster_points = rng.normal(
            loc=centers[idx], scale=cluster_spread, size=(cluster_size, dim)
        )
        embeddings.append(cluster_points)
        positions.append(cluster_points[:, :2])
    embeddings_arr = np.vstack(embeddings)
    positions_arr = np.vstack(positions)
    embeddings_norm = normalize_rows(embeddings_arr)

    sims = embeddings_norm @ embeddings_norm.T
    np.fill_diagonal(sims, -np.inf)

    adjacency: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    for i in range(sims.shape[0]):
        neighbor_idx = np.argpartition(sims[i], -k_neighbors)[-k_neighbors:]
        neighbor_sims = sims[i, neighbor_idx]
        adjacency.append(neighbor_idx.astype(int))
        weights.append(neighbor_sims.astype(float))

    # Symmetrize the graph to keep visualization cleaner.
    n_nodes = sims.shape[0]
    edge_map = [dict() for _ in range(n_nodes)]
    for src, nbrs in enumerate(adjacency):
        for dst, weight in zip(nbrs, weights[src]):
            edge_map[src][dst] = weight
            edge_map[dst][src] = max(edge_map[dst].get(src, -np.inf), weight)

    adj_list: List[np.ndarray] = []
    weight_list: List[np.ndarray] = []
    for node in range(n_nodes):
        nbr_items = sorted(edge_map[node].items(), key=lambda kv: kv[1], reverse=True)
        if nbr_items:
            nodes, wts = zip(*nbr_items)
            adj_list.append(np.array(nodes, dtype=int))
            weight_list.append(np.array(wts, dtype=float))
        else:
            adj_list.append(np.empty(0, dtype=int))
            weight_list.append(np.empty(0, dtype=float))

    return Graph(
        positions=positions_arr,
        embeddings=embeddings_norm,
        adjacency=adj_list,
        weights=weight_list,
    )


@dataclasses.dataclass
class SimulationParams:
    alpha: float = 0.5
    beta: float = 0.5
    temperature: float = 1.0
    gamma: float = 0.9
    epsilon: float = 1e-3
    n_particles_total: int = 200
    particles_per_frame: int = 5
    seed: int = 42


@dataclasses.dataclass
class SimulationState:
    graph: Graph
    params: SimulationParams
    query: np.ndarray
    activation: np.ndarray
    rng: np.random.Generator
    particles_emitted: int = 0

    def next_particle(self) -> None:
        if self.particles_emitted >= self.params.n_particles_total:
            return

        start_nodes = top_similar_nodes(
            self.graph.embeddings, self.query, top_k=3, rng=self.rng
        )
        current = self.rng.choice(start_nodes)
        energy = 1.0

        self.activation[current] += 1
        while energy > self.params.epsilon:
            neighbors = self.graph.adjacency[current]
            weights = self.graph.weights[current]
            if len(neighbors) == 0:
                break

            logits = (
                self.params.alpha * similarity_to_query(self.graph, neighbors, self.query)
                + self.params.beta * weights
            )
            probs = softmax(logits / max(self.params.temperature, 1e-6))
            current = int(self.rng.choice(neighbors, p=probs))
            self.activation[current] += 1
            energy *= self.params.gamma

        self.particles_emitted += 1


def similarity_to_query(graph: Graph, nodes: Sequence[int], query: np.ndarray) -> np.ndarray:
    node_vecs = graph.embeddings[np.array(nodes)]
    return node_vecs @ query


def top_similar_nodes(
    embeddings: np.ndarray,
    query: np.ndarray,
    top_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    sims = embeddings @ query
    top_idx = np.argpartition(sims, -top_k)[-top_k:]
    if len(top_idx) > 1:
        rng.shuffle(top_idx)
    return top_idx


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    exp_z = np.exp(z)
    exp_sum = np.sum(exp_z)
    if exp_sum == 0.0:
        return np.ones_like(x) / len(x)
    return exp_z / exp_sum


def make_query(graph: Graph, rng: np.random.Generator) -> np.ndarray:
    anchor = rng.integers(0, len(graph.embeddings))
    noise = rng.normal(0.0, 0.05, size=graph.embeddings.shape[1])
    query_vec = normalize_rows(
        graph.embeddings[anchor][None, :] + noise[None, :]
    )[0]
    return query_vec


def create_animation(state: SimulationState) -> animation.FuncAnimation:
    plt.style.use("dark_background")
    fig, (ax_graph, ax_hist) = plt.subplots(1, 2, figsize=(12, 6))
    scatter = ax_graph.scatter(
        state.graph.positions[:, 0],
        state.graph.positions[:, 1],
        c=state.activation,
        cmap="viridis",
        s=80,
        edgecolors="white",
    )
    ax_graph.set_title("GCR activation on micro-graph")
    ax_graph.set_axis_off()

    segments = []
    for node, neighbors in enumerate(state.graph.adjacency):
        for dst in neighbors:
            if dst > node:
                segments.append(
                    [
                        state.graph.positions[node],
                        state.graph.positions[dst],
                    ]
                )
    edge_collection = LineCollection(
        segments, colors="gray", linewidths=0.5, alpha=0.4
    )
    ax_graph.add_collection(edge_collection)

    hist_bar = ax_hist.bar(
        np.arange(len(state.activation)),
        state.activation,
        color="skyblue",
        edgecolor="white",
    )
    ax_hist.set_title("Activation histogram (log scale)")
    ax_hist.set_xlabel("Node index")
    ax_hist.set_ylabel("Activation count")
    ax_hist.set_yscale("symlog")
    ax_hist.margins(x=0)

    info_text = ax_hist.text(
        0.02,
        0.95,
        "",
        transform=ax_hist.transAxes,
        fontsize=10,
        va="top",
        ha="left",
    )

    bars = hist_bar.patches

    def update(_frame: int) -> Tuple:
        for _ in range(state.params.particles_per_frame):
            state.next_particle()

        scatter.set_array(state.activation)
        for rect, height in zip(bars, state.activation):
            rect.set_height(max(height, 1e-3))

        mu = np.mean(state.activation)
        sigma = np.std(state.activation)
        info_text.set_text(
            "\n".join(
                [
                    f"Particles: {state.particles_emitted}/{state.params.n_particles_total}",
                    f"μ={mu:.2f}",
                    f"σ={sigma:.2f}",
                ]
            )
        )

        return (scatter, info_text, *bars)

    return animation.FuncAnimation(
        fig,
        update,
        frames=math.ceil(
            state.params.n_particles_total / state.params.particles_per_frame
        ),
        interval=400,
        repeat=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 GCR prototype")
    parser.add_argument("--clusters", type=int, default=3, help="Number of clusters.")
    parser.add_argument(
        "--cluster-size", type=int, default=30, help="Nodes per cluster."
    )
    parser.add_argument("--dim", type=int, default=8, help="Embedding dimensionality.")
    parser.add_argument("--k", type=int, default=8, help="k in k-NN graph.")
    parser.add_argument(
        "--spread",
        type=float,
        default=0.4,
        help="Cluster standard deviation for synthetic points.",
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=200,
        help="Total number of particles to emit.",
    )
    parser.add_argument(
        "--per-frame",
        type=int,
        default=5,
        help="Particles emitted per animation frame.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    return parser.parse_args()


def print_analysis(activation: np.ndarray, params: SimulationParams) -> None:
    """Print detailed analysis of activation distribution."""
    print("\n" + "="*60)
    print("GCR PHASE 0 ANALYSIS")
    print("="*60)
    
    # Basic statistics
    mu = np.mean(activation)
    sigma = np.std(activation)
    median = np.median(activation)
    max_activation = np.max(activation)
    min_activation = np.min(activation)
    zero_nodes = np.sum(activation == 0)
    total_nodes = len(activation)
    
    print(f"Total particles emitted: {params.n_particles_total}")
    print(f"Total nodes: {total_nodes}")
    print(f"Nodes with zero activation: {zero_nodes} ({100*zero_nodes/total_nodes:.1f}%)")
    print(f"Nodes with non-zero activation: {total_nodes - zero_nodes}")
    print()
    
    print("ACTIVATION STATISTICS:")
    print(f"  Mean (μ): {mu:.2f}")
    print(f"  Std Dev (σ): {sigma:.2f}")
    print(f"  Median: {median:.2f}")
    print(f"  Min: {min_activation:.0f}")
    print(f"  Max: {max_activation:.0f}")
    print(f"  Coefficient of Variation (σ/μ): {sigma/mu:.3f}")
    print()
    
    # Distribution shape analysis
    from scipy import stats
    try:
        # Shapiro-Wilk test for normality
        non_zero_activations = activation[activation > 0]
        if len(non_zero_activations) > 3:
            shapiro_stat, shapiro_p = stats.shapiro(non_zero_activations)
            print(f"NORMALITY TEST (Shapiro-Wilk):")
            print(f"  Statistic: {shapiro_stat:.4f}")
            print(f"  p-value: {shapiro_p:.4f}")
            print(f"  Normal distribution: {'YES' if shapiro_p > 0.05 else 'NO'}")
        else:
            print("NORMALITY TEST: Not enough non-zero activations")
    except ImportError:
        print("NORMALITY TEST: scipy not available")
    except Exception as e:
        print(f"NORMALITY TEST: Error - {e}")
    
    print()
    
    # Bell curve criteria
    print("BELL CURVE ANALYSIS:")
    if sigma > 0:
        # Check if distribution is roughly bell-shaped
        # Look for nodes within 1σ, 2σ, 3σ of mean
        within_1sigma = np.sum(np.abs(activation - mu) <= sigma)
        within_2sigma = np.sum(np.abs(activation - mu) <= 2*sigma)
        within_3sigma = np.sum(np.abs(activation - mu) <= 3*sigma)
        
        print(f"  Nodes within 1σ of mean: {within_1sigma}/{total_nodes} ({100*within_1sigma/total_nodes:.1f}%)")
        print(f"  Nodes within 2σ of mean: {within_2sigma}/{total_nodes} ({100*within_2sigma/total_nodes:.1f}%)")
        print(f"  Nodes within 3σ of mean: {within_3sigma}/{total_nodes} ({100*within_3sigma/total_nodes:.1f}%)")
        
        # Expected for normal distribution: ~68%, ~95%, ~99.7%
        expected_1sigma = 0.68 * total_nodes
        expected_2sigma = 0.95 * total_nodes
        expected_3sigma = 0.997 * total_nodes
        
        print(f"  Expected for normal: ~{expected_1sigma:.0f}, ~{expected_2sigma:.0f}, ~{expected_3sigma:.0f}")
        
        bell_score = (within_1sigma / expected_1sigma + within_2sigma / expected_2sigma) / 2
        print(f"  Bell curve score: {bell_score:.3f} (1.0 = perfect bell)")
    else:
        print("  Cannot analyze - zero standard deviation")
    
    print()
    
    # Top activated nodes
    top_indices = np.argsort(activation)[-10:][::-1]
    print("TOP 10 ACTIVATED NODES:")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1:2d}. Node {idx:2d}: {activation[idx]:.0f} activations")
    
    print()
    
    # Phase 0 success criteria
    print("PHASE 0 SUCCESS CRITERIA:")
    print("✓ Visual bell shape: Check histogram")
    print("✓ Q-Q plot linear: Check if points follow diagonal")
    print("✓ Shapiro-Wilk p > 0.05: See normality test above")
    print("✓ Tails reach neighboring clusters: Check graph visualization")
    
    print("\n" + "="*60)


def main() -> None:
    args = parse_args()
    graph = build_micro_graph(
        n_clusters=args.clusters,
        cluster_size=args.cluster_size,
        dim=args.dim,
        k_neighbors=args.k,
        cluster_spread=args.spread,
        seed=args.seed,
    )
    params = SimulationParams(
        n_particles_total=args.particles,
        particles_per_frame=args.per_frame,
        seed=args.seed,
    )
    rng = np.random.default_rng(params.seed)
    query = make_query(graph, rng)
    activation = np.zeros(len(graph.embeddings), dtype=float)
    state = SimulationState(
        graph=graph,
        params=params,
        query=query,
        activation=activation,
        rng=rng,
    )

    print("Starting GCR simulation...")
    print(f"Graph: {len(graph.embeddings)} nodes, {args.clusters} clusters")
    print(f"Parameters: α={params.alpha}, β={params.beta}, T={params.temperature}, γ={params.gamma}")
    print(f"Particles: {params.n_particles_total} total, {params.particles_per_frame} per frame")
    
    anim = create_animation(state)
    
    # Run simulation to completion
    print("\nRunning simulation...")
    while state.particles_emitted < state.params.n_particles_total:
        state.next_particle()
        if state.particles_emitted % 50 == 0:
            print(f"  Progress: {state.particles_emitted}/{state.params.n_particles_total} particles")
    
    print("Simulation complete!")
    
    # Print detailed analysis
    print_analysis(state.activation, params)
    
    try:
        plt.show()
    finally:
        anim.event_source.stop()


if __name__ == "__main__":
    main()
