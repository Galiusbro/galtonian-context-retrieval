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
    alpha: float = 0.3  # Меньше веса на query - больше исследования
    beta: float = 0.7  # Больше веса на структуру графа
    temperature: float = 1.5  # Больше случайности в переходах
    gamma: float = 0.95  # Медленнее затухание энергии
    epsilon: float = 0.01  # Больше шагов для частиц
    n_particles_total: int = 500  # Больше частиц для лучшего покрытия
    particles_per_frame: int = 10  # Больше частиц за кадр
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
            self.graph.embeddings, self.query, top_k=5, rng=self.rng  # Больше стартовых узлов
        )
        current = self.rng.choice(start_nodes)
        energy = 1.0
        steps = 0
        max_steps = 100  # Ограничение на максимальное количество шагов

        self.activation[current] += 1
        while energy > self.params.epsilon and steps < max_steps:
            neighbors = self.graph.adjacency[current]
            weights = self.graph.weights[current]
            if len(neighbors) == 0:
                break

            # Добавляем небольшой шум для избежания застревания
            noise = self.rng.normal(0, 0.1, size=len(neighbors))
            logits = (
                self.params.alpha * similarity_to_query(self.graph, neighbors, self.query)
                + self.params.beta * weights
                + noise  # Шум для разнообразия
            )
            probs = softmax(logits / max(self.params.temperature, 1e-6))
            
            # Иногда делаем случайный переход для исследования
            if self.rng.random() < 0.1:  # 10% случайных переходов
                current = int(self.rng.choice(neighbors))
            else:
                current = int(self.rng.choice(neighbors, p=probs))
            
            self.activation[current] += 1
            energy *= self.params.gamma
            steps += 1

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
    parser.add_argument("--clusters", type=int, default=5, help="Number of clusters.")
    parser.add_argument(
        "--cluster-size", type=int, default=50, help="Nodes per cluster."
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
        default=1000,
        help="Total number of particles to emit.",
    )
    parser.add_argument(
        "--per-frame",
        type=int,
        default=20,
        help="Particles emitted per animation frame.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--stress-test", action="store_true", help="Run stress test with multiple parameter sets.")
    parser.add_argument("--scale-test", action="store_true", help="Run scale test with different graph sizes.")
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
    
    # Bell curve criteria - анализируем только активированные узлы
    activated_nodes = activation[activation > 0]
    if len(activated_nodes) > 0:
        activated_mu = np.mean(activated_nodes)
        activated_sigma = np.std(activated_nodes)
        activated_count = len(activated_nodes)
        
        print("BELL CURVE ANALYSIS (activated nodes only):")
        print(f"  Activated nodes: {activated_count}/{total_nodes} ({100*activated_count/total_nodes:.1f}%)")
        print(f"  Mean of activated: {activated_mu:.2f}")
        print(f"  Std Dev of activated: {activated_sigma:.2f}")
        
        if activated_sigma > 0:
            # Check if activated nodes form bell curve
            within_1sigma = np.sum(np.abs(activated_nodes - activated_mu) <= activated_sigma)
            within_2sigma = np.sum(np.abs(activated_nodes - activated_mu) <= 2*activated_sigma)
            within_3sigma = np.sum(np.abs(activated_nodes - activated_mu) <= 3*activated_sigma)
            
            print(f"  Activated nodes within 1σ: {within_1sigma}/{activated_count} ({100*within_1sigma/activated_count:.1f}%)")
            print(f"  Activated nodes within 2σ: {within_2sigma}/{activated_count} ({100*within_2sigma/activated_count:.1f}%)")
            print(f"  Activated nodes within 3σ: {within_3sigma}/{activated_count} ({100*within_3sigma/activated_count:.1f}%)")
            
            # Expected for normal distribution: ~68%, ~95%, ~99.7%
            expected_1sigma = 0.68 * activated_count
            expected_2sigma = 0.95 * activated_count
            expected_3sigma = 0.997 * activated_count
            
            print(f"  Expected for normal: ~{expected_1sigma:.0f}, ~{expected_2sigma:.0f}, ~{expected_3sigma:.0f}")
            
            bell_score = (within_1sigma / expected_1sigma + within_2sigma / expected_2sigma) / 2
            print(f"  Bell curve score: {bell_score:.3f} (1.0 = perfect bell)")
            
            # Проверяем, есть ли "хвосты" - узлы с низкой активацией
            low_activation = np.sum(activated_nodes < activated_mu - activated_sigma)
            high_activation = np.sum(activated_nodes > activated_mu + activated_sigma)
            print(f"  Low activation nodes: {low_activation} (should be ~16%)")
            print(f"  High activation nodes: {high_activation} (should be ~16%)")
        else:
            print("  Cannot analyze - zero standard deviation in activated nodes")
    else:
        print("BELL CURVE ANALYSIS: No activated nodes!")
    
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


def run_stress_test() -> None:
    """Run stress test with multiple parameter combinations."""
    print("🧪 STRESS TESTING GCR PARAMETERS")
    print("="*60)
    print("Press Ctrl+C to stop the stress test gracefully")
    print("="*60)
    
    # Test different parameter combinations
    test_configs = [
        # (alpha, beta, temperature, gamma, particles, description)
        (0.1, 0.9, 0.5, 0.99, 200, "Low query weight, high structure"),
        (0.9, 0.1, 2.0, 0.8, 200, "High query weight, low structure"),
        (0.5, 0.5, 0.1, 0.9, 200, "Low temperature (deterministic)"),
        (0.5, 0.5, 3.0, 0.9, 200, "High temperature (random)"),
        (0.3, 0.7, 1.5, 0.99, 200, "Very slow decay"),
        (0.3, 0.7, 1.5, 0.8, 200, "Fast decay"),
        (0.3, 0.7, 1.5, 0.95, 50, "Few particles"),
        (0.3, 0.7, 1.5, 0.95, 1000, "Many particles"),
    ]
    
    results = []
    
    try:
        for i, (alpha, beta, temp, gamma, particles, desc) in enumerate(test_configs):
            print(f"\n🔬 TEST {i+1}/{len(test_configs)}: {desc}")
            print(f"Parameters: α={alpha}, β={beta}, T={temp}, γ={gamma}, N={particles}")
            print("-" * 50)
            
            # Build graph
            graph = build_micro_graph(
                n_clusters=3, cluster_size=30, dim=8, k_neighbors=8,
                cluster_spread=0.4, seed=42
            )
            
            # Create params
            params = SimulationParams(
                alpha=alpha, beta=beta, temperature=temp, gamma=gamma,
                n_particles_total=particles, particles_per_frame=10, seed=42
            )
            
            # Run simulation
            rng = np.random.default_rng(42)
            query = make_query(graph, rng)
            activation = np.zeros(len(graph.embeddings), dtype=float)
            state = SimulationState(
                graph=graph, params=params, query=query, activation=activation, rng=rng
            )
            
            # Run to completion
            while state.particles_emitted < state.params.n_particles_total:
                state.next_particle()
            
            # Analyze results
            activated_nodes = activation[activation > 0]
            if len(activated_nodes) > 0:
                activated_mu = np.mean(activated_nodes)
                activated_sigma = np.std(activated_nodes)
                activated_count = len(activated_nodes)
                
                # Bell curve score
                if activated_sigma > 0:
                    within_1sigma = np.sum(np.abs(activated_nodes - activated_mu) <= activated_sigma)
                    within_2sigma = np.sum(np.abs(activated_nodes - activated_mu) <= 2*activated_sigma)
                    expected_1sigma = 0.68 * activated_count
                    expected_2sigma = 0.95 * activated_count
                    bell_score = (within_1sigma / expected_1sigma + within_2sigma / expected_2sigma) / 2
                else:
                    bell_score = 0.0
            else:
                bell_score = 0.0
                activated_count = 0
            
            # Store results
            results.append({
                'config': desc,
                'alpha': alpha, 'beta': beta, 'temp': temp, 'gamma': gamma, 'particles': particles,
                'activated_nodes': activated_count,
                'coverage': activated_count / len(graph.embeddings),
                'bell_score': bell_score,
                'max_activation': np.max(activation),
                'cv': np.std(activation) / np.mean(activation) if np.mean(activation) > 0 else 0
            })
            
            print(f"  Activated nodes: {activated_count}/{len(graph.embeddings)} ({100*activated_count/len(graph.embeddings):.1f}%)")
            print(f"  Bell curve score: {bell_score:.3f}")
            print(f"  Max activation: {np.max(activation):.0f}")
            print(f"  CV: {np.std(activation)/np.mean(activation):.3f}" if np.mean(activation) > 0 else "  CV: N/A")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Stress test interrupted by user (Ctrl+C)")
        print(f"Completed {len(results)}/{len(test_configs)} tests")
        if len(results) == 0:
            print("No results to analyze. Exiting...")
            return
    
    # Summary
    print("\n" + "="*60)
    print("📊 STRESS TEST SUMMARY")
    print("="*60)
    
    if len(results) == 0:
        print("No results to analyze.")
        return
    
    # Sort by bell score
    results.sort(key=lambda x: x['bell_score'], reverse=True)
    
    print("\n🏆 BEST CONFIGURATIONS (by bell curve score):")
    for i, result in enumerate(results[:3]):
        print(f"  {i+1}. {result['config']}")
        print(f"     Bell score: {result['bell_score']:.3f}, Coverage: {result['coverage']:.1%}")
    
    if len(results) > 3:
        print("\n⚠️  WORST CONFIGURATIONS:")
        for i, result in enumerate(results[-3:]):
            print(f"  {i+1}. {result['config']}")
            print(f"     Bell score: {result['bell_score']:.3f}, Coverage: {result['coverage']:.1%}")
    
    # Parameter sensitivity analysis
    print("\n🔍 PARAMETER SENSITIVITY:")
    
    # Alpha sensitivity
    alpha_results = [r for r in results if r['alpha'] != 0.3]
    if alpha_results:
        alpha_scores = [r['bell_score'] for r in alpha_results]
        print(f"  Alpha variation: {min(alpha_scores):.3f} - {max(alpha_scores):.3f}")
    
    # Temperature sensitivity  
    temp_results = [r for r in results if r['temp'] != 1.5]
    if temp_results:
        temp_scores = [r['bell_score'] for r in temp_results]
        print(f"  Temperature variation: {min(temp_scores):.3f} - {max(temp_scores):.3f}")
    
    # Gamma sensitivity
    gamma_results = [r for r in results if r['gamma'] != 0.95]
    if gamma_results:
        gamma_scores = [r['bell_score'] for r in gamma_results]
        print(f"  Gamma variation: {min(gamma_scores):.3f} - {max(gamma_scores):.3f}")
    
    print("\n✅ Stress test complete!")


def run_scale_test() -> None:
    """Run scale test with different graph sizes."""
    print("📈 SCALE TESTING GCR PERFORMANCE")
    print("="*60)
    print("Testing GCR performance on different graph sizes")
    print("="*60)
    
    # Test different graph sizes
    scale_configs = [
        # (clusters, cluster_size, particles, description)
        (3, 30, 200, "Small graph (90 nodes)"),
        (5, 50, 500, "Medium graph (250 nodes)"),
        (7, 70, 1000, "Large graph (490 nodes)"),
        (10, 100, 2000, "Very large graph (1000 nodes)"),
    ]
    
    results = []
    
    try:
        for i, (clusters, cluster_size, particles, desc) in enumerate(scale_configs):
            print(f"\n🔬 SCALE TEST {i+1}/{len(scale_configs)}: {desc}")
            print(f"Graph: {clusters} clusters × {cluster_size} nodes = {clusters * cluster_size} total")
            print(f"Particles: {particles}")
            print("-" * 50)
            
            # Build graph
            graph = build_micro_graph(
                n_clusters=clusters, cluster_size=cluster_size, dim=8, k_neighbors=12,
                cluster_spread=0.4, seed=42
            )
            
            # Use optimal parameters from stress test
            params = SimulationParams(
                alpha=0.1, beta=0.9, temperature=1.5, gamma=0.99,
                n_particles_total=particles, particles_per_frame=20, seed=42
            )
            
            # Run simulation
            rng = np.random.default_rng(42)
            query = make_query(graph, rng)
            activation = np.zeros(len(graph.embeddings), dtype=float)
            state = SimulationState(
                graph=graph, params=params, query=query, activation=activation, rng=rng
            )
            
            # Time the simulation
            import time
            start_time = time.time()
            
            # Run to completion
            while state.particles_emitted < state.params.n_particles_total:
                state.next_particle()
            
            end_time = time.time()
            simulation_time = end_time - start_time
            
            # Analyze results
            activated_nodes = activation[activation > 0]
            if len(activated_nodes) > 0:
                activated_mu = np.mean(activated_nodes)
                activated_sigma = np.std(activated_nodes)
                activated_count = len(activated_nodes)
                
                # Bell curve score
                if activated_sigma > 0:
                    within_1sigma = np.sum(np.abs(activated_nodes - activated_mu) <= activated_sigma)
                    within_2sigma = np.sum(np.abs(activated_nodes - activated_mu) <= 2*activated_sigma)
                    expected_1sigma = 0.68 * activated_count
                    expected_2sigma = 0.95 * activated_count
                    bell_score = (within_1sigma / expected_1sigma + within_2sigma / expected_2sigma) / 2
                else:
                    bell_score = 0.0
            else:
                bell_score = 0.0
                activated_count = 0
            
            # Store results
            results.append({
                'size': clusters * cluster_size,
                'clusters': clusters,
                'cluster_size': cluster_size,
                'particles': particles,
                'activated_nodes': activated_count,
                'coverage': activated_count / len(graph.embeddings),
                'bell_score': bell_score,
                'simulation_time': simulation_time,
                'particles_per_second': particles / simulation_time,
                'max_activation': np.max(activation),
                'cv': np.std(activation) / np.mean(activation) if np.mean(activation) > 0 else 0
            })
            
            print(f"  Activated nodes: {activated_count}/{len(graph.embeddings)} ({100*activated_count/len(graph.embeddings):.1f}%)")
            print(f"  Bell curve score: {bell_score:.3f}")
            print(f"  Simulation time: {simulation_time:.2f}s")
            print(f"  Particles/sec: {particles/simulation_time:.1f}")
            print(f"  Max activation: {np.max(activation):.0f}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Scale test interrupted by user (Ctrl+C)")
        print(f"Completed {len(results)}/{len(scale_configs)} tests")
        if len(results) == 0:
            print("No results to analyze. Exiting...")
            return
    
    # Summary
    print("\n" + "="*60)
    print("📊 SCALE TEST SUMMARY")
    print("="*60)
    
    if len(results) == 0:
        print("No results to analyze.")
        return
    
    # Sort by graph size
    results.sort(key=lambda x: x['size'])
    
    print("\n📈 SCALABILITY ANALYSIS:")
    for result in results:
        print(f"  {result['size']:4d} nodes: {result['bell_score']:.3f} bell score, "
              f"{result['coverage']:.1%} coverage, {result['simulation_time']:.2f}s")
    
    # Performance analysis
    print("\n⚡ PERFORMANCE METRICS:")
    for result in results:
        print(f"  {result['size']:4d} nodes: {result['particles_per_second']:.1f} particles/sec")
    
    # Check if performance degrades
    if len(results) > 1:
        small_time = results[0]['simulation_time']
        large_time = results[-1]['simulation_time']
        time_ratio = large_time / small_time
        size_ratio = results[-1]['size'] / results[0]['size']
        
        print(f"\n🔍 SCALING ANALYSIS:")
        print(f"  Size increase: {size_ratio:.1f}x ({results[0]['size']} → {results[-1]['size']} nodes)")
        print(f"  Time increase: {time_ratio:.1f}x ({small_time:.2f}s → {large_time:.2f}s)")
        print(f"  Scaling factor: {time_ratio/size_ratio:.2f} (1.0 = linear, <1.0 = sublinear)")
        
        if time_ratio/size_ratio < 1.0:
            print("  ✅ GCR scales sublinearly (excellent!)")
        elif time_ratio/size_ratio < 1.5:
            print("  ✅ GCR scales near-linearly (good)")
        else:
            print("  ⚠️  GCR scales superlinearly (may need optimization)")
    
    print("\n✅ Scale test complete!")


def main() -> None:
    args = parse_args()
    
    if args.stress_test:
        run_stress_test()
        return
    
    if args.scale_test:
        run_scale_test()
        return
    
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
    print("Press Ctrl+C to stop the simulation")
    
    anim = None
    try:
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
        
        plt.show()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Simulation interrupted by user (Ctrl+C)")
        print(f"Completed {state.particles_emitted}/{state.params.n_particles_total} particles")
        print("Analyzing partial results...")
        
        # Print analysis of partial results
        print_analysis(state.activation, params)
        
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        
    finally:
        # Clean up animation
        if anim is not None and hasattr(anim, 'event_source'):
            try:
                anim.event_source.stop()
            except:
                pass


if __name__ == "__main__":
    main()
