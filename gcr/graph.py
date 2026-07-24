from __future__ import annotations

import dataclasses
from typing import Dict, List

import numpy as np


@dataclasses.dataclass
class Graph:
    embeddings: np.ndarray
    adjacency: List[np.ndarray]
    weights: List[np.ndarray]
    clusters: np.ndarray
    positions: np.ndarray

    @property
    def n_nodes(self) -> int:
        return self.embeddings.shape[0]


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return x / norms


def build_synthetic_graph(
    *,
    n_clusters: int,
    cluster_size: int,
    dim: int,
    k_neighbors: int,
    cluster_spread: float,
    bridge_frac: float,
    noise_frac: float,
    seed: int,
) -> Graph:
    """Generate a synthetic graph with controllable structure."""

    rng = np.random.default_rng(seed)
    centers = rng.normal(loc=0.0, scale=6.0, size=(n_clusters, dim))

    embeddings: List[np.ndarray] = []
    positions: List[np.ndarray] = []
    clusters: List[int] = []

    for cluster_idx in range(n_clusters):
        points = rng.normal(
            loc=centers[cluster_idx], scale=cluster_spread, size=(cluster_size, dim)
        )
        embeddings.append(points)
        positions.append(points[:, :2])
        clusters.extend([cluster_idx] * cluster_size)

    embeddings_arr = np.vstack(embeddings)
    positions_arr = np.vstack(positions)
    clusters_arr = np.array(clusters, dtype=int)
    embeddings_norm = _normalize_rows(embeddings_arr)

    sims = embeddings_norm @ embeddings_norm.T
    np.fill_diagonal(sims, -np.inf)

    adjacency_sets: List[set[int]] = []
    for i in range(sims.shape[0]):
        idx = np.argpartition(sims[i], -k_neighbors)[-k_neighbors:].tolist()
        adjacency_sets.append(set(idx))

    def sample_neighbors(
        candidates: np.ndarray,
        count: int,
    ) -> List[int]:
        if count <= 0 or len(candidates) == 0:
            return []
        chosen = rng.choice(
            candidates,
            size=min(count, len(candidates)),
            replace=False,
        )
        return [int(x) for x in chosen]

    bridge_count = max(0, int(round(k_neighbors * bridge_frac)))
    noise_count = max(0, int(round(k_neighbors * noise_frac)))

    for node in range(embeddings_norm.shape[0]):
        same_cluster = np.where(clusters_arr == clusters_arr[node])[0]
        other_cluster = np.where(clusters_arr != clusters_arr[node])[0]

        if bridge_count > 0 and len(other_cluster) > 0:
            adjacency_sets[node].update(
                sample_neighbors(other_cluster, bridge_count)
            )
        if noise_count > 0:
            all_candidates = np.setdiff1d(np.arange(embeddings_norm.shape[0]), node)
            adjacency_sets[node].update(
                sample_neighbors(all_candidates, noise_count)
            )

    n_nodes = embeddings_norm.shape[0]
    edge_map: List[Dict[int, float]] = [dict() for _ in range(n_nodes)]

    for src, neighbors in enumerate(adjacency_sets):
        for dst in neighbors:
            if dst == src:
                continue
            weight = float(sims[src, dst])
            edge_map[src][dst] = max(edge_map[src].get(dst, -np.inf), weight)
            edge_map[dst][src] = max(edge_map[dst].get(src, -np.inf), weight)

    adjacency: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    for neighbor_weights in edge_map:
        if not neighbor_weights:
            adjacency.append(np.empty(0, dtype=int))
            weights.append(np.empty(0, dtype=float))
            continue
        sorted_neighbors = sorted(
            neighbor_weights.items(), key=lambda item: item[1], reverse=True
        )
        neighbors_arr = np.array([n for n, _ in sorted_neighbors], dtype=int)
        weights_arr = np.array([w for _, w in sorted_neighbors], dtype=float)
        adjacency.append(neighbors_arr)
        weights.append(weights_arr)

    return Graph(
        embeddings=embeddings_norm,
        adjacency=adjacency,
        weights=weights,
        clusters=clusters_arr,
        positions=positions_arr,
    )
