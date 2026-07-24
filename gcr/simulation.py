from __future__ import annotations

import dataclasses
import math
import time
from typing import List, Optional, Sequence

import numpy as np

from .graph import Graph
from .query import Query


@dataclasses.dataclass
class SimulationConfig:
    n_particles: int = 500
    max_steps: int = 96
    alpha: float = 0.7
    beta: float = 0.3
    temperature: float = 0.9
    gamma: float = 0.95
    epsilon: float = 1e-3
    start_top_k: int = 5
    transition_mode: str = "softmax"  # {"softmax", "linear", "random"}
    random_jump_prob: float = 0.05
    fixed_trajectory: bool = False
    seed: int = 7
    store_paths: bool = False
    paths_sample: int = 5

    def identifier(self) -> str:
        return (
            f"N{self.n_particles}_steps{self.max_steps}_alpha{self.alpha}_beta{self.beta}"
            f"_T{self.temperature}_gamma{self.gamma}_mode{self.transition_mode}"
            f"_jump{self.random_jump_prob}_fixed{int(self.fixed_trajectory)}"
        )


@dataclasses.dataclass
class SimulationResult:
    activation: np.ndarray
    config: SimulationConfig
    query: Query
    duration_sec: float
    stored_paths: List[List[int]]


def _cosine_similarity_to_query(
    graph: Graph, nodes: Sequence[int], query: np.ndarray
) -> np.ndarray:
    return graph.embeddings[np.array(nodes)] @ query


def _top_k_similar_nodes(
    graph: Graph, query: np.ndarray, top_k: int, rng: np.random.Generator
) -> np.ndarray:
    sims = graph.embeddings @ query
    candidates = np.argpartition(sims, -top_k)[-top_k:]
    rng.shuffle(candidates)
    return candidates


def _run_particle(
    graph: Graph,
    config: SimulationConfig,
    query: Query,
    rng: np.random.Generator,
    precomputed_path: Optional[List[int]] = None,
) -> List[int]:
    if precomputed_path is not None:
        return list(precomputed_path)

    start_nodes = _top_k_similar_nodes(graph, query.vector, config.start_top_k, rng)
    current = int(start_nodes[0])
    path: List[int] = [current]
    energy = 1.0
    steps = 0

    while energy > config.epsilon and steps < config.max_steps:
        neighbors = graph.adjacency[current]
        weights = graph.weights[current]
        if len(neighbors) == 0:
            break

        if config.transition_mode == "random" or (
            config.alpha == 0.0 and config.beta == 0.0
        ):
            probs = np.full(len(neighbors), 1.0 / len(neighbors))
        else:
            logits = (
                config.alpha
                * _cosine_similarity_to_query(graph, neighbors, query.vector)
                + config.beta * weights
            )

            if config.transition_mode == "linear":
                logits = logits - logits.min()
                if np.allclose(logits, 0.0):
                    probs = np.full(len(neighbors), 1.0 / len(neighbors))
                else:
                    probs = logits / logits.sum()
            else:
                temp = max(config.temperature, 1e-6)
                shifted = logits / temp
                shifted = shifted - np.max(shifted)
                exp_vals = np.exp(shifted)
                denom = exp_vals.sum()
                if denom == 0.0 or not np.isfinite(denom):
                    probs = np.full(len(neighbors), 1.0 / len(neighbors))
                else:
                    probs = exp_vals / denom

        if config.random_jump_prob > 0 and rng.random() < config.random_jump_prob:
            current = int(rng.choice(neighbors))
        else:
            current = int(rng.choice(neighbors, p=probs))

        path.append(current)
        energy *= config.gamma
        steps += 1
        if math.isclose(config.gamma, 1.0) and steps >= config.max_steps:
            break

    return path


def run_simulation(
    graph: Graph,
    config: SimulationConfig,
    query: Query,
) -> SimulationResult:
    rng = np.random.default_rng(config.seed)
    activation = np.zeros(graph.n_nodes, dtype=float)
    stored_paths: List[List[int]] = []

    start_time = time.perf_counter()

    if config.fixed_trajectory:
        base_path = _run_particle(graph, config, query, rng)
        for _ in range(config.n_particles):
            for node in base_path:
                activation[node] += 1
        if config.store_paths:
            stored_paths = [base_path]
    else:
        for particle_idx in range(config.n_particles):
            path = _run_particle(graph, config, query, rng)
            for node in path:
                activation[node] += 1
            if config.store_paths and particle_idx < config.paths_sample:
                stored_paths.append(path)

    duration = time.perf_counter() - start_time
    return SimulationResult(
        activation=activation,
        config=config,
        query=query,
        duration_sec=duration,
        stored_paths=stored_paths,
    )
