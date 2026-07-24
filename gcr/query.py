from __future__ import annotations

import dataclasses

import numpy as np

from .graph import Graph


@dataclasses.dataclass
class Query:
    vector: np.ndarray
    anchor_node: int
    anchor_cluster: int


def make_query(graph: Graph, rng: np.random.Generator) -> Query:
    anchor_node = int(rng.integers(0, graph.n_nodes))
    anchor_cluster = int(graph.clusters[anchor_node])
    noise = rng.normal(0.0, 0.05, size=graph.embeddings.shape[1])
    query_vec = graph.embeddings[anchor_node] + noise
    query_vec = query_vec / np.linalg.norm(query_vec)
    return Query(vector=query_vec, anchor_node=anchor_node, anchor_cluster=anchor_cluster)
