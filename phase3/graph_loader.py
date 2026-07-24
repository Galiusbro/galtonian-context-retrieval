from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from gcr.graph import Graph


@dataclass
class GraphArtifacts:
    graph: Graph
    node_to_doc: Dict[int, str]
    doc_embeddings: Optional[np.ndarray]


def load_graph_from_npz(
    graph_path: Path,
    mapping_path: Path,
) -> GraphArtifacts:
    """Load GCR graph components from disk.

    The NPZ file is expected to contain:
        embeddings  (float32) -> shape (n_nodes, dim)
        adjacency   (object)  -> list of arrays with neighbor indices
        weights     (object)  -> list of arrays with edge weights
        positions   (float32) -> optional, shape (n_nodes, 2)
        clusters    (int64)   -> optional, shape (n_nodes,)

    mapping_path (JSON) should contain: {"node_to_doc": {"0": "doc123", ...}}
    """

    data = np.load(graph_path, allow_pickle=True)

    embeddings = data["embeddings"]
    adjacency = data["adjacency"]
    weights = data["weights"]
    positions = data["positions"] if "positions" in data else np.zeros((embeddings.shape[0], 2), dtype=float)
    clusters = data["clusters"] if "clusters" in data else np.zeros(embeddings.shape[0], dtype=int)

    adjacency_list = [np.array(adj, dtype=int) for adj in adjacency]
    weight_list = [np.array(w, dtype=float) for w in weights]

    graph = Graph(
        embeddings=embeddings,
        adjacency=adjacency_list,
        weights=weight_list,
        clusters=clusters,
        positions=positions,
    )

    mapping_data = json.loads(mapping_path.read_text(encoding="utf-8"))
    node_to_doc = {int(node): str(doc) for node, doc in mapping_data["node_to_doc"].items()}

    doc_embeddings = mapping_data.get("doc_embeddings_path")
    if doc_embeddings:
        doc_embeddings = np.load(Path(doc_embeddings))
    else:
        doc_embeddings = None

    return GraphArtifacts(graph=graph, node_to_doc=node_to_doc, doc_embeddings=doc_embeddings)
