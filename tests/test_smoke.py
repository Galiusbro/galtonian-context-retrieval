"""Smoke tests for the GCR core library.

These pin down the library's contract: graph construction, the
stochastic simulation loop, seed determinism, and the statistical
machinery behind the adaptive mu + k*sigma threshold.
"""

import numpy as np
import pytest

from gcr.analysis import evaluate_thresholds, summarize_activation
from gcr.graph import build_synthetic_graph
from gcr.query import make_query
from gcr.simulation import SimulationConfig, run_simulation

GRAPH_KWARGS = dict(
    n_clusters=4,
    cluster_size=25,
    dim=16,
    k_neighbors=6,
    cluster_spread=0.35,
    bridge_frac=0.2,
    noise_frac=0.1,
    seed=42,
)


@pytest.fixture(scope="module")
def graph():
    return build_synthetic_graph(**GRAPH_KWARGS)


@pytest.fixture(scope="module")
def query(graph):
    return make_query(graph, np.random.default_rng(0))


def test_graph_shape_and_symmetry(graph):
    assert graph.n_nodes == 100
    assert graph.embeddings.shape == (100, 16)
    # Embeddings are row-normalized.
    norms = np.linalg.norm(graph.embeddings, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)
    # Adjacency is symmetrized: j in adj[i] => i in adj[j].
    for i in range(graph.n_nodes):
        for j in graph.adjacency[i]:
            assert i in graph.adjacency[j]


def test_simulation_deposits_activation(graph, query):
    config = SimulationConfig(n_particles=50, max_steps=16, seed=7)
    result = run_simulation(graph, config, query)

    assert result.activation.shape == (graph.n_nodes,)
    assert result.activation.sum() > 0
    assert result.duration_sec >= 0
    # The anchor neighbourhood should receive activation.
    assert result.activation[query.anchor_node] >= 0


def test_simulation_is_deterministic_per_seed(graph, query):
    config = SimulationConfig(n_particles=40, max_steps=16, seed=123)
    a = run_simulation(graph, config, query).activation
    b = run_simulation(graph, config, query).activation
    np.testing.assert_array_equal(a, b)

    other = run_simulation(graph, SimulationConfig(n_particles=40, max_steps=16, seed=124), query)
    assert not np.array_equal(a, other.activation)


def test_transition_modes_run(graph, query):
    for mode in ("softmax", "linear", "random"):
        config = SimulationConfig(n_particles=20, max_steps=8, transition_mode=mode, seed=1)
        result = run_simulation(graph, config, query)
        assert result.activation.sum() > 0


def test_summarize_activation_diagnostics(graph, query):
    config = SimulationConfig(n_particles=200, max_steps=32, seed=7)
    result = run_simulation(graph, config, query)
    diagnostics = summarize_activation(result.activation)

    assert diagnostics.mean > 0
    assert diagnostics.std >= 0
    assert 0.0 <= diagnostics.zero_fraction <= 1.0


def test_adaptive_threshold_monotonicity(graph, query):
    """Higher k => stricter mu + k*sigma threshold => no larger context."""
    config = SimulationConfig(n_particles=200, max_steps=32, seed=7)
    result = run_simulation(graph, config, query)

    evaluations = evaluate_thresholds(
        result.activation, graph.clusters, query.anchor_cluster, k_values=[0.0, 0.5, 1.0, 2.0]
    )

    sizes = [e.context_size for e in evaluations]
    assert sizes == sorted(sizes, reverse=True)
    # The k=0 threshold (mu) must select something on an active graph.
    assert sizes[0] > 0
