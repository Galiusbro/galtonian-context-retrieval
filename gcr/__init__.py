"""Utility package for Phase 1 GCR experiments."""

from .graph import Graph, build_synthetic_graph
from .query import Query, make_query
from .simulation import SimulationConfig, SimulationResult, run_simulation
from .analysis import (
    DistributionDiagnostics,
    ThresholdEvaluation,
    evaluate_thresholds,
    summarize_activation,
    save_qq_plot,
    print_distribution_report,
)
from .experiments import (
    run_base_experiment,
    run_convergence_experiment,
    run_parameter_grid,
    run_adaptive_threshold_experiment,
    run_control_experiments,
    run_complex_graph_experiment,
    run_mixing_experiment,
    run_multiseed_experiment,
    run_graph_sweep_experiment,
)

__all__ = [
    "Graph",
    "Query",
    "SimulationConfig",
    "SimulationResult",
    "DistributionDiagnostics",
    "ThresholdEvaluation",
    "build_synthetic_graph",
    "make_query",
    "run_simulation",
    "evaluate_thresholds",
    "summarize_activation",
    "save_qq_plot",
    "print_distribution_report",
    "run_base_experiment",
    "run_convergence_experiment",
    "run_parameter_grid",
    "run_adaptive_threshold_experiment",
    "run_control_experiments",
    "run_complex_graph_experiment",
    "run_mixing_experiment",
    "run_multiseed_experiment",
    "run_graph_sweep_experiment",
]
