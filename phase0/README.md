# Phase 0 Prototype (GCR)

Minimal prototype implementing the Phase 0 requirements from `docs/plan.md`.

## What the script does

- Synthetically generates a micro-graph (≈90 nodes, 3 clusters) with k-NN edges.
- Runs a stochastic particle activation spreading process following the base GCR formula.
- Shows in real time:
  - the graph with nodes highlighted by activation level;
  - a histogram of the activation distribution (log scale) to track the emergence of a "bell-shaped" form.
- Prints the current μ and σ values as the simulation progresses.

## Running

```bash
python phase0/prototype.py
```

Arguments (optional):

| Parameter       | Default      | Description                            |
| --------------- | ------------ | -------------------------------------- |
| `--clusters`    | 3            | Number of clusters                     |
| `--cluster-size`| 30           | Nodes per cluster                      |
| `--dim`         | 8            | Embedding dimensionality               |
| `--k`           | 8            | Number of neighbors in the k-NN graph  |
| `--spread`      | 0.4          | Intra-cluster standard deviation       |
| `--particles`   | 200          | Total number of particles              |
| `--per-frame`   | 5            | Particles per animation frame          |
| `--seed`        | 7            | Random number generator seed           |

## Observed behavior

After only 100–150 particles the activation distribution is expected to move noticeably closer to a Gaussian shape, with nodes at cluster centers receiving more activation than boundary ones.

If this does not happen, you can quickly experiment with the parameters (temperature, γ, number of particles) without rewriting the code.
