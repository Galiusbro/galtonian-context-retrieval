# Phase 5: Interpretability & User-Facing Scenarios

Goals of this phase:

1. **Visualizing the GCR process** — show the "activation landscape", the connected nodes, and how the particle energy is distributed.
2. **Qualitative cases** — compare the output of GCR and the baselines on specific questions (simple, complex, multi-hop).
3. **Operational scenarios** — lock in the best settings (based on the Phase 4 results) and prepare scripts for reports/demos.

## Structure

```
phase5/
  visualize_activation.py   # script for building the activation histogram and scatter plot
  compare_retrievers.py     # textual comparison of GCR against baselines on selected examples
  README.md                 # this description
```

### Recommended parameters (from Phase 4)

- **GCR-fast**: `N=100`, `max_steps=32`, `random_jump_prob=0.0`, `γ=0.95` — a good balance of quality (~0.77 recall@20) and latency (~3 s).
- **GCR-boosted**: `N=200`, `max_steps=32`, `random_jump_prob=0.05`, `γ=0.95` — maximum recall@20 ≈ 0.80 at ~6 s latency.
- Choose the configuration based on the quality/speed trade-off; for visualizations the "fast" variant is more convenient.

## Usage scenarios

### 1. Activation visualization

```bash
python phase5/visualize_activation.py \
    --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl \
    --example-id 12345 \
    --graph graphs/hotpot_graph.npz \
    --mapping graphs/hotpot_mapping.json \
    --output phase5/figures/hotpot_example123.png \
    --particles 100 --max-steps 32 --gamma 0.95 --random-jump 0.0
```

The script:
- loads an example (`question`, `answers`, `query_embedding`);
- runs the GCR simulation;
- builds an activation histogram and a scatter plot over the node coordinates;
- saves a PNG and prints the top contributors to the console (mapping `node_id → doc_id → text`).

### 2. Qualitative retriever comparison

```bash
python phase5/compare_retrievers.py \
    --dataset phase3/data/hotpotqa_sample_with_embeddings.jsonl \
    --summary-a phase3/results/hotpotqa_fast/bm25_baseline_retrieval.json \
    --summary-b phase3/results/hotpotqa_fast/gcr_fast_retrieval.json \
    --example-id 12345
```

The script prints:
- the question and the target answers;
- the top-N documents for each retriever with score/source;
- marks matches with `positive_doc_ids`. Handy for assembling cases ("GCR found tail doc X that BM25 misses").

## Next steps

1. Assemble a set of examples (simple/complex/multi-hop queries) and save screenshots/textual comparisons.
2. (Optionally) Record a short demo (e.g., a Jupyter notebook based on the scripts) and hook up an LLM to generate answers from the GCR context.
3. Put together a section for the final report/presentation: visual materials + qualitative analysis.
