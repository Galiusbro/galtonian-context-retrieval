#!/usr/bin/env python3
"""Compare retrieval outputs (e.g., BM25 vs GCR) for a single example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from phase3 import data


def load_retrieval(path: Path) -> Dict[str, List[dict]]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {entry["example_id"]: entry["retrieved"] for entry in entries}


def format_context(ctx: dict, dataset: data.EvaluationDataset, positives: set, top_k: int) -> List[str]:
    doc_id = ctx["doc_id"]
    doc = dataset.corpus.get(doc_id)
    snippet = (doc.text[:200] + "...") if doc and len(doc.text) > 200 else (doc.text if doc else "")
    marker = "✓" if doc_id in positives else " "
    score = ctx.get("score")
    meta = ctx.get("metadata", {})
    source = meta.get("source", "unknown")
    return [
        f"[{marker}] doc_id={doc_id}",
        f"    score={score:.3f}  source={source}",
        f"    snippet: {snippet}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two retrieval summaries for interpretability study.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--summary-a", type=Path, required=True)
    parser.add_argument("--summary-b", type=Path, required=True)
    parser.add_argument("--example-id", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    dataset = data.load_dataset_from_jsonl(args.dataset)
    summaries_a = load_retrieval(args.summary_a)
    summaries_b = load_retrieval(args.summary_b)

    example = next((ex for ex in dataset.examples if ex.example_id == args.example_id), None)
    if example is None:
        raise ValueError(f"Example id {args.example_id} not found in dataset.")

    positives = set(example.positive_doc_ids)
    contexts_a = summaries_a.get(args.example_id, [])[: args.top_k]
    contexts_b = summaries_b.get(args.example_id, [])[: args.top_k]

    print(f"=== Example {example.example_id} ===")
    print(f"Question: {example.question}")
    print(f"Answers: {example.answers}")
    print(f"Positive doc ids: {sorted(positives)}\n")

    print(f"--- Summary A ({args.summary_a.name}) Top-{args.top_k} ---")
    for ctx in contexts_a:
        for line in format_context(ctx, dataset, positives, args.top_k):
            print(line)
    print()

    print(f"--- Summary B ({args.summary_b.name}) Top-{args.top_k} ---")
    for ctx in contexts_b:
        for line in format_context(ctx, dataset, positives, args.top_k):
            print(line)


if __name__ == "__main__":
    main()
