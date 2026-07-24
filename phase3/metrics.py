from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .data import EvaluationExample
from .retrievers import RetrievedContext


@dataclasses.dataclass
class RetrievalMetrics:
    recall_at_k: Dict[int, float]
    precision_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    average_context_size: float
    coverage_rate: float


def _recall_at_k(example: EvaluationExample, contexts: Sequence[RetrievedContext], k: int) -> float:
    positives = set(example.positive_doc_ids)
    if not positives:
        return 0.0
    retrieved = {ctx.doc_id for ctx in contexts[:k]}
    return len(retrieved & positives) / len(positives)


def _precision_at_k(example: EvaluationExample, contexts: Sequence[RetrievedContext], k: int) -> float:
    """Standard precision@k: hits divided by k.

    Dividing by ``min(k, len(contexts))`` (a previous version did) silently
    favors retrievers that return fewer than k documents.
    """
    if k == 0:
        return 0.0
    positives = set(example.positive_doc_ids)
    retrieved = {ctx.doc_id for ctx in contexts[:k]}
    return len(retrieved & positives) / k


def _ndcg_at_k(example: EvaluationExample, contexts: Sequence[RetrievedContext], k: int) -> float:
    """Standard nDCG@k with binary relevance.

    IDCG is computed from the number of known positives (capped at k) —
    not from the retrieved list, which would score "found 1 of 3 gold
    documents at rank 1" as a perfect 1.0.
    """
    positives = set(example.positive_doc_ids)
    if not positives:
        return 0.0
    gains = [1.0 if ctx.doc_id in positives else 0.0 for ctx in contexts[:k]]
    dcg = sum(g / np.log2(idx + 2) for idx, g in enumerate(gains))
    ideal_count = min(k, len(positives))
    idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_count))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    examples: Sequence[EvaluationExample],
    results: Sequence[Sequence[RetrievedContext]],
    ks: Iterable[int],
) -> RetrievalMetrics:
    ks = sorted(set(ks))
    recall_sum = {k: 0.0 for k in ks}
    precision_sum = {k: 0.0 for k in ks}
    ndcg_sum = {k: 0.0 for k in ks}
    context_sizes = []
    coverage_hits = 0

    for example, contexts in zip(examples, results):
        context_sizes.append(len(contexts))
        positives = set(example.positive_doc_ids)
        coverage_hits += 1 if positives & {ctx.doc_id for ctx in contexts} else 0

        for k in ks:
            recall_sum[k] += _recall_at_k(example, contexts, k)
            precision_sum[k] += _precision_at_k(example, contexts, k)
            ndcg_sum[k] += _ndcg_at_k(example, contexts, k)

    n = max(len(examples), 1)
    recall_at_k = {k: recall_sum[k] / n for k in ks}
    precision_at_k = {k: precision_sum[k] / n for k in ks}
    ndcg_at_k = {k: ndcg_sum[k] / n for k in ks}
    average_context_size = float(np.mean(context_sizes)) if context_sizes else 0.0
    coverage_rate = coverage_hits / n if n else 0.0

    return RetrievalMetrics(
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        ndcg_at_k=ndcg_at_k,
        average_context_size=average_context_size,
        coverage_rate=coverage_rate,
    )


def metrics_to_dict(metrics: RetrievalMetrics) -> Dict[str, float]:
    payload: Dict[str, float] = {
        "average_context_size": metrics.average_context_size,
        "coverage_rate": metrics.coverage_rate,
    }
    for k, value in metrics.recall_at_k.items():
        payload[f"recall@{k}"] = value
    for k, value in metrics.precision_at_k.items():
        payload[f"precision@{k}"] = value
    for k, value in metrics.ndcg_at_k.items():
        payload[f"ndcg@{k}"] = value
    return payload
