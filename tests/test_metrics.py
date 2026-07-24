"""Unit tests for retrieval metrics — standard definitions, edge cases."""

import pytest

from phase3.metrics import _ndcg_at_k, _precision_at_k, _recall_at_k
from phase3.retrievers import RetrievedContext


class FakeExample:
    def __init__(self, positives):
        self.positive_doc_ids = positives


def ctxs(*doc_ids):
    return [RetrievedContext(doc_id=d, score=1.0, text="") for d in doc_ids]


def test_recall_at_k():
    ex = FakeExample(["a", "b"])
    assert _recall_at_k(ex, ctxs("a", "x", "y"), 3) == 0.5
    assert _recall_at_k(ex, ctxs("a", "b"), 2) == 1.0
    assert _recall_at_k(ex, ctxs("x"), 1) == 0.0


def test_precision_divides_by_k_not_context_length():
    ex = FakeExample(["a"])
    # 1 hit in a 1-doc list at k=5 is precision 0.2, not 1.0.
    assert _precision_at_k(ex, ctxs("a"), 5) == pytest.approx(0.2)
    assert _precision_at_k(ex, ctxs("a", "x", "y", "z", "w"), 5) == pytest.approx(0.2)


def test_ndcg_uses_ideal_from_positives():
    ex = FakeExample(["a", "b", "c"])
    # Found 1 of 3 gold docs at rank 1: DCG=1, IDCG=1+1/log2(3)+1/log2(4).
    got = _ndcg_at_k(ex, ctxs("a", "x", "y"), 3)
    idcg = 1.0 + 1.0 / 1.5849625007211562 + 0.5
    assert got == pytest.approx(1.0 / idcg)
    # A previous (buggy) definition returned 1.0 here.
    assert got < 0.5


def test_ndcg_perfect_ranking_is_one():
    ex = FakeExample(["a", "b"])
    assert _ndcg_at_k(ex, ctxs("a", "b", "x"), 3) == pytest.approx(1.0)


def test_ndcg_rank_sensitivity():
    ex = FakeExample(["a"])
    first = _ndcg_at_k(ex, ctxs("a", "x"), 2)
    second = _ndcg_at_k(ex, ctxs("x", "a"), 2)
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(1.0 / 1.5849625007211562)
    assert first > second


def test_empty_cases():
    ex = FakeExample([])
    assert _ndcg_at_k(ex, ctxs("a"), 1) == 0.0
    assert _precision_at_k(FakeExample(["a"]), [], 5) == 0.0
