from __future__ import annotations

import dataclasses
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from gcr.graph import Graph
from gcr.query import Query
from gcr.simulation import SimulationConfig, run_simulation

from .data import Corpus, EvaluationBatch, EvaluationExample

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    BM25Okapi = None  # type: ignore


@dataclasses.dataclass
class RetrievedContext:
    doc_id: str
    score: float
    text: str
    metadata: Optional[Dict[str, object]] = None


class Retriever:
    name: str

    def prepare(self, corpus: Corpus) -> None:  # pragma: no cover - interface
        self._corpus = corpus

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        raise NotImplementedError


class RandomRetriever(Retriever):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._doc_ids: List[str] = []
        self._corpus: Optional[Corpus] = None

    def prepare(self, corpus: Corpus) -> None:
        super().prepare(corpus)
        self._corpus = corpus
        self._doc_ids = list(corpus.documents.keys())

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        results: List[List[RetrievedContext]] = []
        if not self._doc_ids:
            raise RuntimeError("RandomRetriever not prepared with a corpus")
        for _example in batch.examples:
            sampled = self._rng.choice(self._doc_ids, size=min(top_k, len(self._doc_ids)), replace=False)
            contexts: List[RetrievedContext] = []
            for doc_id in sampled:
                doc = self._corpus.get(doc_id) if self._corpus else None
                text = doc.text if doc else ""
                contexts.append(RetrievedContext(doc_id=doc_id, score=0.0, text=text, metadata={"source": "random"}))
            results.append(contexts)
        return results


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer=None) -> None:
        if BM25Okapi is None:
            raise RuntimeError("rank_bm25 is required for BM25Retriever but not installed.")
        self._bm25 = None
        self._corpus: Optional[Corpus] = None
        self._k1 = k1
        self._b = b
        self._tokenizer = tokenizer or (lambda text: text.split())

    def prepare(self, corpus: Corpus) -> None:
        super().prepare(corpus)
        self._corpus = corpus
        tokenized = [self._tokenizer(doc.text) for doc in corpus.documents.values()]
        self._doc_ids = list(corpus.documents)
        self._bm25 = BM25Okapi(tokenized, k1=self._k1, b=self._b)

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        if self._bm25 is None or self._corpus is None:
            raise RuntimeError("BM25Retriever must be prepared before calling retrieve().")

        results: List[List[RetrievedContext]] = []
        for example in batch.examples:
            tokens = self._tokenizer(example.question)
            scores = self._bm25.get_scores(tokens)
            top_indices = np.argsort(scores)[::-1][:top_k]
            contexts: List[RetrievedContext] = []
            for idx in top_indices:
                doc_id = self._doc_ids[idx]
                doc = self._corpus.get(doc_id)
                contexts.append(
                    RetrievedContext(
                        doc_id=doc_id,
                        score=float(scores[idx]),
                        text=doc.text if doc else "",
                        metadata={"source": "bm25"},
                    )
                )
            results.append(contexts)
        return results


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(
        self,
        doc_embeddings: np.ndarray,
        doc_ids: Sequence[str],
        query_encoder,
        normalize: bool = True,
    ) -> None:
        if doc_embeddings.shape[0] != len(doc_ids):
            raise ValueError("Number of embeddings must match number of doc ids.")
        self._doc_embeddings = doc_embeddings.astype(np.float32)
        self._doc_ids = list(doc_ids)
        if normalize:
            norms = np.linalg.norm(self._doc_embeddings, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self._doc_embeddings /= norms
        self._query_encoder = query_encoder

    def prepare(self, corpus: Corpus) -> None:
        super().prepare(corpus)
        self._corpus = corpus

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        if not hasattr(self, "_corpus"):
            raise RuntimeError("DenseRetriever must be prepared before calling retrieve().")

        results: List[List[RetrievedContext]] = []
        for example in batch.examples:
            query_vec = self._encode_query(example)
            scores = np.dot(self._doc_embeddings, query_vec)
            top_indices = np.argsort(scores)[::-1][:top_k]
            contexts: List[RetrievedContext] = []
            for idx in top_indices:
                doc_id = self._doc_ids[idx]
                doc = self._corpus.get(doc_id)
                contexts.append(
                    RetrievedContext(
                        doc_id=doc_id,
                        score=float(scores[idx]),
                        text=doc.text if doc else "",
                        metadata={"source": "dense"},
                    )
                )
            results.append(contexts)
        return results

    def _encode_query(self, example: EvaluationExample) -> np.ndarray:
        if example.query_embedding is not None:
            vec = np.asarray(example.query_embedding, dtype=np.float32)
        else:
            vec = np.asarray(self._query_encoder(example.question), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class GCRRetriever(Retriever):
    name = "gcr"

    def __init__(
        self,
        graph: Graph,
        node_to_doc: Dict[int, str],
        simulation_config: SimulationConfig,
        threshold_k: float = 0.5,
        min_contexts: int = 5,
        max_nodes: Optional[int] = None,
    ) -> None:
        self._graph = graph
        self._node_to_doc = node_to_doc
        self._config = simulation_config
        self._threshold_k = threshold_k
        self._min_contexts = min_contexts
        self._max_nodes = max_nodes
        self._corpus: Optional[Corpus] = None

    def prepare(self, corpus: Corpus) -> None:
        super().prepare(corpus)
        self._corpus = corpus

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        results: List[List[RetrievedContext]] = []
        for example in batch.examples:
            query_vec = self._query_vector(example)
            anchor_node = self._best_matching_node(query_vec)
            query = Query(vector=query_vec, anchor_node=anchor_node, anchor_cluster=int(self._graph.clusters[anchor_node]))
            sim_result = run_simulation(self._graph, self._config, query)

            activation = sim_result.activation
            mu = float(np.mean(activation))
            sigma = float(np.std(activation))
            threshold = mu + self._threshold_k * sigma

            sorted_indices = np.argsort(activation)[::-1]
            if self._max_nodes is not None:
                sorted_indices = sorted_indices[: self._max_nodes]

            contexts: List[RetrievedContext] = []
            for idx in sorted_indices:
                score = float(activation[idx])
                if score < threshold and len(contexts) >= self._min_contexts:
                    break
                doc_id = self._node_to_doc.get(int(idx))
                if not doc_id:
                    continue
                doc = self._corpus.get(doc_id) if self._corpus else None
                contexts.append(
                    RetrievedContext(
                        doc_id=doc_id,
                        score=score,
                        text=doc.text if doc else "",
                        metadata={
                            "source": "gcr",
                            "node_id": int(idx),
                            "mu": mu,
                            "sigma": sigma,
                        },
                    )
                )
                if len(contexts) >= top_k:
                    break

            results.append(contexts)
        return results

    def _query_vector(self, example: EvaluationExample) -> np.ndarray:
        if example.query_embedding is None:
            raise ValueError("GCRRetriever requires 'query_embedding' for each example.")
        vec = np.asarray(example.query_embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def _best_matching_node(self, query_vec: np.ndarray) -> int:
        similarities = self._graph.embeddings @ query_vec
        return int(np.argmax(similarities))


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one retriever.")
        self._retrievers = list(retrievers)
        if weights is None:
            self._weights = [1.0 for _ in retrievers]
        else:
            if len(weights) != len(retrievers):
                raise ValueError("Weights length must match retrievers length.")
            self._weights = list(weights)
        self._corpus: Optional[Corpus] = None

    def prepare(self, corpus: Corpus) -> None:
        self._corpus = corpus
        for retr in self._retrievers:
            retr.prepare(corpus)

    def retrieve(self, batch: EvaluationBatch, top_k: int) -> List[List[RetrievedContext]]:
        aggregated: List[Dict[str, RetrievedContext]] = [
            {} for _ in batch.examples
        ]

        for weight, retr in zip(self._weights, self._retrievers):
            retr_results = retr.retrieve(batch, top_k=top_k * 2)
            for idx, contexts in enumerate(retr_results):
                store = aggregated[idx]
                if not contexts:
                    continue
                # Min-max normalize scores within this retriever's list:
                # BM25 scores, cosine similarities, and raw activation
                # counts live on incomparable scales.
                raw = [ctx.score for ctx in contexts]
                lo, hi = min(raw), max(raw)
                span = hi - lo
                for ctx in contexts:
                    normalized = (ctx.score - lo) / span if span > 0 else 1.0
                    new_score = normalized * weight
                    prev = store.get(ctx.doc_id)
                    if prev is None or new_score > prev.score:
                        store[ctx.doc_id] = dataclasses.replace(
                            ctx,
                            score=new_score,
                            metadata={**(ctx.metadata or {}), "hybrid_weight": weight},
                        )

        merged_results: List[List[RetrievedContext]] = []
        for store in aggregated:
            contexts = sorted(store.values(), key=lambda c: c.score, reverse=True)[:top_k]
            merged_results.append(contexts)
        return merged_results
