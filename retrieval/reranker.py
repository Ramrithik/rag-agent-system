"""Batched CPU-friendly cross-encoder reranking over hybrid RRF candidates."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Protocol

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import RetrievedDocument

logger = logging.getLogger("rag_agent_system.retrieval.reranker")

_RERANKER_CACHE: dict[str, object] = {}
_RERANKER_LOCK = threading.Lock()


class PairScorer(Protocol):
    """Protocol for cross-encoder scorers (enables fast unit test stubs)."""

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Reranks (query, passage) pairs using cross-encoder/ms-marco-MiniLM-L-6-v2."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 16,
        device: str = "cpu",
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.device = device
        self.max_length = max_length
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        cache_key = f"{self.model_name}|{self.device}"
        with _RERANKER_LOCK:
            if cache_key not in _RERANKER_CACHE:
                from sentence_transformers import CrossEncoder

                logger.info("Loading cross-encoder '%s' on %s...", self.model_name, self.device)
                _RERANKER_CACHE[cache_key] = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=self.max_length,
                )
            self._model = _RERANKER_CACHE[cache_key]
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Compute relevance logits for each (query, document) pair in batches."""
        if not documents:
            return []
        model = self._load_model()
        pairs = [(query, doc) for doc in documents]
        scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedDocument],
        *,
        top_k: int = 5,
    ) -> list[RetrievedDocument]:
        """Score candidates, sort descending by relevance, and keep top_k."""
        return rerank_documents(query, candidates, scorer=self, top_k=top_k)


def rerank_documents(
    query: str,
    candidates: list[RetrievedDocument],
    *,
    scorer: PairScorer,
    top_k: int = 5,
) -> list[RetrievedDocument]:
    """Sort RetrievedDocument candidates by cross-encoder relevance scores."""
    if not candidates or top_k <= 0:
        return []
    texts = [doc.text for doc in candidates]
    scores = scorer.score(query, texts)
    if len(scores) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates."
        )

    scored_pairs = sorted(
        zip(candidates, scores),
        key=lambda item: (-float(item[1]), item[0].rank, item[0].chunk_id),
    )[:top_k]

    reranked: list[RetrievedDocument] = []
    for new_rank, (doc, rel_score) in enumerate(scored_pairs, start=1):
        breakdown = dict(doc.score_breakdown)
        breakdown["rerank_score"] = float(rel_score)
        reranked.append(
            RetrievedDocument(
                chunk_id=doc.chunk_id,
                text=doc.text,
                source=doc.source,
                page=doc.page,
                score=float(rel_score),
                rank=new_rank,
                retrieval_method="hybrid_rerank",
                metadata=dict(doc.metadata),
                score_breakdown=breakdown,
            )
        )
    return reranked


class RerankedRetriever:
    """Two-stage retriever: hybrid RRF (top candidate_k) -> cross-encoder (top_k)."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: PairScorer,
        *,
        candidate_k: int = 20,
        default_top_k: int = 5,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.default_top_k = default_top_k
        self.last_latency_ms: float = 0.0
        self.last_latency_breakdown_ms: dict[str, float] = {}

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Fetch top candidate_k via hybrid RRF, rerank, and return top_k."""
        final_k = self.default_top_k if top_k is None else top_k
        fetch_k = max(self.candidate_k, final_k)

        total_start = time.perf_counter()
        h_start = time.perf_counter()
        candidates = self.hybrid_retriever.retrieve(query, top_k=fetch_k, where=where)
        hybrid_ms = (time.perf_counter() - h_start) * 1000.0

        r_start = time.perf_counter()
        results = rerank_documents(query, candidates, scorer=self.reranker, top_k=final_k)
        rerank_ms = (time.perf_counter() - r_start) * 1000.0

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self.last_latency_ms = total_ms
        self.last_latency_breakdown_ms = {
            **self.hybrid_retriever.last_latency_breakdown_ms,
            "hybrid_stage_ms": hybrid_ms,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
        }
        return results

