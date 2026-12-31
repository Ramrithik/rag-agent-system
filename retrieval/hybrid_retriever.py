"""Hybrid retriever combining Dense (ChromaDB) and Sparse (BM25) via RRF."""

from __future__ import annotations

import time
from typing import Any

from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.models import RetrievedDocument


class HybridRetriever:
    """Two-leg dense + BM25 retriever fused using Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
        default_top_k: int = 5,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.default_top_k = default_top_k
        self.last_latency_breakdown_ms: dict[str, float] = {}
        self.last_latency_ms: float = 0.0

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Run dense and BM25 retrieval, deduplicate, and fuse with RRF."""
        final_k = self.default_top_k if top_k is None else top_k
        fetch_k = max(self.candidate_k, final_k)

        total_start = time.perf_counter()

        d_start = time.perf_counter()
        dense_hits = self.dense_retriever.retrieve(query, top_k=fetch_k, where=where)
        dense_ms = (time.perf_counter() - d_start) * 1000.0

        b_start = time.perf_counter()
        bm25_hits = self.bm25_retriever.retrieve(query, top_k=fetch_k)
        if where and "source" in where:
            allowed_source = where["source"]
            bm25_hits = [d for d in bm25_hits if d.source == allowed_source]
        bm25_ms = (time.perf_counter() - b_start) * 1000.0

        f_start = time.perf_counter()
        fused = reciprocal_rank_fusion(
            {"dense": dense_hits, "bm25": bm25_hits},
            k=self.rrf_k,
            top_n=final_k,
        )
        fusion_ms = (time.perf_counter() - f_start) * 1000.0

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self.last_latency_ms = total_ms
        self.last_latency_breakdown_ms = {
            "dense_ms": dense_ms,
            "bm25_ms": bm25_ms,
            "fusion_ms": fusion_ms,
            "total_ms": total_ms,
        }
        return fused

