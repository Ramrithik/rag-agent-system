"""Dense semantic retriever backed by ChromaDB and BGE embeddings."""

from __future__ import annotations

import time
from typing import Any

from retrieval.models import RetrievedDocument
from retrieval.vector_store import VectorStore


class DenseRetriever:
    """Retrieves top-k semantically similar chunks using ChromaDB."""

    def __init__(self, vector_store: VectorStore, default_top_k: int = 5) -> None:
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.last_latency_ms: float = 0.0

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Run dense vector similarity search and record retrieval latency."""
        k = self.default_top_k if top_k is None else top_k
        start = time.perf_counter()
        results = self.vector_store.similarity_search(query, top_k=k, where=where)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        for idx, doc in enumerate(results, start=1):
            doc.rank = idx
            doc.retrieval_method = "dense"
        return results

