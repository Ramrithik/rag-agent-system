"""BM25 sparse keyword retriever synchronized with ChromaDB."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Callable

from rank_bm25 import BM25Okapi

from ingest.chunker import Chunk
from retrieval.models import RetrievedDocument
from retrieval.vector_store import VectorStore

logger = logging.getLogger("rag_agent_system.retrieval.bm25")

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving acronyms, error codes, and hyphenated model IDs."""
    if not text:
        return []
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip("._+-")
        if not cleaned:
            continue
        tokens.append(cleaned)
        # Also emit sub-parts for hyphenated/slashed identifiers (e.g., bge-small -> bge, small)
        if "-" in cleaned or "." in cleaned:
            for part in re.split(r"[-.]", cleaned):
                if len(part) >= 2 and part != cleaned:
                    tokens.append(part)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi retriever synced from a VectorStore or chunk list."""

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        *,
        vector_store: VectorStore | None = None,
        tokenizer: Callable[[str], list[str]] = tokenize_for_bm25,
        default_top_k: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._vector_store = vector_store
        self._tokenizer = tokenizer
        self.default_top_k = default_top_k
        self.k1 = k1
        self.b = b
        self._lock = threading.Lock()
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self.last_latency_ms: float = 0.0

        if chunks is not None:
            self._build_index(chunks)
        elif vector_store is not None:
            self.refresh()

    @classmethod
    def from_vector_store(
        cls,
        vector_store: VectorStore,
        *,
        default_top_k: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Retriever":
        """Build a BM25Retriever populated from every chunk in ChromaDB."""
        return cls(
            vector_store=vector_store,
            default_top_k=default_top_k,
            k1=k1,
            b=b,
        )

    def _build_index(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self._chunks = list(chunks)
            if not self._chunks:
                self._bm25 = None
                return
            tokenized_corpus = [self._tokenizer(c.text) for c in self._chunks]
            # Handle edge case where all chunks tokenize to empty lists
            if not any(tokenized_corpus):
                self._bm25 = None
                return
            self._bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
            logger.info("Built BM25 index over %d chunks.", len(self._chunks))

    def refresh(self) -> int:
        """Rebuild the BM25 index from the linked VectorStore."""
        if self._vector_store is None:
            return len(self._chunks)
        chunks = self._vector_store.get_all_chunks()
        self._build_index(chunks)
        return len(chunks)

    @property
    def corpus_size(self) -> int:
        return len(self._chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
        """Return top-k lexical matches with positive BM25 scores."""
        k = self.default_top_k if top_k is None else top_k
        start = time.perf_counter()

        with self._lock:
            bm25 = self._bm25
            chunks = self._chunks

        if bm25 is None or not chunks or not query or not query.strip():
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0
            return []

        query_tokens = self._tokenizer(query)
        if not query_tokens:
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0
            return []

        scores = bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            (idx for idx, score in enumerate(scores) if float(score) > 0.0),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[: max(1, k)]

        results: list[RetrievedDocument] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = chunks[idx]
            bm25_score = float(scores[idx])
            meta = dict(chunk.metadata)
            results.append(
                RetrievedDocument(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=str(meta.get("source", "unknown")),
                    page=int(meta.get("page", 0)),
                    score=bm25_score,
                    rank=rank,
                    retrieval_method="bm25",
                    metadata=meta,
                    score_breakdown={"bm25": bm25_score},
                )
            )

        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return results

