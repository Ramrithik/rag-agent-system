"""Factory assembling synchronized Dense, BM25, Hybrid, and Reranked retrievers."""

from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from ingest.embedding import BGEEmbeddingModel, Embedder
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker, PairScorer, RerankedRetriever
from retrieval.vector_store import VectorStore


@dataclass
class RetrievalSuite:
    """Container holding all synchronized retrieval components."""

    vector_store: VectorStore
    dense: DenseRetriever
    bm25: BM25Retriever
    hybrid: HybridRetriever
    hybrid_rerank: RerankedRetriever
    reranker: PairScorer

    def get(self, mode: str):
        """Return the retriever matching mode ('dense', 'hybrid', 'hybrid_rerank')."""
        normalized = mode.strip().lower()
        mapping = {
            "dense": self.dense,
            "hybrid": self.hybrid,
            "hybrid_rerank": self.hybrid_rerank,
        }
        if normalized not in mapping:
            raise ValueError(f"Unknown retrieval mode {mode!r}. Expected one of {tuple(mapping)}.")
        return mapping[normalized]

    def refresh_sparse_index(self) -> int:
        """Rebuild the BM25 index to match the latest ChromaDB collection state."""
        return self.bm25.refresh()


def build_retrieval_suite(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    reranker: PairScorer | None = None,
    top_k: int | None = None,
) -> RetrievalSuite:
    """Construct a complete, synchronized retrieval suite from settings."""
    settings.ensure_directories()
    active_embedder = embedder or BGEEmbeddingModel(
        model_name=settings.embedding_model_name,
        max_seq_length=settings.embedding_max_tokens,
    )
    store = VectorStore(
        persist_dir=settings.chroma_db_dir,
        embedder=active_embedder,
        collection_name=settings.chroma_collection_name,
    )
    k = settings.default_top_k if top_k is None else top_k
    dense = DenseRetriever(store, default_top_k=k)
    bm25 = BM25Retriever.from_vector_store(store, default_top_k=settings.hybrid_candidate_k)
    hybrid = HybridRetriever(
        dense,
        bm25,
        candidate_k=settings.hybrid_candidate_k,
        rrf_k=settings.rrf_k,
        default_top_k=k,
    )
    active_reranker = reranker or CrossEncoderReranker(
        model_name=settings.reranker_model_name,
        batch_size=settings.reranker_batch_size,
    )
    hybrid_rerank = RerankedRetriever(
        hybrid,
        active_reranker,
        candidate_k=settings.hybrid_candidate_k,
        default_top_k=k,
    )
    return RetrievalSuite(
        vector_store=store,
        dense=dense,
        bm25=bm25,
        hybrid=hybrid,
        hybrid_rerank=hybrid_rerank,
        reranker=active_reranker,
    )

