"""Phase 4 tests: BM25 retrieval, Reciprocal Rank Fusion, and hybrid pipeline."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from config import Settings
from ingest.chunker import Chunk
from retrieval.bm25_retriever import BM25Retriever, tokenize_for_bm25
from retrieval.dense_retriever import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import RetrievedDocument
from retrieval.vector_store import VectorStore


class SimpleEmbedder:
    model_name = "simple-test"

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * 64
        for tok in tokenize_for_bm25(text):
            d = hashlib.md5(tok.encode("utf-8")).digest()
            vec[int.from_bytes(d[:2], "big") % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_bm25_retriever_exact_code_matching() -> None:
    chunks = [
        Chunk("c1", "Kubernetes cluster error ERR-5092 occurs during ingress TLS handshake.", {"source": "ops.pdf", "page": 1}),
        Chunk("c2", "Python virtual environments isolate project dependencies cleanly.", {"source": "dev.pdf", "page": 2}),
        Chunk("c3", "Cloud deployment separates stateless frontends from stateful storage.", {"source": "cloud.pdf", "page": 3}),
    ]
    bm25 = BM25Retriever(chunks=chunks, default_top_k=2)
    hits = bm25.retrieve("ERR-5092 ingress TLS")
    assert len(hits) >= 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].retrieval_method == "bm25"
    assert hits[0].source == "ops.pdf"
    assert hits[0].page == 1

    # Unmatched terms should return empty list, not zero-scored noise
    assert bm25.retrieve("zzzz_nonexistent_token_xyz") == []


def test_rrf_formula_deduplicates_and_rewards_consensus() -> None:
    d_a = RetrievedDocument("A", "alpha", "f.pdf", 1, 0.9, 1, "dense")
    d_b = RetrievedDocument("B", "beta", "f.pdf", 2, 0.8, 2, "dense")
    d_c = RetrievedDocument("C", "gamma", "f.pdf", 3, 0.7, 3, "dense")

    b_b = RetrievedDocument("B", "beta", "f.pdf", 2, 12.0, 1, "bm25")
    b_d = RetrievedDocument("D", "delta", "f.pdf", 4, 9.0, 2, "bm25")
    b_a = RetrievedDocument("A", "alpha", "f.pdf", 1, 7.0, 3, "bm25")

    fused = reciprocal_rank_fusion({"dense": [d_a, d_b, d_c], "bm25": [b_b, b_d, b_a]}, k=60, top_n=10)
    ids = [d.chunk_id for d in fused]
    # No duplicates
    assert len(ids) == len(set(ids)) == 4
    # A: 1/61 + 1/63; B: 1/62 + 1/61 -> B must beat A!
    assert ids[0] == "B"
    assert ids[1] == "A"
    expected_b = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs(fused[0].score - expected_b) < 1e-12
    assert fused[0].score_breakdown["dense_rank"] == 2.0
    assert fused[0].score_breakdown["bm25_rank"] == 1.0


def test_hybrid_retriever_syncs_after_deletion(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", chroma_db_dir=tmp_path / "chroma")
    store = VectorStore(settings.chroma_db_dir, SimpleEmbedder(), collection_name="hyb_test")
    chunks = [
        Chunk("h1", "Reciprocal Rank Fusion merges dense and sparse rankings.", {"source": "a.pdf", "page": 1, "chunk_id": "h1", "file_hash": "aaa"}),
        Chunk("h2", "BM25 uses k1 and b for term saturation and length norm.", {"source": "b.pdf", "page": 2, "chunk_id": "h2", "file_hash": "bbb"}),
    ]
    store.add_chunks(chunks)

    dense = DenseRetriever(store, default_top_k=5)
    bm25 = BM25Retriever.from_vector_store(store, default_top_k=5)
    hybrid = HybridRetriever(dense, bm25, candidate_k=10, rrf_k=60, default_top_k=2)

    hits = hybrid.retrieve("Reciprocal Rank Fusion BM25")
    assert {h.chunk_id for h in hits} == {"h1", "h2"}
    assert "dense_ms" in hybrid.last_latency_breakdown_ms

    # Delete b.pdf and refresh BM25 -> stale chunk must disappear!
    store.delete_by_source("b.pdf")
    bm25.refresh()
    after_delete = hybrid.retrieve("BM25 k1 saturation")
    assert all(h.source != "b.pdf" for h in after_delete)

