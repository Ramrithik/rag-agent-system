"""Phase 4 tests: cross-encoder reranking logic and two-stage pipeline."""

from __future__ import annotations

import pytest

from retrieval.models import RetrievedDocument
from retrieval.reranker import RerankedRetriever, rerank_documents


class KeywordPairScorer:
    """Deterministic stub scorer mimicking cross-encoder logit ordering."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_words = set(query.lower().split())
        scores: list[float] = []
        for doc in documents:
            overlap = sum(1 for w in doc.lower().split() if w in q_words)
            scores.append(float(overlap * 3.0) - 2.0)
        return scores


def test_rerank_documents_reorders_and_keeps_top_k() -> None:
    candidates = [
        RetrievedDocument("c1", "bananas apples oranges", "f.pdf", 1, 0.032, 1, "hybrid", score_breakdown={"rrf_score": 0.032}),
        RetrievedDocument("c2", "hybrid reranking cross encoder improves precision", "f.pdf", 2, 0.025, 2, "hybrid", score_breakdown={"rrf_score": 0.025}),
        RetrievedDocument("c3", "reranking with cross encoder", "f.pdf", 3, 0.020, 3, "hybrid", score_breakdown={"rrf_score": 0.020}),
    ]
    reranked = rerank_documents(
        "cross encoder reranking precision",
        candidates,
        scorer=KeywordPairScorer(),
        top_k=2,
    )
    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rank == 1
    assert reranked[0].retrieval_method == "hybrid_rerank"
    assert "rrf_score" in reranked[0].score_breakdown
    assert "rerank_score" in reranked[0].score_breakdown
    assert reranked[1].chunk_id == "c3"


def test_reranked_retriever_fetches_candidate_pool_before_trimming() -> None:
    seen_top_k: list[int | None] = []

    class StubHybrid:
        last_latency_breakdown_ms = {"dense_ms": 1.0, "bm25_ms": 0.5, "fusion_ms": 0.2}

        def retrieve(self, query: str, top_k: int | None = None, *, where=None):
            seen_top_k.append(top_k)
            return [
                RetrievedDocument(f"c{i}", f"chunk {i} " + ("exact match" if i == 15 else "noise"), "d.pdf", i, 1.0 / (60 + i), i, "hybrid")
                for i in range(1, 21)
            ]

    rr = RerankedRetriever(StubHybrid(), KeywordPairScorer(), candidate_k=20, default_top_k=5)
    out = rr.retrieve("exact match", top_k=5)
    assert seen_top_k == [20]
    assert len(out) == 5
    assert out[0].chunk_id == "c15"
    assert "rerank_ms" in rr.last_latency_breakdown_ms


def test_rerank_mismatched_score_length_raises() -> None:
    class BadScorer:
        def score(self, query: str, documents: list[str]) -> list[float]:
            return [1.0]  # wrong length

    candidates = [
        RetrievedDocument("c1", "text 1", "a.pdf", 1, 0.5, 1),
        RetrievedDocument("c2", "text 2", "a.pdf", 2, 0.4, 2),
    ]
    with pytest.raises(RuntimeError, match="returned 1 scores for 2"):
        rerank_documents("q", candidates, scorer=BadScorer(), top_k=2)

