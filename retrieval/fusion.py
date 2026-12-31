"""Reciprocal Rank Fusion (RRF) for heterogeneous ranked retrieval lists."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from retrieval.models import RetrievedDocument


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievedDocument]],
    *,
    k: int = 60,
    top_n: int = 20,
) -> list[RetrievedDocument]:
    """Merge ranked candidate lists using RRF: RRF(d) = sum(1 / (k + rank(d))).

    Deduplicates strictly by stable chunk_id and preserves component ranks/scores.
    """
    if k <= 0:
        raise ValueError(f"RRF constant k must be positive, got {k}.")
    if top_n <= 0:
        return []

    rrf_scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}
    docs_by_id: dict[str, RetrievedDocument] = {}
    breakdowns: dict[str, dict[str, float]] = {}

    for method_name, docs in ranked_lists.items():
        seen_in_list: set[str] = set()
        for position, doc in enumerate(docs, start=1):
            cid = doc.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)

            contribution = 1.0 / (k + position)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + contribution
            best_ranks[cid] = min(best_ranks.get(cid, position), position)

            if cid not in docs_by_id:
                docs_by_id[cid] = doc
                breakdowns[cid] = {}

            breakdowns[cid][f"{method_name}_score"] = float(doc.score)
            breakdowns[cid][f"{method_name}_rank"] = float(position)
            breakdowns[cid][f"{method_name}_rrf"] = float(contribution)

    sorted_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: (-rrf_scores[cid], best_ranks[cid], cid),
    )[:top_n]

    fused: list[RetrievedDocument] = []
    for final_rank, cid in enumerate(sorted_ids, start=1):
        base = docs_by_id[cid]
        detail = dict(breakdowns[cid])
        detail["rrf_score"] = rrf_scores[cid]
        fused.append(
            RetrievedDocument(
                chunk_id=base.chunk_id,
                text=base.text,
                source=base.source,
                page=base.page,
                score=rrf_scores[cid],
                rank=final_rank,
                retrieval_method="hybrid",
                metadata=dict(base.metadata),
                score_breakdown=detail,
            )
        )
    return fused

