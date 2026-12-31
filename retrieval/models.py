"""Shared data models for retrieval results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedDocument:
    """Standardized retrieved chunk representation across all retrievers."""

    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    rank: int = 0
    retrieval_method: str = "dense"
    metadata: dict[str, Any] = field(default_factory=dict)
    score_breakdown: dict[str, float] = field(default_factory=dict)

    def to_citation(self) -> dict[str, Any]:
        """Return citation-ready dictionary for UI and API responses."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "score": round(float(self.score), 6),
            "rank": self.rank,
            "retrieval_method": self.retrieval_method,
            "excerpt": self.text,
            "score_breakdown": {k: round(float(v), 6) for k, v in self.score_breakdown.items()},
        }

