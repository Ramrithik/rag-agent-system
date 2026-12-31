"""Persistent ChromaDB vector store with deduplication and per-file deletion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from ingest.chunker import Chunk
from ingest.embedding import Embedder
from retrieval.models import RetrievedDocument

logger = logging.getLogger("rag_agent_system.retrieval.vector_store")


class VectorStore:
    """ChromaDB wrapper storing chunks, metadata, and embeddings persistently."""

    def __init__(
        self,
        persist_dir: Path | str,
        embedder: Embedder,
        collection_name: str = "rag_documents",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        """Total number of chunks stored in the collection."""
        return int(self._collection.count())

    def has_file_hash(self, file_hash: str) -> bool:
        """Return True if any chunk with the given SHA-256 file hash already exists."""
        if not file_hash or self.count == 0:
            return False
        res = self._collection.get(where={"file_hash": file_hash}, limit=1, include=[])
        return bool(res.get("ids"))

    def has_source(self, source: str) -> bool:
        """Return True if any chunk from the given filename already exists."""
        if not source or self.count == 0:
            return False
        res = self._collection.get(where={"source": source}, limit=1, include=[])
        return bool(res.get("ids"))

    def add_chunks(
        self,
        chunks: list[Chunk],
        *,
        skip_duplicates: bool = True,
        batch_size: int = 64,
    ) -> int:
        """Embed and persist chunks, avoiding duplicate chunk IDs."""
        if not chunks:
            return 0

        to_add = chunks
        if skip_duplicates and self.count > 0:
            candidate_ids = [c.chunk_id for c in chunks]
            existing = self._collection.get(ids=candidate_ids, include=[])
            existing_ids = set(existing.get("ids") or [])
            to_add = [c for c in chunks if c.chunk_id not in existing_ids]

        if not to_add:
            logger.info("No new chunks to add (all %d already present).", len(chunks))
            return 0

        added = 0
        for start in range(0, len(to_add), batch_size):
            batch = to_add[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.embedder.embed_documents(texts)
            ids = [c.chunk_id for c in batch]
            metadatas = [dict(c.metadata) for c in batch]
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            added += len(batch)

        logger.info("Stored %d chunks in ChromaDB collection '%s'.", added, self.collection_name)
        return added

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        *,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve top-k chunks ordered by cosine similarity."""
        if not query or not query.strip():
            return []
        total = self.count
        if total == 0:
            return []

        effective_k = min(max(1, top_k), total)
        query_embedding = self.embedder.embed_query(query)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": effective_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self._collection.query(**query_kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedDocument] = []
        for rank, (chunk_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, distances), start=1
        ):
            meta_dict = dict(meta or {})
            similarity = float(1.0 - float(dist))
            results.append(
                RetrievedDocument(
                    chunk_id=str(meta_dict.get("chunk_id", chunk_id)),
                    text=str(text or ""),
                    source=str(meta_dict.get("source", "unknown")),
                    page=int(meta_dict.get("page", 0)),
                    score=similarity,
                    rank=rank,
                    retrieval_method="dense",
                    metadata=meta_dict,
                    score_breakdown={"dense_cosine": similarity},
                )
            )
        return results

    def get_all_chunks(self) -> list[Chunk]:
        """Load every chunk from the collection (used to synchronize BM25)."""
        if self.count == 0:
            return []
        raw = self._collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        chunks: list[Chunk] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            meta_dict = dict(meta or {})
            chunks.append(
                Chunk(
                    chunk_id=str(meta_dict.get("chunk_id", chunk_id)),
                    text=str(text or ""),
                    metadata=meta_dict,
                )
            )
        return chunks

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate unique uploaded documents stored in the collection."""
        chunks = self.get_all_chunks()
        grouped: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            meta = chunk.metadata
            source = str(meta.get("source", "unknown"))
            entry = grouped.setdefault(
                source,
                {
                    "source": source,
                    "file_hash": str(meta.get("file_hash", "")),
                    "total_pages": int(meta.get("total_pages", 0)),
                    "chunk_count": 0,
                    "pages_indexed": set(),
                },
            )
            entry["chunk_count"] += 1
            if "page" in meta:
                entry["pages_indexed"].add(int(meta["page"]))

        result = []
        for item in grouped.values():
            result.append(
                {
                    "source": item["source"],
                    "file_hash": item["file_hash"],
                    "total_pages": item["total_pages"],
                    "chunk_count": item["chunk_count"],
                    "pages_indexed": sorted(item["pages_indexed"]),
                }
            )
        result.sort(key=lambda d: d["source"].lower())
        return result

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks belonging to the specified filename."""
        if not source or self.count == 0:
            return 0
        existing = self._collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        logger.info("Deleted %d chunks belonging to '%s'.", len(ids), source)
        return len(ids)

    def reset_collection(self) -> None:
        """Delete and recreate the collection (useful for isolated benchmarks/tests)."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

