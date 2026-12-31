"""Embedding generation using BAAI/bge-small-en-v1.5 with CPU batching."""

from __future__ import annotations

import logging
import threading
from typing import Protocol

logger = logging.getLogger("rag_agent_system.ingest.embedding")

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

class Embedder(Protocol):
    """Protocol implemented by both SentenceTransformer and test embedders."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...

_MODEL_CACHE: dict[str, object] = {}
_CACHE_LOCK = threading.Lock()

def warmup_ml_imports() -> None:
    """Import torch/accelerate/transformers sequentially to prevent circular-import races."""
    with _CACHE_LOCK:
        try:
            import accelerate.big_modeling
        except Exception:
            pass
        import transformers
        import sentence_transformers

class BGEEmbeddingModel:
    """Lazy-loaded SentenceTransformers embedding model enforcing max 512 tokens."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        max_seq_length: int = 512,
        batch_size: int = 32,
        device: str = "cpu",
        normalize_embeddings: bool = True,
        use_query_instruction: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.use_query_instruction = use_query_instruction
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        cache_key = f"{self.model_name}|{self.device}"
        with _CACHE_LOCK:
            if cache_key not in _MODEL_CACHE:
                try:
                    import accelerate.big_modeling
                except Exception:
                    pass
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model '%s' on %s...", self.model_name, self.device)
                model = SentenceTransformer(self.model_name, device=self.device)
                model.max_seq_length = self.max_seq_length
                _MODEL_CACHE[cache_key] = model
            self._model = _MODEL_CACHE[cache_key]
        return self._model

    @property
    def tokenizer(self):
        """Expose underlying HuggingFace tokenizer for token-aware chunking."""
        return self._load_model().tokenizer

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document chunks in batches with normalization."""
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a search query using BGE's recommended retrieval prefix."""
        text = query.strip()
        if not text:
            raise ValueError("Query text cannot be empty.")
        if self.use_query_instruction and "bge-" in self.model_name.lower():
            text = f"{BGE_QUERY_INSTRUCTION}{text}"
        model = self._load_model()
        vector = model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )[0]
        return vector.tolist()

