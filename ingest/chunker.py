"""Tokenizer-aware document chunker respecting BGE's 512-token limit."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

from ingest.document_processor import ProcessedDocument
from ingest.pdf_loader import PageDocument

logger = logging.getLogger("rag_agent_system.ingest.chunker")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class Chunk:
    """Single text chunk preserving full source/page/chunk_id metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


class TokenizerAdapter:
    """Abstraction over a HuggingFace tokenizer with a safe offline fallback."""

    def __init__(self, hf_tokenizer: Any | None = None, model_name: str = "") -> None:
        self._tokenizer = hf_tokenizer
        self.model_name = model_name
        self.using_fallback = hf_tokenizer is None

    def encode(self, text: str) -> list[int]:
        if self._tokenizer is not None:
            return list(self._tokenizer.encode(text, add_special_tokens=False))
        # Conservative whitespace-word fallback when HF tokenizer is unavailable.
        # Uses UTF-8 word/punctuation tokens to stay strictly under subword limits.
        return [idx for idx, _ in enumerate(re.findall(r"\S+", text))]

    def decode(self, token_ids: list[int], original_tokens: list[str] | None = None) -> str:
        if self._tokenizer is not None:
            return self._tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        if original_tokens is not None:
            return " ".join(original_tokens[i] for i in token_ids if 0 <= i < len(original_tokens))
        return ""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        # Conservative ~1.35x multiplier accounts for subword splitting vs whitespace words.
        word_count = len(re.findall(r"\S+", text))
        return max(1, int(word_count * 1.35) + 1)

    def split_text_exact(self, text: str, max_tokens: int, overlap_tokens: int) -> list[tuple[str, int]]:
        """Split a long block into exact token windows strictly <= max_tokens."""
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be strictly less than max_tokens.")

        step = max_tokens - overlap_tokens
        if self._tokenizer is not None:
            token_ids = self._tokenizer.encode(text, add_special_tokens=False)
            if not token_ids:
                return []
            windows: list[tuple[str, int]] = []
            for start in range(0, len(token_ids), step):
                window_ids = token_ids[start : start + max_tokens]
                chunk_text = self._tokenizer.decode(window_ids, skip_special_tokens=True).strip()
                if chunk_text:
                    token_len = len(self._tokenizer.encode(chunk_text, add_special_tokens=False))
                    windows.append((chunk_text, token_len))
                if start + max_tokens >= len(token_ids):
                    break
            return windows

        # Offline fallback: shrink word window conservatively by 1.35 factor
        words = re.findall(r"\S+", text)
        if not words:
            return []
        safe_word_max = max(10, int(max_tokens / 1.35))
        safe_word_overlap = min(int(overlap_tokens / 1.35), safe_word_max - 1)
        word_step = max(1, safe_word_max - safe_word_overlap)
        windows = []
        for start in range(0, len(words), word_step):
            slice_words = words[start : start + safe_word_max]
            chunk_text = " ".join(slice_words).strip()
            if chunk_text:
                windows.append((chunk_text, self.count_tokens(chunk_text)))
            if start + safe_word_max >= len(words):
                break
        return windows


def load_tokenizer_adapter(
    model_name: str = "BAAI/bge-small-en-v1.5",
    *,
    local_files_only: bool = False,
) -> TokenizerAdapter:
    """Load the HuggingFace tokenizer for model_name, falling back cleanly if offline."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        return TokenizerAdapter(hf_tokenizer=tok, model_name=model_name)
    except Exception as exc:
        logger.warning(
            "Could not load HF tokenizer '%s' (%s); using conservative word fallback.",
            model_name,
            exc,
        )
        return TokenizerAdapter(hf_tokenizer=None, model_name=model_name)


class DocumentChunker:
    """Page-preserving, tokenizer-aware chunker with configurable overlap."""

    def __init__(
        self,
        chunk_size_tokens: int = 450,
        chunk_overlap_tokens: int = 75,
        embedding_max_tokens: int = 512,
        special_token_reserve: int = 16,
        tokenizer: TokenizerAdapter | None = None,
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        hard_limit = embedding_max_tokens - special_token_reserve
        if chunk_size_tokens <= 0:
            raise ValueError("chunk_size_tokens must be positive.")
        if chunk_size_tokens > hard_limit:
            raise ValueError(
                f"chunk_size_tokens ({chunk_size_tokens}) exceeds safe limit ({hard_limit}) "
                f"for embedding model max length {embedding_max_tokens}."
            )
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({chunk_overlap_tokens}) must satisfy "
                f"0 <= overlap < chunk_size_tokens ({chunk_size_tokens})."
            )
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.embedding_max_tokens = embedding_max_tokens
        self.hard_limit = hard_limit
        self._tokenizer = tokenizer
        self._model_name = model_name

    @property
    def tokenizer(self) -> TokenizerAdapter:
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer_adapter(self._model_name)
        return self._tokenizer

    def _split_into_units(self, text: str) -> list[str]:
        """Split a page into paragraphs, breaking oversized paragraphs into sentences."""
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if self.tokenizer.count_tokens(para) <= self.chunk_size_tokens:
                units.append(para)
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sentence in sentences:
                if self.tokenizer.count_tokens(sentence) <= self.chunk_size_tokens:
                    units.append(sentence)
                else:
                    # Break oversized single sentence/table into exact token windows
                    windows = self.tokenizer.split_text_exact(
                        sentence,
                        max_tokens=self.chunk_size_tokens,
                        overlap_tokens=self.chunk_overlap_tokens,
                    )
                    units.extend(w_text for w_text, _ in windows)
        return units

    def _pack_units(self, units: list[str]) -> list[tuple[str, int]]:
        """Greedily pack semantic units up to chunk_size_tokens with overlap."""
        packed: list[tuple[str, int]] = []
        current_units: list[str] = []
        current_tokens = 0

        for unit in units:
            unit_tokens = self.tokenizer.count_tokens(unit)
            if not current_units:
                current_units.append(unit)
                current_tokens = unit_tokens
                continue

            candidate_text = "\n\n".join(current_units + [unit])
            candidate_tokens = self.tokenizer.count_tokens(candidate_text)
            if candidate_tokens <= self.chunk_size_tokens:
                current_units.append(unit)
                current_tokens = candidate_tokens
                continue

            # Emit current chunk
            emitted_text = "\n\n".join(current_units).strip()
            emitted_tokens = self.tokenizer.count_tokens(emitted_text)
            if emitted_text:
                if emitted_tokens > self.hard_limit:
                    packed.extend(
                        self.tokenizer.split_text_exact(
                            emitted_text, self.chunk_size_tokens, self.chunk_overlap_tokens
                        )
                    )
                else:
                    packed.append((emitted_text, emitted_tokens))

            # Build overlap tail from trailing units
            overlap_units: list[str] = []
            overlap_tok = 0
            if self.chunk_overlap_tokens > 0:
                for prev in reversed(current_units):
                    prev_tok = self.tokenizer.count_tokens(prev)
                    if overlap_tok + prev_tok <= self.chunk_overlap_tokens:
                        overlap_units.insert(0, prev)
                        overlap_tok += prev_tok
                    elif not overlap_units:
                        # Take exact trailing token slice of the previous unit
                        tail_windows = self.tokenizer.split_text_exact(
                            prev,
                            max_tokens=self.chunk_overlap_tokens,
                            overlap_tokens=0,
                        )
                        if tail_windows:
                            overlap_units = [tail_windows[-1][0]]
                            overlap_tok = tail_windows[-1][1]
                        break
                    else:
                        break

            # Combine overlap + new unit if it fits; otherwise start fresh with unit
            if overlap_units:
                combined = "\n\n".join(overlap_units + [unit])
                combined_tokens = self.tokenizer.count_tokens(combined)
                if combined_tokens <= self.chunk_size_tokens:
                    current_units = overlap_units + [unit]
                    current_tokens = combined_tokens
                else:
                    current_units = [unit]
                    current_tokens = unit_tokens
            else:
                current_units = [unit]
                current_tokens = unit_tokens

        if current_units:
            emitted_text = "\n\n".join(current_units).strip()
            emitted_tokens = self.tokenizer.count_tokens(emitted_text)
            if emitted_text:
                if emitted_tokens > self.hard_limit:
                    packed.extend(
                        self.tokenizer.split_text_exact(
                            emitted_text, self.chunk_size_tokens, self.chunk_overlap_tokens
                        )
                    )
                else:
                    packed.append((emitted_text, emitted_tokens))

        return packed

    def chunk_page(self, page_doc: PageDocument) -> list[Chunk]:
        """Split a single PageDocument into chunks with deterministic IDs."""
        if not page_doc.text.strip():
            return []
        units = self._split_into_units(page_doc.text)
        packed = self._pack_units(units)
        chunks: list[Chunk] = []
        hash_prefix = page_doc.file_hash[:12]

        for idx, (text, token_count) in enumerate(packed):
            chunk_id = f"{hash_prefix}_p{page_doc.page}_c{idx}"
            metadata = {
                "source": page_doc.source,
                "page": int(page_doc.page),
                "chunk_id": chunk_id,
                "file_hash": page_doc.file_hash,
                "chunk_index": idx,
                "token_count": int(token_count),
                "total_pages": int(page_doc.total_pages),
            }
            chunks.append(Chunk(chunk_id=chunk_id, text=text, metadata=metadata))
        return chunks

    def chunk_document(self, processed: ProcessedDocument) -> list[Chunk]:
        """Chunk all pages in a ProcessedDocument."""
        all_chunks: list[Chunk] = []
        for page_doc in processed.pages:
            all_chunks.extend(self.chunk_page(page_doc))
        logger.info(
            "Chunked '%s' into %d chunks (target=%d tokens, overlap=%d, fallback=%s).",
            processed.source,
            len(all_chunks),
            self.chunk_size_tokens,
            self.chunk_overlap_tokens,
            self.tokenizer.using_fallback,
        )
        return all_chunks


def build_chunk_factory(
    chunk_size_tokens: int = 450,
    chunk_overlap_tokens: int = 75,
    embedding_max_tokens: int = 512,
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> Callable[[ProcessedDocument], list[Chunk]]:
    """Return a reusable callable that chunks ProcessedDocument instances."""
    chunker = DocumentChunker(
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        embedding_max_tokens=embedding_max_tokens,
        model_name=model_name,
    )
    return chunker.chunk_document

