"""Phase 2 tests: PDF loading, processing, chunking, vector store, and basic RAG."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from fpdf import FPDF

from config import Settings
from ingest.chunker import DocumentChunker, TokenizerAdapter
from ingest.document_processor import clean_text, process_pdf_result
from ingest.pdf_loader import (
    PDFLoadError,
    PDFValidationError,
    load_pdf_file,
    sanitize_filename,
    validate_pdf_bytes,
)
from ingest.pipeline import IngestionPipeline
from retrieval.dense_retriever import DenseRetriever
from retrieval.rag_chain import (
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_MESSAGE,
    format_context_with_citations,
    generate_grounded_answer,
)
from retrieval.vector_store import VectorStore


class DeterministicHashEmbedder:
    """Fast, offline deterministic bag-of-words hash embedder for unit tests."""

    model_name = "test-hash-embedder"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in text.lower().split():
            cleaned = "".join(ch for ch in token if ch.isalnum())
            if not cleaned:
                continue
            digest = hashlib.md5(cleaned.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


def _build_pdf(path: Path, pages: list[str | None]) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=11)
    for page_text in pages:
        pdf.add_page()
        if page_text:
            pdf.multi_cell(0, 7, page_text)
    pdf.output(str(path))
    return path


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        chroma_db_dir=tmp_path / "chroma_db",
        sqlite_db_path=tmp_path / "data" / "mem.sqlite",
        eval_results_dir=tmp_path / "eval" / "results",
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
    )


def test_sanitize_filename_blocks_traversal() -> None:
    assert sanitize_filename("../../secret/my report?.pdf") == "my report_.pdf"
    assert sanitize_filename("notes") == "notes.pdf"


def test_validate_pdf_rejects_bad_inputs() -> None:
    with pytest.raises(PDFValidationError, match="Only .pdf"):
        validate_pdf_bytes(b"%PDF-1.4 data", "notes.txt")
    with pytest.raises(PDFValidationError, match="empty"):
        validate_pdf_bytes(b"", "empty.pdf")
    with pytest.raises(PDFValidationError, match="valid PDF header"):
        validate_pdf_bytes(b"not a real pdf payload", "fake.pdf")
    with pytest.raises(PDFValidationError, match="limit"):
        validate_pdf_bytes(b"%PDF-1.4" + b"a" * (2 * 1024 * 1024), "big.pdf", max_size_mb=1)


def test_pdf_loader_preserves_page_numbers_and_skips_empty_pages(tmp_path: Path) -> None:
    pdf_path = _build_pdf(
        tmp_path / "sample.pdf",
        [
            "Page one discusses cloud computing architecture and scalability.",
            None,
            "Page three explains hybrid retrieval with BM25 and vector search.",
        ],
    )
    res = load_pdf_file(pdf_path)
    assert res.source == "sample.pdf"
    assert res.total_pages == 3
    assert res.empty_pages == [2]
    assert [p.page for p in res.pages] == [1, 3]
    assert "cloud computing" in res.pages[0].text
    assert "BM25" in res.pages[1].text


def test_corrupted_pdf_raises_pdf_load_error(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"%PDF-1.7\n<<<totally corrupted binary garbage>>>")
    with pytest.raises(PDFLoadError):
        load_pdf_file(bad)


def test_clean_text_normalizes_whitespace_and_hyphenation() -> None:
    raw = "Intro-\nduction\x00   to   \u00a0RAG.\r\n\r\n\r\n\r\nSecond   line."
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "Introduction to RAG." in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned.endswith("Second line.")


def test_chunker_respects_token_limit_and_preserves_metadata(tmp_path: Path) -> None:
    long_text = " ".join(
        [f"Sentence {i} explains retrieval augmented generation and indexing." for i in range(60)]
    )
    pdf_path = _build_pdf(tmp_path / "long.pdf", [long_text, "Second page summary."])
    loaded = load_pdf_file(pdf_path)
    processed = process_pdf_result(loaded)

    tokenizer = TokenizerAdapter(hf_tokenizer=None, model_name="fallback")
    chunker = DocumentChunker(
        chunk_size_tokens=100,
        chunk_overlap_tokens=20,
        embedding_max_tokens=512,
        tokenizer=tokenizer,
    )
    chunks = chunker.chunk_document(processed)
    assert len(chunks) >= 3
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        assert chunk.metadata["source"] == "long.pdf"
        assert 1 <= chunk.metadata["page"] <= loaded.total_pages
        assert chunk.metadata["chunk_id"] == chunk.chunk_id
        assert tokenizer.count_tokens(chunk.text) <= 496


def test_chunker_rejects_oversized_chunk_setting() -> None:
    with pytest.raises(ValueError, match="exceeds safe limit"):
        DocumentChunker(chunk_size_tokens=510, chunk_overlap_tokens=50, embedding_max_tokens=512)


def test_vector_store_persist_dedup_search_and_delete(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = DeterministicHashEmbedder()
    store = VectorStore(settings.chroma_db_dir, embedder, collection_name="test_col")
    chunker = DocumentChunker(
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        tokenizer=TokenizerAdapter(hf_tokenizer=None),
    )
    pipeline = IngestionPipeline(settings, store, chunker=chunker)

    pdf_path = _build_pdf(
        tmp_path / "rag_guide.pdf",
        [
            "ChromaDB stores dense vector embeddings for semantic similarity search.",
            "Kubernetes orchestrates containers across distributed cloud clusters.",
        ],
    )
    pdf_bytes = pdf_path.read_bytes()

    first = pipeline.ingest_bytes(pdf_bytes, "rag_guide.pdf")
    assert first.status == "ingested"
    assert first.chunk_count == 2
    assert store.count == 2

    # Duplicate upload skipped
    dup = pipeline.ingest_bytes(pdf_bytes, "rag_guide_copy.pdf")
    assert dup.status == "duplicate_skipped"
    assert store.count == 2

    # Persistence check: reload store from disk
    reloaded_store = VectorStore(settings.chroma_db_dir, embedder, collection_name="test_col")
    assert reloaded_store.count == 2
    retriever = DenseRetriever(reloaded_store, default_top_k=2)
    hits = retriever.retrieve("dense vector embeddings ChromaDB")
    assert hits
    assert hits[0].source == "rag_guide.pdf"
    assert hits[0].page == 1

    # Delete by source removes chunks, manifest, and upload
    delete_report = pipeline.delete_document("rag_guide.pdf")
    assert delete_report["deleted_chunks"] == 2
    assert reloaded_store.count == 0
    assert reloaded_store.list_documents() == []


def test_grounded_rag_answer_and_unanswerable(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = DeterministicHashEmbedder()
    store = VectorStore(settings.chroma_db_dir, embedder, collection_name="rag_col")
    chunker = DocumentChunker(
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        tokenizer=TokenizerAdapter(hf_tokenizer=None),
    )
    pipeline = IngestionPipeline(settings, store, chunker=chunker)
    retriever = DenseRetriever(store, default_top_k=5)

    class FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            assert messages[0].content == GROUNDED_SYSTEM_PROMPT
            assert "<document_context>" in messages[1].content
            return SimpleNamespace(content="RRF merges ranked lists (handbook.pdf, p. 1).")

    # Empty store -> explicit insufficient context without invoking LLM
    fake_llm = FakeLLM()
    empty_resp = generate_grounded_answer("What is RRF?", retriever, fake_llm)
    assert empty_resp.insufficient_context is True
    assert empty_resp.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert fake_llm.calls == 0

    pdf_path = _build_pdf(
        tmp_path / "handbook.pdf",
        ["Reciprocal Rank Fusion combines dense and sparse rankings cleanly."],
    )
    pipeline.ingest_file(pdf_path)

    resp = generate_grounded_answer("What is RRF?", retriever, fake_llm)
    assert resp.insufficient_context is False
    assert "handbook.pdf" in resp.answer
    assert resp.sources[0]["source"] == "handbook.pdf"
    assert resp.sources[0]["page"] == 1
    formatted = format_context_with_citations(resp.retrieved_chunks)
    assert "<document_context>" in formatted and "Page: 1" in formatted

