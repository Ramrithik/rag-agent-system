"""End-to-end PDF ingestion orchestration and document lifecycle management."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import Settings
from ingest.chunker import DocumentChunker
from ingest.document_processor import (
    delete_processed_manifest,
    process_pdf_result,
    save_processed_manifest,
)
from ingest.pdf_loader import (
    PDFValidationError,
    compute_sha256,
    load_pdf_file,
    save_uploaded_pdf,
    validate_pdf_bytes,
)
from retrieval.vector_store import VectorStore

logger = logging.getLogger("rag_agent_system.ingest.pipeline")


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after ingesting a PDF document."""

    status: str  # "ingested", "duplicate_skipped", "no_text", "failed"
    source: str
    file_hash: str
    total_pages: int
    pages_with_text: int
    empty_pages_skipped: list[int]
    chunk_count: int
    message: str
    saved_path: Path | None = None
    manifest_path: Path | None = None


class IngestionPipeline:
    """Validates, loads, cleans, chunks, embeds, and stores uploaded PDFs."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        chunker: DocumentChunker | None = None,
        on_corpus_change: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.chunker = chunker or DocumentChunker(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            embedding_max_tokens=settings.embedding_max_tokens,
            model_name=settings.embedding_model_name,
        )
        self.on_corpus_change = on_corpus_change
        self.settings.ensure_directories()

    def ingest_bytes(self, data: bytes, filename: str) -> IngestionResult:
        """Ingest an uploaded PDF from raw bytes (e.g., Streamlit file_uploader)."""
        try:
            safe_name = validate_pdf_bytes(
                data, filename, max_size_mb=self.settings.max_pdf_size_mb
            )
            file_hash = compute_sha256(data)
            if self.vector_store.has_file_hash(file_hash):
                logger.info("Skipping duplicate PDF '%s' (hash %s).", safe_name, file_hash[:12])
                return IngestionResult(
                    status="duplicate_skipped",
                    source=safe_name,
                    file_hash=file_hash,
                    total_pages=0,
                    pages_with_text=0,
                    empty_pages_skipped=[],
                    chunk_count=0,
                    message=f"'{safe_name}' is already ingested (identical content hash). Skipped duplicate.",
                )

            saved_path, safe_name, file_hash = save_uploaded_pdf(
                data,
                safe_name,
                self.settings.uploads_dir,
                max_size_mb=self.settings.max_pdf_size_mb,
            )
            return self.ingest_file(saved_path, skip_hash_check=True)
        except PDFValidationError as exc:
            return IngestionResult(
                status="failed",
                source=Path(filename).name,
                file_hash="",
                total_pages=0,
                pages_with_text=0,
                empty_pages_skipped=[],
                chunk_count=0,
                message=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error ingesting uploaded PDF '%s'.", filename)
            return IngestionResult(
                status="failed",
                source=Path(filename).name,
                file_hash="",
                total_pages=0,
                pages_with_text=0,
                empty_pages_skipped=[],
                chunk_count=0,
                message=f"Failed to ingest PDF: {exc}",
            )

    def ingest_file(self, path: Path | str, *, skip_hash_check: bool = False) -> IngestionResult:
        """Ingest a PDF file from disk."""
        pdf_path = Path(path)
        try:
            pdf_result = load_pdf_file(
                pdf_path,
                max_size_mb=self.settings.max_pdf_size_mb,
                max_pages=self.settings.max_pdf_pages,
            )
            if not skip_hash_check and self.vector_store.has_file_hash(pdf_result.file_hash):
                return IngestionResult(
                    status="duplicate_skipped",
                    source=pdf_result.source,
                    file_hash=pdf_result.file_hash,
                    total_pages=pdf_result.total_pages,
                    pages_with_text=len(pdf_result.pages),
                    empty_pages_skipped=pdf_result.empty_pages,
                    chunk_count=0,
                    message=f"'{pdf_result.source}' is already ingested (duplicate content).",
                    saved_path=pdf_path,
                )

            processed = process_pdf_result(pdf_result)
            if not processed.pages:
                return IngestionResult(
                    status="no_text",
                    source=processed.source,
                    file_hash=processed.file_hash,
                    total_pages=processed.total_pages,
                    pages_with_text=0,
                    empty_pages_skipped=processed.empty_pages_skipped,
                    chunk_count=0,
                    message=(
                        f"'{processed.source}' contained no extractable text "
                        "(it may be scanned/image-only)."
                    ),
                    saved_path=pdf_path,
                )

            chunks = self.chunker.chunk_document(processed)
            added = self.vector_store.add_chunks(chunks, skip_duplicates=True)
            manifest_path = save_processed_manifest(
                processed, chunk_count=len(chunks), processed_dir=self.settings.processed_dir
            )
            if self.on_corpus_change is not None:
                self.on_corpus_change()

            return IngestionResult(
                status="ingested",
                source=processed.source,
                file_hash=processed.file_hash,
                total_pages=processed.total_pages,
                pages_with_text=len(processed.pages),
                empty_pages_skipped=processed.empty_pages_skipped,
                chunk_count=added,
                message=(
                    f"Ingested '{processed.source}' ({len(processed.pages)}/"
                    f"{processed.total_pages} pages, {added} chunks)."
                ),
                saved_path=pdf_path,
                manifest_path=manifest_path,
            )
        except Exception as exc:
            logger.exception("Ingestion failed for '%s'.", pdf_path.name)
            return IngestionResult(
                status="failed",
                source=pdf_path.name,
                file_hash="",
                total_pages=0,
                pages_with_text=0,
                empty_pages_skipped=[],
                chunk_count=0,
                message=str(exc),
                saved_path=pdf_path,
            )

    def delete_document(self, source: str) -> dict[str, int | bool]:
        """Delete all stored chunks, manifest, and uploaded copy for a filename."""
        docs = {d["source"]: d for d in self.vector_store.list_documents()}
        doc_info = docs.get(source)
        deleted_chunks = self.vector_store.delete_by_source(source)

        manifest_removed = False
        if doc_info and doc_info.get("file_hash"):
            manifest_removed = delete_processed_manifest(
                str(doc_info["file_hash"]), self.settings.processed_dir
            )

        upload_removed = False
        candidate = (self.settings.uploads_dir / Path(source).name).resolve()
        if self.settings.uploads_dir.resolve() in candidate.parents and candidate.is_file():
            candidate.unlink()
            upload_removed = True

        if self.on_corpus_change is not None:
            self.on_corpus_change()

        return {
            "deleted_chunks": deleted_chunks,
            "manifest_removed": manifest_removed,
            "upload_removed": upload_removed,
        }

