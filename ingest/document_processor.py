"""Text cleaning, normalization, and processed document persistence."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ingest.pdf_loader import PDFLoadResult, PageDocument

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class ProcessedDocument:
    """Cleaned page-wise document ready for tokenizer-aware chunking."""

    source: str
    file_hash: str
    total_pages: int
    pages: list[PageDocument]
    empty_pages_skipped: list[int]
    total_characters: int


def clean_text(text: str) -> str:
    """Normalize Unicode, remove control characters, dehyphenate, and tidy whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CTRL_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _HYPHEN_BREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _HORIZONTAL_WS_RE.sub(" ", cleaned)
    cleaned = _TRAILING_SPACE_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def process_pdf_result(pdf_result: PDFLoadResult) -> ProcessedDocument:
    """Clean every extracted page while preserving filename, page numbers, and hash."""
    cleaned_pages: list[PageDocument] = []
    skipped_pages: list[int] = list(pdf_result.empty_pages)
    total_chars = 0

    for page_doc in pdf_result.pages:
        cleaned = clean_text(page_doc.text)
        if not cleaned:
            if page_doc.page not in skipped_pages:
                skipped_pages.append(page_doc.page)
            continue
        cleaned_pages.append(
            PageDocument(
                source=page_doc.source,
                page=page_doc.page,
                text=cleaned,
                file_hash=page_doc.file_hash,
                total_pages=page_doc.total_pages,
            )
        )
        total_chars += len(cleaned)

    skipped_pages.sort()
    return ProcessedDocument(
        source=pdf_result.source,
        file_hash=pdf_result.file_hash,
        total_pages=pdf_result.total_pages,
        pages=cleaned_pages,
        empty_pages_skipped=skipped_pages,
        total_characters=total_chars,
    )


def save_processed_manifest(
    processed: ProcessedDocument,
    chunk_count: int,
    processed_dir: Path,
) -> Path:
    """Save a JSON audit manifest for an ingested PDF inside data/processed/."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / f"{processed.file_hash[:12]}.json"
    payload: dict[str, Any] = {
        "source": processed.source,
        "file_hash": processed.file_hash,
        "total_pages": processed.total_pages,
        "pages_with_text": len(processed.pages),
        "empty_pages_skipped": processed.empty_pages_skipped,
        "total_characters": processed.total_characters,
        "chunk_count": chunk_count,
        "pages": [asdict(p) for p in processed.pages],
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def delete_processed_manifest(file_hash: str, processed_dir: Path) -> bool:
    """Remove a processed JSON manifest by file hash if present."""
    manifest_path = processed_dir / f"{file_hash[:12]}.json"
    if manifest_path.is_file():
        manifest_path.unlink()
        return True
    return False

