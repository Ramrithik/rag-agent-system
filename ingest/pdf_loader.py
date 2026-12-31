"""Safe PDF loading with validation, hashing, and page-level extraction."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger("rag_agent_system.ingest.pdf_loader")

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_PDF_MAGIC = b"%PDF-"


class PDFValidationError(ValueError):
    """Raised when an uploaded or supplied file fails PDF validation checks."""


class PDFLoadError(RuntimeError):
    """Raised when a PDF cannot be parsed or decrypted safely."""


@dataclass(frozen=True)
class PageDocument:
    """Extracted text and provenance metadata for a single PDF page."""

    source: str
    page: int  # 1-indexed page number
    text: str
    file_hash: str
    total_pages: int


@dataclass(frozen=True)
class PDFLoadResult:
    """Result of loading a PDF document including empty/error diagnostics."""

    source: str
    file_hash: str
    total_pages: int
    pages: list[PageDocument]
    empty_pages: list[int]


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters while keeping readability."""
    base = Path(filename).name.strip()
    if not base:
        raise PDFValidationError("Filename cannot be empty.")
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:180]


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(data: bytes, filename: str, max_size_mb: int = 25) -> str:
    """Validate extension, non-empty payload, size limit, and PDF magic header."""
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError(f"Unsupported file type for {filename!r}. Only .pdf files are allowed.")
    if not data:
        raise PDFValidationError(f"File {filename!r} is empty (0 bytes).")
    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        size_mb = len(data) / (1024 * 1024)
        raise PDFValidationError(
            f"File {filename!r} is {size_mb:.2f} MB, exceeding the {max_size_mb} MB limit."
        )
    if _PDF_MAGIC not in data[:1024]:
        raise PDFValidationError(
            f"File {filename!r} does not have a valid PDF header and may be corrupted or spoofed."
        )
    return sanitize_filename(filename)


def save_uploaded_pdf(
    file_bytes: bytes,
    filename: str,
    uploads_dir: Path,
    max_size_mb: int = 25,
) -> tuple[Path, str, str]:
    """Validate and persist an uploaded PDF file safely inside uploads_dir.

    Returns (saved_path, safe_filename, sha256_hash).
    """
    safe_name = validate_pdf_bytes(file_bytes, filename, max_size_mb=max_size_mb)
    file_hash = compute_sha256(file_bytes)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    target = (uploads_dir / safe_name).resolve()
    if uploads_dir.resolve() not in target.parents:
        raise PDFValidationError("Invalid upload destination path detected.")
    target.write_bytes(file_bytes)
    return target, safe_name, file_hash


def _extract_from_bytes(
    data: bytes,
    source: str,
    *,
    max_size_mb: int = 25,
    max_pages: int = 500,
) -> PDFLoadResult:
    safe_source = validate_pdf_bytes(data, source, max_size_mb=max_size_mb)
    file_hash = compute_sha256(data)

    try:
        reader = PdfReader(BytesIO(data), strict=False)
    except (PdfReadError, OSError, ValueError, Exception) as exc:
        raise PDFLoadError(f"Failed to parse PDF {safe_source!r}: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFLoadError(
                    f"PDF {safe_source!r} is password-protected and cannot be ingested."
                )
        except PDFLoadError:
            raise
        except Exception as exc:
            raise PDFLoadError(
                f"Failed to decrypt PDF {safe_source!r}: {exc}"
            ) from exc

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFLoadError(f"Could not read page count for {safe_source!r}: {exc}") from exc

    if total_pages == 0:
        raise PDFLoadError(f"PDF {safe_source!r} contains 0 pages.")
    if total_pages > max_pages:
        raise PDFValidationError(
            f"PDF {safe_source!r} has {total_pages} pages, exceeding the {max_pages}-page limit."
        )

    pages: list[PageDocument] = []
    empty_pages: list[int] = []
    for idx, page_obj in enumerate(reader.pages, start=1):
        try:
            raw_text = page_obj.extract_text() or ""
        except Exception as exc:
            logger.warning("Skipping unreadable page %d in %s: %s", idx, safe_source, exc)
            empty_pages.append(idx)
            continue

        if not raw_text.strip():
            empty_pages.append(idx)
            continue

        pages.append(
            PageDocument(
                source=safe_source,
                page=idx,
                text=raw_text,
                file_hash=file_hash,
                total_pages=total_pages,
            )
        )

    logger.info(
        "Loaded PDF '%s': %d total pages, %d with text, %d empty.",
        safe_source,
        total_pages,
        len(pages),
        len(empty_pages),
    )
    return PDFLoadResult(
        source=safe_source,
        file_hash=file_hash,
        total_pages=total_pages,
        pages=pages,
        empty_pages=empty_pages,
    )


def load_pdf_file(
    path: Path | str,
    *,
    max_size_mb: int = 25,
    max_pages: int = 500,
) -> PDFLoadResult:
    """Load and extract page-wise text from a PDF file on disk."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    data = pdf_path.read_bytes()
    return _extract_from_bytes(
        data,
        pdf_path.name,
        max_size_mb=max_size_mb,
        max_pages=max_pages,
    )


def load_pdf_stream(
    stream: BinaryIO,
    filename: str,
    *,
    max_size_mb: int = 25,
    max_pages: int = 500,
) -> PDFLoadResult:
    """Load and extract page-wise text from an uploaded binary stream."""
    data = stream.read()
    return _extract_from_bytes(
        data,
        filename,
        max_size_mb=max_size_mb,
        max_pages=max_pages,
    )

