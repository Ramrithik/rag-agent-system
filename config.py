"""Centralized configuration, validation, and secret-safe logging setup."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _load_streamlit_secrets() -> None:
    """Populate missing env vars from Streamlit Community Cloud secrets when running there."""
    try:
        import streamlit as st

        if not hasattr(st, "secrets"):
            return
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[key] = str(value)
    except Exception:
        # Safe no-op when running outside Streamlit or when no secrets.toml exists.
        return


_load_streamlit_secrets()

_VALID_RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")
_KEY_PATTERN = re.compile(
    r"(gsk_[A-Za-z0-9]{10,}|lsv2_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9_-]{10,})"
)


def _resolve_path(raw: str, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def _get_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if val < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {val}.")
    return val


def _get_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if val < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {val}.")
    return val


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips known API key patterns and configured secrets."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secrets or []) if s and len(s) >= 8]

    def _redact(self, value: str) -> str:
        redacted = _KEY_PATTERN.sub("[REDACTED_KEY]", value)
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables and defaults."""

    # LLM
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        or "openai/gpt-oss-120b"
    )
    groq_temperature: float = field(default_factory=lambda: _get_float("GROQ_TEMPERATURE", 0.0))
    groq_request_timeout: float = field(
        default_factory=lambda: _get_float("GROQ_REQUEST_TIMEOUT", 60.0, minimum=1.0)
    )
    groq_max_retries: int = field(default_factory=lambda: _get_int("GROQ_MAX_RETRIES", 2, minimum=0))

    # LangSmith / Observability
    langchain_api_key: str = field(
        default_factory=lambda: (
            os.getenv("LANGCHAIN_API_KEY", "").strip()
            or os.getenv("LANGSMITH_API_KEY", "").strip()
        )
    )
    langchain_tracing_v2: bool = field(
        default_factory=lambda: _get_bool("LANGCHAIN_TRACING_V2", False)
    )
    langchain_project: str = field(
        default_factory=lambda: os.getenv("LANGCHAIN_PROJECT", "Advanced-RAG-Agent").strip()
        or "Advanced-RAG-Agent"
    )

    # Embeddings & Chunking
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5").strip()
    )
    embedding_max_tokens: int = 512
    chunk_size_tokens: int = field(
        default_factory=lambda: _get_int("CHUNK_SIZE_TOKENS", 450, minimum=50)
    )
    chunk_overlap_tokens: int = field(
        default_factory=lambda: _get_int("CHUNK_OVERLAP_TOKENS", 75, minimum=0)
    )
    max_pdf_size_mb: int = field(default_factory=lambda: _get_int("MAX_PDF_SIZE_MB", 25, minimum=1))
    max_pdf_pages: int = field(default_factory=lambda: _get_int("MAX_PDF_PAGES", 500, minimum=1))

    # Retrieval & Reranking
    chroma_collection_name: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "rag_documents").strip()
        or "rag_documents"
    )
    default_retrieval_mode: str = field(
        default_factory=lambda: os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid_rerank").strip().lower()
    )
    default_top_k: int = field(default_factory=lambda: _get_int("DEFAULT_TOP_K", 5, minimum=1))
    hybrid_candidate_k: int = field(
        default_factory=lambda: _get_int("HYBRID_CANDIDATE_K", 20, minimum=1)
    )
    rrf_k: int = field(default_factory=lambda: _get_int("RRF_K", 60, minimum=1))
    reranker_model_name: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip()
    )
    reranker_batch_size: int = field(
        default_factory=lambda: _get_int("RERANKER_BATCH_SIZE", 16, minimum=1)
    )

    # Agent safety
    agent_max_tool_calls: int = field(
        default_factory=lambda: _get_int("AGENT_MAX_TOOL_CALLS", 6, minimum=1)
    )
    agent_max_iterations: int = field(
        default_factory=lambda: _get_int("AGENT_MAX_ITERATIONS", 12, minimum=2)
    )
    tool_timeout_seconds: float = field(
        default_factory=lambda: _get_float("TOOL_TIMEOUT_SECONDS", 20.0, minimum=1.0)
    )
    web_search_max_results: int = field(
        default_factory=lambda: _get_int("WEB_SEARCH_MAX_RESULTS", 5, minimum=1)
    )

    # Paths
    data_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("DATA_DIR", "data")))
    chroma_db_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("CHROMA_DB_DIR", "chroma_db"))
    )
    sqlite_db_path: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("SQLITE_DB_PATH", "data/agent_memory.sqlite")
        )
    )
    eval_results_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("EVAL_RESULTS_DIR", "eval/results"))
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def langsmith_enabled(self) -> bool:
        return self.langchain_tracing_v2 and bool(self.langchain_api_key)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.processed_dir,
            self.chroma_db_dir,
            self.eval_results_dir,
            self.sqlite_db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def validate(self, require_groq_key: bool = False) -> list[str]:
        """Validate settings and return a list of actionable error messages."""
        errors: list[str] = []

        if require_groq_key and not self.groq_api_key:
            errors.append(
                "GROQ_API_KEY is not set. Add it to your .env file (see .env.example) "
                "or export it in your environment."
            )
        if not self.groq_model:
            errors.append("GROQ_MODEL must not be empty (e.g., llama-3.3-70b-versatile).")
        if self.chunk_size_tokens >= self.embedding_max_tokens:
            errors.append(
                f"CHUNK_SIZE_TOKENS ({self.chunk_size_tokens}) must be strictly less than "
                f"the embedding model limit ({self.embedding_max_tokens} tokens) to leave room "
                "for special tokens."
            )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            errors.append(
                f"CHUNK_OVERLAP_TOKENS ({self.chunk_overlap_tokens}) must be smaller than "
                f"CHUNK_SIZE_TOKENS ({self.chunk_size_tokens})."
            )
        if self.default_retrieval_mode not in _VALID_RETRIEVAL_MODES:
            errors.append(
                f"DEFAULT_RETRIEVAL_MODE ({self.default_retrieval_mode!r}) must be one of "
                f"{_VALID_RETRIEVAL_MODES}."
            )
        if self.hybrid_candidate_k < self.default_top_k:
            errors.append(
                f"HYBRID_CANDIDATE_K ({self.hybrid_candidate_k}) should be >= "
                f"DEFAULT_TOP_K ({self.default_top_k})."
            )
        if self.agent_max_iterations < self.agent_max_tool_calls + 2:
            errors.append(
                f"AGENT_MAX_ITERATIONS ({self.agent_max_iterations}) should be at least "
                "AGENT_MAX_TOOL_CALLS + 2 to allow final answer synthesis."
            )
        return errors

    def safe_summary(self) -> dict[str, Any]:
        """Return a non-secret summary suitable for logs or UI diagnostics."""
        return {
            "groq_api_key": "configured" if self.has_groq_key else "missing",
            "groq_model": self.groq_model,
            "langsmith_tracing": "enabled" if self.langsmith_enabled else "disabled",
            "langchain_project": self.langchain_project,
            "embedding_model": self.embedding_model_name,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "default_retrieval_mode": self.default_retrieval_mode,
            "default_top_k": self.default_top_k,
            "hybrid_candidate_k": self.hybrid_candidate_k,
            "rrf_k": self.rrf_k,
            "reranker_model": self.reranker_model_name,
            "max_pdf_size_mb": self.max_pdf_size_mb,
            "agent_max_tool_calls": self.agent_max_tool_calls,
            "agent_max_iterations": self.agent_max_iterations,
        }


def get_settings(reload_env: bool = False) -> Settings:
    """Return a Settings instance, optionally reloading .env first."""
    if reload_env:
        load_dotenv(PROJECT_ROOT / ".env", override=True)
    return Settings()


def setup_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure application logging with secret redaction."""
    cfg = settings or get_settings()
    level = getattr(logging, cfg.log_level, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)

    secrets = [cfg.groq_api_key, cfg.langchain_api_key]
    redactor = SecretRedactingFilter(secrets)
    for handler in root.handlers:
        handler.filters = [f for f in handler.filters if not isinstance(f, SecretRedactingFilter)]
        handler.addFilter(redactor)

    return logging.getLogger("rag_agent_system")


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Enable LangSmith tracing only when a valid API key is present.

    Prevents spurious 401 errors when LANGCHAIN_TRACING_V2=true is left set
    without credentials. Returns True if tracing is active.
    """
    cfg = settings or get_settings()
    logger = logging.getLogger("rag_agent_system.observability")

    if cfg.langchain_tracing_v2 and not cfg.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
        logger.info("LangSmith tracing disabled because LANGCHAIN_API_KEY is not configured.")
        return False

    if cfg.langsmith_enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = cfg.langchain_project
        os.environ["LANGSMITH_PROJECT"] = cfg.langchain_project
        os.environ["LANGCHAIN_API_KEY"] = cfg.langchain_api_key
        os.environ["LANGSMITH_API_KEY"] = cfg.langchain_api_key
        logger.info("LangSmith tracing enabled for project '%s'.", cfg.langchain_project)
        return True

    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    return False


def create_groq_llm(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model_override: str | None = None,
) -> Any:
    """Create and return a configured ChatGroq client.

    Raises RuntimeError with an actionable message if GROQ_API_KEY is missing.
    """
    cfg = settings or get_settings()
    errors = cfg.validate(require_groq_key=True)
    if errors:
        raise RuntimeError("Invalid configuration:\n- " + "\n- ".join(errors))

    from langchain_groq import ChatGroq

    kwargs: dict[str, Any] = {
        "api_key": cfg.groq_api_key,
        "model": model_override or cfg.groq_model,
        "temperature": cfg.groq_temperature if temperature is None else temperature,
        "timeout": cfg.groq_request_timeout,
        "max_retries": cfg.groq_max_retries,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatGroq(**kwargs)


def run_groq_smoke_test(prompt: str = "Reply with a single short sentence confirming you are online.") -> str:
    """Run a single Groq API smoke test and return the model response text."""
    cfg = get_settings()
    setup_logging(cfg)
    configure_langsmith(cfg)
    llm = create_groq_llm(cfg)
    response = llm.invoke(prompt)
    return str(getattr(response, "content", response))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Configuration utilities for Advanced RAG System.")
    parser.add_argument("--check", action="store_true", help="Print safe config summary and validate.")
    parser.add_argument("--smoke-test", action="store_true", help="Send one test prompt to Groq.")
    args = parser.parse_args()

    cfg = get_settings()
    setup_logging(cfg)
    cfg.ensure_directories()

    if args.check or not args.smoke_test:
        print("Configuration summary (secrets redacted):")
        for k, v in cfg.safe_summary().items():
            print(f"  {k}: {v}")
        errs = cfg.validate(require_groq_key=False)
        if errs:
            print("\nValidation errors:")
            for err in errs:
                print(f"  - {err}")
            raise SystemExit(1)
        print("\nStructural configuration: OK")

    if args.smoke_test:
        try:
            reply = run_groq_smoke_test()
            print(f"\nGroq smoke test succeeded:\n{reply}")
        except Exception as exc:
            print(f"\nGroq smoke test failed: {exc}")
            raise SystemExit(1)

