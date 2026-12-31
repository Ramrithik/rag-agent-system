"""Phase 1 tests: configuration, validation, redaction, and LLM factory."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

import config
from config import SecretRedactingFilter, Settings, configure_langsmith, create_groq_llm


def test_settings_defaults_are_valid() -> None:
    cfg = Settings(
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        chunk_size_tokens=450,
        chunk_overlap_tokens=75,
        default_retrieval_mode="hybrid_rerank",
        default_top_k=5,
        hybrid_candidate_k=20,
        agent_max_tool_calls=6,
        agent_max_iterations=12,
    )
    assert cfg.validate(require_groq_key=False) == []
    assert cfg.chunk_size_tokens < cfg.embedding_max_tokens


def test_settings_require_groq_key_validation() -> None:
    cfg = Settings(groq_api_key="")
    errors = cfg.validate(require_groq_key=True)
    assert any("GROQ_API_KEY" in err for err in errors)


def test_chunk_size_cannot_exceed_embedding_limit() -> None:
    cfg = Settings(chunk_size_tokens=512, chunk_overlap_tokens=50)
    errors = cfg.validate()
    assert any("512" in err for err in errors)


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    cfg = Settings(chunk_size_tokens=400, chunk_overlap_tokens=400)
    errors = cfg.validate()
    assert any("CHUNK_OVERLAP_TOKENS" in err for err in errors)


def test_safe_summary_never_exposes_api_keys() -> None:
    fake_groq = "gsk_1234567890abcdefghijklmnop"
    fake_ls = "lsv2_pt_1234567890abcdefghijklmnop"
    cfg = Settings(groq_api_key=fake_groq, langchain_api_key=fake_ls, langchain_tracing_v2=True)
    summary = cfg.safe_summary()
    rendered = str(summary)
    assert fake_groq not in rendered
    assert fake_ls not in rendered
    assert summary["groq_api_key"] == "configured"
    assert summary["langsmith_tracing"] == "enabled"


def test_secret_redacting_filter_masks_tokens() -> None:
    fake_groq = "gsk_ABCDEF1234567890XYZ"
    flt = SecretRedactingFilter([fake_groq])
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Error calling API with key %s",
        args=(fake_groq,),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert fake_groq not in str(record.args)


def test_configure_langsmith_disables_when_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    cfg = Settings(langchain_tracing_v2=True, langchain_api_key="")
    enabled = configure_langsmith(cfg)
    assert enabled is False
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_create_groq_llm_raises_clear_error_without_key() -> None:
    cfg = Settings(groq_api_key="")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        create_groq_llm(cfg)


def test_ensure_directories_creates_paths(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        chroma_db_dir=tmp_path / "chroma_db",
        sqlite_db_path=tmp_path / "db" / "memory.sqlite",
        eval_results_dir=tmp_path / "eval" / "results",
    )
    cfg.ensure_directories()
    assert cfg.uploads_dir.is_dir()
    assert cfg.processed_dir.is_dir()
    assert cfg.chroma_db_dir.is_dir()
    assert cfg.sqlite_db_path.parent.is_dir()
    assert cfg.eval_results_dir.is_dir()


def test_project_root_is_valid() -> None:
    assert (config.PROJECT_ROOT / "config.py").is_file()

