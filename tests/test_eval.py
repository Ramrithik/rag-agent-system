"""Phase 3 tests: evaluation dataset, metrics math, and honest failure handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from config import Settings
from eval.corpus_builder import build_sample_corpus_pdf
from eval.dataset import DEFAULT_EVAL_SAMPLES, load_dataset, save_dataset
from eval.evaluator import evaluate_retriever
from eval.metrics import (
    REQUIRED_RESULT_COLUMNS,
    build_comparison_figure,
    build_comparison_table,
    comparison_table_to_markdown,
    compute_latency_stats,
    summarize_results_df,
)
from ingest.pdf_loader import load_pdf_file
from retrieval.models import RetrievedDocument


def test_default_dataset_size_and_categories(tmp_path: Path) -> None:
    assert 30 <= len(DEFAULT_EVAL_SAMPLES) <= 50
    cats = {s.category for s in DEFAULT_EVAL_SAMPLES}
    assert {"easy", "medium", "difficult", "multi_page", "contextual", "unanswerable"}.issubset(cats)

    j_path, c_path = save_dataset(
        DEFAULT_EVAL_SAMPLES,
        json_path=tmp_path / "ds.json",
        csv_path=tmp_path / "ds.csv",
    )
    from_json = load_dataset(j_path)
    from_csv = load_dataset(c_path)
    assert len(from_json) == len(DEFAULT_EVAL_SAMPLES)
    assert len(from_csv) == len(DEFAULT_EVAL_SAMPLES)
    assert from_json[0].question == from_csv[0].question
    assert from_csv[-1].answerable is False


def test_sample_corpus_pdf_has_exact_ten_pages(tmp_path: Path) -> None:
    pdf_path = build_sample_corpus_pdf(tmp_path / "handbook.pdf")
    loaded = load_pdf_file(pdf_path)
    assert loaded.total_pages == 10
    assert len(loaded.pages) == 10
    assert "Retrieval-Augmented Generation" in loaded.pages[0].text
    assert "prompt-injection" in loaded.pages[9].text.lower()


def test_latency_percentiles_math() -> None:
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats["count"] == 5
    assert stats["avg_ms"] == 40.0
    assert stats["p50_ms"] == 30.0
    assert stats["p95_ms"] == float(np.percentile([10, 20, 30, 40, 100], 95))


def test_missing_api_key_marks_evaluation_failed_without_fake_scores(tmp_path: Path) -> None:
    cfg = Settings(
        groq_api_key="",
        data_dir=tmp_path / "data",
        chroma_db_dir=tmp_path / "chroma_db",
        sqlite_db_path=tmp_path / "data" / "mem.sqlite",
        eval_results_dir=tmp_path / "eval" / "results",
    )

    class DummyRetriever:
        def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
            return []

    res = evaluate_retriever(
        config_name="dense",
        retriever=DummyRetriever(),
        samples=DEFAULT_EVAL_SAMPLES[:3],
        settings=cfg,
        run_tag="test_missing_key",
    )
    assert res.status == "failed"
    assert res.csv_path.is_file()
    df = pd.read_csv(res.csv_path)
    assert list(df.columns) == REQUIRED_RESULT_COLUMNS
    assert (df["status"] == "failed").all()
    assert df["context_precision"].isna().all()
    assert df["faithfulness"].isna().all()


def test_evaluator_records_real_metric_outputs_and_partial_api_failures(tmp_path: Path) -> None:
    cfg = Settings(
        groq_api_key="test-placeholder-not-real",
        data_dir=tmp_path / "data",
        chroma_db_dir=tmp_path / "chroma_db",
        sqlite_db_path=tmp_path / "data" / "mem.sqlite",
        eval_results_dir=tmp_path / "eval" / "results",
    )

    class StubRetriever:
        def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
            return [
                RetrievedDocument(
                    chunk_id="c1",
                    text="RAG combines parametric LMs with external retrieval.",
                    source="handbook.pdf",
                    page=1,
                    score=0.9,
                    rank=1,
                )
            ]

    class StubLLM:
        def invoke(self, messages):
            return SimpleNamespace(content="RAG combines language models with retrieval (handbook.pdf, p. 1).")

    class OkMetric:
        def __init__(self, val: float) -> None:
            self.val = val

        async def ascore(self, **kwargs):
            return SimpleNamespace(value=self.val)

    class FailingMetric:
        async def ascore(self, **kwargs):
            raise RuntimeError("Rate limit 429")

    def ok_factory(_settings):
        return {
            "context_precision": OkMetric(0.85),
            "context_recall": OkMetric(0.90),
            "faithfulness": OkMetric(0.95),
            "answer_relevancy": OkMetric(0.88),
        }

    ok_res = evaluate_retriever(
        config_name="dense",
        retriever=StubRetriever(),
        samples=DEFAULT_EVAL_SAMPLES[:2],
        settings=cfg,
        llm=StubLLM(),
        metrics_factory=ok_factory,
        run_tag="stub_ok",
    )
    assert ok_res.status == "ok"
    assert abs(ok_res.summary["metrics"]["faithfulness"] - 0.95) < 1e-6

    def partial_factory(_settings):
        return {
            "context_precision": OkMetric(0.80),
            "context_recall": FailingMetric(),
            "faithfulness": OkMetric(0.90),
            "answer_relevancy": OkMetric(0.75),
        }

    part_res = evaluate_retriever(
        config_name="hybrid",
        retriever=StubRetriever(),
        samples=DEFAULT_EVAL_SAMPLES[:1],
        settings=cfg,
        llm=StubLLM(),
        metrics_factory=partial_factory,
        run_tag="stub_partial",
    )
    assert part_res.status == "partial"
    assert part_res.dataframe["context_recall"].isna().all()
    assert "429" in part_res.dataframe["error"].iloc[0]

    comp = build_comparison_table({"dense": ok_res.dataframe, "hybrid": part_res.dataframe})
    md = comparison_table_to_markdown(comp)
    assert "Dense" in md and "Hybrid" in md
    fig_q = build_comparison_figure(comp, kind="quality")
    fig_l = build_comparison_figure(comp, kind="latency")
    assert len(fig_q.data) == 2
    assert len(fig_l.data) == 2
    summary = summarize_results_df(ok_res.dataframe)
    assert summary["succeeded"] == 2

