"""RAGAS v2 evaluation runner and multi-configuration benchmarking harness."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from config import Settings, create_groq_llm
from eval.dataset import EvalSample, load_dataset
from eval.metrics import (
    REQUIRED_RESULT_COLUMNS,
    build_comparison_table,
    comparison_table_to_markdown,
    summarize_results_df,
)
from retrieval.rag_chain import RetrieverProtocol, generate_grounded_answer

logger = logging.getLogger("rag_agent_system.eval.evaluator")


@dataclass
class EvaluationRunResult:
    """Output bundle from evaluating a single retrieval configuration."""

    config_name: str
    status: str  # "ok", "partial", "failed"
    csv_path: Path
    dataframe: pd.DataFrame
    summary: dict[str, Any]
    error_message: str = ""


def _build_ragas_components(
    settings: Settings,
    *,
    model_override: str | None = None,
    relevancy_strictness: int = 3,
):
    """Instantiate modern RAGAS 0.4.x judge LLM (Groq) and local BGE embeddings."""
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    # Groq exposes an OpenAI-compatible chat completions endpoint.
    async_client = AsyncOpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=settings.groq_request_timeout,
        max_retries=settings.groq_max_retries,
    )
    judge_llm = llm_factory(
        model_override or settings.groq_model,
        provider="openai",
        client=async_client,
        mode=instructor.Mode.JSON,
        temperature=0.0,
    )
    embeddings = HuggingFaceEmbeddings(
        model=settings.embedding_model_name,
        device="cpu",
        normalize_embeddings=True,
    )
    return {
        "context_precision": ContextPrecisionWithReference(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=judge_llm, embeddings=embeddings, strictness=max(1, relevancy_strictness)
        ),
    }


async def _score_sample_async(
    metrics: dict[str, Any],
    *,
    question: str,
    expected_answer: str,
    generated_answer: str,
    contexts: list[str],
) -> tuple[dict[str, float | None], list[str]]:
    """Score one sample with RAGAS metrics, recording errors instead of fabricating values."""
    scores: dict[str, float | None] = {
        "context_precision": None,
        "context_recall": None,
        "faithfulness": None,
        "answer_relevancy": None,
    }
    errors: list[str] = []

    if not contexts:
        return scores, ["No retrieved contexts supplied to RAGAS scorer."]

    calls = [
        (
            "context_precision",
            metrics["context_precision"].ascore(
                user_input=question,
                reference=expected_answer,
                retrieved_contexts=contexts,
            ),
        ),
        (
            "context_recall",
            metrics["context_recall"].ascore(
                user_input=question,
                retrieved_contexts=contexts,
                reference=expected_answer,
            ),
        ),
        (
            "faithfulness",
            metrics["faithfulness"].ascore(
                user_input=question,
                response=generated_answer,
                retrieved_contexts=contexts,
            ),
        ),
        (
            "answer_relevancy",
            metrics["answer_relevancy"].ascore(
                user_input=question,
                response=generated_answer,
            ),
        ),
    ]
    for name, coro in calls:
        try:
            metric_result = await coro
            val = float(metric_result.value)
            scores[name] = val if np.isfinite(val) else None
            if scores[name] is None:
                errors.append(f"{name}: non-finite score")
        except Exception as exc:
            scores[name] = None
            errors.append(f"{name}: {exc}")
    return scores, errors


def _save_failed_run(
    config_name: str,
    samples: list[EvalSample],
    results_dir: Path,
    error_message: str,
    run_tag: str | None = None,
) -> EvaluationRunResult:
    """Persist an honest failed CSV record with NaN metrics (never fabricated scores)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    stamp = run_tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f"ragas_{config_name}_{stamp}.csv"

    rows = [
        {
            "config_name": config_name,
            "question_id": s.id,
            "category": s.category,
            "difficulty": s.difficulty,
            "question": s.question,
            "expected_answer": s.expected_answer,
            "generated_answer": "",
            "retrieved_contexts": "[]",
            "context_precision": np.nan,
            "context_recall": np.nan,
            "faithfulness": np.nan,
            "answer_relevancy": np.nan,
            "execution_time_ms": np.nan,
            "retrieval_latency_ms": np.nan,
            "generation_latency_ms": np.nan,
            "status": "failed",
            "error": error_message,
            "timestamp": ts,
        }
        for s in samples
    ]
    df = pd.DataFrame(rows, columns=REQUIRED_RESULT_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return EvaluationRunResult(
        config_name=config_name,
        status="failed",
        csv_path=csv_path,
        dataframe=df,
        summary=summarize_results_df(df),
        error_message=error_message,
    )


def evaluate_retriever(
    *,
    config_name: str,
    retriever: RetrieverProtocol,
    samples: list[EvalSample],
    settings: Settings,
    top_k: int = 5,
    llm: Any | None = None,
    metrics_factory: Callable[[Settings], dict[str, Any]] | None = None,
    model_override: str | None = None,
    relevancy_strictness: int = 3,
    delay_seconds: float = 0.0,
    resume: bool = False,
    run_tag: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> EvaluationRunResult:
    """Evaluate a retrieval pipeline using Groq generation and RAGAS 0.4.x metrics.

    Never fabricates scores: missing credentials or API errors produce status='failed'
    rows with empty/NaN metric columns. Supports incremental checkpoint/resume.
    """
    settings.ensure_directories()
    if llm is None and not settings.has_groq_key:
        msg = (
            "GROQ_API_KEY is not configured. Cannot run live RAGAS evaluation without "
            "a Groq LLM API key. Evaluation marked as failed (no scores fabricated)."
        )
        logger.warning(msg)
        return _save_failed_run(config_name, samples, settings.eval_results_dir, msg, run_tag=run_tag)

    try:
        active_llm = (
            llm
            if llm is not None
            else create_groq_llm(settings, temperature=0.0, model_override=model_override)
        )
        if metrics_factory is not None:
            metrics = metrics_factory(settings)
        else:
            metrics = _build_ragas_components(
                settings,
                model_override=model_override,
                relevancy_strictness=relevancy_strictness,
            )
    except Exception as exc:
        msg = f"Failed to initialize evaluation LLM or RAGAS metrics: {exc}"
        logger.exception(msg)
        return _save_failed_run(config_name, samples, settings.eval_results_dir, msg, run_tag=run_tag)

    ts_start = datetime.now(timezone.utc)
    stamp = run_tag or ts_start.strftime("%Y%m%d_%H%M%S")
    csv_path = settings.eval_results_dir / f"ragas_{config_name}_{stamp}.csv"

    existing_ok: dict[str, dict[str, Any]] = {}
    if resume and csv_path.is_file():
        try:
            prev_df = pd.read_csv(csv_path)
            for rec in prev_df.to_dict(orient="records"):
                if str(rec.get("status", "")).lower() == "ok":
                    existing_ok[str(rec["question_id"])] = rec
            logger.info("Resuming %s (%s): reusing %d completed rows.", config_name, stamp, len(existing_ok))
        except Exception as exc:
            logger.warning("Could not resume from %s: %s", csv_path, exc)

    rows: list[dict[str, Any]] = []
    total = len(samples)
    for idx, sample in enumerate(samples, start=1):
        if progress_callback:
            progress_callback(idx, total, sample.id)

        if sample.id in existing_ok:
            rows.append(existing_ok[sample.id])
            print(f"[{config_name}] [{idx:02d}/{total:02d}] {sample.id} -> reused (ok)", flush=True)
            continue

        row_start = time.perf_counter()
        generated_answer = ""
        contexts: list[str] = []
        retrieval_ms = float("nan")
        generation_ms = float("nan")
        scores: dict[str, float | None] = {
            "context_precision": None,
            "context_recall": None,
            "faithfulness": None,
            "answer_relevancy": None,
        }
        row_errors: list[str] = []

        try:
            rag_resp = generate_grounded_answer(
                sample.question,
                retriever,
                active_llm,
                top_k=top_k,
                retrieval_mode=config_name,
            )
            generated_answer = rag_resp.answer
            contexts = [chunk.text for chunk in rag_resp.retrieved_chunks]
            retrieval_ms = rag_resp.retrieval_latency_ms
            generation_ms = rag_resp.generation_latency_ms

            scores, metric_errors = asyncio.run(
                _score_sample_async(
                    metrics,
                    question=sample.question,
                    expected_answer=sample.expected_answer,
                    generated_answer=generated_answer,
                    contexts=contexts,
                )
            )
            row_errors.extend(metric_errors)
        except Exception as exc:
            logger.warning("Evaluation failed on %s (%s): %s", sample.id, config_name, exc)
            row_errors.append(str(exc))

        exec_ms = (time.perf_counter() - row_start) * 1000.0
        has_all_scores = all(scores[k] is not None for k in scores)
        status = "ok" if (has_all_scores and not row_errors) else (
            "partial" if any(scores[k] is not None for k in scores) else "failed"
        )

        row_record = {
            "config_name": config_name,
            "question_id": sample.id,
            "category": sample.category,
            "difficulty": sample.difficulty,
            "question": sample.question,
            "expected_answer": sample.expected_answer,
            "generated_answer": generated_answer,
            "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
            "context_precision": scores["context_precision"] if scores["context_precision"] is not None else np.nan,
            "context_recall": scores["context_recall"] if scores["context_recall"] is not None else np.nan,
            "faithfulness": scores["faithfulness"] if scores["faithfulness"] is not None else np.nan,
            "answer_relevancy": scores["answer_relevancy"] if scores["answer_relevancy"] is not None else np.nan,
            "execution_time_ms": round(exec_ms, 2),
            "retrieval_latency_ms": round(retrieval_ms, 2) if np.isfinite(retrieval_ms) else np.nan,
            "generation_latency_ms": round(generation_ms, 2) if np.isfinite(generation_ms) else np.nan,
            "status": status,
            "error": "; ".join(row_errors),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        rows.append(row_record)
        # Incremental flush after every question so no completed work is ever lost.
        pd.DataFrame(rows, columns=REQUIRED_RESULT_COLUMNS).to_csv(csv_path, index=False, encoding="utf-8")
        print(
            f"[{config_name}] [{idx:02d}/{total:02d}] {sample.id} ({status}) "
            f"CP={scores['context_precision']} CR={scores['context_recall']} "
            f"F={scores['faithfulness']} AR={scores['answer_relevancy']} ({exec_ms:.0f} ms)",
            flush=True,
        )
        if delay_seconds > 0 and idx < total:
            time.sleep(delay_seconds)

    df = pd.DataFrame(rows, columns=REQUIRED_RESULT_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    summary = summarize_results_df(df)

    if summary["failed"] == 0:
        overall_status = "ok"
    elif summary["succeeded"] > 0 or any(v is not None for v in summary["metrics"].values()):
        overall_status = "partial"
    else:
        overall_status = "failed"

    logger.info("Saved %s evaluation results (%s) to %s.", config_name, overall_status, csv_path)
    return EvaluationRunResult(
        config_name=config_name,
        status=overall_status,
        csv_path=csv_path,
        dataframe=df,
        summary=summary,
        error_message="" if overall_status == "ok" else f"{summary['failed']}/{total} rows had errors.",
    )


def benchmark_configurations(
    *,
    retrievers: dict[str, RetrieverProtocol],
    samples: list[EvalSample],
    settings: Settings,
    top_k: int = 5,
    llm: Any | None = None,
    metrics_factory: Callable[[Settings], dict[str, Any]] | None = None,
    model_override: str | None = None,
    relevancy_strictness: int = 3,
    delay_seconds: float = 0.0,
    resume: bool = False,
    run_tag: str | None = None,
) -> tuple[dict[str, EvaluationRunResult], pd.DataFrame, Path]:
    """Run the same evaluation dataset across Dense, Hybrid, and Hybrid+Reranker."""
    stamp = run_tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: dict[str, EvaluationRunResult] = {}
    dfs: dict[str, pd.DataFrame] = {}

    for name, retriever in retrievers.items():
        run_res = evaluate_retriever(
            config_name=name,
            retriever=retriever,
            samples=samples,
            settings=settings,
            top_k=top_k,
            llm=llm,
            metrics_factory=metrics_factory,
            model_override=model_override,
            relevancy_strictness=relevancy_strictness,
            delay_seconds=delay_seconds,
            resume=resume,
            run_tag=stamp,
        )
        results[name] = run_res
        dfs[name] = run_res.dataframe

    comparison_df = build_comparison_table(dfs)
    comp_path = settings.eval_results_dir / f"retrieval_comparison_{stamp}.csv"
    comparison_df.to_csv(comp_path, index=False, encoding="utf-8")

    md_path = settings.eval_results_dir / f"retrieval_comparison_{stamp}.md"
    md_path.write_text(comparison_table_to_markdown(comparison_df) + "\n", encoding="utf-8")
    return results, comparison_df, comp_path


def run_cli_benchmark(
    *,
    dataset_path: Path | None = None,
    configs: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
    top_k: int = 5,
    model_override: str | None = None,
    relevancy_strictness: int = 3,
    delay_seconds: float = 0.0,
    run_tag: str | None = None,
    resume: bool = False,
) -> None:
    """CLI entry point to ingest the sample corpus and benchmark retrieval configs."""
    from config import get_settings, setup_logging
    from eval.corpus_builder import build_sample_corpus_pdf
    from ingest.embedding import BGEEmbeddingModel
    from ingest.pipeline import IngestionPipeline
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.dense_retriever import DenseRetriever
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.reranker import CrossEncoderReranker, RerankedRetriever
    from retrieval.vector_store import VectorStore

    cfg = get_settings()
    setup_logging(cfg)
    cfg.ensure_directories()

    corpus_pdf = build_sample_corpus_pdf()
    embedder = BGEEmbeddingModel(cfg.embedding_model_name, max_seq_length=cfg.embedding_max_tokens)
    store = VectorStore(cfg.chroma_db_dir, embedder, collection_name=cfg.chroma_collection_name)
    pipeline = IngestionPipeline(cfg, store)
    if not store.has_source(corpus_pdf.name):
        res = pipeline.ingest_file(corpus_pdf)
        print(f"Sample corpus ingestion: {res.message}")

    samples = load_dataset(dataset_path) if dataset_path else load_dataset()
    if ids:
        id_set = set(ids)
        samples = [s for s in samples if s.id in id_set]
    if limit is not None and limit > 0:
        samples = samples[:limit]

    dense = DenseRetriever(store, default_top_k=top_k)
    bm25 = BM25Retriever.from_vector_store(store)
    hybrid = HybridRetriever(dense, bm25, candidate_k=cfg.hybrid_candidate_k, rrf_k=cfg.rrf_k, default_top_k=top_k)
    reranker = CrossEncoderReranker(cfg.reranker_model_name, batch_size=cfg.reranker_batch_size)
    hybrid_rerank = RerankedRetriever(
        hybrid, reranker, candidate_k=cfg.hybrid_candidate_k, default_top_k=top_k
    )

    available = {"dense": dense, "hybrid": hybrid, "hybrid_rerank": hybrid_rerank}
    selected = {k: available[k] for k in (configs or list(available.keys())) if k in available}

    _, comp_df, comp_path = benchmark_configurations(
        retrievers=selected,
        samples=samples,
        settings=cfg,
        top_k=top_k,
        model_override=model_override,
        relevancy_strictness=relevancy_strictness,
        delay_seconds=delay_seconds,
        resume=resume,
        run_tag=run_tag,
    )
    print(f"\nComparison saved to: {comp_path}\n")
    print(comparison_table_to_markdown(comp_df))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAGAS evaluation & retrieval benchmark.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to JSON/CSV dataset.")
    parser.add_argument("--configs", nargs="+", choices=["dense", "hybrid", "hybrid_rerank"], default=None)
    parser.add_argument("--ids", nargs="+", default=None, help="Specific question IDs to evaluate.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", type=str, default=None, help="Override GROQ_MODEL for this run.")
    parser.add_argument("--strictness", type=int, default=3, help="AnswerRelevancy question-gen strictness.")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between questions.")
    parser.add_argument("--run-tag", type=str, default=None, help="Stable tag for checkpoint/resume.")
    parser.add_argument("--resume", action="store_true", help="Reuse rows with status=='ok' from matching run-tag.")
    args = parser.parse_args()
    run_cli_benchmark(
        dataset_path=args.dataset,
        configs=args.configs,
        ids=args.ids,
        limit=args.limit,
        top_k=args.top_k,
        model_override=args.model,
        relevancy_strictness=args.strictness,
        delay_seconds=args.delay,
        run_tag=args.run_tag,
        resume=args.resume,
    )

