"""Offline retrieval-only benchmark (Hit@K, MRR@K, P50/P95/Avg latency).

Uses the real BGE embeddings, ChromaDB, BM25Okapi, RRF, and cross-encoder
reranker without requiring an external LLM API key. Distinct from RAGAS
LLM-judge metrics, which are computed separately in eval/evaluator.py.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import get_settings, setup_logging
from eval.corpus_builder import build_sample_corpus_pdf
from eval.dataset import load_dataset
from eval.metrics import compute_latency_stats
from ingest.pipeline import IngestionPipeline
from retrieval.factory import build_retrieval_suite


def run_retrieval_only_benchmark(
    *,
    top_k: int = 5,
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Benchmark Dense, Hybrid (RRF), and Hybrid + Cross-Encoder Reranker."""
    cfg = get_settings()
    setup_logging(cfg)
    cfg.ensure_directories()

    results_dir = output_dir or cfg.eval_results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    corpus_pdf = build_sample_corpus_pdf()
    suite = build_retrieval_suite(cfg, top_k=top_k)
    pipeline = IngestionPipeline(
        cfg,
        suite.vector_store,
        on_corpus_change=suite.refresh_sparse_index,
    )
    if not suite.vector_store.has_source(corpus_pdf.name):
        ingest_res = pipeline.ingest_file(corpus_pdf)
        print(f"Ingested sample corpus: {ingest_res.message}")
    else:
        suite.refresh_sparse_index()

    samples = [s for s in (load_dataset(dataset_path) if dataset_path else load_dataset()) if s.answerable]
    print(f"Benchmarking {len(samples)} answerable questions (top_k={top_k}, candidate_k={cfg.hybrid_candidate_k})...")

    # Warm up models once so cold-start load time does not distort query latency percentiles.
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        _ = suite.get(mode).retrieve("What is RAG?", top_k=top_k)

    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mode, label in (
        ("dense", "Dense"),
        ("hybrid", "Hybrid"),
        ("hybrid_rerank", "Hybrid + Reranker"),
    ):
        retriever = suite.get(mode)
        latencies: list[float] = []
        hit_at_1 = 0
        hit_at_k = 0
        recall_sum = 0.0
        mrr_sum = 0.0

        for sample in samples:
            expected_pages = set(sample.source_pages)
            t0 = time.perf_counter()
            docs = retriever.retrieve(sample.question, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            retrieved_pages = [d.page for d in docs]
            matched_pages = expected_pages.intersection(retrieved_pages)
            hit1 = int(bool(retrieved_pages) and retrieved_pages[0] in expected_pages)
            hitk = int(bool(matched_pages))
            page_recall = (len(matched_pages) / len(expected_pages)) if expected_pages else 0.0

            rr = 0.0
            for rank, page in enumerate(retrieved_pages, start=1):
                if page in expected_pages:
                    rr = 1.0 / rank
                    break

            hit_at_1 += hit1
            hit_at_k += hitk
            recall_sum += page_recall
            mrr_sum += rr

            raw_rows.append(
                {
                    "config_name": mode,
                    "question_id": sample.id,
                    "category": sample.category,
                    "expected_pages": json.dumps(sorted(expected_pages)),
                    "retrieved_pages": json.dumps(retrieved_pages),
                    "hit_at_1": hit1,
                    "hit_at_k": hitk,
                    "page_recall": round(page_recall, 4),
                    "reciprocal_rank": round(rr, 4),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        lat = compute_latency_stats(latencies)
        n = max(1, len(samples))
        summary_rows.append(
            {
                "Configuration": label,
                "Questions": len(samples),
                "Hit@1": round(hit_at_1 / n, 4),
                f"Hit@{top_k}": round(hit_at_k / n, 4),
                f"PageRecall@{top_k}": round(recall_sum / n, 4),
                f"MRR@{top_k}": round(mrr_sum / n, 4),
                "Avg Latency (ms)": round(float(lat["avg_ms"]), 2),
                "P50 Latency (ms)": round(float(lat["p50_ms"]), 2),
                "P95 Latency (ms)": round(float(lat["p95_ms"]), 2),
                "Measured At (UTC)": datetime.now(timezone.utc).isoformat(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    raw_df = pd.DataFrame(raw_rows)

    summary_path = results_dir / "retrieval_only_benchmark.csv"
    raw_path = results_dir / "retrieval_only_benchmark_details.csv"
    md_path = results_dir / "retrieval_only_benchmark.md"

    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    raw_df.to_csv(raw_path, index=False, encoding="utf-8")

    cols = list(summary_df.columns)
    md_lines = [
        "# Retrieval-Only Benchmark (Actual CPU Measurements)",
        "",
        f"Corpus: `{corpus_pdf.name}` | Queries: `{len(samples)}` answerable questions | `top_k={top_k}` | `candidate_k={cfg.hybrid_candidate_k}` | `rrf_k={cfg.rrf_k}`",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in summary_df.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    md_lines.append("")
    md_lines.append("_Note: These are real retrieval-only metrics (no LLM judge required). RAGAS metrics require `GROQ_API_KEY`._")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary_df, summary_path


if __name__ == "__main__":
    df, path = run_retrieval_only_benchmark(top_k=5)
    print(f"\nSaved retrieval-only benchmark to: {path}\n")
    print(df.to_string(index=False))

