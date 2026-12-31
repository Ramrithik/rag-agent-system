"""Latency statistics, evaluation aggregation, and comparison chart helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAGAS_SCORE_COLUMNS = [
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
]

REQUIRED_RESULT_COLUMNS = [
    "config_name",
    "question_id",
    "category",
    "difficulty",
    "question",
    "expected_answer",
    "generated_answer",
    "retrieved_contexts",
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "execution_time_ms",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "status",
    "error",
    "timestamp",
]


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float | int]:
    """Compute real measured latency percentiles (average, P50, P95, min, max)."""
    clean = [float(x) for x in latencies_ms if x is not None and np.isfinite(x)]
    if not clean:
        return {
            "count": 0,
            "avg_ms": float("nan"),
            "p50_ms": float("nan"),
            "p95_ms": float("nan"),
            "min_ms": float("nan"),
            "max_ms": float("nan"),
        }
    arr = np.array(clean, dtype=np.float64)
    return {
        "count": int(arr.size),
        "avg_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def summarize_results_df(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize actual RAGAS evaluation scores and latencies without fabrication."""
    if df.empty:
        return {
            "total_rows": 0,
            "succeeded": 0,
            "failed": 0,
            "metrics": {col: None for col in RAGAS_SCORE_COLUMNS},
            "latency": compute_latency_stats([]),
        }

    metrics: dict[str, float | None] = {}
    for col in RAGAS_SCORE_COLUMNS:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            metrics[col] = float(series.mean()) if not series.empty else None
        else:
            metrics[col] = None

    exec_col = "execution_time_ms" if "execution_time_ms" in df.columns else None
    latencies = (
        pd.to_numeric(df[exec_col], errors="coerce").dropna().tolist() if exec_col else []
    )
    statuses = df["status"].astype(str).str.lower() if "status" in df.columns else pd.Series([], dtype=str)
    succeeded = int((statuses == "ok").sum()) if not statuses.empty else 0
    failed = int((statuses != "ok").sum()) if not statuses.empty else 0

    return {
        "total_rows": int(len(df)),
        "succeeded": succeeded,
        "failed": failed,
        "metrics": metrics,
        "latency": compute_latency_stats(latencies),
    }


def build_comparison_table(config_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build side-by-side comparison DataFrame across retrieval configurations."""
    label_map = {
        "dense": "Dense",
        "hybrid": "Hybrid",
        "hybrid_rerank": "Hybrid + Reranker",
    }
    ordered_keys = [k for k in ("dense", "hybrid", "hybrid_rerank") if k in config_results]
    for k in config_results:
        if k not in ordered_keys:
            ordered_keys.append(k)

    rows = [
        ("Context Precision", "context_precision", "metric"),
        ("Context Recall", "context_recall", "metric"),
        ("Faithfulness", "faithfulness", "metric"),
        ("Answer Relevancy", "answer_relevancy", "metric"),
        ("Average Latency (ms)", "avg_ms", "latency"),
        ("P50 Latency (ms)", "p50_ms", "latency"),
        ("P95 Latency (ms)", "p95_ms", "latency"),
    ]

    summaries = {k: summarize_results_df(config_results[k]) for k in ordered_keys}
    records: list[dict[str, Any]] = []
    for display_name, key, kind in rows:
        record: dict[str, Any] = {"Metric": display_name}
        for cfg in ordered_keys:
            col_name = label_map.get(cfg, cfg)
            if kind == "metric":
                val = summaries[cfg]["metrics"].get(key)
            else:
                val = summaries[cfg]["latency"].get(key)
                if val is not None and not np.isfinite(val):
                    val = None
            record[col_name] = round(val, 4) if (val is not None and kind == "metric") else (
                round(val, 2) if val is not None else None
            )
        records.append(record)
    return pd.DataFrame(records)


def comparison_table_to_markdown(comparison_df: pd.DataFrame) -> str:
    """Render a comparison DataFrame as a Markdown table with blanks for missing scores."""
    if comparison_df.empty:
        return "_No evaluation results available yet._"
    cols = list(comparison_df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in comparison_df.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if pd.isna(val) or val is None:
                cells.append("N/A")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_comparison_figure(comparison_df: pd.DataFrame, *, kind: str = "quality"):
    """Build a Plotly grouped bar chart comparing retrieval configurations.

    kind: "quality" for RAGAS scores (0..1) or "latency" for ms percentiles.
    """
    import plotly.graph_objects as go

    if comparison_df.empty:
        return go.Figure()

    if kind == "quality":
        target = comparison_df[
            comparison_df["Metric"].isin(
                ["Context Precision", "Context Recall", "Faithfulness", "Answer Relevancy"]
            )
        ]
        y_title = "Score (0–1)"
        title = "RAGAS Metric Comparison by Retrieval Strategy"
    else:
        target = comparison_df[
            comparison_df["Metric"].str.contains("Latency", case=False, na=False)
        ]
        y_title = "Latency (ms)"
        title = "End-to-End Latency Comparison (Actual Measured)"

    fig = go.Figure()
    value_cols = [c for c in target.columns if c != "Metric"]
    for col in value_cols:
        y_vals = [float(v) if pd.notna(v) else 0.0 for v in target[col]]
        fig.add_trace(
            go.Bar(
                name=col,
                x=target["Metric"].tolist(),
                y=y_vals,
                text=[f"{float(v):.3f}" if (kind == "quality" and pd.notna(v)) else (f"{float(v):.1f}" if pd.notna(v) else "N/A") for v in target[col]],
                textposition="auto",
            )
        )

    fig.update_layout(
        title=title,
        barmode="group",
        yaxis_title=y_title,
        xaxis_title="",
        legend_title="Configuration",
        template="plotly_dark",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    if kind == "quality":
        fig.update_yaxes(range=[0, 1.05])
    return fig


def list_saved_evaluations(results_dir: Path) -> list[Path]:
    """Return saved evaluation CSV files sorted newest first."""
    if not results_dir.is_dir():
        return []
    files = list(results_dir.glob("*.csv"))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files

