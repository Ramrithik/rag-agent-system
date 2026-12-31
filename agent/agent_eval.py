"""20-query tool-selection test suite for the LangGraph research agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class AgentTestQuery:
    """Single agent routing/tool-selection benchmark case."""

    id: str
    query: str
    expected_tools: list[str]  # Use ["none"] for direct-answer conceptual queries


AGENT_TEST_QUERIES: list[AgentTestQuery] = [
    AgentTestQuery("A01", "What is RAG?", ["none"]),
    AgentTestQuery("A02", "What does my uploaded PDF say about cloud computing?", ["document_search"]),
    AgentTestQuery("A03", "Find recent information about LangGraph.", ["web_search"]),
    AgentTestQuery("A04", "Explain the history of artificial intelligence using Wikipedia.", ["wikipedia_search"]),
    AgentTestQuery("A05", "What is the current price of AAPL?", ["stock_info"]),
    AgentTestQuery("A06", "Calculate (250 * 12) / 5.", ["calculator"]),
    AgentTestQuery("A07", "Compare information in my PDF about LangGraph with current web information.", ["document_search", "web_search"]),
    AgentTestQuery("A08", "What is the difference between BM25 and vector search?", ["none"]),
    AgentTestQuery("A09", "According to the uploaded handbook, what is the default k value for RRF?", ["document_search"]),
    AgentTestQuery("A10", "Compute sqrt(2025) + 3**4.", ["calculator"]),
    AgentTestQuery("A11", "Show the 3-month historical stock performance for MSFT.", ["stock_info"]),
    AgentTestQuery("A12", "Look up Ada Lovelace on Wikipedia.", ["wikipedia_search"]),
    AgentTestQuery("A13", "Search the web for the latest release notes of ChromaDB.", ["web_search"]),
    AgentTestQuery("A14", "What chunk size and overlap does my uploaded PDF recommend for BGE embeddings?", ["document_search"]),
    AgentTestQuery("A15", "What company sector and market cap does NVDA have?", ["stock_info"]),
    AgentTestQuery("A16", "What is (1440 / 24) * (15 + 5) - 100?", ["calculator"]),
    AgentTestQuery("A17", "Search Wikipedia for the origins of the Internet.", ["wikipedia_search"]),
    AgentTestQuery("A18", "Find today's latest AI engineering news online.", ["web_search"]),
    AgentTestQuery("A19", "How does my uploaded PDF mitigate prompt injection attacks?", ["document_search"]),
    AgentTestQuery("A20", "In plain terms, why do transformers use self-attention?", ["none"]),
]


def _check_match(expected: list[str], actual: list[str]) -> bool:
    exp_set = set(expected)
    act_set = set(actual)
    if exp_set == {"none"}:
        return len(act_set) == 0
    return exp_set.issubset(act_set)


def run_agent_tool_suite(
    *,
    output_dir: Path | None = None,
    delay_seconds: float = 1.5,
) -> tuple[pd.DataFrame, Path]:
    """Run the 20-query suite live if GROQ_API_KEY is set; otherwise record honest skipped CSV."""
    import time

    from agent.graph import build_agent_graph, invoke_agent
    from agent.tools import create_agent_tools
    from config import configure_langsmith, create_groq_llm, get_settings, setup_logging
    from eval.corpus_builder import build_sample_corpus_pdf
    from ingest.pipeline import IngestionPipeline
    from retrieval.factory import build_retrieval_suite

    cfg = get_settings()
    setup_logging(cfg)
    configure_langsmith(cfg)
    cfg.ensure_directories()
    out_dir = output_dir or cfg.eval_results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "agent_tool_selection_results.csv"

    if not cfg.has_groq_key:
        rows = [
            {
                "id": t.id,
                "user_query": t.query,
                "expected_tool": ",".join(t.expected_tools),
                "actual_tool": "",
                "tool_execution_result": "Skipped: GROQ_API_KEY not configured",
                "pass_fail": "SKIPPED",
                "latency_ms": None,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            for t in AGENT_TEST_QUERIES
        ]
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False, encoding="utf-8")
        return df, csv_path

    suite = build_retrieval_suite(cfg)
    corpus_pdf = build_sample_corpus_pdf()
    if not suite.vector_store.has_source(corpus_pdf.name):
        pipeline = IngestionPipeline(cfg, suite.vector_store, on_corpus_change=suite.refresh_sparse_index)
        pipeline.ingest_file(corpus_pdf)

    llm = create_groq_llm(cfg, temperature=0.0)
    tools = create_agent_tools(
        suite,
        default_retrieval_mode=cfg.default_retrieval_mode,
        default_top_k=cfg.default_top_k,
        web_max_results=cfg.web_search_max_results,
    )
    graph = build_agent_graph(llm, tools, tool_timeout_seconds=cfg.tool_timeout_seconds)

    rows = []
    for idx, item in enumerate(AGENT_TEST_QUERIES, start=1):
        turn = invoke_agent(
            graph,
            item.query,
            max_tool_calls=cfg.agent_max_tool_calls,
            max_iterations=cfg.agent_max_iterations,
        )
        actual_tools = [t["tool"] for t in turn.tool_trace]
        passed = _check_match(item.expected_tools, actual_tools)
        print(
            f"[{idx:02d}/20] {item.id} | expected={','.join(item.expected_tools)} | "
            f"actual={','.join(actual_tools) or 'none'} | {'PASS' if passed else 'FAIL'} ({turn.latency_ms:.0f} ms)",
            flush=True,
        )
        preview = json.dumps(
            [{"tool": t["tool"], "status": t["status"]} for t in turn.tool_trace],
            ensure_ascii=False,
        )
        rows.append(
            {
                "id": item.id,
                "user_query": item.query,
                "expected_tool": ",".join(item.expected_tools),
                "actual_tool": ",".join(actual_tools) if actual_tools else "none",
                "tool_execution_result": preview,
                "pass_fail": "PASS" if passed else "FAIL",
                "latency_ms": round(turn.latency_ms, 2),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if delay_seconds > 0 and idx < len(AGENT_TEST_QUERIES):
            time.sleep(delay_seconds)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return df, csv_path


if __name__ == "__main__":
    df, path = run_agent_tool_suite()
    print(f"Saved agent tool-selection results to: {path}")
    print(df[["id", "expected_tool", "actual_tool", "pass_fail"]].to_string(index=False))

