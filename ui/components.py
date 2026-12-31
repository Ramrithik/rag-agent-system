"""Reusable Streamlit UI rendering components, styling, and dashboard views."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.tools import TOOL_DISPLAY_NAMES
from eval.dataset import load_dataset
from eval.evaluator import benchmark_configurations
from eval.metrics import (
    build_comparison_figure,
    build_comparison_table,
    list_saved_evaluations,
    summarize_results_df,
)
from ui.services import AppServices

RETRIEVAL_MODE_LABELS = {
    "dense": "Dense (ChromaDB + BGE)",
    "hybrid": "Hybrid (Dense + BM25 + RRF)",
    "hybrid_rerank": "Hybrid + Cross-Encoder Reranker",
}

_TOOL_BADGE_COLORS = {
    "document_search": ("#1e3a5f", "#7dd3fc"),
    "web_search": ("#3b2a54", "#d8b4fe"),
    "wikipedia_search": ("#1f3a32", "#86efac"),
    "stock_info": ("#42311a", "#fcd34d"),
    "calculator": ("#4a1f2d", "#fda4af"),
}

STARTER_PROMPTS = [
    "What does my uploaded PDF say about Reciprocal Rank Fusion?",
    "Compare what my PDF says about RAG with recent web news on LangGraph.",
    "Explain the history of artificial intelligence using Wikipedia.",
    "What is the latest available stock price of AAPL?",
    "Calculate (250 * 12) / 5 + sqrt(2025)",
    "What is the difference between BM25 and vector search?",
]


def inject_custom_css() -> None:
    """Apply clean, modern dark research-assistant styling."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1180px; }
        .hero-card {
            background: linear-gradient(135deg, rgba(30,41,59,0.92), rgba(15,23,42,0.96));
            border: 1px solid rgba(148,163,184,0.22);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0 0 0.25rem 0; color: #f8fafc; }
        .hero-sub { font-size: 0.94rem; color: #cbd5e1; margin: 0; }
        .tool-pill {
            display: inline-block;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.25rem;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .status-chip {
            display: inline-block;
            padding: 0.15rem 0.5rem;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }
        .chip-ok { background: rgba(22,163,74,0.22); color: #86efac; border: 1px solid rgba(34,197,94,0.35); }
        .chip-warn { background: rgba(217,119,6,0.22); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }
        .source-box {
            background: rgba(30,41,59,0.55);
            border-left: 3px solid #38bdf8;
            padding: 0.65rem 0.85rem;
            border-radius: 6px;
            margin-bottom: 0.5rem;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_tool_pills(tool_trace: list[dict[str, Any]]) -> None:
    """Render compact badges for tools that were actually executed in this turn."""
    if not tool_trace:
        return
    pills: list[str] = []
    for entry in tool_trace:
        key = str(entry.get("tool", ""))
        label = html.escape(str(entry.get("display_name") or TOOL_DISPLAY_NAMES.get(key, key)))
        status = str(entry.get("status", "ok"))
        latency = entry.get("latency_ms", 0.0)
        bg, fg = _TOOL_BADGE_COLORS.get(key, ("#334155", "#e2e8f0"))
        suffix = f" · {latency:.0f} ms" if latency else ""
        if status != "ok":
            suffix += f" ({html.escape(status)})"
        pills.append(
            f'<span class="tool-pill" style="background:{bg};color:{fg};">{label}{suffix}</span>'
        )
    st.markdown("".join(pills), unsafe_allow_html=True)


def render_tool_details(tool_trace: list[dict[str, Any]]) -> None:
    """Expandable raw tool output view strictly separated from final synthesized answer."""
    if not tool_trace:
        return
    with st.expander(f"Tool Execution Details ({len(tool_trace)} call{'s' if len(tool_trace) != 1 else ''})", expanded=False):
        for idx, entry in enumerate(tool_trace, start=1):
            name = entry.get("display_name") or entry.get("tool", "tool")
            st.markdown(f"**{idx}. {name}** — status: `{entry.get('status', 'unknown')}` | latency: `{entry.get('latency_ms', 0):.1f} ms`")
            if entry.get("args"):
                st.caption(f"Arguments: `{entry['args']}`")
            st.code(str(entry.get("output_preview", "")), language="text")


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Collapsible citation drawer displaying filename, page number, scores, and excerpt."""
    if not sources:
        return
    with st.expander(f"Retrieved Document Sources ({len(sources)} excerpt{'s' if len(sources) != 1 else ''})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            fname = html.escape(str(src.get("source", "unknown")))
            page = src.get("page", "?")
            method = html.escape(str(src.get("retrieval_method", "")))
            score = src.get("score")
            score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else "N/A"
            excerpt = html.escape(str(src.get("excerpt", "")))
            st.markdown(
                f'<div class="source-box">'
                f"<strong>[{idx}] {fname} — Page {page}</strong> "
                f"<span style='color:#94a3b8;'>({method} | score: {score_str})</span><br/>"
                f"<span style='color:#e2e8f0;'>{excerpt}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


def _auto_ingest_uploads(services: AppServices, uploaded_files: list[Any] | None) -> None:
    """Automatically ingest newly selected PDFs once per upload file_id."""
    if not uploaded_files:
        return
    processed_ids: set[str] = st.session_state.setdefault("processed_upload_ids", set())
    messages: list[tuple[str, str]] = []
    did_change = False

    for uf in uploaded_files:
        uid = str(getattr(uf, "file_id", f"{uf.name}:{uf.size}"))
        if uid in processed_ids:
            continue
        with st.spinner(f"Ingesting '{uf.name}'..."):
            res = services.ingestion_pipeline.ingest_bytes(uf.getvalue(), uf.name)
        if res.status == "ingested":
            processed_ids.add(uid)
            messages.append(("success", f"✅ {res.message}"))
            did_change = True
        elif res.status == "duplicate_skipped":
            processed_ids.add(uid)
            messages.append(("info", f"ℹ️ {res.message}"))
        else:
            messages.append(("error", f"❌ {res.source}: {res.message}"))

    if messages:
        st.session_state["last_upload_messages"] = messages
    if did_change:
        st.rerun()


def _render_upload_feedback() -> None:
    for level, msg in st.session_state.get("last_upload_messages", []):
        if level == "success":
            st.success(msg)
        elif level == "info":
            st.info(msg)
        else:
            st.error(msg)


STRATEGY_THREAD_TITLES = {
    "dense": "Dense",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + Reranker",
}


def render_sidebar(services: AppServices) -> tuple[str, int, str, str | None]:
    """Render sidebar supporting multiple independent conversations per retrieval strategy."""
    with st.sidebar:
        st.markdown("## 🧠 Advanced RAG Agent")
        st.caption("Hybrid Retrieval · Reranking · LangGraph · SQLite")

        groq_chip = (
            '<span class="status-chip chip-ok">Groq Ready</span>'
            if services.settings.has_groq_key
            else '<span class="status-chip chip-warn">Groq Key Missing</span>'
        )
        ls_chip = (
            '<span class="status-chip chip-ok">LangSmith On</span>'
            if services.langsmith_active
            else '<span class="status-chip chip-warn">LangSmith Off</span>'
        )
        st.markdown(f"{groq_chip}{ls_chip}", unsafe_allow_html=True)
        st.divider()

        mode_keys = list(RETRIEVAL_MODE_LABELS.keys())
        default_mode = services.settings.default_retrieval_mode
        if default_mode not in mode_keys:
            default_mode = "hybrid_rerank"
        if "retrieval_mode" not in st.session_state or st.session_state["retrieval_mode"] not in mode_keys:
            st.session_state["retrieval_mode"] = default_mode

        st.markdown("### Retrieval Configuration")
        retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=mode_keys,
            format_func=lambda k: RETRIEVAL_MODE_LABELS[k],
            key="retrieval_mode",
            help="Each strategy keeps its own separate list of conversations.",
        )

        # Counts across all three strategies for instant visibility.
        all_threads = services.memory.list_threads()
        counts_by_mode = {m: 0 for m in mode_keys}
        for item in all_threads:
            rm = str(item.get("retrieval_mode", "")).lower()
            if rm in counts_by_mode:
                counts_by_mode[rm] += 1
        st.caption(
            " · ".join(f"{STRATEGY_THREAD_TITLES[m]}: **{counts_by_mode[m]}**" for m in mode_keys)
        )

        # Ensure the active thread always belongs to the currently selected strategy.
        strategy_threads = [
            t for t in all_threads if str(t.get("retrieval_mode", "")).lower() == retrieval_mode
        ]
        if st.button(f"➕ New {STRATEGY_THREAD_TITLES[retrieval_mode]} Chat", width="stretch", type="primary"):
            new_tid = services.memory.create_thread(title="New Chat", retrieval_mode=retrieval_mode)
            st.session_state["active_thread_id"] = new_tid
            st.rerun()

        valid_ids = {t["thread_id"] for t in strategy_threads}
        active_tid = st.session_state.get("active_thread_id")
        if active_tid not in valid_ids:
            if strategy_threads:
                active_tid = strategy_threads[0]["thread_id"]
            else:
                active_tid = services.memory.create_thread(title="New Chat", retrieval_mode=retrieval_mode)
                strategy_threads = services.memory.list_threads(retrieval_mode=retrieval_mode)
            st.session_state["active_thread_id"] = active_tid

        st.markdown(f"### {STRATEGY_THREAD_TITLES[retrieval_mode]} Conversations")
        for item in strategy_threads[:40]:
            tid = item["thread_id"]
            title = item["title"] or "New Chat"
            msg_count = int(item.get("message_count", 0))
            is_active = tid == active_tid
            col_a, col_b = st.columns([5, 1])
            with col_a:
                label = f"{'▸ ' if is_active else ''}{title[:26]} ({msg_count})"
                if st.button(label, key=f"sel_{tid}", width="stretch"):
                    st.session_state["active_thread_id"] = tid
                    st.rerun()
            with col_b:
                if st.button("🗑", key=f"del_{tid}", help="Delete this conversation"):
                    services.memory.delete_thread(tid)
                    remaining = services.memory.list_threads(retrieval_mode=retrieval_mode)
                    if st.session_state.get("active_thread_id") == tid:
                        st.session_state["active_thread_id"] = (
                            remaining[0]["thread_id"]
                            if remaining
                            else services.memory.create_thread(title="New Chat", retrieval_mode=retrieval_mode)
                        )
                    st.rerun()

        st.divider()
        docs = services.retrieval_suite.vector_store.list_documents()
        doc_options = ["All Indexed PDFs"] + [d["source"] for d in docs]
        selected_scope = st.selectbox(
            "Search Scope",
            options=doc_options,
            index=0,
            key="document_scope",
            help="Query across all uploaded PDFs together or focus on one specific PDF.",
        )
        source_filter = None if selected_scope == "All Indexed PDFs" else selected_scope
        top_k = st.slider(
            "Top-K Chunks",
            min_value=1,
            max_value=15,
            value=services.settings.default_top_k,
            key="top_k",
        )
        st.caption(
            f"RRF k={services.settings.rrf_k} · Candidate pool={services.settings.hybrid_candidate_k} · "
            f"Chunking={services.settings.chunk_size_tokens}/{services.settings.chunk_overlap_tokens} tokens"
        )

        st.divider()
        st.markdown("### 📤 Upload PDFs (Any Folder)")
        sidebar_uploads = st.file_uploader(
            f"Select one or more PDFs (max {services.settings.max_pdf_size_mb} MB each)",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_pdf_uploader",
            help="Pick any PDF from anywhere on your computer — files ingest automatically.",
        )
        _auto_ingest_uploads(services, sidebar_uploads)

        st.markdown("### Indexed Documents")
        if not docs:
            st.caption("No PDFs indexed yet. Browse files above to upload yours.")
        else:
            for doc in docs:
                d_col1, d_col2 = st.columns([5, 1])
                with d_col1:
                    st.markdown(
                        f"**{doc['source']}**  \n"
                        f"<span style='color:#94a3b8;font-size:0.78rem;'>"
                        f"{doc['total_pages']} pages · {doc['chunk_count']} chunks</span>",
                        unsafe_allow_html=True,
                    )
                with d_col2:
                    if st.button("✕", key=f"rmdoc_{doc['source']}", help=f"Delete {doc['source']}"):
                        services.ingestion_pipeline.delete_document(doc["source"])
                        st.session_state.pop("last_upload_messages", None)
                        st.session_state.pop("document_scope", None)
                        st.toast(f"Deleted '{doc['source']}'", icon="🗑")
                        st.rerun()
            if st.button("🗑 Clear All Documents", width="stretch", help="Remove every indexed PDF"):
                for doc in docs:
                    services.ingestion_pipeline.delete_document(doc["source"])
                st.session_state.pop("processed_upload_ids", None)
                st.session_state.pop("last_upload_messages", None)
                st.session_state.pop("document_scope", None)
                st.toast("Cleared all indexed documents", icon="🗑")
                st.rerun()

        st.divider()
        st.caption(f"Model: `{services.settings.groq_model}`")
        st.caption(f"Embeddings: `{services.settings.embedding_model_name}`")
        st.caption(f"Reranker: `{services.settings.reranker_model_name}`")

    return retrieval_mode, top_k, active_tid, source_filter


SOURCE_TOOL_OPTIONS: dict[str, str] = {
    "document_search": "📄 Documents",
    "web_search": "🌐 Web Search",
    "wikipedia_search": "📚 Wikipedia",
    "stock_info": "📈 Stocks",
    "calculator": "🧮 Calculator",
}


def render_source_selector() -> list[str]:
    """Render multi-select source toggle pills directly below the search bar."""
    all_keys = list(SOURCE_TOOL_OPTIONS.keys())
    pending = st.session_state.pop("pending_enabled_sources", None)
    if pending is not None:
        st.session_state["enabled_sources"] = list(pending)
    elif "enabled_sources" not in st.session_state:
        st.session_state["enabled_sources"] = list(all_keys)

    pill_col, all_col, clr_col = st.columns([8, 1, 1], vertical_alignment="center")
    with pill_col:
        selected = st.pills(
            "Search sources",
            options=all_keys,
            format_func=lambda k: SOURCE_TOOL_OPTIONS[k],
            selection_mode="multi",
            key="enabled_sources",
            label_visibility="collapsed",
        )
    with all_col:
        if st.button("All", key="src_select_all", width="stretch", help="Enable all sources"):
            st.session_state["pending_enabled_sources"] = list(all_keys)
            st.rerun()
    with clr_col:
        if st.button("Clear", key="src_clear_all", width="stretch", help="Deselect all (direct chat)"):
            st.session_state["pending_enabled_sources"] = []
            st.rerun()

    enabled = list(selected) if selected is not None else []
    if enabled:
        labels = ", ".join(SOURCE_TOOL_OPTIONS[k] for k in enabled)
        st.caption(f"Active sources: {labels}  ·  Click any chip to select or deselect.")
    else:
        st.caption("Active sources: **None (Direct chat mode)**  ·  Click chips above to enable documents, web, Wikipedia, stocks, or calculator.")
    return enabled


def render_pdf_uploader(services: AppServices) -> None:
    """Always-open PDF upload panel inside Research Chat supporting auto-ingest."""
    with st.expander("📄 Upload Your Own PDF(s) from Anywhere", expanded=True):
        st.caption(
            f"Drag & drop or click **Browse files** to upload any number of PDFs from any folder on your computer "
            f"(max {services.settings.max_pdf_size_mb} MB per file). Files are indexed automatically."
        )
        uploaded_files = st.file_uploader(
            "Choose PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            key="chat_pdf_uploader",
            label_visibility="collapsed",
        )
        _auto_ingest_uploads(services, uploaded_files)
        _render_upload_feedback()


def render_evaluation_dashboard(services: AppServices) -> None:
    """Render actual saved RAGAS, retrieval-only, agent routing, and session latency metrics."""
    st.markdown("### 📊 Evaluation & Benchmark Dashboard")
    st.caption("All metrics below come directly from actual saved CSV files or measured SQLite events — never fabricated.")

    results_dir: Path = services.settings.eval_results_dir

    # --- Live Session Latency ---
    session_lat = services.memory.get_latency_summary()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Measured Chat Turns", str(session_lat["count"]))
    m2.metric("Avg Latency", f"{session_lat['avg_ms']:.0f} ms" if session_lat["count"] else "N/A")
    m3.metric("P50 Latency", f"{session_lat['p50_ms']:.0f} ms" if session_lat["count"] else "N/A")
    m4.metric("P95 Latency", f"{session_lat['p95_ms']:.0f} ms" if session_lat["count"] else "N/A")

    st.divider()

    # --- Retrieval-Only Benchmark ---
    ret_bench_path = results_dir / "retrieval_only_benchmark.csv"
    st.markdown("#### 1. Retrieval-Only Benchmark (Hit@K, MRR@K & Latency)")
    if ret_bench_path.is_file():
        ret_df = pd.read_csv(ret_bench_path)
        st.dataframe(ret_df, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_acc = go.Figure()
            for col in ("Hit@1", "Hit@5", "PageRecall@5", "MRR@5"):
                if col in ret_df.columns:
                    fig_acc.add_trace(go.Bar(name=col, x=ret_df["Configuration"], y=ret_df[col]))
            fig_acc.update_layout(
                title="Retrieval Quality (Actual CPU Benchmark)",
                barmode="group",
                yaxis=dict(range=[0, 1.05], title="Score"),
                template="plotly_dark",
                margin=dict(l=30, r=20, t=45, b=30),
            )
            st.plotly_chart(fig_acc, width="stretch")
        with c2:
            fig_lat = go.Figure()
            for col in ("Avg Latency (ms)", "P50 Latency (ms)", "P95 Latency (ms)"):
                if col in ret_df.columns:
                    fig_lat.add_trace(go.Bar(name=col, x=ret_df["Configuration"], y=ret_df[col]))
            fig_lat.update_layout(
                title="Retrieval Latency Percentiles (ms)",
                barmode="group",
                yaxis_title="ms",
                template="plotly_dark",
                margin=dict(l=30, r=20, t=45, b=30),
            )
            st.plotly_chart(fig_lat, width="stretch")
    else:
        st.info("No retrieval-only benchmark CSV found yet. Run `python -m eval.retrieval_benchmark`.")

    st.divider()

    # --- RAGAS Evaluation Comparison ---
    st.markdown("#### 2. RAGAS LLM-Judge Evaluation & Retrieval Comparison")
    ragas_files = [p for p in list_saved_evaluations(results_dir) if p.name.startswith("ragas_")]
    if ragas_files:
        latest_by_cfg: dict[str, pd.DataFrame] = {}
        for fpath in ragas_files:
            try:
                df = pd.read_csv(fpath)
                if "config_name" in df.columns and not df.empty:
                    cfg_name = str(df["config_name"].iloc[0])
                    if cfg_name not in latest_by_cfg:
                        latest_by_cfg[cfg_name] = df
            except Exception:
                continue

        if latest_by_cfg:
            comp_df = build_comparison_table(latest_by_cfg)
            st.dataframe(comp_df, width="stretch", hide_index=True)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_comparison_figure(comp_df, kind="quality"), width="stretch")
            with c2:
                st.plotly_chart(build_comparison_figure(comp_df, kind="latency"), width="stretch")
    else:
        st.info("No RAGAS CSV results saved yet. Run a benchmark below or via `python -m eval.evaluator`.")

    with st.expander("Run Live RAGAS Benchmark from UI", expanded=False):
        st.warning("This executes live Groq API calls for generation and LLM-as-a-judge scoring.")
        sample_limit = st.number_input("Number of questions to evaluate", min_value=1, max_value=36, value=5)
        selected_cfgs = st.multiselect(
            "Configurations",
            options=["dense", "hybrid", "hybrid_rerank"],
            default=["dense", "hybrid", "hybrid_rerank"],
        )
        if st.button("Start RAGAS Evaluation"):
            if not services.settings.has_groq_key:
                st.error("GROQ_API_KEY is not configured in .env.")
            elif not selected_cfgs:
                st.error("Select at least one retrieval configuration.")
            elif services.retrieval_suite.vector_store.count == 0:
                st.error("No PDFs indexed yet. Upload documents or ingest the sample handbook first.")
            else:
                with st.spinner("Running RAGAS evaluation (may take a few minutes)..."):
                    samples = load_dataset()[: int(sample_limit)]
                    retrievers = {k: services.retrieval_suite.get(k) for k in selected_cfgs}
                    results, comp_df, comp_path = benchmark_configurations(
                        retrievers=retrievers,
                        samples=samples,
                        settings=services.settings,
                        top_k=services.settings.default_top_k,
                    )
                st.success(f"Benchmark complete! Saved comparison to `{comp_path.name}`.")
                for cfg_name, r in results.items():
                    s = summarize_results_df(r.dataframe)
                    st.caption(f"`{cfg_name}`: status={r.status}, ok={s['succeeded']}, failed={s['failed']}")
                st.rerun()

    st.divider()

    # --- Agent 20-Query Tool Selection Results ---
    st.markdown("#### 3. LangGraph Agent 20-Query Tool Selection Suite")
    agent_csv = results_dir / "agent_tool_selection_results.csv"
    if agent_csv.is_file():
        adf = pd.read_csv(agent_csv)
        passed = int((adf["pass_fail"] == "PASS").sum())
        total = len(adf)
        pct = (passed / total * 100.0) if total else 0.0
        st.metric("Tool Selection Accuracy", f"{passed}/{total} ({pct:.1f}%)")
        st.dataframe(adf, width="stretch", hide_index=True)
    else:
        st.info("No agent tool-selection CSV found yet. Run `python -m agent.agent_eval`.")

    st.divider()

    # --- Saved CSV History Explorer ---
    st.markdown("#### 4. Evaluation History Explorer")
    all_csvs = list_saved_evaluations(results_dir)
    if all_csvs:
        chosen = st.selectbox("Inspect saved evaluation file", options=all_csvs, format_func=lambda p: p.name)
        if chosen:
            try:
                hist_df = pd.read_csv(chosen)
                st.dataframe(hist_df, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Could not read {chosen.name}: {exc}")
    else:
        st.caption("No CSV files in `eval/results/` yet.")


def render_diagnostics_tab(services: AppServices) -> None:
    """Render safe non-secret system diagnostics and security checklist."""
    st.markdown("### ⚙️ System Diagnostics (Secrets Redacted)")
    st.json(services.settings.safe_summary())
    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed Chunks (ChromaDB)", str(services.retrieval_suite.vector_store.count))
    col2.metric("BM25 Corpus Chunks", str(services.retrieval_suite.bm25.corpus_size))
    col3.metric("Saved Conversations", str(len(services.memory.list_threads())))
    st.markdown(
        """
        **Active Security Controls**
        - `.env` excluded from Git and API keys redacted from logs and UI diagnostics
        - PDF upload checks: `.pdf` extension, `%PDF-` magic header, size limit, filename sanitization
        - Prompt-injection boundary: PDF/web snippets wrapped as untrusted reference data
        - Safe AST calculator (no raw `eval()`), bounded exponents and factorial limits
        - Stock ticker regex validation and delayed-data disclaimer on `yfinance` output
        - Bounded LangGraph execution (`max_tool_calls`, `max_iterations`, per-tool timeouts)
        - Per-thread SQLite conversation isolation using unique UUID `thread_id`
        """
    )

