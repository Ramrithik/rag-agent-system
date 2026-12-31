"""Streamlit frontend entry point for the Advanced RAG & Agentic AI Assistant."""

from __future__ import annotations

import sys

if sys.platform.startswith("linux"):
    try:
        import sqlite3

        if sqlite3.sqlite_version_info < (3, 35, 0):
            __import__("pysqlite3")
            sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except Exception:
        pass

import sys

# Ensure ChromaDB has SQLite >= 3.35 on older Linux containers (e.g., Streamlit Community Cloud).
if sys.platform.startswith("linux"):
    try:
        import sqlite3

        if sqlite3.sqlite_version_info < (3, 35, 0):
            __import__("pysqlite3")
            sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except Exception:
        pass

import streamlit as st

from agent.graph import invoke_agent
from ui.components import (
    RETRIEVAL_MODE_LABELS,
    STARTER_PROMPTS,
    inject_custom_css,
    render_diagnostics_tab,
    render_evaluation_dashboard,
    render_pdf_uploader,
    render_sidebar,
    render_source_selector,
    render_sources,
    render_tool_details,
    render_tool_pills,
)
from ui.services import AppServices, get_app_services

def _ensure_active_thread(services: AppServices) -> str:
    if "active_thread_id" not in st.session_state:
        existing = services.memory.list_threads()
        if existing:
            st.session_state["active_thread_id"] = existing[0]["thread_id"]
        else:
            st.session_state["active_thread_id"] = services.memory.create_thread(
                title="New Chat",
                retrieval_mode=services.settings.default_retrieval_mode,
            )
    return str(st.session_state["active_thread_id"])

def _handle_user_prompt(
    services: AppServices,
    prompt: str,
    *,
    thread_id: str,
    retrieval_mode: str,
    top_k: int,
    source_filter: str | None = None,
    enabled_tools: list[str] | None = None,
) -> None:
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not services.settings.has_groq_key:
            error_msg = (
                "GROQ_API_KEY is not configured. Copy `.env.example` to `.env`, "
                "add your key, and restart the app."
            )
            st.error(error_msg)
            return

        with st.spinner(f"Thinking using {RETRIEVAL_MODE_LABELS.get(retrieval_mode, retrieval_mode)}..."):
            try:
                graph = services.build_graph(
                    retrieval_mode=retrieval_mode,
                    top_k=top_k,
                    source_filter=source_filter,
                    enabled_tools=enabled_tools,
                )
                turn = invoke_agent(
                    graph,
                    prompt,
                    thread_id=thread_id,
                    retrieval_mode=retrieval_mode,
                    top_k=top_k,
                    max_tool_calls=services.settings.agent_max_tool_calls,
                    max_iterations=services.settings.agent_max_iterations,
                )
            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")
                return

        if turn.tool_trace:
            render_tool_pills(turn.tool_trace)
        st.markdown(turn.answer or "_No response text returned._")
        render_sources(turn.retrieved_sources)
        render_tool_details(turn.tool_trace)
        st.caption(
            f"Latency: {turn.latency_ms:.0f} ms · Tool calls: {turn.tool_calls_made} · "
            f"Iterations: {turn.iterations} · Mode: `{retrieval_mode}`"
        )

        services.memory.record_turn(
            thread_id,
            user_query=prompt,
            assistant_answer=turn.answer,
            tool_trace=turn.tool_trace,
            sources=turn.retrieved_sources,
            latency_ms=turn.latency_ms,
            retrieval_mode=retrieval_mode,
            status="error" if turn.error else "ok",
        )

def _render_chat_tab(
    services: AppServices,
    *,
    thread_id: str,
    retrieval_mode: str,
    top_k: int,
    source_filter: str | None = None,
) -> None:
    st.markdown(
        f'<div class="hero-card">'
        f'<div class="hero-title">Advanced RAG & Agentic AI Research Assistant</div>'
        f'<p class="hero-sub">Active strategy: <strong>{RETRIEVAL_MODE_LABELS.get(retrieval_mode, retrieval_mode)}</strong> · '
        f'Hybrid Dense + BM25, RRF, cross-encoder reranking, LangGraph tools, and persistent SQLite memory.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not services.settings.has_groq_key:
        st.warning(
            "No `GROQ_API_KEY` detected. You can still upload PDFs and inspect benchmarks, "
            "but chat requires adding `GROQ_API_KEY` to `.env`."
        )

    render_pdf_uploader(services)

    history = services.memory.get_turn_history(thread_id)
    queued_prompt = st.session_state.pop("queued_prompt", None)

    if not history and not queued_prompt:
        st.markdown("#### Try asking:")
        cols = st.columns(2)
        for idx, starter in enumerate(STARTER_PROMPTS):
            with cols[idx % 2]:
                if st.button(starter, key=f"starter_{idx}", width="stretch"):
                    st.session_state["queued_prompt"] = starter
                    st.rerun()

    for turn in history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "assistant" and turn.get("tool_trace"):
                render_tool_pills(turn["tool_trace"])
            st.markdown(turn["content"])
            if turn["role"] == "assistant":
                render_sources(turn.get("sources") or [])
                render_tool_details(turn.get("tool_trace") or [])
                if turn.get("latency_ms") is not None:
                    st.caption(f"Latency: {float(turn['latency_ms']):.0f} ms")

    with st.form("search_prompt_form", clear_on_submit=True, border=False):
        in_col, btn_col = st.columns([8.2, 1.8], vertical_alignment="center")
        with in_col:
            user_input = st.text_input(
                "Ask a question",
                placeholder="Ask about your PDFs, web news, Wikipedia, stocks, or math...",
                label_visibility="collapsed",
                key="search_prompt_input",
            )
        with btn_col:
            submitted = st.form_submit_button("Send ➤", type="primary", width="stretch")

    enabled_tools = render_source_selector()

    typed_prompt = user_input.strip() if (submitted and user_input and user_input.strip()) else None
    active_prompt = queued_prompt or typed_prompt
    if active_prompt:
        _handle_user_prompt(
            services,
            active_prompt,
            thread_id=thread_id,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            source_filter=source_filter,
            enabled_tools=enabled_tools,
        )
        if queued_prompt or typed_prompt:
            st.rerun()

def main() -> None:
    """Configure page layout and render tabbed research assistant interface."""
    st.set_page_config(
        page_title="Advanced RAG & Agentic AI Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    services = get_app_services()
    thread_id = _ensure_active_thread(services)
    retrieval_mode, top_k, thread_id, source_filter = render_sidebar(services)

    tab_chat, tab_eval, tab_diag = st.tabs(
        ["💬 Research Chat", "📊 Evaluation Dashboard", "⚙️ Diagnostics"]
    )
    with tab_chat:
        _render_chat_tab(
            services,
            thread_id=thread_id,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            source_filter=source_filter,
        )
    with tab_eval:
        render_evaluation_dashboard(services)
    with tab_diag:
        render_diagnostics_tab(services)

if __name__ == "__main__":
    main()

