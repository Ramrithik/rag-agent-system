"""Cached backend service lifecycle bridging Streamlit with RAG and LangGraph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from agent.graph import build_agent_graph
from agent.memory import MemoryManager
from agent.tools import create_agent_tools
from config import Settings, configure_langsmith, create_groq_llm, get_settings, setup_logging
from ingest.pipeline import IngestionPipeline
from retrieval.factory import RetrievalSuite, build_retrieval_suite


@dataclass
class AppServices:
    """Shared backend resources cached per Streamlit server process."""

    settings: Settings
    retrieval_suite: RetrievalSuite
    ingestion_pipeline: IngestionPipeline
    memory: MemoryManager
    langsmith_active: bool

    def build_graph(
        self,
        *,
        retrieval_mode: str,
        top_k: int,
        source_filter: str | None = None,
        enabled_tools: list[str] | None = None,
    ) -> Any:
        """Compile a LangGraph agent bound to the active retrieval & source selections."""
        llm = create_groq_llm(self.settings)
        tools = create_agent_tools(
            self.retrieval_suite,
            default_retrieval_mode=retrieval_mode,
            default_top_k=top_k,
            source_filter=source_filter,
            web_max_results=self.settings.web_search_max_results,
        )
        if enabled_tools is not None:
            allowed = set(enabled_tools)
            tools = [t for t in tools if t.name in allowed]
        return build_agent_graph(
            llm,
            tools,
            checkpointer=self.memory.checkpointer,
            tool_timeout_seconds=self.settings.tool_timeout_seconds,
        )


@st.cache_resource(show_spinner="Initializing RAG engine, embeddings, and memory...")
def get_app_services() -> AppServices:
    """Initialize settings, logging, ChromaDB, BM25, reranker, and SQLite memory once."""
    from ingest.embedding import warmup_ml_imports

    settings = get_settings(reload_env=True)
    setup_logging(settings)
    langsmith_active = configure_langsmith(settings)
    settings.ensure_directories()

    # Pre-import ML libraries sequentially on startup so hot-reloads or parallel
    # uploads never trigger accelerate/transformers circular-import races.
    warmup_ml_imports()

    suite = build_retrieval_suite(settings)
    pipeline = IngestionPipeline(
        settings=settings,
        vector_store=suite.vector_store,
        on_corpus_change=suite.refresh_sparse_index,
    )
    memory = MemoryManager(settings.sqlite_db_path)

    return AppServices(
        settings=settings,
        retrieval_suite=suite,
        ingestion_pipeline=pipeline,
        memory=memory,
        langsmith_active=langsmith_active,
    )

