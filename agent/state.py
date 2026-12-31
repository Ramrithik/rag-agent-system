"""LangGraph state schema for the multi-tool research agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Stateful payload carried across LangGraph nodes and SQLite checkpoints."""

    messages: Annotated[list[BaseMessage], add_messages]
    # Per-turn execution tracking (reset at the start of every new user turn).
    tool_calls_made: int
    iterations: int
    tool_trace: list[dict[str, Any]]
    retrieved_sources: list[dict[str, Any]]
    # Runtime configuration & guardrails
    retrieval_mode: str
    top_k: int
    max_tool_calls: int
    max_iterations: int
    error: str

