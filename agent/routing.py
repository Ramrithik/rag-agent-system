"""Conditional edge routing with strict loop and tool-call guardrails."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage

from agent.state import AgentState


def route_after_model(state: AgentState) -> Literal["tools", "final", "end"]:
    """Decide whether to run tools, synthesize a forced final answer, or stop.

    Returns:
      - "tools": last AI message requested tool call(s) and budgets allow execution.
      - "final": budget reached while tool calls are pending (synthesize safely).
      - "end": last AI message is already a final answer with no pending tool calls.
    """
    messages = state.get("messages") or []
    if not messages:
        return "end"

    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None) if isinstance(last, AIMessage) else None
    if not tool_calls:
        return "end"

    tool_calls_made = int(state.get("tool_calls_made", 0))
    iterations = int(state.get("iterations", 0))
    max_tool_calls = int(state.get("max_tool_calls", 6))
    max_iterations = int(state.get("max_iterations", 12))

    if tool_calls_made >= max_tool_calls or iterations >= max_iterations:
        return "final"
    return "tools"

