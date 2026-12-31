"""LangGraph agent compilation and turn-level invocation helper."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from agent.nodes import build_system_prompt, make_final_node, make_model_node, make_tool_node
from agent.routing import route_after_model
from agent.state import AgentState


@dataclass
class AgentTurnResult:
    """Structured result returned after executing one user turn through the graph."""

    thread_id: str
    answer: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    retrieved_sources: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    iterations: int = 0
    tool_calls_made: int = 0
    error: str = ""


def build_agent_graph(
    llm: Any,
    tools: list[BaseTool],
    *,
    checkpointer: Any | None = None,
    tool_timeout_seconds: float = 20.0,
):
    """Compile the LangGraph workflow:

    START -> model -> (tools | final | END)
               ^         |
               +---------+
    """
    tools_by_name = {tool.name: tool for tool in tools}
    allowed_names = set(tools_by_name.keys())
    llm_with_tools = llm.bind_tools(tools) if tools else llm
    dynamic_system_prompt = build_system_prompt([tool.name for tool in tools])

    graph = StateGraph(AgentState)
    graph.add_node(
        "model",
        make_model_node(
            llm_with_tools,
            system_prompt=dynamic_system_prompt,
            allowed_tool_names=allowed_names,
        ),
    )
    graph.add_node("tools", make_tool_node(tools_by_name, timeout_seconds=tool_timeout_seconds))
    graph.add_node(
        "final",
        make_final_node(
            llm,
            system_prompt=dynamic_system_prompt,
            allowed_tool_names=allowed_names,
        ),
    )

    graph.add_edge(START, "model")
    graph.add_conditional_edges(
        "model",
        route_after_model,
        {
            "tools": "tools",
            "final": "final",
            "end": END,
        },
    )
    graph.add_edge("tools", "model")
    graph.add_edge("final", END)

    return graph.compile(checkpointer=checkpointer)


def invoke_agent(
    compiled_graph: Any,
    user_query: str,
    *,
    thread_id: str | None = None,
    retrieval_mode: str = "hybrid_rerank",
    top_k: int = 5,
    max_tool_calls: int = 6,
    max_iterations: int = 12,
    run_name: str = "advanced-rag-agent-turn",
) -> AgentTurnResult:
    """Execute one user message on a checkpointed or stateless LangGraph agent."""
    active_thread = thread_id or str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": active_thread},
        "recursion_limit": max(25, max_iterations * 2 + 5),
        "run_name": run_name,
        "metadata": {
            "thread_id": active_thread,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
        },
    }
    initial_input: AgentState = {
        "messages": [HumanMessage(content=user_query)],
        "tool_calls_made": 0,
        "iterations": 0,
        "tool_trace": [],
        "retrieved_sources": [],
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "max_tool_calls": max_tool_calls,
        "max_iterations": max_iterations,
        "error": "",
    }

    t0 = time.perf_counter()
    final_state = compiled_graph.invoke(initial_input, config=config)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    messages = final_state.get("messages") or []
    answer_text = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            answer_text = str(msg.content)
            break

    return AgentTurnResult(
        thread_id=active_thread,
        answer=answer_text,
        tool_trace=list(final_state.get("tool_trace") or []),
        retrieved_sources=list(final_state.get("retrieved_sources") or []),
        latency_ms=latency_ms,
        iterations=int(final_state.get("iterations", 0)),
        tool_calls_made=int(final_state.get("tool_calls_made", 0)),
        error=str(final_state.get("error", "")),
    )

