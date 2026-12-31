"""Phase 5 tests: safe AST calculator, five tools, LangGraph routing, and safety caps."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from agent.agent_eval import AGENT_TEST_QUERIES, _check_match
from agent.graph import build_agent_graph, invoke_agent
from agent.tools import (
    UnsafeExpressionError,
    create_agent_tools,
    run_stock_info,
    run_web_search,
    run_wikipedia_search,
    safe_calculate,
    validate_ticker,
)
from retrieval.models import RetrievedDocument

@pytest.mark.parametrize(
    ("expr", "expected_suffix"),
    [
        ("(250 * 12) / 5", "= 600"),
        ("2**10", "= 1024"),
        ("sqrt(144) + 3**2", "= 21"),
        ("factorial(5)", "= 120"),
        ("round(pi, 4)", "= 3.1416"),
        ("log10(1000) + abs(-7)", "= 10"),
        ("17 % 5 + 17 // 5", "= 5"),
    ],
)
def test_safe_calculate_valid_expressions(expr: str, expected_suffix: str) -> None:
    out = safe_calculate(expr)
    assert out.endswith(expected_suffix)

@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "().__class__.__mro__",
        "eval('1+1')",
        "lambda x: x + 1",
        "1 / 0",
        "10 ** 10000",
        "factorial(500)",
        "x + 1",
        "'hello' * 5",
        "",
        "1+" * 120 + "1",
    ],
)
def test_safe_calculate_blocks_unsafe_or_invalid_expressions(bad_expr: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        safe_calculate(bad_expr)

def test_validate_ticker_rules() -> None:
    assert validate_ticker("  aapl ") == "AAPL"
    assert validate_ticker("BRK-B") == "BRK-B"
    assert validate_ticker("^GSPC") == "^GSPC"
    with pytest.raises(ValueError):
        validate_ticker("AAPL; DROP TABLE")
    with pytest.raises(ValueError):
        validate_ticker("TOOLONGTICKERSYMBOL123")

def test_web_search_formats_and_labels_results() -> None:
    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.text.return_value = [
        {"title": "LangGraph Docs", "href": "https://langchain-ai.github.io/langgraph/", "body": "Stateful agents."},
    ]
    with patch("ddgs.DDGS", return_value=fake_ddgs_instance):
        out = run_web_search("LangGraph", max_results=3)
    fake_ddgs_instance.text.assert_called_with(query="LangGraph", max_results=3)
    assert "WEB SEARCH RESULTS" in out
    assert "NOT from uploaded PDF" in out
    assert "LangGraph Docs" in out
    assert "https://langchain-ai.github.io/langgraph/" in out

    fake_ddgs_instance.text.return_value = []
    with patch("ddgs.DDGS", return_value=fake_ddgs_instance):
        empty_out = run_web_search("no hits query")
    assert "No web search results" in empty_out

def test_wikipedia_tool_handles_success_and_missing() -> None:
    fake_page = SimpleNamespace(title="Artificial intelligence", url="https://en.wikipedia.org/wiki/Artificial_intelligence")
    with (
        patch("wikipedia.set_lang"),
        patch("wikipedia.search", return_value=["Artificial intelligence"]),
        patch("wikipedia.page", return_value=fake_page),
        patch("wikipedia.summary", return_value="AI is intelligence demonstrated by machines."),
    ):
        out = run_wikipedia_search("history of artificial intelligence")
    assert "[WIKIPEDIA" in out
    assert "Artificial intelligence" in out

    with patch("wikipedia.set_lang"), patch("wikipedia.search", return_value=[]):
        assert "No Wikipedia articles" in run_wikipedia_search("zzzz_not_real")

def test_stock_info_includes_exchange_currency_and_delay_disclaimer() -> None:
    fake_ticker = MagicMock()
    fake_ticker.info = {
        "longName": "Apple Inc.",
        "exchange": "NMS",
        "currency": "USD",
        "currentPrice": 225.50,
        "previousClose": 220.00,
        "dayLow": 221.0,
        "dayHigh": 226.0,
        "marketState": "CLOSED",
    }
    with patch("yfinance.Ticker", return_value=fake_ticker):
        out = run_stock_info("aapl", action="quote")
    assert "NMS" in out
    assert "USD" in out
    assert "225.50" in out
    assert "delayed" in out.lower()

    bad = run_stock_info("AAPL; rm -rf /")
    assert "validation error" in bad.lower()

class ScriptedToolLLM:
    """Deterministic LLM stub returning scripted AIMessages in sequence."""

    def __init__(self, script: list[AIMessage]) -> None:
        self._script = list(script)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return self._script[idx]

def _make_stub_suite():
    doc = RetrievedDocument("c1", "Cloud computing provides elastic compute.", "handbook.pdf", 10, 0.91, 1, "hybrid_rerank")
    retriever = MagicMock()
    retriever.retrieve.return_value = [doc]
    suite = MagicMock()
    suite.vector_store.count = 1
    suite.get.return_value = retriever
    return suite

def test_agent_direct_answer_skips_tools() -> None:
    llm = ScriptedToolLLM([AIMessage(content="RAG combines retrieval with generation.")])
    tools = create_agent_tools(_make_stub_suite())
    graph = build_agent_graph(llm, tools)
    turn = invoke_agent(graph, "What is RAG?")
    assert turn.answer == "RAG combines retrieval with generation."
    assert turn.tool_trace == []
    assert turn.tool_calls_made == 0

def test_agent_executes_document_search_and_captures_citations() -> None:
    llm = ScriptedToolLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "document_search", "args": {"query": "cloud computing"}}],
            ),
            AIMessage(content="Your PDF covers elastic compute (handbook.pdf, p. 10)."),
        ]
    )
    tools = create_agent_tools(_make_stub_suite())
    graph = build_agent_graph(llm, tools)
    turn = invoke_agent(graph, "What does my PDF say about cloud computing?")
    assert "handbook.pdf" in turn.answer
    assert len(turn.tool_trace) == 1
    assert turn.tool_trace[0]["tool"] == "document_search"
    assert turn.tool_trace[0]["status"] == "ok"
    assert turn.retrieved_sources[0]["source"] == "handbook.pdf"
    assert turn.retrieved_sources[0]["page"] == 10

def test_agent_executes_calculator_and_unknown_tool_safely() -> None:
    llm = ScriptedToolLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc1", "name": "calculator", "args": {"expression": "(250 * 12) / 5"}},
                    {"id": "tc2", "name": "nonexistent_tool", "args": {}},
                ],
            ),
            AIMessage(content="The result is 600."),
        ]
    )
    tools = create_agent_tools(_make_stub_suite())
    graph = build_agent_graph(llm, tools)
    turn = invoke_agent(graph, "Calculate (250 * 12) / 5")
    statuses = {t["tool"]: t["status"] for t in turn.tool_trace}
    assert statuses["calculator"] == "ok"
    assert statuses["nonexistent_tool"] == "invalid_tool"
    assert "600" in turn.tool_trace[0]["output_preview"]

def test_agent_enforces_max_tool_call_limit_no_infinite_loop() -> None:
    class LoopingLLM:
        def __init__(self):
            self.bound_calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if any("limit for this turn has been reached" in str(m.content) for m in messages):
                return AIMessage(content="Reached budget; partial result is 2.")
            self.bound_calls += 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"loop_{self.bound_calls}",
                        "name": "calculator",
                        "args": {"expression": "1 + 1"},
                    }
                ],
            )

    llm = LoopingLLM()
    tools = create_agent_tools(_make_stub_suite())
    graph = build_agent_graph(llm, tools)
    turn = invoke_agent(graph, "Loop forever", max_tool_calls=2, max_iterations=10)
    assert turn.tool_calls_made == 2
    assert "Reached budget" in turn.answer

def test_agent_tool_timeout_handled_gracefully() -> None:
    def _slow(x: str) -> str:
        time.sleep(2.0)
        return x

    slow_tool = StructuredTool.from_function(
        func=_slow, name="slow_tool", description="Sleeps too long."
    )
    llm = ScriptedToolLLM(
        [
            AIMessage(content="", tool_calls=[{"id": "s1", "name": "slow_tool", "args": {"x": "hi"}}]),
            AIMessage(content="The tool timed out safely."),
        ]
    )
    graph = build_agent_graph(llm, [slow_tool], tool_timeout_seconds=0.2)
    turn = invoke_agent(graph, "Run slow tool")
    assert turn.tool_trace[0]["status"] == "timeout"
    assert "timed out" in turn.answer.lower()

def test_twenty_query_suite_integrity() -> None:
    assert len(AGENT_TEST_QUERIES) == 20
    assert len({q.id for q in AGENT_TEST_QUERIES}) == 20
    assert _check_match(["none"], []) is True
    assert _check_match(["none"], ["web_search"]) is False
    assert _check_match(["document_search", "web_search"], ["document_search", "web_search"]) is True
    assert _check_match(["document_search", "web_search"], ["document_search"]) is False

def test_compact_messages_for_budget_prevents_tpm_overflow() -> None:
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    from agent.nodes import _compact_messages_for_budget

    giant_old_tool = "X" * 12000
    giant_new_tool = "Y" * 12000
    messages = [
        SystemMessage(content="sys"),
        HumanMessage(content="turn 1"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "document_search", "args": {"query": "q1"}}]),
        ToolMessage(content=giant_old_tool, tool_call_id="c1", name="document_search"),
        AIMessage(content="answer 1"),
        HumanMessage(content="turn 2"),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "document_search", "args": {"query": "q2"}}]),
        ToolMessage(content=giant_new_tool, tool_call_id="c2", name="document_search"),
    ]
    compacted = _compact_messages_for_budget(
        messages, max_total_chars=14000, max_current_tool_chars=7500
    )
    assert len(compacted[3].content) < 200
    assert compacted[3].tool_call_id == "c1"
    assert len(compacted[-1].content) <= 7600
    assert compacted[-1].tool_call_id == "c2"
    total_chars = sum(len(str(m.content)) for m in compacted)
    assert total_chars < 10000

def test_build_system_prompt_and_zero_tools_direct_mode() -> None:
    from agent.nodes import build_system_prompt

    subset_prompt = build_system_prompt(["document_search", "web_search"])
    assert "document_search" in subset_prompt
    assert "web_search" in subset_prompt
    assert "Disabled sources for this turn" in subset_prompt
    assert "stock_info" in subset_prompt

    none_prompt = build_system_prompt([])
    assert "Enabled tools for this turn: NONE" in none_prompt

    class NoBindLLM:
        def bind_tools(self, tools):
            raise AssertionError("bind_tools must not be called when tools list is empty")

        def invoke(self, messages):
            assert "NONE (direct chat mode)" in str(messages[0].content)
            return AIMessage(content="Direct reply without tools.")

    graph = build_agent_graph(NoBindLLM(), [])
    turn = invoke_agent(graph, "What is RAG?")
    assert turn.answer == "Direct reply without tools."
    assert turn.tool_trace == []


def test_disabled_tool_history_stripping_and_friendly_error() -> None:
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    from agent.nodes import _compact_messages_for_budget, make_model_node

    messages = [
        SystemMessage(content="sys"),
        HumanMessage(content="old pdf question"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "document_search", "args": {"query": "x"}}]),
        ToolMessage(content="secret cv excerpt autoCV.pdf", tool_call_id="c1", name="document_search"),
        AIMessage(content="final old pdf answer from autoCV.pdf"),
        HumanMessage(content="plain chat question"),
        AIMessage(content="plain chat reply"),
        HumanMessage(content="new web question"),
    ]
    cleaned = _compact_messages_for_budget(messages, allowed_tool_names={"web_search"})
    assert all(not isinstance(m, ToolMessage) for m in cleaned)
    assert all(not getattr(m, "tool_calls", None) for m in cleaned)
    assert all("autoCV.pdf" not in str(m.content) for m in cleaned)
    assert any("plain chat reply" in str(m.content) for m in cleaned)

    class FailingDisabledToolLLM:
        def invoke(self, _msgs):
            raise RuntimeError(
                "Error code: 400 - {'error': {'message': \"attempted to call tool 'document_search' "
                "which was not in request.tools\", 'code': 'tool_use_failed'}}"
            )

    node = make_model_node(FailingDisabledToolLLM(), allowed_tool_names={"web_search"})
    out = node({"messages": [HumanMessage(content="Deepika Adloori")], "iterations": 0})
    text = str(out["messages"][0].content)
    assert "Document Search" in text
    assert "deselected" in text
    assert "GROQ_API_KEY" not in text
