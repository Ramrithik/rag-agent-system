"""Phase 6 tests: SQLite persistent memory, restart survival, and thread isolation."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from agent.graph import build_agent_graph, invoke_agent
from agent.memory import MemoryManager


class MemoryEchoLLM:
    """Remembers what the user said earlier in the thread to prove state restoration."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        user_msgs = [str(m.content) for m in messages if m.type == "human"]
        if len(user_msgs) == 1:
            return AIMessage(content=f"Noted: {user_msgs[0]}")
        return AIMessage(content=f"Earlier you said: '{user_msgs[0]}'. Now: '{user_msgs[-1]}'.")


def test_memory_persists_across_restart_and_isolates_threads(tmp_path: Path) -> None:
    db_file = tmp_path / "agent_memory.sqlite"
    llm = MemoryEchoLLM()

    # Session 1: create two separate threads and write distinct facts
    with MemoryManager(db_file) as mem1:
        graph1 = build_agent_graph(llm, [], checkpointer=mem1.checkpointer)
        tid_alice = mem1.create_thread(title="New Chat")
        tid_bob = mem1.create_thread(title="New Chat")
        assert tid_alice != tid_bob

        t1 = invoke_agent(graph1, "My favorite database is ChromaDB.", thread_id=tid_alice)
        mem1.record_turn(
            tid_alice,
            user_query="My favorite database is ChromaDB.",
            assistant_answer=t1.answer,
            latency_ms=t1.latency_ms,
            retrieval_mode="hybrid_rerank",
        )

        t2 = invoke_agent(graph1, "My favorite language is Python.", thread_id=tid_bob)
        mem1.record_turn(
            tid_bob,
            user_query="My favorite language is Python.",
            assistant_answer=t2.answer,
            latency_ms=t2.latency_ms,
            retrieval_mode="dense",
        )

    # Simulated full application restart: open brand new MemoryManager + graph
    with MemoryManager(db_file) as mem2:
        graph2 = build_agent_graph(llm, [], checkpointer=mem2.checkpointer)
        threads = mem2.list_threads()
        assert len(threads) == 2

        alice_follow = invoke_agent(graph2, "What is my favorite database?", thread_id=tid_alice)
        assert "ChromaDB" in alice_follow.answer
        assert "Python" not in alice_follow.answer  # No cross-thread leakage!

        bob_follow = invoke_agent(graph2, "What is my favorite language?", thread_id=tid_bob)
        assert "Python" in bob_follow.answer
        assert "ChromaDB" not in bob_follow.answer

        # Checkpoint state API
        cp_msgs = mem2.get_checkpoint_messages(graph2, tid_alice)
        assert len(cp_msgs) == 4  # 2 human + 2 AI

        # Rich history & auto-generated titles
        alice_hist = mem2.get_turn_history(tid_alice)
        assert len(alice_hist) == 2
        assert "ChromaDB" in mem2.get_thread(tid_alice)["title"]

        # Actual measured latency summary
        lat = mem2.get_latency_summary()
        assert lat["count"] == 2
        assert lat["p50_ms"] >= 0.0
        assert lat["p95_ms"] >= lat["p50_ms"]

        # Delete thread removes metadata + checkpoints
        mem2.delete_thread(tid_bob)
        assert len(mem2.list_threads()) == 1
        assert mem2.get_checkpoint_messages(graph2, tid_bob) == []


def test_multiple_conversations_per_strategy(tmp_path: Path) -> None:
    db_file = tmp_path / "strategy_memory.sqlite"
    llm = MemoryEchoLLM()
    with MemoryManager(db_file) as mem:
        graph = build_agent_graph(llm, [], checkpointer=mem.checkpointer)
        d1 = mem.create_thread(title="Dense Chat 1", retrieval_mode="dense")
        d2 = mem.create_thread(title="Dense Chat 2", retrieval_mode="dense")
        h1 = mem.create_thread(title="Hybrid Chat 1", retrieval_mode="hybrid")
        h2 = mem.create_thread(title="Hybrid Chat 2", retrieval_mode="hybrid")
        r1 = mem.create_thread(title="Rerank Chat 1", retrieval_mode="hybrid_rerank")

        assert len({d1, d2, h1, h2, r1}) == 5
        assert len(mem.list_threads(retrieval_mode="dense")) == 2
        assert len(mem.list_threads(retrieval_mode="hybrid")) == 2
        assert len(mem.list_threads(retrieval_mode="hybrid_rerank")) == 1

        invoke_agent(graph, "Dense chat one secret", thread_id=d1)
        mem.record_turn(d1, user_query="Dense chat one secret", assistant_answer="Saved 1", retrieval_mode="dense")
        invoke_agent(graph, "Dense chat two secret", thread_id=d2)
        mem.record_turn(d2, user_query="Dense chat two secret", assistant_answer="Saved 2", retrieval_mode="dense")

        # Deleting one Dense conversation preserves the other Dense conversation and all other strategies.
        mem.delete_thread(d1)
        assert [t["thread_id"] for t in mem.list_threads(retrieval_mode="dense")] == [d2]
        assert len(mem.list_threads(retrieval_mode="hybrid")) == 2
        assert len(mem.list_threads(retrieval_mode="hybrid_rerank")) == 1


