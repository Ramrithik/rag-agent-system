"""Persistent SQLite conversation memory, LangGraph checkpointing, and latency logs."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from eval.metrics import compute_latency_stats

logger = logging.getLogger("rag_agent_system.agent.memory")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryManager:
    """Manages isolated chat threads, SQLite checkpoints, and latency telemetry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()
        self._init_metadata_tables()

    def _init_metadata_tables(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    retrieval_mode TEXT NOT NULL DEFAULT 'hybrid_rerank'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turn_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_trace_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES conversations (thread_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS latency_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute("PRAGMA foreign_keys = ON;")

    def create_thread(
        self,
        title: str = "New Chat",
        retrieval_mode: str = "hybrid_rerank",
        thread_id: str | None = None,
    ) -> str:
        """Create and persist a new unique conversation thread ID."""
        tid = thread_id or str(uuid.uuid4())
        normalized_mode = retrieval_mode.strip().lower()
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO conversations
                    (thread_id, title, created_at, updated_at, message_count, retrieval_mode)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (tid, title[:80], now, now, normalized_mode),
            )
        return tid

    def list_threads(self, retrieval_mode: str | None = None) -> list[dict[str, Any]]:
        """Return stored conversations sorted newest first, optionally filtered by strategy."""
        with self._lock:
            if retrieval_mode is not None:
                rows = self._conn.execute(
                    """
                    SELECT thread_id, title, created_at, updated_at, message_count, retrieval_mode
                    FROM conversations
                    WHERE retrieval_mode = ?
                    ORDER BY updated_at DESC
                    """,
                    (retrieval_mode.strip().lower(),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT thread_id, title, created_at, updated_at, message_count, retrieval_mode
                    FROM conversations
                    ORDER BY updated_at DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return dict(row) if row else None

    def rename_thread(self, thread_id: str, title: str) -> None:
        clean = (title or "Untitled Chat").strip()[:80]
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE thread_id = ?",
                (clean, _utc_now(), thread_id),
            )

    def record_turn(
        self,
        thread_id: str,
        *,
        user_query: str,
        assistant_answer: str,
        tool_trace: list[dict[str, Any]] | None = None,
        sources: list[dict[str, Any]] | None = None,
        latency_ms: float | None = None,
        retrieval_mode: str = "hybrid_rerank",
        status: str = "ok",
    ) -> None:
        """Persist rich UI turn history (tools + citations) and latency metrics."""
        self.create_thread(retrieval_mode=retrieval_mode, thread_id=thread_id)
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO turn_metadata
                    (thread_id, role, content, tool_trace_json, sources_json, latency_ms, created_at)
                VALUES (?, 'user', ?, '[]', '[]', NULL, ?)
                """,
                (thread_id, user_query, now),
            )
            self._conn.execute(
                """
                INSERT INTO turn_metadata
                    (thread_id, role, content, tool_trace_json, sources_json, latency_ms, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    assistant_answer,
                    json.dumps(tool_trace or [], ensure_ascii=False),
                    json.dumps(sources or [], ensure_ascii=False),
                    float(latency_ms) if latency_ms is not None else None,
                    now,
                ),
            )
            row = self._conn.execute(
                "SELECT title, message_count FROM conversations WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            new_count = (int(row["message_count"]) if row else 0) + 2
            title = str(row["title"]) if row else "New Chat"
            if title == "New Chat" and user_query.strip():
                title = user_query.strip().replace("\n", " ")[:60]

            self._conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?, message_count = ?, retrieval_mode = ?
                WHERE thread_id = ?
                """,
                (title, now, new_count, retrieval_mode, thread_id),
            )
            if latency_ms is not None:
                self._conn.execute(
                    """
                    INSERT INTO latency_events
                        (thread_id, operation, retrieval_mode, latency_ms, status, created_at)
                    VALUES (?, 'agent_turn', ?, ?, ?, ?)
                    """,
                    (thread_id, retrieval_mode, float(latency_ms), status, now),
                )

    def get_turn_history(self, thread_id: str) -> list[dict[str, Any]]:
        """Load rich UI message history (content, tool_trace, sources) for one thread."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content, tool_trace_json, sources_json, latency_ms, created_at
                FROM turn_metadata
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()
        history: list[dict[str, Any]] = []
        for row in rows:
            history.append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "tool_trace": json.loads(row["tool_trace_json"] or "[]"),
                    "sources": json.loads(row["sources_json"] or "[]"),
                    "latency_ms": row["latency_ms"],
                    "created_at": row["created_at"],
                }
            )
        return history

    def get_checkpoint_messages(self, compiled_graph: Any, thread_id: str) -> list[dict[str, str]]:
        """Inspect user/assistant messages restored directly from LangGraph SQLite checkpoint."""
        snapshot = compiled_graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot or not snapshot.values:
            return []
        raw_messages = snapshot.values.get("messages") or []
        out: list[dict[str, str]] = []
        for msg in raw_messages:
            if isinstance(msg, HumanMessage):
                out.append({"role": "user", "content": str(msg.content)})
            elif isinstance(msg, AIMessage) and msg.content:
                out.append({"role": "assistant", "content": str(msg.content)})
        return out

    def get_latency_summary(self, retrieval_mode: str | None = None) -> dict[str, Any]:
        """Compute actual measured avg/P50/P95 request latency from logged turns."""
        with self._lock:
            if retrieval_mode:
                rows = self._conn.execute(
                    "SELECT latency_ms FROM latency_events WHERE retrieval_mode = ?",
                    (retrieval_mode,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT latency_ms FROM latency_events").fetchall()
        latencies = [float(r["latency_ms"]) for r in rows]
        return compute_latency_stats(latencies)

    def delete_thread(self, thread_id: str) -> None:
        """Delete a conversation's metadata and LangGraph SQLite checkpoints safely."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM turn_metadata WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM latency_events WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM conversations WHERE thread_id = ?", (thread_id,))
            # Clean LangGraph checkpoint tables if present.
            for table in ("checkpoints", "writes"):
                try:
                    self._conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
                except sqlite3.OperationalError:
                    pass

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> "MemoryManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

