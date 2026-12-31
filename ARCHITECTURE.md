# Architecture Reference — Advanced RAG & Agentic AI System

## 1. Design Principles

1. **Modular boundaries** — Ingestion, retrieval, reranking, evaluation, agent orchestration, persistent memory, and UI live in independent packages with narrow dataclass/protocol contracts (`PageDocument`, `ProcessedDocument`, `Chunk`, `RetrievedDocument`, `RAGResponse`, `AgentTurnResult`).
2. **Evidence-first grounding** — Document questions are answered strictly from retrieved excerpts tagged with `(filename.pdf, p. X)` inside explicit `<document_context>` delimiters.
3. **Zero fabricated metrics** — Evaluation pipelines mark missing API keys or judge failures as `failed`/`partial` with `NaN` scores instead of inventing numbers.
4. **Defense in depth** — Upload validation (`%PDF-` header, size cap, filename sanitization), secret redaction in logs, prompt-injection boundaries, restricted AST math evaluation (no `eval()`), regex ticker validation, bounded agent loops, per-tool timeouts, and UUID-isolated SQLite memory.
5. **Testability without live APIs** — Embedders (`Embedder` protocol), rerankers (`PairScorer` protocol), LLMs, and RAGAS metric factories are injectable for deterministic offline `pytest` verification.

## 2. Package Map

| Package / File | Responsibility |
| --- | --- |
| `config.py` | Environment loading, validation, secret-redacting log filter, safe LangSmith toggling, Groq LLM factory. |
| `ingest/pdf_loader.py` | Extension/size/header/page validation, SHA-256 hashing, `pypdf` page-wise extraction. |
| `ingest/document_processor.py` | NFKC normalization, control-char stripping, dehyphenation, whitespace cleanup, JSON manifest persistence. |
| `ingest/chunker.py` | Tokenizer-aware packing targeting 450 tokens / 75 overlap (strictly `< 512`), deterministic `chunk_id` generation. |
| `ingest/embedding.py` | Cached CPU-batched `BAAI/bge-small-en-v1.5` encoder with asymmetric query prefixing. |
| `ingest/pipeline.py` | End-to-end ingest/dedup/delete orchestration with BM25 refresh callback. |
| `retrieval/models.py` | Shared `RetrievedDocument` schema and citation serialization. |
| `retrieval/vector_store.py` | Persistent `ChromaDB` collection (`cosine`), duplicate skipping, per-file deletion. |
| `retrieval/dense_retriever.py` | Dense top-k retrieval wrapper with latency timing. |
| `retrieval/bm25_retriever.py` | In-memory `BM25Okapi` index preserving acronyms/error codes, synced with ChromaDB. |
| `retrieval/fusion.py` | Reciprocal Rank Fusion `RRF(d) = Σ 1 / (k + rank(d))` with `chunk_id` deduplication. |
| `retrieval/hybrid_retriever.py` | Dual-leg Dense + BM25 retrieval fused via RRF (top-20 candidate pool). |
| `retrieval/reranker.py` | Batched CPU `cross-encoder/ms-marco-MiniLM-L-6-v2` second-stage reranker keeping top-k. |
| `retrieval/factory.py` | Single synchronized wiring point returning `RetrievalSuite`. |
| `retrieval/rag_chain.py` | Document-grounded RAG prompt, `<document_context>` isolation, and citation formatting. |
| `agent/state.py` | LangGraph `AgentState` schema with per-turn tracking fields. |
| `agent/tools.py` | Five timeout-protected LangChain tools (`document_search`, `web_search`, `wikipedia_search`, `stock_info`, `calculator`). |
| `agent/routing.py` | Conditional edge enforcing `max_tool_calls` and `max_iterations`. |
| `agent/nodes.py` | `model`, `tools`, and `final` synthesis nodes with error recovery and source capture. |
| `agent/graph.py` | Compiled `StateGraph` (`START -> model -> tools/final/END`) and `invoke_agent()`. |
| `agent/memory.py` | `SqliteSaver` checkpointing, `conversations`, `turn_metadata`, and `latency_events` tables. |
| `agent/agent_eval.py` | 20-query tool-selection benchmark runner. |
| `eval/corpus_builder.py` | Generates the 10-page `ai_rag_cloud_handbook.pdf` reference corpus. |
| `eval/dataset.py` | 36 curated Q&A pairs across easy, medium, difficult, multi-page, contextual, and unanswerable categories. |
| `eval/metrics.py` | `avg`/`P50`/`P95` latency stats, summary aggregations, Markdown tables, and Plotly charts. |
| `eval/evaluator.py` | RAGAS v2 (`0.4.x`) async evaluator and multi-config comparison runner. |
| `eval/retrieval_benchmark.py` | Offline retrieval-only benchmark (`Hit@1`, `Hit@5`, `PageRecall@5`, `MRR@5`, latency). |
| `ui/services.py` | `@st.cache_resource` backend initialization for Streamlit. |
| `ui/components.py` | Custom styling, sidebar, uploader, tool pills, collapsible citations, evaluation dashboard, diagnostics. |
| `app.py` | Thin Streamlit entry point composing UI tabs and chat turn lifecycle. |

## 3. Data & Metadata Contracts

Every chunk stored in ChromaDB carries:

```json
{
  "source": "filename.pdf",
  "page": 1,
  "chunk_id": "<sha256_12>_p1_c0",
  "file_hash": "<full_sha256>",
  "chunk_index": 0,
  "token_count": 382,
  "total_pages": 10
}
```

Every `RetrievedDocument` carries `chunk_id`, `text`, `source`, `page`, `score`, `rank`, `retrieval_method`, `metadata`, and `score_breakdown` (e.g., `dense_score`, `dense_rank`, `bm25_score`, `bm25_rank`, `rrf_score`, `rerank_score`).

## 4. Runtime Flow & Failure Modes

- **PDF ingestion**: Invalid extension/header/size fails early with `PDFValidationError`; corrupted/encrypted PDFs return `PDFLoadError` cleanly without crashing; duplicate SHA-256 hashes skip re-embedding; deletion purges ChromaDB vectors, JSON manifest, uploaded file, and rebuilds BM25.
- **Agent execution**: Conditional routing guarantees termination within `max_tool_calls` (default 6) and `max_iterations` (default 12). Tool exceptions and timeouts convert into structured `ToolMessage` errors so the LLM recovers honestly rather than crashing or fabricating tool outputs.
- **Memory isolation**: Every conversation receives a UUID `thread_id`. Per-turn counters (`tool_calls_made`, `iterations`, `tool_trace`, `retrieved_sources`) reset on each new `HumanMessage` so prior turns never exhaust future turn budgets.
- **Observability**: `configure_langsmith()` activates tracing only when `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` is present. Local SQLite `latency_events` always records real wall-clock turn timings for `avg`, `P50`, and `P95`.
- **Scaling path**: Replace embedded `ChromaDB` with a dedicated Chroma server / Qdrant / pgvector and `SqliteSaver` with `PostgresSaver` (`langgraph-checkpoint-postgres`) for multi-replica production deployments.

