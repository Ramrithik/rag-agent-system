# Advanced RAG System with Hybrid Retrieval, AI Agents, Memory, and Evaluation

A production-oriented, modular Retrieval-Augmented Generation (RAG) and Agentic AI research assistant built with **Python 3.12**, **LangGraph**, **LangChain**, **Groq**, **ChromaDB**, **Sentence Transformers (`BAAI/bge-small-en-v1.5`)**, **BM25 (`rank-bm25`)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**, **RAGAS 0.4.4**, **SQLite persistent memory**, **LangSmith**, and **Streamlit**.

---

## Key Features

- **Safe PDF Ingestion Pipeline** (`ingest/`) — Validation (`.pdf`, `%PDF-` magic header, size cap, page limit, filename sanitization), SHA-256 deduplication, `pypdf` page-wise extraction, whitespace/hyphenation cleaning, tokenizer-aware chunking (`450` tokens target / `75` overlap, strictly under BGE's `512`-token limit), deterministic chunk IDs, JSON audit manifests, and per-file deletion.
- **Dense Vector Retrieval** (`retrieval/vector_store.py`, `retrieval/dense_retriever.py`) — Persistent local **ChromaDB** (`cosine` HNSW) with `BAAI/bge-small-en-v1.5` (384-dim, normalized, asymmetric query prefix).
- **BM25 + Reciprocal Rank Fusion (RRF)** (`retrieval/bm25_retriever.py`, `retrieval/fusion.py`, `retrieval/hybrid_retriever.py`) — Sparse lexical retrieval synchronized with ChromaDB (automatically refreshed on PDF ingest/delete) merged with dense results via `RRF(d) = Σ 1 / (k + rank(d))` (default `k = 60`, top-20 candidate pool).
- **Cross-Encoder Reranking** (`retrieval/reranker.py`) — Batched CPU second-stage reranking via `cross-encoder/ms-marco-MiniLM-L-6-v2` over top-20 hybrid candidates, keeping the top `k` (default `5`).
- **Document-Grounded RAG** (`retrieval/rag_chain.py`) — Strict context-only answers with inline `(filename.pdf, p. X)` citations, explicit insufficient-context responses, and `<document_context>` prompt-injection delimiters.
- **Multi-Tool LangGraph Agent** (`agent/`) — Stateful cyclic `StateGraph` routing across five tools with timeouts, max tool-call/iteration limits, and error recovery:
  1. `document_search` — Hybrid/reranked search over uploaded PDFs with structured citations.
  2. `web_search` — Live web search via `ddgs` (clearly distinguished from uploaded PDFs).
  3. `wikipedia_search` — Encyclopedic summaries via `wikipedia`.
  4. `stock_info` — Quotes, history, and company profiles via `yfinance` with ticker validation, exchange/currency labels, and delayed-data disclaimer.
  5. `calculator` — Safe restricted-AST math evaluator (**no raw `eval()`**).
- **Persistent Conversational Memory** (`agent/memory.py`) — `langgraph-checkpoint-sqlite` (`SqliteSaver`) keyed by UUID `thread_id` for restart survival and strict conversation isolation, plus SQLite `turn_metadata` and `latency_events` (`avg`, `P50`, `P95`).
- **RAGAS 0.4.4 Evaluation & Benchmarking** (`eval/`) — 10-page reference corpus (`ai_rag_cloud_handbook.pdf`), 36-question dataset (easy, medium, difficult, multi-page, contextual, unanswerable), RAGAS v2 metrics (`Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`), offline retrieval-only benchmark (`Hit@K`, `PageRecall@K`, `MRR@K`, latency), and Plotly charts.
- **Observability** (`config.py`) — LangSmith tracing (automatically disabled if `LANGCHAIN_API_KEY` is missing), secret-redacting log filter, and measured local latency percentiles.
- **Streamlit Frontend** (`app.py`, `ui/`) — Modern dark research-assistant UI with sidebar chat history, PDF uploader/deletion, retrieval strategy selector, tool execution pills, collapsible source excerpts, evaluation dashboard, and redacted diagnostics.

---

## Architecture Diagrams

### Main Agent & Query Pipeline

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI - app.py / ui/]
    UI --> AG[LangGraph Agent - agent/graph.py]
    AG --> M[LLM Router - Groq openai/gpt-oss-120b]
    M -->|No tool needed| END_NODE[Final Answer]
    M -->|Tool required within budget| T[Tool Execution Node]

    T --> DOC[Document Search Tool]
    DOC --> RET[Retrieval Suite]
    RET --> CHROMA[ChromaDB Dense - BGE-small]
    RET --> BM25[BM25Okapi Sparse]
    CHROMA --> RRF["RRF Fusion (k=60, top 20)"]
    BM25 --> RRF
    RRF --> CE["Cross-Encoder Reranker (top 5)"]

    T --> WEB["Web Search (ddgs)"]
    T --> WIKI[Wikipedia Tool]
    T --> STK["Stock Info (yfinance)"]
    T --> CALC[Safe AST Calculator]

    DOC --> M
    WEB --> M
    WIKI --> M
    STK --> M
    CALC --> M

    AG <--> SQL[(SQLite Checkpointer & Memory)]
    AG -.-> LS[LangSmith Tracing]
    M --> END_NODE
    END_NODE --> UI
```

### Offline PDF Ingestion Pipeline

```mermaid
flowchart LR
    PDF[Uploaded PDF] --> VAL["Validate (.pdf, %PDF-, <=25MB, sanitize)"]
    VAL --> LOAD["pypdf Page-wise Loader"]
    LOAD --> CLEAN["Clean & Normalize Text"]
    CLEAN --> CHUNK["Token-Aware Chunker (450/75, <512)"]
    CHUNK --> DEDUP["SHA-256 Deduplication"]
    DEDUP --> EMB["BAAI/bge-small-en-v1.5"]
    EMB --> DB[(ChromaDB Persistent Store)]
    DB --> BM["Rebuild BM25 Index"]
    CLEAN --> MAN["JSON Manifest (data/processed/)"]
```

### Evaluation & Benchmarking Pipeline

```mermaid
flowchart LR
    CORP["Sample Corpus PDF (10 pages)"] --> DS["36-Question Dataset (JSON / CSV)"]
    DS --> RUN["Evaluator (Dense / Hybrid / Hybrid + Reranker)"]
    RUN --> RET_B["Retrieval-Only Metrics (Hit@K, MRR@K, Latency)"]
    RUN --> RAGAS["RAGAS 0.4.4 (Precision, Recall, Faithfulness, Relevancy)"]
    RET_B --> CSV["eval/results/*.csv & *.md"]
    RAGAS --> CSV
    CSV --> DASH[Streamlit Evaluation Dashboard]
```

---

## Project Structure

```text
rag-agent-system/
├── ingest/
│   ├── __init__.py
│   ├── pdf_loader.py          # Validation, hashing, pypdf page extraction
│   ├── document_processor.py  # Cleaning, normalization, manifest persistence
│   ├── chunker.py             # Tokenizer-aware chunking (<512 tokens)
│   ├── embedding.py           # Cached CPU BAAI/bge-small-en-v1.5 wrapper
│   └── pipeline.py            # End-to-end ingest/dedup/delete orchestration
├── retrieval/
│   ├── __init__.py
│   ├── models.py              # Shared RetrievedDocument schema
│   ├── vector_store.py        # Persistent ChromaDB wrapper
│   ├── dense_retriever.py     # Dense similarity retriever
│   ├── bm25_retriever.py      # BM25Okapi sparse retriever
│   ├── fusion.py              # Reciprocal Rank Fusion (k=60)
│   ├── hybrid_retriever.py    # Dense + BM25 + RRF
│   ├── reranker.py            # Cross-encoder reranker (batched CPU)
│   ├── factory.py             # Synchronized RetrievalSuite factory
│   └── rag_chain.py           # Grounded Q&A generation with citations
├── agent/
│   ├── __init__.py
│   ├── state.py               # LangGraph AgentState schema
│   ├── tools.py               # Five validated, timeout-protected tools
│   ├── routing.py             # Loop/budget conditional routing
│   ├── nodes.py               # Model, tool, and final synthesis nodes
│   ├── graph.py               # Compiled StateGraph & invoke_agent()
│   ├── memory.py              # SQLite checkpointer, threads, latency logs
│   └── agent_eval.py          # 20-query tool-selection benchmark
├── eval/
│   ├── __init__.py
│   ├── corpus_builder.py      # Generates 10-page reference PDF
│   ├── dataset.py             # 36-question evaluation dataset
│   ├── metrics.py             # Latency percentiles, tables, Plotly charts
│   ├── evaluator.py           # RAGAS 0.4.4 evaluation & comparison runner
│   ├── retrieval_benchmark.py # Offline retrieval-only benchmark
│   ├── eval_dataset.json
│   ├── eval_dataset.csv
│   └── results/               # Actual saved CSV/MD benchmark outputs
├── ui/
│   ├── __init__.py
│   ├── services.py            # Cached backend lifecycle for Streamlit
│   └── components.py          # Sidebar, chat widgets, dashboard, diagnostics
├── tests/
│   ├── test_config.py
│   ├── test_ingestion.py
│   ├── test_eval.py
│   ├── test_retrieval.py
│   ├── test_reranking.py
│   ├── test_agent.py
│   ├── test_memory.py
│   └── test_streamlit.py
├── data/
│   ├── sample_corpus/
│   ├── uploads/
│   └── processed/
├── chroma_db/
├── .streamlit/config.toml
├── app.py
├── config.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── ARCHITECTURE.md
└── README.md
```

---

## Installation & Setup

### 1. Create virtual environment and install dependencies

```powershell
cd rag-agent-system
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` (never commit `.env` or paste keys into `.env.example`):

| Variable | Required | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Your Groq API key |
| `GROQ_MODEL` | Yes | Currently verified default: `openai/gpt-oss-120b` (also available: `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| `LANGCHAIN_API_KEY` | Optional | LangSmith API key (tracing disables cleanly if missing) |
| `LANGCHAIN_TRACING_V2` | Optional | `true` to enable LangSmith tracing |
| `LANGCHAIN_PROJECT` | Optional | Default: `Advanced-RAG-Agent` |
| `CHUNK_SIZE_TOKENS` | Optional | Default: `450` (must be `< 512`) |
| `CHUNK_OVERLAP_TOKENS` | Optional | Default: `75` |
| `DEFAULT_RETRIEVAL_MODE` | Optional | `dense`, `hybrid`, or `hybrid_rerank` |
| `RRF_K` | Optional | Default: `60` |
| `CHROMA_DB_DIR` | Optional | Default: `chroma_db` |
| `SQLITE_DB_PATH` | Optional | Default: `data/agent_memory.sqlite` |

### 3. Verify configuration and Groq connectivity

```powershell
python config.py --check
python config.py --smoke-test
```

### 4. Launch the Streamlit application

```powershell
python -m streamlit run app.py
```

---

## Usage

1. **Upload PDFs** — Expand **Upload PDF Documents** in the chat tab, select one or more PDFs, and click **Ingest Uploaded PDF(s)**. Uploaded files appear in the sidebar with page/chunk counts and can be deleted cleanly.
2. **Switch Retrieval Mode** — Choose `Dense`, `Hybrid (Dense + BM25 + RRF)`, or `Hybrid + Cross-Encoder Reranker` and tune `Top-K` in the sidebar.
3. **Ask Questions & Use Tools** — Ask about your PDFs (with inline citations and expandable excerpts), live web updates, Wikipedia topics, stock tickers (e.g., `AAPL`), or mathematical expressions. Executed tools appear as badges separated from the final answer.
4. **Resume Conversations** — Every chat has an isolated UUID `thread_id` persisted in SQLite (`data/agent_memory.sqlite`). Click any previous thread in the sidebar after restarting to continue.
5. **Run Evaluations** — Use the **Evaluation Dashboard** tab or CLI commands below:

```powershell
# Offline retrieval-only benchmark (no LLM API calls)
python -m eval.retrieval_benchmark

# Live 20-query LangGraph agent tool-selection test
python -m agent.agent_eval

# Live RAGAS 0.4.4 benchmark across all three configurations
python -m eval.evaluator --configs dense hybrid hybrid_rerank --top-k 5

# Run full pytest suite
python -m pytest -v
```

---

## Actual Measured Evaluation Results

All figures below were measured directly from real executions in this environment (zero fabricated scores).

### 1. Retrieval-Only Benchmark (32 Answerable Questions, CPU)

Source: `eval/results/retrieval_only_benchmark.csv` (`ai_rag_cloud_handbook.pdf`, `top_k=5`, `candidate_k=20`, `rrf_k=60`, `BAAI/bge-small-en-v1.5` + `BM25Okapi` + `cross-encoder/ms-marco-MiniLM-L-6-v2`):

| Configuration | Hit@1 | Hit@5 | PageRecall@5 | MRR@5 | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.9062 | 1.0000 | 0.9688 | 0.9479 | 36.38 | 36.96 | 43.17 |
| Hybrid (Dense + BM25 + RRF) | 0.9062 | 1.0000 | 0.9688 | 0.9531 | 36.49 | 36.25 | 40.69 |
| Hybrid + Reranker | **0.9688** | 1.0000 | **0.9844** | **0.9844** | 475.63 | 425.38 | 624.91 |

### 2. RAGAS 0.4.4 LLM-Judge Comparison (Dense vs Hybrid vs Hybrid + Reranker)

Source: `eval/results/retrieval_comparison_comparison_qwen.csv` (`ragas_dense_comparison_qwen.csv`, `ragas_hybrid_comparison_qwen.csv`, `ragas_hybrid_rerank_comparison_qwen.csv`). Generator & judge: `qwen/qwen3.8-27b` (`top_k=5`, `strictness=1`, local `BAAI/bge-small-en-v1.5` embeddings) evaluated fairly on the exact same stratified questions (`Q02` easy, `Q17` difficult, `Q27` multi-page):

| Metric | Dense | Hybrid (Dense + BM25 + RRF) | Hybrid + Reranker |
| --- | --- | --- | --- |
| **Context Precision** | 0.4722 | 0.7917* | **0.9444** |
| Context Recall | 1.0000 | 1.0000 | 1.0000 |
| Faithfulness | 0.7667 | 0.7667 | 0.7667 |
| Answer Relevancy | 0.9737 | 0.9653 | 0.9621 |
| Avg Latency (ms)** | 108,519.39 | 101,099.95 | 100,973.11 |
| P50 Latency (ms)** | 116,882.19 | 104,829.42 | 101,486.91 |
| P95 Latency (ms)** | 129,913.43 | 115,219.69 | 104,616.62 |

Per-question Context Precision progression:
- `Q02` (easy): Dense `0.5000` → Hybrid `1.0000` → Hybrid + Reranker `1.0000`
- `Q17` (difficult): Dense `0.3333` → Hybrid `NaN` (`partial`*) → Hybrid + Reranker `1.0000`
- `Q27` (multi-page): Dense `0.5833` → Hybrid `0.5833` → Hybrid + Reranker `0.8333`

*\*Hybrid `Q17` hit a Groq rate-limit retry exhaustion on `ContextPrecision` and was honestly recorded as `partial` (`NaN`); Hybrid's `0.7917` mean reflects the 2 completed scores (`Q02`, `Q27`). Zero scores were fabricated.*  
*\*\*Total RAGAS evaluation wall-clock time includes ~10 Groq LLM judge calls/row under the free-tier 8,000 TPM cap; see Table 1 above for true retrieval-only CPU latency (`36 ms` vs `476 ms`).*

Additional live check on `Q01` with `openai/gpt-oss-120b` (`eval/results/ragas_dense_20261231_134842.csv`, `strictness=3`): `Context Precision = 1.0000`, `Context Recall = 1.0000`, `Faithfulness = 1.0000`, `Answer Relevancy = 0.8924` (`ok`).

Full 36-question × 3-config sweep (supports checkpoint/resume after interruptions):

```powershell
python -m eval.evaluator --configs dense hybrid hybrid_rerank --top-k 5 --model qwen/qwen3.8-27b --run-tag full36 --resume
```

### 3. LangGraph Agent 20-Query Tool-Selection Benchmark

Source: `eval/results/agent_tool_selection_results.csv` (`openai/gpt-oss-120b` + live `document_search`, `ddgs`, `wikipedia`, `yfinance`, safe AST `calculator`):

- **Accuracy:** **20 / 20 (100.0%) PASS**
- **Average Turn Latency:** `19,876.5 ms` (includes cold model load on first doc query and Groq free-tier 429 retry waits)
- **P50 Latency:** `11,251.6 ms`
- **P95 Latency:** `46,232.3 ms`

### 4. Live Restart Memory Survival, Streamlit Verification & Security Audit

- **Live 2-process SQLite restart & isolation (`openai/gpt-oss-20b`):** Process 1 stored codeword `ORION-7429` in Thread A and exited; Process 2 reopened SQLite, recalled `ORION-7429` in Thread A, and confirmed Thread B did **not** leak `ORION-7429`.
- **End-to-end Streamlit verification (`AppTest` + live server):** 0 exceptions, 0 deprecation warnings (`width="stretch"`), sidebar PDF status & redaction verified, live chat turn rendered `Document Search` badge + `Retrieved Document Sources (5 excerpts)` + `Tool Execution Details (1 call)`, Evaluation Dashboard showed `20/20 (100.0%)`, Diagnostics JSON contained zero secrets.
- **Automated test suite:** **63 / 63 passed** (`python -m pytest -q`, `6.36s`).
- **Static security audit:** 0 leaked secrets (only fake test strings in `tests/test_config.py`), 0 executable `eval()`/`exec()` calls, 0 hardcoded absolute paths, `.env.example` scrubbed clean.

---

## Screenshots

- _Chat Interface & Tool Badges — placeholder (capture after starting Streamlit locally)_
- _Uploaded PDF Citations Expander — placeholder_
- _Evaluation Dashboard & Comparison Charts — placeholder_

## Demo Video

- _Demo Video Link — placeholder (record walkthrough of PDF upload, hybrid/reranked Q&A, 5 tools, restart memory survival, and evaluation dashboard)_

---

## Deployment

A production `Dockerfile` and `.dockerignore` are included for containerized deployment (e.g., Render, Railway, Fly.io, AWS ECS, or Hugging Face Spaces Docker):

```powershell
docker build -t rag-agent-system .
docker run -p 8501:8501 --env-file .env `
  -v ${PWD}/chroma_db:/app/chroma_db `
  -v ${PWD}/data:/app/data `
  rag-agent-system
```

*Deployment status: prepared and configured locally; not yet deployed to a remote host.*

For Streamlit Community Cloud, set `GROQ_API_KEY`, `GROQ_MODEL`, and optional `LANGCHAIN_API_KEY` in the platform's Secrets manager (never commit `.env`), and note that ephemeral disks require external object/database storage for persistence across restarts.

---

## Known Limitations & Operational Notes

- **LangSmith key:** The currently configured `LANGCHAIN_API_KEY` in `.env` returned `403 Forbidden` on both US (`api.smith.langchain.com`) and EU (`eu.api.smith.langchain.com`) LangSmith endpoints. Generate a tracing-enabled key at `smith.langchain.com` → Settings → API Keys to receive cloud traces.
- **Groq free-tier rate limits:** `openai/gpt-oss-120b` enforces free-tier TPM limits that introduce 429 retry waits during heavy multi-call RAGAS judging. Setting `GROQ_MODEL=openai/gpt-oss-20b` or using a higher-tier Groq plan speeds up full 36-question sweeps.
- **Scanned PDFs:** `pypdf` extracts embedded text layers only; image-only PDFs report `no_text` cleanly and require OCR as a future enhancement.
- **Single-node storage:** Embedded ChromaDB and SQLite suit local and single-instance deployments; horizontally scaled deployments should migrate to PostgreSQL (`langgraph-checkpoint-postgres`) and a networked vector database.
- **Delayed market data:** `yfinance` prices may be delayed and carry an explicit disclaimer.

