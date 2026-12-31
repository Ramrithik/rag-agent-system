"""Build a clean, multi-page reference PDF corpus for evaluation and demos."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

SAMPLE_CORPUS_FILENAME = "ai_rag_cloud_handbook.pdf"

# Each entry maps cleanly to one PDF page (exact page numbers match eval_dataset.py).
HANDBOOK_PAGES: list[tuple[str, str]] = [
    (
        "Chapter 1: Foundations of Retrieval-Augmented Generation (RAG)",
        (
            "Retrieval-Augmented Generation (RAG) is an AI architecture that combines parametric "
            "language models with non-parametric external knowledge retrieval. Instead of relying "
            "solely on facts memorized during pre-training, a RAG pipeline retrieves relevant "
            "passages from an indexed corpus at query time and supplies them as grounded context "
            "to the generator model.\n\n"
            "The primary advantages of RAG over standalone fine-tuning include lower hallucination "
            "rates, immediate knowledge updates without retraining weights, transparent source "
            "citations at the document and page level, and stronger enterprise access control "
            "because documents can be filtered before generation. Fine-tuning remains superior for "
            "teaching specialized output styles, domain jargon, or structured reasoning formats, "
            "while RAG excels at factual freshness and verifiability.\n\n"
            "A standard RAG pipeline contains two phases: offline indexing (document loading, "
            "text cleaning, chunking, embedding generation, and vector storage) and online "
            "inference (query encoding, retrieval, optional reranking, prompt construction, and "
            "citation-aware answer synthesis)."
        ),
    ),
    (
        "Chapter 2: Document Ingestion and Token-Aware Chunking",
        (
            "Reliable RAG quality begins with accurate ingestion. PDF extractors such as pypdf "
            "parse documents page by page, preserving the original filename and 1-indexed page "
            "number in chunk metadata. Ingestion pipelines must handle empty pages, scanned "
            "documents without embedded text layers, password-protected files, and malformed PDF "
            "headers without crashing the application.\n\n"
            "Chunking balances semantic completeness against embedding model capacity. The "
            "BAAI/bge-small-en-v1.5 embedding model enforces a hard maximum input length of 512 "
            "tokens, including special boundary tokens such as [CLS] and [SEP]. Using a target "
            "chunk size between 400 and 450 tokens with approximately 75 tokens of overlap "
            "prevents truncation while retaining cross-boundary context between adjacent chunks.\n\n"
            "Whitespace normalization removes redundant spaces, null bytes, and line-break "
            "hyphenation artifacts before tokenization. Assigning deterministic chunk IDs derived "
            "from the SHA-256 content hash, page number, and chunk index prevents duplicate "
            "ingestion when users re-upload identical documents and enables reliable deduplication "
            "during hybrid rank fusion."
        ),
    ),
    (
        "Chapter 3: Dense Embeddings and Vector Databases",
        (
            "Dense retrieval maps both documents and queries into a shared continuous vector "
            "space where semantic similarity corresponds to geometric proximity. BAAI/bge-small-"
            "en-v1.5 produces 384-dimensional normalized embeddings optimized for English semantic "
            "search while remaining lightweight enough for low-latency CPU inference. For "
            "asymmetric retrieval, BGE recommends prefixing user queries with the instruction "
            "'Represent this sentence for searching relevant passages: ' while embedding document "
            "passages without a prefix.\n\n"
            "ChromaDB serves as a persistent local vector database supporting Hierarchical "
            "Navigable Small World (HNSW) approximate nearest neighbor search. Configuring the "
            "collection with cosine distance allows similarity scores to be computed as 1 minus "
            "cosine distance. Storing scalar metadata fields such as source, page, chunk_id, and "
            "file_hash enables targeted deletion of a single uploaded document and filtered search.\n\n"
            "Dense retrieval excels at paraphrased questions and conceptual matches where query "
            "terms differ from passage wording, but it can struggle on rare acronyms, exact error "
            "codes, SKU identifiers, or highly specific lexical terms."
        ),
    ),
    (
        "Chapter 4: Sparse Retrieval (BM25) and Hybrid Search",
        (
            "BM25 (Best Matching 25) is a probabilistic sparse keyword retrieval algorithm "
            "derived from TF-IDF. Unlike naive term frequency, BM25 applies term-frequency "
            "saturation governed by parameter k1 (commonly 1.2 to 2.0) and document-length "
            "normalization governed by parameter b (typically 0.75). Consequently, repeating a "
            "keyword fifty times in a chunk yields diminishing score returns, and longer passages "
            "are not unfairly favored solely for containing more words.\n\n"
            "Because BM25 relies on exact inverted lexical matching, it strongly outperforms "
            "dense embeddings on exact codes, proper nouns, function names, model identifiers, "
            "and compliance clauses. Hybrid retrieval combines dense semantic search and BM25 "
            "sparse search to capture both conceptual intent and exact keyword precision.\n\n"
            "Keeping BM25 synchronized with the vector database is essential: whenever a PDF is "
            "ingested or deleted, the in-memory BM25 corpus index must be rebuilt or invalidated "
            "so stale chunks never appear in sparse search results."
        ),
    ),
    (
        "Chapter 5: Reciprocal Rank Fusion (RRF)",
        (
            "When combining ranked lists from heterogeneous retrievers such as ChromaDB cosine "
            "similarity and BM25 Okapi scores, raw scores cannot be added directly because they "
            "live on incompatible numerical scales. Reciprocal Rank Fusion (RRF) solves this by "
            "merging rankings solely through ordinal rank positions.\n\n"
            "The RRF score for a candidate document d across a set of retrieval lists R is "
            "defined as RRF(d) = sum over r in R of 1 / (k + rank_r(d)), where rank_r(d) is the "
            "1-based position of document d in list r and k is a smoothing constant, commonly set "
            "to 60. A larger k dampens the advantage of appearing at rank 1 in only one retriever "
            "and rewards documents that appear consistently near the top of multiple retrievers.\n\n"
            "Candidate deduplication must occur using stable chunk identifiers before summing "
            "scores. In a two-stage hybrid pipeline, RRF typically retains the top 20 fused "
            "candidates to pass onward to a cross-encoder reranker."
        ),
    ),
    (
        "Chapter 6: Cross-Encoder Reranking",
        (
            "Bi-encoder embedding models encode the query and each document independently, "
            "enabling fast precomputation and millisecond vector lookup, yet preventing fine-"
            "grained token-level interaction between query and passage words. Cross-encoders "
            "address this limitation by concatenating the query and candidate passage into a "
            "single input sequence and passing it through full self-attention layers.\n\n"
            "The model cross-encoder/ms-marco-MiniLM-L-6-v2 is a compact 6-layer MiniLM network "
            "fine-tuned on the MS MARCO passage ranking benchmark. It outputs an unbounded "
            "relevance logit for each (query, passage) pair. Higher logits indicate stronger "
            "relevance. Because full attention over pairs is computationally more expensive than "
            "dot products, cross-encoders are deployed strictly in the second stage over a small "
            "candidate pool - typically the top 20 chunks returned by hybrid RRF - before keeping the "
            "top 5 chunks for generation.\n\n"
            "On CPU deployments, batching pairs (for example batch size 16) significantly "
            "improves reranking throughput while maintaining predictable tail latency."
        ),
    ),
    (
        "Chapter 7: Quantitative RAG Evaluation with RAGAS",
        (
            "RAGAS (Retrieval-Augmented Generation Assessment) provides reference-free and "
            "reference-guided metrics to diagnose retrieval and generation failures separately. "
            "The core quartet consists of Context Precision, Context Recall, Faithfulness, and "
            "Answer Relevancy, each scored between 0.0 and 1.0 where higher values indicate "
            "better quality.\n\n"
            "Context Precision measures signal-to-noise ratio and ranking quality - whether the "
            "most useful chunks appear near the top of the retrieved list. Context Recall "
            "compares retrieved chunks against a reference ground-truth answer to quantify how "
            "much required information was actually recovered. Faithfulness decomposes the "
            "generated answer into atomic factual claims and verifies each claim against the "
            "retrieved contexts to detect hallucinations. Answer Relevancy checks whether the "
            "response directly addresses the user question by generating synthetic questions "
            "from the answer and measuring semantic similarity to the original query.\n\n"
            "Production teams pair quality metrics with P50 (median) and P95 (tail) latency "
            "percentiles to quantify the trade-off between accuracy gains from reranking and "
            "additional inference time. Missing or failed API evaluations must be flagged as "
            "failed rather than imputed with fabricated numbers."
        ),
    ),
    (
        "Chapter 8: Agentic AI Workflows with LangGraph",
        (
            "LangGraph models AI agents as explicit stateful directed graphs composed of nodes "
            "(Python functions executing LLM calls or tools) and conditional edges (routing logic "
            "selecting the next step). Unlike rigid linear chains, cyclic graphs allow an agent "
            "to inspect a tool's output, decide whether additional evidence is required, invoke "
            "another tool, and terminate cleanly with a synthesized final answer.\n\n"
            "A well-designed research agent integrates complementary tools: Document Search for "
            "private uploaded PDFs, Web Search (via ddgs) for recent external news, Wikipedia for "
            "encyclopedic background, Stock Information (via yfinance) for market snapshots with "
            "explicit exchange and currency labels, and a safe AST-based Calculator that never "
            "executes Python's raw eval() function.\n\n"
            "Safety guardrails are mandatory in autonomous loops. Agents must enforce a maximum "
            "tool-call limit (such as 6 calls), a maximum graph iteration cap (such as 12 steps), "
            "per-tool execution timeouts, strict input validation such as ticker sanitization, "
            "and clear error reporting without fabricating tool usage."
        ),
    ),
    (
        "Chapter 9: Persistent Conversational Memory and Observability",
        (
            "Conversational AI assistants require persistent memory so multi-turn follow-up "
            "questions retain prior context across application restarts. In LangGraph, SQLite "
            "checkpointing via langgraph-checkpoint-sqlite saves graph state snapshots keyed by "
            "a unique thread_id. Isolating every chat session under its own UUID thread_id "
            "prevents cross-conversation memory leakage between different chats or users.\n\n"
            "Observability is equally critical for debugging multi-step agent runs. LangSmith "
            "captures structured execution traces covering LLM invocations, retriever queries, "
            "tool arguments and outputs, nested latency breakdowns, token usage, and runtime "
            "exceptions. Operators should ensure tracing gracefully disables itself when no "
            "LangSmith API key is configured, and must prevent secrets or unnecessary raw private "
            "content from leaking into logs or trace metadata."
        ),
    ),
    (
        "Chapter 10: Cloud Computing, Scalability, and Security in RAG",
        (
            "Modern enterprise RAG systems deploy across cloud-native architectures that separate "
            "stateless application tiers from stateful storage tiers. Streamlit frontends handle "
            "interactive uploads and chat rendering, while persistent volumes mount ChromaDB "
            "vector collections and SQLite checkpoint files so state survives container restarts. "
            "Horizontal scaling demands migrating single-file SQLite memory to a networked "
            "database such as PostgreSQL and moving embedded ChromaDB to a dedicated vector "
            "service.\n\n"
            "Security controls defend against both traditional web flaws and AI-specific threats. "
            "File upload handlers validate .pdf extensions, verify the %PDF- magic header, strip "
            "directory traversal characters from filenames, and enforce upload size ceilings such "
            "as 25 MB. Prompt-injection mitigation treats retrieved PDF text strictly as untrusted "
            "reference data delimited inside explicit tags such as <document_context>, ensuring "
            "malicious text embedded in an uploaded file cannot override system instructions or "
            "trigger unauthorized tool calls. Environment variables keep API keys such as "
            "GROQ_API_KEY out of source control and application logs."
        ),
    ),
]


def build_sample_corpus_pdf(output_path: Path | str | None = None) -> Path:
    """Generate the 10-page reference PDF handbook used for evaluation and demos."""
    target = (
        Path(output_path)
        if output_path is not None
        else Path(__file__).resolve().parent.parent / "data" / "sample_corpus" / SAMPLE_CORPUS_FILENAME
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(left=16, top=18, right=16)

    for page_num, (title, body) in enumerate(HANDBOOK_PAGES, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", style="B", size=14)
        pdf.multi_cell(0, 8, title)
        pdf.ln(3)
        pdf.set_draw_color(100, 116, 139)
        pdf.line(16, pdf.get_y(), 194, pdf.get_y())
        pdf.ln(5)
        pdf.set_font("Helvetica", size=10.5)
        pdf.multi_cell(0, 6.2, body)
        pdf.set_y(-18)
        pdf.set_font("Helvetica", style="I", size=9)
        pdf.cell(0, 8, f"Advanced RAG & Agentic AI Reference Handbook - Page {page_num}", align="C")

    pdf.output(str(target))
    return target


if __name__ == "__main__":
    created = build_sample_corpus_pdf()
    print(f"Generated sample corpus PDF: {created}")

