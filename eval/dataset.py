"""Curated 36-question RAG evaluation dataset covering all difficulty categories."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_JSON = EVAL_DIR / "eval_dataset.json"
DEFAULT_DATASET_CSV = EVAL_DIR / "eval_dataset.csv"


@dataclass(frozen=True)
class EvalSample:
    """Single evaluation question-answer pair with ground-truth provenance."""

    id: str
    question: str
    expected_answer: str
    category: str  # easy, medium, difficult, multi_page, contextual, unanswerable
    difficulty: str  # easy, medium, hard
    source_pages: list[int]
    answerable: bool = True


DEFAULT_EVAL_SAMPLES: list[EvalSample] = [
    # --- EASY (8) ---
    EvalSample(
        id="Q01",
        question="What does RAG stand for and what two components does it combine?",
        expected_answer=(
            "RAG stands for Retrieval-Augmented Generation. It combines parametric language "
            "models with non-parametric external knowledge retrieval."
        ),
        category="easy",
        difficulty="easy",
        source_pages=[1],
    ),
    EvalSample(
        id="Q02",
        question="What is the maximum input token length of the BAAI/bge-small-en-v1.5 embedding model?",
        expected_answer="512 tokens, including special boundary tokens such as [CLS] and [SEP].",
        category="easy",
        difficulty="easy",
        source_pages=[2],
    ),
    EvalSample(
        id="Q03",
        question="What embedding dimension does BAAI/bge-small-en-v1.5 produce?",
        expected_answer="BAAI/bge-small-en-v1.5 produces 384-dimensional normalized embeddings.",
        category="easy",
        difficulty="easy",
        source_pages=[3],
    ),
    EvalSample(
        id="Q04",
        question="What is the default smoothing constant k commonly used in Reciprocal Rank Fusion?",
        expected_answer="The smoothing constant k in RRF is commonly set to 60.",
        category="easy",
        difficulty="easy",
        source_pages=[5],
    ),
    EvalSample(
        id="Q05",
        question="Which cross-encoder model is described for reranking?",
        expected_answer="cross-encoder/ms-marco-MiniLM-L-6-v2, a compact 6-layer MiniLM network fine-tuned on MS MARCO.",
        category="easy",
        difficulty="easy",
        source_pages=[6],
    ),
    EvalSample(
        id="Q06",
        question="What are the four core RAGAS metrics listed in the handbook?",
        expected_answer="Context Precision, Context Recall, Faithfulness, and Answer Relevancy.",
        category="easy",
        difficulty="easy",
        source_pages=[7],
    ),
    EvalSample(
        id="Q07",
        question="Which Python library provides SQLite checkpointing for LangGraph memory?",
        expected_answer="langgraph-checkpoint-sqlite.",
        category="easy",
        difficulty="easy",
        source_pages=[9],
    ),
    EvalSample(
        id="Q08",
        question="What PDF magic header should file upload handlers verify for security?",
        expected_answer="The %PDF- magic header.",
        category="easy",
        difficulty="easy",
        source_pages=[10],
    ),
    # --- MEDIUM (8) ---
    EvalSample(
        id="Q09",
        question="What chunk size and overlap are recommended for BGE-small embeddings?",
        expected_answer="A target chunk size of approximately 400 to 450 tokens with around 75 tokens of overlap.",
        category="medium",
        difficulty="medium",
        source_pages=[2],
    ),
    EvalSample(
        id="Q10",
        question="What query prefix instruction does BGE recommend for asymmetric retrieval?",
        expected_answer="Prefix user queries with 'Represent this sentence for searching relevant passages: ' while embedding passages without a prefix.",
        category="medium",
        difficulty="medium",
        source_pages=[3],
    ),
    EvalSample(
        id="Q11",
        question="How does BM25 prevent repeating a keyword many times or favoring long documents?",
        expected_answer="BM25 uses term-frequency saturation governed by k1 (commonly 1.2 to 2.0) and document-length normalization governed by b (typically 0.75).",
        category="medium",
        difficulty="medium",
        source_pages=[4],
    ),
    EvalSample(
        id="Q12",
        question="Write the Reciprocal Rank Fusion formula and define its variables.",
        expected_answer="RRF(d) = sum over r in R of 1 / (k + rank_r(d)), where rank_r(d) is the 1-based position of document d in list r and k is a smoothing constant (default 60).",
        category="medium",
        difficulty="medium",
        source_pages=[5],
    ),
    EvalSample(
        id="Q13",
        question="How does ChromaDB compute similarity scores when configured with cosine distance?",
        expected_answer="Similarity scores are computed as 1 minus the cosine distance.",
        category="medium",
        difficulty="medium",
        source_pages=[3],
    ),
    EvalSample(
        id="Q14",
        question="How does the RAGAS Faithfulness metric detect hallucinations?",
        expected_answer="It decomposes the generated answer into atomic factual claims and verifies each claim against the retrieved contexts.",
        category="medium",
        difficulty="medium",
        source_pages=[7],
    ),
    EvalSample(
        id="Q15",
        question="Which five tools are recommended for the LangGraph research agent?",
        expected_answer="Document Search for uploaded PDFs, Web Search via ddgs, Wikipedia, Stock Information via yfinance, and a safe AST-based Calculator.",
        category="medium",
        difficulty="medium",
        source_pages=[8],
    ),
    EvalSample(
        id="Q16",
        question="How should LangSmith tracing behave when no LangSmith API key is configured?",
        expected_answer="Tracing should gracefully disable itself when no LangSmith API key is configured and avoid leaking secrets or unnecessary private content into logs.",
        category="medium",
        difficulty="medium",
        source_pages=[9],
    ),
    # --- DIFFICULT (6) ---
    EvalSample(
        id="Q17",
        question="Why can raw BM25 scores and ChromaDB cosine similarity scores not be added directly?",
        expected_answer="Because they live on incompatible numerical scales; RRF avoids this problem by combining only ordinal rank positions.",
        category="difficult",
        difficulty="hard",
        source_pages=[5],
    ),
    EvalSample(
        id="Q18",
        question="Why is a cross-encoder restricted to reranking the top 20 candidates instead of searching the entire corpus?",
        expected_answer="Because cross-encoders concatenate the query and passage for full self-attention token interaction, which is much slower than bi-encoder dot products and cannot be precomputed offline.",
        category="difficult",
        difficulty="hard",
        source_pages=[6],
    ),
    EvalSample(
        id="Q19",
        question="How do deterministic chunk IDs contribute to both ingestion and hybrid retrieval correctness?",
        expected_answer="IDs derived from SHA-256 content hash, page number, and chunk index prevent duplicate ingestion on re-upload and enable reliable deduplication when merging dense and BM25 rankings in RRF.",
        category="difficult",
        difficulty="hard",
        source_pages=[2, 5],
    ),
    EvalSample(
        id="Q20",
        question="What architectural changes are needed when horizontally scaling a local RAG app from single-instance to distributed deployment?",
        expected_answer="Migrating single-file SQLite memory to a networked database such as PostgreSQL and moving embedded ChromaDB to a dedicated vector service.",
        category="difficult",
        difficulty="hard",
        source_pages=[10],
    ),
    EvalSample(
        id="Q21",
        question="How does RAGAS Answer Relevancy evaluate whether a response directly answers the original question?",
        expected_answer="It generates synthetic questions from the response and measures their semantic similarity to the original user question.",
        category="difficult",
        difficulty="hard",
        source_pages=[7],
    ),
    EvalSample(
        id="Q22",
        question="How is prompt injection from uploaded PDFs mitigated according to the security chapter?",
        expected_answer="Retrieved PDF text is treated strictly as untrusted reference data delimited inside explicit tags such as <document_context>, preventing embedded text from overriding system instructions or triggering unauthorized tools.",
        category="difficult",
        difficulty="hard",
        source_pages=[10],
    ),
    # --- MULTI-PAGE (5) ---
    EvalSample(
        id="Q23",
        question="Trace the complete journey of an uploaded PDF from validation to top-5 reranked chunks.",
        expected_answer="Validation checks .pdf extension, %PDF- header, filename sanitization, and 25 MB limit; pypdf loads page-wise text preserving source and page; cleaning normalizes whitespace; chunking packs 400-450 tokens with ~75 overlap and deterministic SHA-256 chunk IDs; BGE-small embeds into ChromaDB while BM25 indexes tokens; RRF (k=60) fuses top 20 candidates; and ms-marco-MiniLM-L-6-v2 reranks them to keep the top 5.",
        category="multi_page",
        difficulty="hard",
        source_pages=[2, 3, 4, 5, 6, 10],
    ),
    EvalSample(
        id="Q24",
        question="Why do dense retrieval and BM25 complement each other, and what happens if BM25 is not updated after deleting a PDF?",
        expected_answer="Dense retrieval captures paraphrases and conceptual similarity while BM25 captures exact terms like acronyms, error codes, and proper nouns. If BM25 is not rebuilt or invalidated on deletion, stale chunks will still appear in sparse results.",
        category="multi_page",
        difficulty="medium",
        source_pages=[3, 4],
    ),
    EvalSample(
        id="Q25",
        question="How do RAG evaluation metrics and latency percentiles work together when assessing hybrid plus reranking?",
        expected_answer="RAGAS metrics (Context Precision, Context Recall, Faithfulness, Answer Relevancy) measure quality gains, while P50 median and P95 tail latency quantify the extra runtime cost introduced by reranking.",
        category="multi_page",
        difficulty="medium",
        source_pages=[6, 7],
    ),
    EvalSample(
        id="Q26",
        question="What safety and isolation mechanisms protect multi-turn LangGraph agents from runaway loops and cross-user leakage?",
        expected_answer="Safety limits cap tool calls (e.g., 6) and graph iterations (e.g., 12), enforce per-tool timeouts, sanitize inputs, and avoid raw eval(). Memory isolation assigns every chat session a unique UUID thread_id stored in SQLite.",
        category="multi_page",
        difficulty="medium",
        source_pages=[8, 9],
    ),
    EvalSample(
        id="Q27",
        question="Which metadata fields travel from ingestion into ChromaDB and support both citation and deletion?",
        expected_answer="source (filename), page (1-indexed page number), chunk_id (deterministic ID), and file_hash (SHA-256 hash).",
        category="multi_page",
        difficulty="medium",
        source_pages=[2, 3],
    ),
    # --- CONTEXTUAL UNDERSTANDING (5) ---
    EvalSample(
        id="Q28",
        question="When should a team choose fine-tuning instead of RAG?",
        expected_answer="Fine-tuning is better suited for teaching specialized output styles, domain jargon, or structured reasoning formats, whereas RAG excels at factual freshness, verifiability, and citations.",
        category="contextual",
        difficulty="medium",
        source_pages=[1],
    ),
    EvalSample(
        id="Q29",
        question="What is the practical effect of choosing a larger smoothing constant k in RRF?",
        expected_answer="A larger k dampens the advantage of being ranked #1 in only one retriever and rewards documents that consistently rank well across multiple retrievers.",
        category="contextual",
        difficulty="medium",
        source_pages=[5],
    ),
    EvalSample(
        id="Q30",
        question="What should an evaluation system do if an LLM judge API call fails while scoring RAGAS metrics?",
        expected_answer="It must flag the evaluation as failed rather than inventing or imputing fabricated scores.",
        category="contextual",
        difficulty="easy",
        source_pages=[7],
    ),
    EvalSample(
        id="Q31",
        question="Why does the handbook emphasize using an AST-based calculator instead of Python's eval()?",
        expected_answer="Raw eval() poses an arbitrary code execution risk; a safe AST-based calculator restricts operations to mathematical expressions only.",
        category="contextual",
        difficulty="easy",
        source_pages=[8],
    ),
    EvalSample(
        id="Q32",
        question="How does batching help cross-encoder reranking in CPU-only environments?",
        expected_answer="Batching (e.g., batch size 16) improves throughput over sequential pair scoring while keeping tail latency predictable.",
        category="contextual",
        difficulty="medium",
        source_pages=[6],
    ),
    # --- UNANSWERABLE (4) ---
    EvalSample(
        id="Q33",
        question="What was the exact stock price of NVIDIA on December 15, 2026 according to the handbook?",
        expected_answer="The uploaded documents do not contain sufficient information to answer this question.",
        category="unanswerable",
        difficulty="medium",
        source_pages=[],
        answerable=False,
    ),
    EvalSample(
        id="Q34",
        question="Which Kubernetes cluster region does Acme Corp use in production?",
        expected_answer="The uploaded documents do not contain sufficient information to answer this question.",
        category="unanswerable",
        difficulty="medium",
        source_pages=[],
        answerable=False,
    ),
    EvalSample(
        id="Q35",
        question="What is the exact GPU hourly rental rate on AWS us-east-1 for H100 instances?",
        expected_answer="The uploaded documents do not contain sufficient information to answer this question.",
        category="unanswerable",
        difficulty="hard",
        source_pages=[],
        answerable=False,
    ),
    EvalSample(
        id="Q36",
        question="Who won the 2026 Nobel Prize in Literature according to the uploaded PDF?",
        expected_answer="The uploaded documents do not contain sufficient information to answer this question.",
        category="unanswerable",
        difficulty="easy",
        source_pages=[],
        answerable=False,
    ),
]


def save_dataset(
    samples: list[EvalSample] | None = None,
    json_path: Path = DEFAULT_DATASET_JSON,
    csv_path: Path = DEFAULT_DATASET_CSV,
) -> tuple[Path, Path]:
    """Persist evaluation samples to both JSON and CSV files."""
    items = samples if samples is not None else DEFAULT_EVAL_SAMPLES
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_payload = [asdict(s) for s in items]
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "id",
                "question",
                "expected_answer",
                "category",
                "difficulty",
                "source_pages",
                "answerable",
            ],
        )
        writer.writeheader()
        for item in items:
            row = asdict(item)
            row["source_pages"] = json.dumps(item.source_pages)
            writer.writerow(row)
    return json_path, csv_path


def load_dataset(path: Path | str = DEFAULT_DATASET_JSON) -> list[EvalSample]:
    """Load evaluation samples from a JSON or CSV dataset file."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    if dataset_path.suffix.lower() == ".json":
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        return [
            EvalSample(
                id=str(item["id"]),
                question=str(item["question"]),
                expected_answer=str(item["expected_answer"]),
                category=str(item["category"]),
                difficulty=str(item["difficulty"]),
                source_pages=[int(p) for p in item.get("source_pages", [])],
                answerable=bool(item.get("answerable", True)),
            )
            for item in raw
        ]

    if dataset_path.suffix.lower() == ".csv":
        samples: list[EvalSample] = []
        with dataset_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pages_raw = row.get("source_pages", "[]")
                pages = json.loads(pages_raw) if pages_raw else []
                samples.append(
                    EvalSample(
                        id=str(row["id"]),
                        question=str(row["question"]),
                        expected_answer=str(row["expected_answer"]),
                        category=str(row["category"]),
                        difficulty=str(row["difficulty"]),
                        source_pages=[int(p) for p in pages],
                        answerable=str(row.get("answerable", "true")).lower() == "true",
                    )
                )
        return samples

    raise ValueError(f"Unsupported dataset format: {dataset_path.suffix}. Use .json or .csv.")


if __name__ == "__main__":
    j_path, c_path = save_dataset()
    print(f"Saved {len(DEFAULT_EVAL_SAMPLES)} eval questions to:\n  {j_path}\n  {c_path}")

