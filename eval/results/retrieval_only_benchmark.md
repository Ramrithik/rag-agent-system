# Retrieval-Only Benchmark (Actual CPU Measurements)

Corpus: `ai_rag_cloud_handbook.pdf` | Queries: `32` answerable questions | `top_k=5` | `candidate_k=20` | `rrf_k=60`

| Configuration | Questions | Hit@1 | Hit@5 | PageRecall@5 | MRR@5 | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Measured At (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 32 | 0.9062 | 1.0 | 0.9688 | 0.9479 | 36.38 | 36.96 | 43.17 | 2026-12-31T13:30:57.977481+00:00 |
| Hybrid | 32 | 0.9062 | 1.0 | 0.9688 | 0.9531 | 36.49 | 36.25 | 40.69 | 2026-12-31T13:30:59.148216+00:00 |
| Hybrid + Reranker | 32 | 0.9688 | 1.0 | 0.9844 | 0.9844 | 475.63 | 425.38 | 624.91 | 2026-12-31T13:31:14.371381+00:00 |

_Note: These are real retrieval-only metrics (no LLM judge required). RAGAS metrics require `GROQ_API_KEY`._
