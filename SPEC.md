# ROLE & OBJECTIVE
You are a Senior AI Engineer building a clean, laptop-friendly, production-structured portfolio project named **"FinRAG: Multimodal Agentic Corrective RAG for Vietnamese Financial Services"**.
Priority: **Reliability, speed on a standard laptop (CPU-friendly local components + API/vLLM-compatible LLM), clean engineering, and rigorous evaluation** over bloated infrastructure.
Strictly forbidden: `# TODO`, `pass` placeholders, over-engineered boilerplate, or heavy local containers that fail without an enterprise GPU.

# ARCHITECTURE & TECH STACK (LAPTOP-OPTIMIZED & PRODUCTION-READY)
1. **Domain**: Vietnamese Personal Finance, Banking & E-Wallet Support (fee schedules, eKYC limits, transfer error & refund policies, transaction screenshot troubleshooting).
2. **Vector Database & Hybrid Retrieval (`Qdrant`)**:
   - Supports **Zero-Docker Local Disk Mode** (`QdrantClient(path="./qdrant_storage")`) by default for smooth laptop development, seamlessly switchable to Qdrant Server URL via `.env`.
   - **Hybrid Search**:
     - Dense Embeddings: `bkai-foundation-models/vietnamese-bi-encoder` (lightweight ~540MB, Vietnamese-native, fast on CPU).
     - Sparse Embeddings: `Qdrant/bm25` via `fastembed` (lightweight ONNX CPU for exact Vietnamese financial keywords, error codes, and fee tiers).
     - Fusion: Reciprocal Rank Fusion (RRF) fetching `top_k=10` candidates.
   - **Cross-Encoder Reranking**: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (lightweight multilingual reranker, fast on CPU; configurable via `.env` to swap to `BAAI/bge-reranker-v2-m3` on GPU) returning `final_k=4` chunks.
3. **Multimodal Vision Pipeline (Receipt / Transaction Screenshot Understanding)**:
   - Lightweight VLM extractor calling an OpenAI-compatible Vision endpoint (e.g., Gemini Flash / OpenAI / Qwen2-VL via vLLM) to parse uploaded Vietnamese transaction screenshots or fee tables into strict structured JSON (`transaction_id`, `amount`, `status`, `error_code`, `summary`).
   - Feeds extracted structured context directly into the RAG query so the agent can look up exact troubleshooting/refund policies.
4. **Agentic Corrective RAG (`LangGraph`) — Latency-Optimized**:
   - Clean, deterministic StateGraph avoiding excessive LLM round-trips (max 2–3 LLM calls per query):
     `retrieve_and_rerank` -> `batch_grade_documents` (1 single structured LLM call evaluating all top-4 chunks together) ->
     - If insufficient & `rewrite_count < 1`: `rewrite_query` -> loop back to `retrieve_and_rerank`.
     - If sufficient: `generate_answer` (with inline citations `[Nguồn: file - section]`) -> `hallucination_guard` (verifies numerical fees, limits, and claims against context; triggers safe fallback if ungrounded).
     - If still insufficient after retry: `safe_fallback` (politely declines to guess and directs user to official support).
5. **LLM Serving (Laptop-Friendly + vLLM-Ready)**:
   - Uses a single unified OpenAI-compatible client (`langchain-openai` with configurable `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).
   - Works out-of-the-box on a laptop via free/fast OpenAI-compatible APIs (Gemini OpenAI-compat, Groq, or local Ollama), AND connects identically to a self-hosted **vLLM** server (`Qwen/Qwen2.5-7B-Instruct`) without changing application code.
   - Includes `deploy/docker-compose.vllm.yml` and `scripts/benchmark_inference.py` to measure TTFT (Time-to-First-Token), tokens/sec, and P50/P95 latency against vLLM/API endpoints.
6. **Observability & Evaluation (`Langfuse` + `LLM-as-a-Judge` + `Failure Analysis`)**:
   - Optional **Langfuse Cloud** integration via callback handler (auto-disabled cleanly if keys are empty—no heavy local Langfuse Docker stack).
   - Evaluation suite (`src/evaluation/run_eval.py`) comparing **Baseline Naive RAG (Dense-only, no rerank, no CRAG)** vs **FinRAG (Hybrid + Rerank + CRAG)** across 20 curated Vietnamese financial test cases (`direct_lookup`, `colloquial_rewrite`, `multi_hop`, `out_of_domain_trap`).
   - Computes: `Context Recall@4`, `Context Precision@4`, `Faithfulness (Hallucination Detection)`, `Answer Relevancy`, `Refusal Accuracy` (on out-of-domain traps), and `P50/P95 Latency`.
   - Automatically exports `data/eval/benchmark_report.md` and `data/eval/failure_cases.md` cataloging failure modes and root causes.
7. **Backend, Frontend & Packaging (`FastAPI` + `Streamlit` + `Docker` + `Pytest`)**:
   - Clean REST FastAPI backend (`/health`, `/api/v1/ingest`, `/api/v1/chat`, `/api/v1/vision-chat`) returning answer, citations, agent reasoning trace, and latency breakdown.
   - Clean 3-tab Streamlit UI (Chat & Receipt Upload with expandable Agent Trace, Hybrid Search Inspector, Evaluation Benchmark Charts).
   - Lightweight `docker-compose.yml` (API + UI + optional Qdrant) and core `pytest` unit tests (`tests/`) verifying chunking, retrieval, and graph routing.

# TARGET DIRECTORY STRUCTURE
finrag-agent/
├── README.md                        # Portfolio-grade documentation with Mermaid diagram & real benchmark table
├── docker-compose.yml               # Lightweight laptop stack (api + ui)
├── deploy/
│   └── docker-compose.vllm.yml      # Separate GPU profile for vLLM serving (Qwen2.5-7B-Instruct)
├── Dockerfile
├── .env.example
├── requirements.txt
├── data/
│   ├── raw/                         # 3 rich Vietnamese financial markdown docs (tables, fees, eKYC, error codes)
│   └── eval/                        # 20-case Golden QA dataset + generated benchmark & failure reports
├── src/
│   ├── __init__.py
│   ├── config.py                    # Pydantic BaseSettings (LLM, VLM, Qdrant mode, Models, Langfuse)
│   ├── ingestion/
│   │   ├── chunker.py               # Markdown-header & table-preserving Vietnamese chunker
│   │   └── indexer.py               # Qdrant hybrid indexer (Dense Vietnamese + Sparse BM25)
│   ├── retrieval/
│   │   ├── reranker.py              # Lightweight Cross-Encoder reranker with latency tracking
│   │   └── hybrid_retriever.py      # Dense-only (baseline) & Hybrid RRF + Rerank (proposed)
│   ├── multimodal/
│   │   └── vision_service.py        # Structured VLM receipt/screenshot extractor
│   ├── agent/
│   │   ├── state.py                 # LangGraph state & Pydantic structured output schemas
│   │   ├── prompts.py               # Focused Vietnamese financial system prompts
│   │   ├── nodes.py                 # Retrieve, Batch Grade, Rewrite, Generate, Hallucination Guard, Fallback
│   │   └── graph.py                 # Compiled StateGraph + optional Langfuse callback
│   ├── api/
│   │   ├── schemas.py               # FastAPI request/response models
│   │   └── main.py                  # FastAPI app with lifespan warmup
│   └── evaluation/
│       ├── dataset.py               # 20 curated Vietnamese financial QA test cases
│       └── run_eval.py              # Naive RAG vs FinRAG benchmark + failure case analyzer
├── scripts/
│   └── benchmark_inference.py       # Measure TTFT, tokens/sec, concurrent throughput (vLLM / API)
├── tests/
│   └── test_pipeline.py             # Unit tests for chunker, table preservation, and CRAG routing logic
└── ui/
    └── app.py                       # Streamlit dashboard (Chat+Vision, Retrieval Inspector, Eval Results)

# ENGINEERING CONSTRAINTS
- All models must load cleanly on CPU (no hard-coded `.cuda()` calls; auto-detect device via PyTorch).
- Never split Markdown tables across chunks.
- Every numeric fee, limit, or error code in generated answers must be grounded in retrieved chunks.
- Keep `requirements.txt` minimal and pinned to compatible versions so `pip install -r requirements.txt` succeeds cleanly on Windows/Linux laptops.