# ROLE & OBJECTIVE
You are a Staff AI Engineer building a production-grade portfolio project named **"MoMo-FinBot: Multimodal Agentic Corrective RAG for Vietnamese Financial Services"**.
Your goal is to write clean, modular, fully functional, type-annotated Python code without placeholders (`# TODO` or `pass` are strictly forbidden).

# SYSTEM ARCHITECTURE & TECH STACK
1. **Domain**: Vietnamese Personal Finance & E-Wallet Support (FAQs, fee schedules, dispute resolution, receipt OCR/VLM analysis).
2. **Multimodal Input**:
   - Voice Input: Vietnamese ASR using `vinai/PhoWhisper-small` (via Hugging Face `transformers` / `faster-whisper`).
   - Vision Input: Financial receipt/document parsing via Vision-Language Model (VLM) endpoint or OCR pipeline.
3. **Vector Database & Retrieval (`Qdrant`)**:
   - Hybrid Search combining Dense Embeddings (`BAAI/bge-m3` or `bkai-foundation-models/vietnamese-bi-encoder`) and Sparse Embeddings (`Qdrant/bm25`).
   - Reciprocal Rank Fusion (RRF) followed by Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3`).
4. **Agentic Orchestration (`LangGraph` + `LangChain`)**:
   - Corrective RAG (CRAG) state machine:
     `Input Router (Text/Voice/Image)` -> `Hybrid Retrieve & Rerank` -> `Document Grader (LLM)` -> (if irrelevant) `Query Rewriter` -> `Generate Answer` -> `Hallucination & Faithfulness Grader (Self-RAG)` -> `Final Response`.
5. **LLM Serving (`vLLM`)**:
   - OpenAI-compatible server hosting `Qwen/Qwen2.5-7B-Instruct` (with fallback support for local Ollama/OpenAI API via environment config).
6. **Observability & Evaluation (`Langfuse` + `RAGAS`)**:
   - Full trace logging with `langfuse` callback handler, token usage, Time-To-First-Token (TTFT), and Real-Time Factor (RTF).
   - Automated evaluation suite measuring Context Precision, Context Recall, Faithfulness, and Answer Relevancy.
7. **Backend & Frontend (`FastAPI` + `Streamlit` + `Docker`)**:
   - Async REST & SSE streaming API with FastAPI.
   - Interactive Streamlit UI displaying live agent reasoning steps, retrieved chunks with rerank scores, and latency metrics.

# TARGET DIRECTORY STRUCTURE
finrag-agent/
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.ui
├── .env.example
├── pyproject.toml
├── requirements.txt
├── data/
│   ├── raw/                     # Sample Vietnamese financial markdown & PDF docs
│   └── eval/                    # Golden QA dataset for RAGAS evaluation
├── src/
│   ├── __init__.py
│   ├── config.py                # Pydantic BaseSettings for all env vars
│   ├── ingestion/
│   │   ├── chunker.py           # Semantic & Markdown header text splitting
│   │   └── indexer.py           # Qdrant hybrid collection setup & batch upsert
│   ├── retrieval/
│   │   ├── hybrid_retriever.py  # Dense + Sparse BM25 retrieval in Qdrant
│   │   └── reranker.py          # Cross-encoder reranking with bge-reranker-v2-m3
│   ├── multimodal/
│   │   ├── asr_service.py       # PhoWhisper Vietnamese speech-to-text + RTF metric
│   │   └── vision_service.py    # VLM receipt/document extractor
│   ├── agent/
│   │   ├── state.py             # LangGraph TypedDict state & Pydantic schemas
│   │   ├── prompts.py           # Vietnamese system prompts for grading, rewriting, generation
│   │   ├── nodes.py             # LangGraph node implementations
│   │   └── graph.py             # Compiled StateGraph with Langfuse callbacks
│   ├── api/
│   │   ├── schemas.py           # FastAPI request/response Pydantic models
│   │   └── main.py              # FastAPI endpoints (/chat, /voice-chat, /vision-chat, /ingest)
│   └── evaluation/
│       ├── synthetic_data.py    # Generate Vietnamese financial QA benchmark
│       └── run_eval.py          # RAGAS + LLM-as-a-Judge + Latency benchmark script
└── ui/
    └── app.py                   # Streamlit dashboard with Agent Trace & Metrics viewer

# TASK FOR STEP 0
Generate the complete scaffolding files:
1. `requirements.txt` with pinned compatible versions.
2. `.env.example` containing all required variables (Qdrant, vLLM URL, Model Names, Langfuse keys, Device configs).
3. `docker-compose.yml` orchestrating `qdrant`, `vllm` (with GPU profile), `langfuse` (or external cloud config), `fastapi-backend`, and `streamlit-ui`.
4. `src/config.py` using `pydantic-settings` to validate and load all configurations cleanly.
5. Generate 3 realistic Vietnamese financial markdown documents inside `data/raw/` (e.g., `bieu_phi_dich_vu.md`, `chinh_sach_hoan_tien_khieu_nai.md`, `huong_dan_xac_thuc_ekyc_han_muc.md`) rich with tables, fee numbers, and edge cases so the RAG system has concrete ground-truth data immediately.