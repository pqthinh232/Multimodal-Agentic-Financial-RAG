# 🏛️ FinRAG: Multimodal Agentic RAG for Vietnamese Financial Services

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-CRAG-FF6F00.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_Search-DC2626.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **FinRAG** is a Multimodal **Corrective RAG (CRAG)** assistant for Vietnamese digital banking and e-wallets. It handles tiered fee schedules, biometric eKYC limits (SBV Decision 2345/QĐ-NHNN), refund/dispute policies, and payment error screenshots with strict source grounding and anti-hallucination guardrails.

📄 **Technical Report:** [REPORT.md](REPORT.md) · 🛡️ **Failure Analysis:** [data/eval/failure_cases.md](data/eval/failure_cases.md)

---

## ⚙️ Architecture

```mermaid
flowchart TD
    A["💬 Text Query + 📸 Receipt Screenshot"] --> B["Vision Parser (VLM / OCR Fallback)\n{transaction_id, amount, status, error_code}"]
    B --> C["Qdrant Hybrid Search (RRF, k=60)\nDense: vietnamese-bi-encoder + Sparse: BM25"]
    C --> D["Cross-Encoder Reranker\nbge-reranker-v2-m3 (Sigmoid >= 0.45)"]
    D --> E["LangGraph: batch_grade_documents\n(1 Single Structured LLM Call, -73.2% Latency)"]
    E -- "Irrelevant & Retry <= 1" --> F["rewrite_query\n(Slang -> Formal Banking Terms)"]
    F --> C
    E -- "No Valid Docs" --> G["fallback_response\n(Safe Refusal + CSKH)"]
    E -- "Relevant" --> H["generate_answer\n(Grounded + Inline Citations)"]
    H --> I["check_hallucination\n(Self-RAG Groundedness Audit)"]
    I -- "Ungrounded (Retry <= 1)" --> H
    I -- "Grounded" --> J["Final Verified Answer"]
```

---

## 🌟 Core Engineering Highlights

- **Table-Preserving Chunking (`src/ingestion/chunker.py`)**: Splits Markdown fee tables strictly on row boundaries and repeats column headers across chunks so fee tiers are never misquoted.
- **Hybrid Search + Calibrated Reranking (`src/retrieval/`)**: Fuses `vietnamese-bi-encoder` (768d) and BM25 via RRF ($k=60$) in zero-Docker local Qdrant, reranked by `BAAI/bge-reranker-v2-m3` calibrated to Sigmoid `0.45` via threshold ablation.
- **Single-Call Batch Grading (`src/agent/nodes.py`)**: Grades all candidate chunks in one structured Pydantic LLM call, cutting grading latency by **73.2%** (`7987.0 ms → 2141.6 ms`).
- **Self-Corrective CRAG & Anti-Hallucination (`src/agent/graph.py`)**: Rewrites Vietnamese slang into formal banking terminology, audits generated claims against source chunks, and routes out-of-domain traps to a safe refusal.
- **Multimodal Receipt Parsing (`src/multimodal/vision_service.py`)**: Extracts structured JSON (`transaction_id`, `amount`, `status`, `error_code`) from payment screenshots via OpenAI-compatible VLM with regex/OCR fallback (**100% exact match** on 5 test receipts).

---

## 📊 Live Benchmark Results

Evaluated live on **32 Vietnamese financial QA cases** ([vietnamese_fin_qa.json](data/eval/vietnamese_fin_qa.json): 24 in-domain + 8 out-of-domain traps) using `gemini-3.1-flash-lite` for both Baseline and FinRAG (no `--mock` results).

| Metric | Baseline (Naive Dense RAG) | **FinRAG (Agentic CRAG)** | Delta |
| :--- | :---: | :---: | :---: |
| **Context Precision@4** *(In-Domain, 24)* | `0.9097` | **`0.9833`** | **+8.1%** |
| **Context Recall@4** *(In-Domain, 24)* | `0.8877` | **`0.8544`** | `-3.8%` |
| **Faithfulness** *(In-Domain, 24)* | `1.0000` | **`1.0000`** | `0.0%` |
| **Answer Relevancy** *(In-Domain, 24)* | `0.7708` | **`0.8937`** | **+15.9%** |
| **Trap Refusal Accuracy** *(Out-of-Domain, 8)* | `37.5%` | **`87.5%`** | **+133.3%** |
| **Mean / P50 End-to-End Latency** | `2.96 s` / `2.10 s` | `21.96 s` / `13.78 s` | Multi-step CRAG overhead |

- **Batch Grading Speedup**: `7987.0 ms → 2141.6 ms` (**-73.2%** latency).
- **Multimodal Vision (`eval_vision.py`)**: **100.0%** exact match across all 4 fields on 5 payment screenshots (mean `5987 ms` via live VLM).
- **Streaming Profiling (`benchmark_inference.py`)**: TTFT P50 **`1151.71 ms`**, throughput **`19.27 tok/s`** via SSE.

---

## 📂 Project Structure

```text
├── README.md                       # Project overview & quickstart
├── REPORT.md                       # Concise technical & benchmark report
├── deploy/docker-compose.vllm.yml  # Self-hosted GPU vLLM serving blueprint
├── data/
│   ├── raw/                        # Financial policy Markdown documents
│   └── eval/                       # 32-case QA benchmark, metrics JSON & receipts
├── src/
│   ├── config.py                   # Pydantic BaseSettings configuration
│   ├── ingestion/                  # Table-preserving chunker & Qdrant indexer
│   ├── retrieval/                  # Hybrid RRF retriever & Cross-Encoder reranker
│   ├── multimodal/                 # VLM receipt parser with OCR/regex fallback
│   ├── agent/                      # LangGraph CRAG state machine, prompts & nodes
│   ├── api/                        # FastAPI REST + Streaming SSE backend
│   └── evaluation/                 # Live RAG & Vision benchmark runners
├── scripts/                        # Threshold ablation, TTFT profiler & report sync
├── tests/test_pipeline.py          # Core unit test suite
└── ui/app.py                       # Streamlit interactive dashboard
```

---

## 🚀 Quickstart

```bash
# 1. Setup environment
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # Configure LLM_BASE_URL, LLM_API_KEY, LLM_MODEL_NAME

# 2. Index financial knowledge base (local Qdrant, zero Docker required)
python -m src.ingestion.indexer --recreate

# 3. Run unit tests & live evaluation
python tests/test_pipeline.py
python -m src.evaluation.run_eval

# 4. Launch API & UI (two terminals)
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload
python -m streamlit run ui/app.py
```

---

## 📜 License

MIT License.
