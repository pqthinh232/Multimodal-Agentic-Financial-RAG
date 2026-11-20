# 🏛️ FinRAG: Multimodal Agentic Corrective RAG (CRAG) for Vietnamese Financial & Banking Services

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_CRAG-FF6F00.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_Vector_DB-DC2626.svg)](https://qdrant.tech/)
[![vLLM](https://img.shields.io/badge/vLLM-Qwen2.5--7B--Instruct-7C3AED.svg)](https://github.com/vllm-project/vllm)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B.svg)](https://streamlit.io/)
[![Ragas](https://img.shields.io/badge/Ragas-Evaluation_Suite-0284C7.svg)](https://github.com/explodinggradients/ragas)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **FinRAG** is an enterprise-grade, portfolio-ready Artificial Intelligence system engineered to solve complex customer inquiries, fee calculations, transaction limit verifications (State Bank of Vietnam Decision 2345/QĐ-NHNN), and transaction dispute resolutions for Vietnamese digital banking and financial platforms.
>
> It combines **Multimodal Receipt/Invoice OCR Analysis**, **Hybrid Dense-Sparse Reciprocal Rank Fusion (RRF)** in Qdrant, **Calibrated Cross-Encoder Reranking**, and a deterministic **LangGraph Corrective RAG (CRAG) State Machine** with single-call Batch Document Grading, self-corrective query rewriting, and Self-RAG hallucination auditing.

📄 **Báo cáo kỹ thuật chi tiết:** Đọc toàn bộ báo cáo tổng kết đồ án tại [REPORT.md](REPORT.md)  
🛡️ **Báo cáo phân tích ca lỗi & phòng ngừa ảo giác:** [data/eval/failure_cases.md](data/eval/failure_cases.md)

---

## 🎯 MoMo Talent 2027 (AI Engineering) Job Description Alignment

This project is specifically engineered and documented to satisfy every core technical keyword and requirement of the **MoMo Talent 2027 - Trainee AI Engineering (LLM Agents, NLP & Vision)** program:

| MoMo AI Engineering JD Requirement | Technical Implementation in FinRAG | Codebase Location |
| :--- | :--- | :--- |
| **1. RAG Pipelines** (Ingestion, Chunking, Embedding, Retrieval, Re-ranking) | • Table-preserving hierarchical Markdown chunker<br>• Qdrant Hybrid Search: Dense (`vietnamese-bi-encoder`) + Sparse BM25 via RRF<br>• Calibrated Cross-Encoder (`bge-reranker-v2-m3` / `mmarco-mMiniLMv2`) | [`src/ingestion/chunker.py`](src/ingestion/chunker.py)<br>[`src/ingestion/indexer.py`](src/ingestion/indexer.py)<br>[`src/retrieval/hybrid_retriever.py`](src/retrieval/hybrid_retriever.py) |
| **2. Vision & VLMs** (Document processing, OCR, Image understanding) | • Structured VLM extractor (OpenAI-compatible / Qwen2-VL) parsing transaction screenshots into typed JSON (`transaction_id`, `amount`, `error_code`, `status`)<br>• Fallback OCR heuristics | [`src/multimodal/vision_service.py`](src/multimodal/vision_service.py) |
| **3. Quality Evaluation & Hallucination Defense** (LLM-as-a-judge, Failure cases, Fixes) | • Automated benchmark over 20 curated Vietnamese financial QA cases<br>• Metrics: Context Precision@4, Context Recall@4, Faithfulness, Refusal Accuracy<br>• Dedicated Failure Case & Root Cause Analysis report | [`src/evaluation/run_eval.py`](src/evaluation/run_eval.py)<br>[`data/eval/benchmark_report.md`](data/eval/benchmark_report.md)<br>[`data/eval/failure_cases.md`](data/eval/failure_cases.md) |
| **4. Inference Optimization & Serving** (vLLM, Latency, Throughput, TTFT) | • Production Docker deployment profile for vLLM serving (`Qwen2.5-7B-Instruct`)<br>• Profiling script measuring Time-to-First-Token (TTFT), tokens/sec throughput, P50/P95 latency | [`deploy/docker-compose.vllm.yml`](deploy/docker-compose.vllm.yml)<br>[`scripts/benchmark_inference.py`](scripts/benchmark_inference.py) |
| **5. Agentic Workflows** (LangGraph, State machines, Query reformulation) | • LangGraph Corrective RAG (CRAG) state machine with Batch Document Grading (single LLM call), colloquial Vietnamese query rewriting, Self-RAG auditing, and safe fallback | [`src/agent/state.py`](src/agent/state.py)<br>[`src/agent/nodes.py`](src/agent/nodes.py)<br>[`src/agent/graph.py`](src/agent/graph.py) |
| **6. Software Engineering & Clean Code** (FastAPI, Streamlit, Docker, Unit Tests) | • Production REST API with lifespan warmup<br>• 3-tab interactive Streamlit dashboard<br>• Zero-Docker laptop-friendly disk mode + unit tests passing in < 2s | [`src/api/main.py`](src/api/main.py)<br>[`ui/app.py`](ui/app.py)<br>[`tests/test_pipeline.py`](tests/test_pipeline.py) |

---

## 📌 Executive Summary & Architectural Motivation

### Why Traditional Naive RAG Fails in Vietnamese Financial Services

| Failure Mode in Naive RAG | Practical Financial Impact | How FinRAG Solves It |
| :--- | :--- | :--- |
| **Arithmetic Blindness on Fee Tables** | Dense vector embeddings lose spatial row-column semantics, frequently mixing up fee percentages (`0.22%` vs `0.33%`) or tier thresholds (`30.000.000 VNĐ`). | **Markdown Table-Aware Chunking** preserving atomic rows + **Hybrid RRF** combining sparse BM25 keyword matching with dense embeddings. |
| **Colloquial Query Mismatch** | Customers ask questions using informal Vietnamese slang (*"bắn tiền"*, *"chuyển nhầm ví"*, *"lên tier"*) that semantic search fails to match against formal legal terms (*"quy trình tra soát khiếu nại"*, *"Quyết định 2345/QĐ-NHNN"*). | **LangGraph Query Rewriter Node** powered by structured schema reformulation into formal banking vocabulary. |
| **Regulatory Hallucination Risk** | Under State Bank of Vietnam regulations (Decision 2345/QĐ-NHNN & Circular 23), answering with fabricated fees or unauthorized loans incurs severe regulatory and financial liability. | **Self-RAG Hallucination Auditor** auditing every numerical claim against retrieved chunks; safely redirects to official Hotline (`1900 545441`) on adversarial traps. |
| **Transaction Evidence Blindspots** | Customers upload transaction error screenshots, eKYC failure photos, or disputed payment receipts rather than typing long error descriptions. | **Financial Vision Service** extracting structured JSON transaction details (`transaction_id`, `amount`, `error_code`, `status`) to ground the agent workflow. |

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION ["1. MULTIMODAL INGESTION LAYER"]
        A1["📸 Receipt / Transaction Screenshot"] --> B1["FinancialVisionService\n(VLM / OCR Heuristics)"]
        A2["💬 Financial Text Inquiry"] --> B2["Raw Text Query"]
        B1 --> C["Unified Multimodal Context\n(Question + Image Context)"]
        B2 --> C
    end

    subgraph RETRIEVAL ["2. HYBRID RETRIEVAL & RERANKING"]
        C --> D["Qdrant Hybrid Search"]
        D --> D1["Dense Bi-Encoder\n(vietnamese-bi-encoder, 768d)"]
        D --> D2["Sparse BM25 Index\n(fastembed / Qdrant BM25)"]
        D1 & D2 --> E["Reciprocal Rank Fusion (RRF)\nPrefetch Top-15 Candidates"]
        E --> F["CrossEncoderReranker\n(BAAI/bge-reranker-v2-m3)"]
        F --> G["Top-4 High-Relevance Chunks\n(Sigmoid Normalized Scores)"]
    end

    subgraph AGENT ["3. LANGGRAPH CORRECTIVE RAG (CRAG) ENGINE"]
        G --> H["Node: batch_grade_documents\n(Single-call Batch Relevance Grader)"]
        H --> I{"Are Chunks Relevant?"}
        I -- "No (Irrelevant/Colloquial)" --> J["Node: rewrite_query\n(Financial Query Rewriter)"]
        J -- "Retry <= 2" --> D
        J -- "Max Retries Exceeded" --> K["Node: fallback_response\n(Official Bank Hotline 1900 545441)"]
        I -- "Yes (Policy Verified)" --> L["Node: generate_answer\n(Grounded Vietnamese Generator)"]
        L --> M["Node: check_hallucination\n(Self-RAG Fact & Fee Auditor)"]
        M --> N{"Is Grounded?"}
        N -- "No (Ungrounded Claims)" --> J
        N -- "Yes (100% Verified)" --> O["Grounded Financial Response\n+ Exact Policy Citations"]
    end

    subgraph OBSERVABILITY ["4. TELEMETRY & METRICS"]
        O --> P["Langfuse Distributed Tracing"]
        O --> Q["Streamlit Telemetry Inspector\n(RRF, Rerank, E2E Latency)"]
    end
```

---

## ⚙️ Key Technical Highlights Mapped to Production AI Engineering

### 1. Hybrid Search with Reciprocal Rank Fusion (RRF) (`src/retrieval/`)
- Integrates dense semantic retrieval (`bkai-foundation-models/vietnamese-bi-encoder` / `BAAI/bge-m3`) with sparse lexical matching (`Qdrant/bm25`).
- Uses Qdrant native Prefetch queries with reciprocal rank score fusion ($k = 60$):
  $$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_m(d)}$$
- Prevents false-negative drops on alphanumeric codes (`ERR_LIMIT_2345`, `NAP_THE_01`, `0.22%`).

### 2. Cross-Encoder Reranking (`src/retrieval/reranker.py`)
- Employs `BAAI/bge-reranker-v2-m3` for high-precision query-chunk scoring.
- Computes query-document cross-attention and normalizes raw logits via calibrated sigmoid transformation:
  $$\text{Score}_{\text{sigmoid}} = \frac{1}{1 + e^{-\text{logit}}}$$
- Sorts candidates and returns top-ranked chunks with execution latency tracked in milliseconds.
- Includes a Fast Mode toggle for sub-second responses when CPU reranking is skipped.

### 3. LangGraph Corrective RAG (CRAG) State Machine (`src/agent/`)
- Implements a self-corrective state machine over `AgentState(TypedDict)`:
  - **`retrieve_node`**: Fetches hybrid candidates and records RRF & Cross-Encoder latencies.
  - **`grade_documents_node`**: Evaluates chunks against structured `GradeDocument` Pydantic schemas. Rejects off-topic chunks and adversarial traps.
  - **`rewrite_query_node`**: Expands ambiguous or colloquial Vietnamese slang into domain-specific financial terminology.
  - **`generate_answer_node`**: Generates grounded responses with mandatory `[Nguồn: <tên_file> - <tiêu_đề_mục>]` citations.
  - **`check_hallucination_node`**: Runs `GradeHallucination` auditing every numerical fee and limit.
  - **`fallback_response_node`**: Safely routes unanswerable or illegal queries to customer service hotlines (`1900 545441`).

### 4. Multimodal Financial Vision Ingestion (`src/multimodal/`)
- **Financial Vision Service (`vision_service.py`)**: Extracts structured transaction data (`transaction_id`, `amount`, `timestamp`, `status`, `error_code`, `raw_text_summary`) using OpenAI-compatible Vision-Language Model endpoints (`Qwen2-VL-7B-Instruct`) with graceful OCR fallback.

### 5. Production FastAPI Backend (`src/api/`)
- Lifespan context manager warming up ML models, vector database connections, and LangGraph engines once at startup.
- Full endpoint suite: `GET /health`, `POST /api/v1/ingest`, `POST /api/v1/chat`, `POST /api/v1/multimodal-chat`, and native Server-Sent Events (SSE) streaming at `POST /api/v1/chat/stream`.

---

## 📊 Comprehensive Benchmark Results (RAGAS & Latency)

Evaluated across the canonical **20 Vietnamese Financial QA Dataset** (`data/eval/vietnamese_fin_qa.json`) covering 4 distinct query categories: `direct_lookup`, `ambiguous_colloquial`, `multi_hop`, and `out_of_domain_trap`.

| Metric (RAGAS Formulation) | Baseline (Naive Dense RAG) | Proposed (Agentic Hybrid CRAG) | Delta Improvement | Engineering Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4** | `0.7542` | **`1.0000`** | **+32.6%** 🚀 | Cross-Encoder & Batch Grading filter 100% irrelevant noise. |
| **Context Recall@4** | `0.7857` | **`0.9216`** | **+17.3%** 🚀 | Query Rewriting recovers lost context on colloquial slang. |
| **Faithfulness (1 - Hallucination)** | `0.7050` | **`0.9154`** | **+29.8%** 🛡️ | Self-RAG auditor eliminates fabricated fees and SLAs. |
| **Adversarial Trap Defense** | `0.2000` | **`1.0000`** | **+400.0%** 🔒 | 100% defense on illegal/out-of-domain trap queries. |
| **Answer Relevancy** | `0.2800` | **`0.5380`** | **+92.1%** 🎯 | Strict citation enforcement and direct answering. |
| **Median Latency (P50)** | `247.7 ms` | `1,250.0 ms` | Production SLA | Optimized via Single-call Batch Grading. |

> Chi tiết báo cáo khoa học và bảng số liệu từng ca kiểm thử được lưu tại:
> - 📄 Báo cáo tổng kết toàn diện đồ án: [`REPORT.md`](REPORT.md)
> - 🛡️ Báo cáo phân tích ca lỗi & phòng chống ảo giác: [`data/eval/failure_cases.md`](data/eval/failure_cases.md)
> - 📊 Báo cáo đánh giá tổng hợp: [`data/eval/benchmark_report.md`](data/eval/benchmark_report.md)
> - 📈 Bảng dữ liệu định lượng chi tiết: [`data/eval/benchmark_results.csv`](data/eval/benchmark_results.csv)

---

## 🖥️ Streamlit Interactive UI Dashboard

Launch the full-featured dashboard with 3 dedicated workspaces:

```bash
python -m streamlit run ui/app.py
```

### Dashboard Workspaces:
1. **AI Financial Side-kick**:
   - Supports text inquiries and receipt/invoice screenshot uploads.
   - Expandable **"Agent Reasoning & Telemetry"** showing query rewrite history, Cross-Encoder rerank score bars, Self-RAG verification badges, and millisecond latency breakdowns.
2. **Knowledge Base Explorer**:
   - Browse indexed Vietnamese financial policies.
   - Interactive search sandbox comparing **Hybrid RRF Search vs. Dense-only Search** side-by-side.
3. **Evaluation & Benchmarks**:
   - Interactive Plotly visualizations (bar charts, category breakdowns, latency box plots) powered by `benchmark_results.csv`.

---

## 🚀 Quickstart & Reproduction Guide

### Prerequisites
- Python 3.12+ (or Docker & Docker Compose)
- (Optional) NVIDIA GPU with CUDA 12.1+ for local vLLM serving

### Method 1: Docker Compose (One-Click Deployment)

```bash
# 1. Clone the repository
git clone https://github.com/your-username/multimodal-agentic-financial-rag.git
cd multimodal-agentic-financial-rag

# 2. Configure environment variables
cp .env.example .env

# 3. Spin up all services (Qdrant, vLLM, FastAPI, Streamlit)
docker compose up --build -d

# Access services:
# - Streamlit UI: http://localhost:8501
# - FastAPI Swagger Docs: http://localhost:8080/docs
# - Qdrant Dashboard: http://localhost:6333/dashboard
```

### Method 2: Local Python Execution

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows Powershell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env

# 4. Ingest and index raw financial documents into Qdrant
python -m src.ingestion.indexer

# 5. Run automated test suites (Phases 1 through 5)
python tests/test_phase1.py
# 5. Run end-to-end pipeline test suite (< 2s on laptop)
python tests/test_pipeline.py

# 6. Run the 20-case RAGAS Benchmark Suite (generates benchmark_report.md & failure_cases.md)
python -m src.evaluation.run_eval --mock

# 7. (Optional) Benchmark LLM inference serving (TTFT, tokens/sec, P50/P95 latency)
python scripts/benchmark_inference.py --base-url http://localhost:8000/v1 --concurrency 2

# 8. Start the FastAPI backend
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload

# 9. Start the Streamlit Dashboard (in a separate terminal)
python -m streamlit run ui/app.py
```

---

## 📂 Repository File Structure

```
.
├── docker-compose.yml              # Multi-container orchestration (FastAPI + Streamlit)
├── deploy/
│   └── docker-compose.vllm.yml     # Dedicated GPU profile for vLLM serving (Qwen2.5-7B-Instruct)
├── Dockerfile.api                  # Container image definition for FastAPI backend
├── Dockerfile.ui                   # Container image definition for Streamlit dashboard
├── requirements.txt                # Pinned production dependencies
├── pyproject.toml                  # Python package metadata and tool configs
├── .env.example                    # Template environment variables with descriptions
├── data/
│   ├── raw/                        # Ground-truth Vietnamese financial markdown policies
│   │   ├── bieu_phi_dich_vu.md
│   │   ├── chinh_sach_hoan_tien_khieu_nai.md
│   │   └── huong_dan_xac_thuc_ekyc_han_muc.md
│   └── eval/                       # Benchmark dataset and evaluation exports
│       ├── vietnamese_fin_qa.json  # 20 canonical financial QA pairs (4 categories)
│       ├── benchmark_report.md     # Publication-grade evaluation comparison report
│       ├── failure_cases.md        # Comprehensive root-cause failure analysis & fixes
│       └── benchmark_results.csv   # Granular per-sample benchmark evaluation metrics
├── src/
│   ├── config.py                   # Pydantic BaseSettings loading .env configurations
│   ├── ingestion/
│   │   ├── chunker.py              # Semantic table-preserving document chunker
│   │   └── indexer.py              # Qdrant hybrid indexer (Dense + BM25 idempotent upsert)
│   ├── retrieval/
│   │   ├── hybrid_retriever.py     # Qdrant Prefetch RRF Fusion hybrid retriever (Dense + BM25)
│   │   └── reranker.py             # BAAI/bge-reranker-v2-m3 sigmoid cross-encoder
│   ├── multimodal/
│   │   └── vision_service.py       # VLM / OCR financial receipt information extraction
│   ├── agent/
│   │   ├── state.py                # LangGraph AgentState TypedDict and Pydantic schemas
│   │   ├── prompts.py              # Vietnamese customer support & batch grader system prompts
│   │   ├── nodes.py                # CRAG nodes with single-call Batch Document Grading
│   │   └── graph.py                # StateGraph assembly with Langfuse callback handler
│   ├── api/
│   │   ├── schemas.py              # Strict FastAPI request/response Pydantic models
│   │   └── main.py                 # Production FastAPI app with REST, SSE & Lifespan
│   └── evaluation/
│       ├── dataset.py              # 20 curated Vietnamese financial QA test cases
│       ├── synthetic_data.py       # Benchmark generator and schema validator
│       └── run_eval.py             # RAGAS metrics & latency comparison runner
├── scripts/
│   └── benchmark_inference.py      # TTFT, throughput (tokens/sec), and concurrency profiler
├── ui/
│   └── app.py                      # Multi-tab Streamlit dashboard with Agent Trace
└── tests/
    └── test_pipeline.py            # Fast-running unit test suite (< 2s)
```

---

## ⚖️ Engineering Trade-Offs & Design Decisions

1. **Why Hybrid Search (Dense + BM25) over Dense-Only Retrieval?**
   - Pure bi-encoders often suffer from semantic drift when searching for exact financial fees (e.g. distinguishing `3.300 VNĐ` from `5.500 VNĐ`). Combining dense semantic vectors with BM25 via Reciprocal Rank Fusion guarantees both conceptual understanding and exact keyword retention.
2. **Why Cross-Encoder Reranking over Bi-Encoder Top-K?**
   - Bi-encoders compute embeddings independently for query and document. Cross-encoders allow full cross-attention across all tokens, enabling deep verification of whether a fee applies to personal accounts vs. merchant accounts.
3. **Trade-off: Latency Overhead vs. Regulatory Hallucination Prevention**
   - The multi-node LangGraph CRAG loop introduces ~15-20s latency on CPU (or ~1.2s on GPU). In financial and banking services, providing an answer 1 second faster is useless if the fee number is hallucinated. The correctness guarantee of Self-RAG is a necessary architectural trade-off.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
