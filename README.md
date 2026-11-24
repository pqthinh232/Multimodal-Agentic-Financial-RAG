# 🏛️ FinRAG: Multimodal Agentic RAG for Vietnamese Financial Services

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_CRAG-FF6F00.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_Vector_DB-DC2626.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **FinRAG** is an intelligent financial assistant that uses **Corrective RAG (CRAG)** and **Multimodal Vision**. It helps users check banking fees, verify biometric eKYC limits (State Bank of Vietnam Decision 2345/QĐ-NHNN), resolve transaction disputes, and extract details directly from payment screenshots.

📄 **Full Technical Report:** [REPORT.md](REPORT.md)  
🛡️ **Failure Case & Anti-Hallucination Analysis:** [data/eval/failure_cases.md](data/eval/failure_cases.md)

---

## 📌 1. Why Naive RAG Fails in Finance

Standard RAG systems (simple vector search + LLM prompt) often fail on financial data due to four core issues:

| Problem in Naive RAG | Real-World Impact | How FinRAG Solves It |
| :--- | :--- | :--- |
| **Broken Tables** | Standard chunking cuts tables in half. The model loses column headers and confuses fee tiers (`0.22%` vs `0.33%`). | **Table-Preserving Chunking** keeps table rows intact and repeats header rows across chunks. |
| **Vietnamese Slang** | Users use casual words (*"bắn nhầm tiền"*, *"tạch quét mặt nfc"*) that do not match formal legal documents. | **Query Reformulation** rewrites slang into formal banking terms before searching. |
| **Hallucination on Traps** | When asked about unsupported topics (crypto, predatory loans), Naive RAG guesses and makes up fake fees. | **Relevance Grader & Safe Fallback** reject irrelevant chunks and refuse to guess. |
| **No Image Support** | Users often upload transaction error screenshots instead of typing long text. | **Multimodal Vision Service** extracts key fields (`transaction_id`, `amount`, `status`, `error_code`) into structured JSON. |

---

## ⚙️ 2. System Architecture

```mermaid
flowchart TD
    subgraph INGESTION ["1. MULTIMODAL INGESTION LAYER"]
        A1["📸 Payment Receipt / Screenshot"] --> B1["FinancialVisionService\n(VLM / OCR Fallback)"]
        A2["💬 User Text Question"] --> B2["Text Query"]
        B1 --> C["Unified Context\n(Question + Image Data)"]
        B2 --> C
    end

    subgraph RETRIEVAL ["2. HYBRID RETRIEVAL & RERANKING"]
        C --> D["Qdrant Hybrid Search"]
        D --> D1["Dense: vietnamese-bi-encoder (768d)"]
        D --> D2["Sparse: BM25 (fastembed ONNX)"]
        D1 & D2 --> E["Reciprocal Rank Fusion (RRF, k=60)\nPrefetch Top-10 Chunks"]
        E --> F["Cross-Encoder Reranker\n(bge-reranker-v2-m3)"]
        F --> G["Top-4 High-Relevance Chunks\n(Sigmoid Score >= 0.45)"]
    end

    subgraph AGENT ["3. LANGGRAPH CRAG STATE MACHINE"]
        G --> H["Node: batch_grade_documents\n(Single-Call Batch Grader)"]
        H --> I{"Are Chunks Relevant?"}
        I -- "No (Irrelevant/Slang, Retry <= 1)" --> J["Node: rewrite_query\n(Reformulate to Banking Terms)"]
        J --> D
        I -- "No (Max Retries Exceeded)" --> K["Node: fallback_response\n(Safe Refusal + Support Info)"]
        I -- "Yes (Policy Verified)" --> L["Node: generate_answer\n(Grounded Answer + Citations)"]
        L --> M["Node: check_hallucination\n(Self-RAG Number Auditor)"]
        M --> N{"Is Grounded?"}
        N -- "No (Ungrounded, Retry <= 1)" --> L
        N -- "No (Regeneration Failed)" --> K
        N -- "Yes (Grounded & Verified)" --> O["Final Answer\n+ [Source: file - section]"]
    end
```

---

## 🌟 3. Key Technical Highlights

1. **Table-Preserving Chunker ([src/ingestion/chunker.py](src/ingestion/chunker.py))**:
   - Detects Markdown tables and ensures rows are never cut in the middle.
   - Automatically repeats table column headers when a large table spans multiple chunks.
2. **Qdrant Hybrid Search & RRF ([src/retrieval/hybrid_retriever.py](src/retrieval/hybrid_retriever.py))**:
   - Combines semantic vectors (`vietnamese-bi-encoder`) with lexical BM25 using Reciprocal Rank Fusion ($k=60$).
   - Runs in **Zero-Docker Local Disk Mode** for fast, lightweight laptop execution.
3. **Calibrated Cross-Encoder Reranker ([src/retrieval/reranker.py](src/retrieval/reranker.py))**:
   - Applies cross-attention between question and document chunk using `BAAI/bge-reranker-v2-m3`.
   - Calibrated to a Sigmoid threshold of `0.45` via threshold ablation, recovering secondary policy chunks in multi-hop queries without passing noise.
4. **Batch Document Grading ([src/agent/nodes.py](src/agent/nodes.py))**:
   - Evaluates all retrieved candidate chunks in **1 single structured LLM call**, cutting grading latency by **73.2%** (measured 7987.0 ms to 2141.6 ms) compared to sequential per-chunk loops.
5. **Multimodal Receipt Parsing ([src/multimodal/vision_service.py](src/multimodal/vision_service.py))**:
   - Extracts structured transaction details from receipts and error screenshots into JSON format (`transaction_id`, `amount`, `status`, `error_code`) with regex/OCR fallbacks. Evaluated on 5 realistic payment screenshots with 100% field exact match.

---

## 📊 4. Benchmark Results

Evaluated across **32 real-world Vietnamese financial test cases** ([vietnamese_fin_qa.json](data/eval/vietnamese_fin_qa.json)) across 4 categories (8 cases each for `direct_lookup`, `ambiguous_colloquial`, `multi_hop`, and `out_of_domain_trap`):

### Overall Comparison: Naive RAG vs. Proposed FinRAG
| Evaluation Metric | Baseline (Naive Dense RAG) | FinRAG (Agentic Hybrid CRAG) | Delta / Change | Engineering Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4 (In-Domain, 24 cases)** | `0.9097` | **`0.9833`** | **+8.1%** 🚀 | Cross-Encoder & Batch Grader prioritize genuine policy chunks. |
| **Context Recall@4 (In-Domain, 24 cases)** | `0.8877` | **`0.8544`** | **-3.8%** | Strict batch grading prioritizes precision, trading slight recall on borderline chunks for noise-free context. |
| **Faithfulness (1 - Hallucination, In-Domain)** | `1.0000` | **`1.0000`** | **+0.0%** | Both pipelines achieve 100% groundedness on in-domain policy queries with zero hallucinations. |
| **Answer Relevancy (In-Domain, 24 cases)** | `0.7708` | **`0.8937`** | **+15.9%** 🚀 | Evaluated strictly on in-domain cases; FinRAG delivers thorough multi-step advice vs concise baseline snippets. |
| **Trap Refusal Accuracy (Out-of-Domain, 8 cases)** | `37.5%` | **`87.5%`** | **+133.3%** 🚀 | Safe refusal on adversarial/out-of-domain queries via Batch Grader. |
| **Mean End-to-End Latency** | `2963.20 ms` | `21957.11 ms` | +641.0% (Overhead) | Multi-step agentic graph tradeoff (batch grading + hallucination audit round-trips) vs single-pass vector lookup. |
| **P50 Latency (Median)** | `2095.24 ms` | `13780.67 ms` | - | Median latency under local CPU execution. |
| **P95 Latency (95th Percentile)** | `7328.63 ms` | `69429.88 ms` | - | Worst-case latency bounded when query rewriting or regeneration occurs. |

### Multimodal Vision Evaluation (`src/evaluation/eval_vision.py`)
Tested across 5 realistic Vietnamese payment and error receipt screenshots (`data/eval/sample_receipts/`) via **VLM (gemini-2.5-flash)**:

| Evaluation Field | Target Extraction | Exact Match Accuracy | Mean Latency |
| :--- | :--- | :---: | :---: |
| `transaction_id` | Transaction / Reference Code | **100.0%** (5/5) | ~5987 ms |
| `amount` | Transaction Amount with Currency | **100.0%** (5/5) | ~5987 ms |
| `status` | Status (Thành công / Thất bại / Đang xử lý) | **100.0%** (5/5) | ~5987 ms |
| `error_code` | System Error (e.g. `ERR_LIMIT_2345`) | **100.0%** (5/5) | ~5987 ms |
| **Overall Extraction** | All 4 JSON Fields Exact Match | **100.0%** (5/5) | **5987.24 ms** |

### Reranker Threshold Ablation (`scripts/ablate_reranker_threshold.py`)
Evaluated across Sigmoid score thresholds strictly on in-domain (24) vs trap (8) items:

| Sigmoid Cutoff | In-Domain Precision@4 | In-Domain Recall@4 | F1 Score | Trap Rejection | Practical Assessment |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.65` | 0.5417 | 0.4722 | 0.5046 | 62.5% | Severe false negative rate; drops valid secondary chunks in multi-hop queries. |
| `0.58` | 0.7500 | 0.6564 | 0.7001 | 50.0% | Moderate recall recovery; still drops low-scoring colloquial chunks. |
| `0.50` | 0.9347 | 0.9014 | 0.9178 | 0.0% | High recall with 0% trap rejection at reranker stage (filtered by LLM grader). |
| **`0.45` (Selected)** | **0.9347** | **0.9014** | **0.9178** | **0.0%** | **Optimal F1 balance**; preserves full context recall while noise is filtered by LLM grader. |
| `0.30` | 0.9347 | 0.9014 | 0.9178 | 0.0% | Plateau reached; identical to 0.45. |

---

## 📂 5. Project Directory Structure

```
.
├── REPORT.md                       # Comprehensive technical project report
├── README.md                       # Project overview and quickstart
├── requirements.txt                # Pinned dependencies
├── docker-compose.yml              # Container deployment (API + UI)
├── deploy/
│   └── docker-compose.vllm.yml     # vLLM serving configuration for GPU
├── data/
│   ├── raw/                        # Ground-truth markdown policies (fees, eKYC, refunds)
│   └── eval/                       # Benchmark dataset, results CSV & failure analysis
│       └── sample_receipts/        # 5 generated receipt screenshots for vision evaluation
├── src/
│   ├── config.py                   # Central settings using Pydantic BaseSettings
│   ├── ingestion/                  # Table-preserving chunker & Qdrant indexer
│   ├── retrieval/                  # Hybrid retriever (RRF) & Cross-Encoder reranker
│   ├── multimodal/                 # Vision service for screenshot & receipt parsing
│   ├── agent/                      # LangGraph CRAG state machine, prompts & nodes
│   ├── api/                        # FastAPI app with REST & Server-Sent Events
│   └── evaluation/                 # Benchmark runner, vision evaluation & RAGAS metrics
├── scripts/
│   ├── ablate_reranker_threshold.py # Sigmoid cutoff ablation study
│   └── benchmark_inference.py      # TTFT and throughput profiler
├── tests/
│   └── test_pipeline.py            # Unit test suite (< 2s execution)
└── ui/
    └── app.py                      # 3-tab Streamlit dashboard
```

---

## 🚀 6. Quickstart Guide

### Step 1: Environment Setup
```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Create environment file
cp .env.example .env
```

### Step 2: Index Financial Documents
```bash
python -m src.ingestion.indexer --recreate
```

### Step 3: Run Automated Tests & Benchmarks

#### Option A: Fast Offline CI Verification (No external GPU/API required)
```bash
# 1. Run unit test suite (< 2 seconds)
python tests/test_pipeline.py

# 2. Run multimodal vision evaluation on payment screenshots (~30 seconds via live VLM)
python -m src.evaluation.eval_vision

# 3. Run reranker threshold ablation study (~40 seconds on CPU)
python scripts/ablate_reranker_threshold.py

# 4. Run automated 32-sample RAG benchmark in deterministic mock mode
python -m src.evaluation.run_eval --mock
```

#### Option B: Live Production Evaluation (Requires running vLLM or OpenAI endpoint)
```bash
python -m src.evaluation.run_eval
```

### Step 4: Start the Applications
```bash
# Start FastAPI backend (port 8080)
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload

# Start Streamlit UI (port 8501, in a new terminal)
python -m streamlit run ui/app.py
```

---

## 📜 License

Distributed under the **MIT License**.
