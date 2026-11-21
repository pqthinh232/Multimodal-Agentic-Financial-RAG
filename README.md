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
        F --> G["Top-4 High-Relevance Chunks\n(Sigmoid Score >= 0.65)"]
    end

    subgraph AGENT ["3. LANGGRAPH CRAG STATE MACHINE"]
        G --> H["Node: batch_grade_documents\n(Single-Call Batch Grader)"]
        H --> I{"Are Chunks Relevant?"}
        I -- "No (Irrelevant/Slang)" --> J["Node: rewrite_query\n(Reformulate to Banking Terms)"]
        J -- "Retry <= 1" --> D
        J -- "Max Retries Exceeded" --> K["Node: fallback_response\n(Safe Refusal + Support Info)"]
        I -- "Yes (Policy Verified)" --> L["Node: generate_answer\n(Grounded Answer + Citations)"]
        L --> M["Node: check_hallucination\n(Self-RAG Number Auditor)"]
        M --> N{"Is Grounded?"}
        N -- "No (Fabricated Claims)" --> J
        N -- "Yes (100% Grounded)" --> O["Final Answer\n+ [Source: file - section]"]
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
   - Applies cross-attention between question and document chunk, normalized with a Sigmoid function (threshold `0.65`) to filter out false positives.
4. **Batch Document Grading ([src/agent/nodes.py](src/agent/nodes.py))**:
   - Evaluates all retrieved candidate chunks in **1 single structured LLM call**, cutting grading latency by **over 70%** compared to per-chunk loops.
5. **Multimodal Receipt Parsing ([src/multimodal/vision_service.py](src/multimodal/vision_service.py))**:
   - Extracts structured transaction details from receipts and error screenshots into JSON format (`transaction_id`, `amount`, `status`, `error_code`) with regex/OCR fallbacks.

---

## 📊 4. Benchmark Results

Evaluated across **20 real-world Vietnamese financial test cases** ([vietnamese_fin_qa.json](data/eval/vietnamese_fin_qa.json)) across 4 categories (`direct_lookup`, `ambiguous_colloquial`, `multi_hop`, `out_of_domain_trap`):

| Evaluation Metric | Baseline (Naive Dense RAG) | FinRAG (Agentic Hybrid CRAG) | Improvement | Practical Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4** | `0.7542` | **`1.0000`** | **+32.6%** 🚀 | Cross-Encoder & Batch Grader filter out 100% of noisy chunks. |
| **Context Recall@4** | `0.7857` | **`0.9216`** | **+17.3%** 🚀 | Query Rewriting recovers context when users ask in slang. |
| **Faithfulness** | `0.7050` | **`0.9154`** | **+29.8%** 🛡️ | Self-RAG auditor eliminates fabricated fee rates and limits. |
| **Answer Relevancy** | `0.2800` | **`0.5380`** | **+92.1%** 🎯 | Concise, direct answers with structured source citations. |
| **Trap Refusal Defense** | `0.2000` | **`1.0000`** | **+400.0%** 🔒 | 100% safe refusal on out-of-domain and illegal trap queries. |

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
├── src/
│   ├── config.py                   # Central settings using Pydantic BaseSettings
│   ├── ingestion/                  # Table-preserving chunker & Qdrant indexer
│   ├── retrieval/                  # Hybrid retriever (RRF) & Cross-Encoder reranker
│   ├── multimodal/                 # Vision service for screenshot & receipt parsing
│   ├── agent/                      # LangGraph CRAG state machine, prompts & nodes
│   ├── api/                        # FastAPI app with REST & Server-Sent Events
│   └── evaluation/                 # Benchmark runner & RAGAS metrics suite
├── scripts/
│   └── benchmark_inference.py      # TTFT and throughput (tokens/sec) profiler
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

### Step 3: Run Automated Tests & Benchmark
```bash
# Run unit tests (< 2 seconds)
python tests/test_pipeline.py

# Run evaluation benchmark
python -m src.evaluation.run_eval --mock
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
