# 🏛️ Technical Report: FinRAG

**Multimodal Agentic Corrective RAG for Vietnamese Financial Services**  
*Date: November 2026*

---

## 1. Executive Summary

**FinRAG** is an agentic RAG system built for Vietnamese digital banking and e-wallet support (fee schedules, SBV Decision 2345/QĐ-NHNN biometric limits, refund/dispute policies, and payment error screenshots).

Standard Naive RAG fails on financial policies due to split fee tables, colloquial Vietnamese slang (*"bắn nhầm tiền"*, *"tạch quét mặt NFC"*), and hallucinations on unsupported topics (crypto, predatory loans). FinRAG solves these via **table-preserving chunking**, **Qdrant Hybrid Search (Dense + BM25 RRF)**, **calibrated Cross-Encoder reranking (`0.45`)**, **LangGraph CRAG with single-call batch grading**, and **VLM receipt parsing**.

Across a **32-case live benchmark** (`gemini-3.1-flash-lite`, zero `--mock` metrics), FinRAG achieved:
- **0.9833 Context Precision@4** (+8.1% over baseline; **1.0000** on direct lookup & multi-hop).
- **0.8937 Answer Relevancy** (+15.9%) with **1.0000 In-Domain Faithfulness**.
- **87.5% Trap Refusal Accuracy** (+133.3% over baseline's 37.5%).
- **-73.2% document grading latency** via single-call structured batching (`7987.0 ms → 2141.6 ms`).
- **100.0% field exact match** across 5 payment screenshots (`transaction_id`, `amount`, `status`, `error_code`).

---

## 2. Core Engineering Design

| Component | Design Choice | Why It Matters |
| :--- | :--- | :--- |
| **Chunking** (`chunker.py`) | Row-boundary Markdown table splitter + header repetition | Prevents separating fee rates (`0.22%` vs `0.33%`) from column headers. |
| **Retrieval** (`hybrid_retriever.py`) | Qdrant Hybrid: `vietnamese-bi-encoder` (768d) + `Qdrant/bm25` via RRF ($k=60$) | Captures both Vietnamese semantics and exact policy codes (`2345/QĐ-NHNN`, error codes). |
| **Reranking** (`reranker.py`) | `BAAI/bge-reranker-v2-m3` with Sigmoid cutoff `0.45` | Calibrated via ablation to recover multi-hop recall (`0.4722 → 0.9014`) at peak F1 (`0.9178`). |
| **CRAG Graph** (`agent/`) | `batch_grade_documents` → `rewrite_query` (max 1) → `generate_answer` → `check_hallucination` (max 1) → `fallback_response` | Cuts grading calls from 4 to 1 (-73.2% latency), normalizes slang, and blocks ungrounded answers. |
| **Vision** (`vision_service.py`) | OpenAI-compatible VLM + regex/OCR fallback | Extracts structured JSON from error screenshots directly into RAG context. |

### Reranker Threshold Ablation (`scripts/ablate_reranker_threshold.py`)

| Sigmoid Cutoff | In-Domain Precision@4 | In-Domain Recall@4 | F1 Score | Trap Rejection (Reranker Stage) | Decision |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.65` | 0.5417 | 0.4722 | 0.5046 | 62.5% | Too strict; drops secondary multi-hop chunks. |
| `0.58` | 0.7500 | 0.6564 | 0.7001 | 50.0% | Still loses colloquial & secondary policy chunks. |
| **`0.45` (Selected)** | **0.9347** | **0.9014** | **0.9178** | **0.0%** | **Peak F1**; preserves full recall while LLM Batch Grader filters traps. |
| `0.30` | 0.9347 | 0.9014 | 0.9178 | 0.0% | Plateau reached (identical to `0.45`). |

---

## 3. Live Benchmark Evaluation

### 3.1. Overall Comparison (32 Cases: 24 In-Domain + 8 Out-of-Domain Traps)

| Metric | Baseline (Naive Dense RAG) | **FinRAG (Agentic CRAG)** | Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4** *(In-Domain)* | `0.9097` | **`0.9833`** | **+8.1%** | Cross-Encoder + Batch Grader eliminate irrelevant chunks. |
| **Context Recall@4** *(In-Domain)* | `0.8877` | **`0.8544`** | `-3.8%` | Precision-focused filtering drops minor borderline chunks. |
| **Faithfulness** *(In-Domain)* | `1.0000` | **`1.0000`** | `0.0%` | Zero hallucinations on in-domain policy queries for both pipelines. |
| **Answer Relevancy** *(In-Domain)* | `0.7708` | **`0.8937`** | **+15.9%** | Structured multi-step guidance with `[Nguồn: ...]` citations. |
| **Trap Refusal Accuracy** *(8 Traps)* | `37.5%` | **`87.5%`** | **+133.3%** | Batch Grader rejects 7/8 adversarial/off-topic queries vs 3/8. |
| **End-to-End Latency (Mean / P50 / P95)** | `2.96s` / `2.10s` / `7.33s` | `21.96s` / `13.78s` / `69.43s` | Multi-step overhead | Expected tradeoff of multi-node CRAG over public Free-Tier API. |

*Methodology Note:* In-domain retrieval/relevancy metrics are computed strictly over the 24 in-domain cases; the 8 adversarial traps are evaluated separately via Trap Refusal Accuracy so safe refusals do not distort retrieval scores.

### 3.2. Per-Category Breakdown (8 Cases per Category)

| Category | Pipeline | Precision@4 | Recall@4 | Faithfulness | Relevancy | Trap Refusal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **direct_lookup** | Baseline / **FinRAG** | `0.9688` / **`1.0000`** | `0.9280` / **`1.0000`** | `1.0000` / **`1.0000`** | `0.7438` / **`1.0000`** | N/A |
| **ambiguous_colloquial** | Baseline / **FinRAG** | `0.7792` / **`0.9500`** | `0.8577` / `0.7571` | `1.0000` / **`1.0000`** | `0.8750` / **`0.9187`** | N/A |
| **multi_hop** | Baseline / **FinRAG** | `0.9812` / **`1.0000`** | `0.8775` / `0.8061` | `1.0000` / **`1.0000`** | `0.6938` / **`0.7625`** | N/A |
| **out_of_domain_trap** | Baseline / **FinRAG** | — | — | `0.4812` / **`0.8562`** | — | `37.5%` / **`87.5%`** |

### 3.3. Engineering Profiling: Batch Grading, Vision & Streaming

- **Batch vs. Sequential Grading (`run_eval.py`)**: 4 sequential LLM calls took **`7987.0 ms`** vs. 1 structured batch call **`2141.6 ms`** (**-73.2% latency**, rate-limit sleeps excluded from timers).
- **Multimodal Vision (`eval_vision.py`)**: **100.0% exact match** (5/5 receipts × 4 JSON fields: `transaction_id`, `amount`, `status`, `error_code`), mean latency **`5987.24 ms`** via live VLM (`gemini-2.5-flash`).
- **Live Streaming Profiling (`benchmark_inference.py`, `gemini-3.1-flash-lite`)**: TTFT Mean **`1825.77 ms`**, TTFT P50 **`1151.71 ms`**, TTFT P95 **`3266.76 ms`**, Mean Latency **`2425.13 ms`**, Throughput **`19.27 tok/s`**.

---

## 4. Experimental Setup & Limitations

- **Runtime**: Generator & LLM-as-a-Judge: `gemini-3.1-flash-lite` (Google AI Studio OpenAI-compatible API); Vision VLM: `gemini-2.5-flash`; Local CPU Embeddings (`vietnamese-bi-encoder`, `Qdrant/bm25`) & Reranker (`BAAI/bge-reranker-v2-m3`); Local persistent Qdrant.
- **Deployment Blueprint**: `deploy/docker-compose.vllm.yml` provides an OpenAI-compatible GPU serving template (`Qwen/Qwen2.5-7B-Instruct`) for self-hosted production deployment (not used as the local benchmark runtime).
- **Honest Limitations**:
  1. **Dataset Scale**: 32 QA cases and 5 receipts serve as a focused PoC benchmark rather than a large-scale production corpus.
  2. **Self-Preference Bias**: Generator and Judge share the same model family (`gemini-3.1-flash-lite`), mitigated via strict reference-guided Pydantic rubrics.
  3. **Agentic Latency**: Multi-round CRAG adds latency over public APIs; self-hosted vLLM or speculative parallel grading is recommended for low-latency production SLAs.
