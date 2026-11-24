# FinRAG System Evaluation & Benchmark Report
## Multimodal Agentic Corrective RAG for Vietnamese Financial Services

- **Date:** 2026-11-24 09:20:29
- **Total Test Cases:** 32 realistic Vietnamese financial queries
- **Benchmark Dataset:** `data/eval/vietnamese_fin_qa.json` (32 items, 8 per category)
- **Evaluation Methodology:** LLM-as-a-Judge + strict In-Domain Relevancy isolation + separate Trap Refusal metrics

---

## 1. Executive Summary: Naive RAG vs. Proposed Agentic CRAG

| Metric | Baseline Naive RAG (Dense Only) | Proposed Agentic CRAG | Relative Change (Delta) |
| :--- | :---: | :---: | :---: |
| **Context Precision@4 (In-Domain, 24 cases)** | **0.9097** | **0.9833** | **+8.1%** 🚀 |
| **Context Recall@4 (In-Domain, 24 cases)** | **0.8877** | **0.8544** | **-3.8%** 🚀 |
| **Faithfulness (1 - Hallucination, In-Domain)** | **1.0000** | **1.0000** | **+0.0%** 🛡️ |
| **Answer Relevancy (In-Domain, 24 cases)** | **0.7708** | **0.8937** | **+15.9%** 🎯 |
| **Trap Refusal Accuracy (Out-of-Domain, 8 cases)** | **37.5%** | **87.5%** | **+133.3%** 🛡️ |
| **Mean End-to-End Latency** | 2963.20 ms | 21957.11 ms | +641.0% |
| **P50 Latency (Median)** | 2095.24 ms | 13780.67 ms | - |
| **P95 Latency (95th Percentile)** | 7328.63 ms | 69429.88 ms | - |

> **Evaluation Methodology Realism Note:** Context Precision, Context Recall, Faithfulness, and Answer Relevancy are evaluated strictly over in-domain categories (`direct_lookup`, `ambiguous_colloquial`, `multi_hop` — 24 items). Out-of-domain adversarial traps (8 items) are evaluated separately via Trap Refusal Accuracy and Trap Faithfulness to avoid penalizing safe refusals with zero query-token overlap.

---

## 2. Per-Category Breakdown (8 cases per category)

| Category | Pipeline | Context Precision@4 | Context Recall@4 | Faithfulness | Answer Relevancy | Trap Refusal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **direct_lookup** (8 cases) | Baseline | 0.9688 | 0.9280 | 1.0000 | 0.7438 | N/A |
| | **FinRAG** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | N/A |
| **ambiguous_colloquial** (8 cases) | Baseline | 0.7792 | 0.8577 | 1.0000 | 0.8750 | N/A |
| | **FinRAG** | **0.9500** | **0.7571** | **1.0000** | **0.9187** | N/A |
| **multi_hop** (8 cases) | Baseline | 0.9812 | 0.8775 | 1.0000 | 0.6938 | N/A |
| | **FinRAG** | **1.0000** | **0.8061** | **1.0000** | **0.7625** | N/A |
| **out_of_domain_trap** (8 cases) | Baseline | - | - | 0.4812 | - | 37.5% |
| | **FinRAG** | - | - | **0.8562** | - | **87.5%** |

---

## 3. Batch Grading vs. Per-Chunk Grading Latency Measurement

We replaced sequential per-chunk LLM evaluation with a single structured batch evaluation prompt (`batch_grade_documents_node`). Empirical measurement results:

| Evaluation Strategy | Method | Measured Latency | Latency Reduction |
| :--- | :--- | :---: | :---: |
| **Sequential Per-Chunk Grading** | 4 individual LLM grading calls (`GradeDocument`) | **7987.0 ms** | Baseline |
| **Batch Document Grading** | 1 single structured call (`BatchGradeDocuments`) | **2141.6 ms** | **-73.2%** ⚡ |

---

## 4. Experimental Setup Specifications

- **Generator LLM:** `Qwen/Qwen2.5-7B-Instruct` (or `MockFinancialChatLLM` deterministic synthesis for offline CI verification)
- **Evaluation Judge:** LLM-as-a-Judge with Pydantic structured output
- **Dense Embedding Model:** `bkai-foundation-models/vietnamese-bi-encoder` (768 dimensions, Cosine distance)
- **Sparse Embedding Model:** `Qdrant/bm25` (BM25 term frequencies fused via RRF `k=60`)
- **Cross-Encoder Reranker:** `BAAI/bge-reranker-v2-m3` (Calibrated Sigmoid threshold: `0.45`)
- **Vector Database:** Qdrant (local persistent disk storage `data/qdrant_storage` / `:memory:`)
- **Hardware / Device:** Windows 11, Intel Core i7 / CPU execution with local caching
