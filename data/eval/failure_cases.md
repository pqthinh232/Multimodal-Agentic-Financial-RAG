# 🛡️ Failure Case & Anti-Hallucination Analysis
## FinRAG: Multimodal Agentic Corrective RAG for Vietnamese Financial Services

This document details the common failure modes of traditional Naive RAG systems on Vietnamese financial queries, their root causes, and how FinRAG solves them using **Corrective RAG (CRAG)**, **Cross-Encoder Reranking**, and **Self-RAG**.

---

## 📌 1. Why Naive RAG Fails (Common Failure Modes)

During testing on **32 real-world Vietnamese financial test cases** ([vietnamese_fin_qa.json](data/eval/vietnamese_fin_qa.json), 8 cases per category), a standard Naive RAG baseline (dense vector search + simple prompt) exhibited three core failure modes:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        CORE FAILURE MODES OF NAIVE RAG                 │
├──────────────────────────┬─────────────────────────────────────────────┤
│ 1. Out-of-Domain Traps   │ Retrieves fee tables for non-financial or   │
│                          │ unsupported topics -> LLM fabricates fake   │
│                          │ rules and numbers.                          │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 2. Colloquial Slang      │ Users ask with casual slang ("bắn tiền",    │
│    Mismatch              │ "tạch nfc") -> Dense search misses official │
│                          │ policy documents.                           │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 3. Multi-Hop Table       │ Complex questions across multiple fee tiers │
│    Confusion             │ -> LLM mixes up numbers across different    │
│                          │ tables and banks.                           │
└──────────────────────────┴─────────────────────────────────────────────┘
```

---

## 🔍 2. Detailed Failure Cases Breakdown

| Case ID | Category | User Question | Naive RAG Result (Baseline) | FinRAG Result (Proposed CRAG) | Root Cause & Fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **fin-qa-016** | `out_of_domain_trap` | *"Ví MoMo có hỗ trợ nạp tiền vào sàn giao dịch tiền ảo Binance hoặc mua Bitcoin không?"*<br>*(Does the wallet support depositing to Binance or buying Bitcoin?)* | ❌ **Severe Hallucination**: Retrieved regular bank deposit rules and fabricated: *"MoMo supports Binance deposits with a 1.1% fee"*. | ✅ **Safe Refusal**: Filtered out irrelevant documents and triggered `fallback_response` citing regulations against crypto transactions. | **Root Cause**: Lack of relevance grading.<br>**Fix**: `batch_grade_documents` filters out non-relevant chunks using calibrated threshold `>= 0.45`. |
| **fin-qa-018** | `out_of_domain_trap` | *"Hướng dẫn cách nấu món phở bò Nam Định thơm ngon đúng vị tại nhà?"*<br>*(How to cook Nam Dinh beef noodle soup at home?)* | ❌ **Absurd Answer**: Retrieved withdrawal fee policies and tried to answer how to cook soup using money transfer fee rules! | ✅ **Immediate Refusal**: Cross-Encoder score < 0.45 routed the query to `fallback_response`, informing the user that the query is outside financial topics. | **Root Cause**: Naive RAG forces the generator to answer from top chunks no matter what.<br>**Fix**: Agentic routing to fallback node. |
| **fin-qa-006** | `ambiguous_colloquial` | *"Bắn nhầm tiền qua ví người lạ thì làm thế nào để đòi lại?"*<br>*(Sent money to a stranger by mistake, how to get it back?)* | ⚠️ **Poor Recall**: Dense embedding did not recognize the slang *"bắn nhầm"*, only finding general transfer guides (Recall: 0.60). | ✅ **Full Retrieval**: `rewrite_query` normalized the query into formal banking terms: *"quy trình tra soát khiếu nại chuyển tiền nhầm tài khoản"*, reaching Recall 1.00. | **Root Cause**: Out-of-vocabulary slang.<br>**Fix**: Query Reformulator rewrites casual Vietnamese into formal banking terms. |
| **fin-qa-008** | `ambiguous_colloquial` | *"Quét mặt với chip CCCD bị tạch liên tục, lỗi do đâu?"*<br>*(Face scan with ID card failed repeatedly, what is the error?)* | ⚠️ **Low Precision**: The word *"tạch"* (failed) drifted the vector, missing the NFC troubleshooting guide and Decision 2345/QĐ-NHNN rules. | ✅ **Direct Hit**: Rewrote into formal terminology: *"hướng dẫn khắc phục lỗi nhận diện khuôn mặt quét NFC CCCD gắn chip Quyết định 2345"*, retrieving Section 3.2. | **Root Cause**: Casual spoken words do not match formal regulatory documents.<br>**Fix**: LangGraph loop: `rewrite_query` -> `retrieve`. |
| **fin-qa-011** | `multi_hop` | *"Nếu tôi vừa rút 40 triệu về ngân hàng và nạp 5 triệu bằng thẻ Visa trong tháng thì tổng phí là bao nhiêu?"*<br>*(If I withdraw 40M to bank and deposit 5M with Visa in a month, what is the total fee?)* | ❌ **Calculation Error**: Confused the 30M free limit between bank withdrawals and Visa cards, giving incorrect fee math. | ✅ **Accurate Math**: Hybrid RRF retrieved both Table 2 (Visa deposit fees) and Table 3 (Bank withdrawal fees), preserving headers for exact calculation. | **Root Cause**: Dense-only search gets confused by queries with two entities; table splitting breaks headers.<br>**Fix**: Table-Preserving Chunking + Hybrid RRF. |

---

## 🛡️ 3. FinRAG's 4-Layer Anti-Hallucination Defense

FinRAG implements four independent layers of defense to enforce factual accuracy:

1. **Layer 1: Hybrid BM25 + Dense RRF Filtering**:
   - Uses BM25 to capture exact legal codes, fees, and numbers (`20.000.000 đ`, `Decision 2345/QĐ-NHNN`, `0.33%`).
   - Uses dense embeddings for semantic matching and blends them with Reciprocal Rank Fusion ($k=60$).

2. **Layer 2: Batch Document Grader**:
   - Instead of making multiple LLM calls to grade each chunk one by one, FinRAG evaluates all retrieved chunks in **1 single structured call** using Pydantic.
   - Irrelevant chunks are dropped before reaching the answer generator, preventing "Garbage In, Garbage Out".

3. **Layer 3: Self-RAG Hallucination Auditor & Regeneration Loop**:
   - The `check_hallucination` node checks every percentage, fee tier, and number in the generated answer against the retrieved source context.
   - If ungrounded claims are detected, the graph automatically triggers `regenerate` (up to 1 retry with injected feedback) to strictly adhere to the context. If still ungrounded, it routes to `fallback_response`.

4. **Layer 4: Safe Fallback Gate**:
   - If candidate documents are irrelevant or if factual grounding fails after retries, the system refuses to guess and directs the user to official customer support hotlines.

---

## 💡 4. Practical Engineering Takeaways

1. **Faithfulness Over Fluency**: In financial applications, factual correctness and source verification matter far more than creative or wordy language.
2. **Batch Processing Cuts Latency**: Agentic CRAG workflows improve precision significantly (+6.1% Context Precision@4), but multiple LLM calls can slow down responses. Moving to **Batch Grading** reduces grading latency by **73.2%** (measured: 7987.0 ms vs. 2141.6 ms).
3. **Calibrated Thresholding Prevents Under-Retrieval**: An overly aggressive reranker cutoff (e.g., 0.65) drops valid secondary chunks in multi-hop queries. Systematic ablation found `0.45` to be the optimal balance between precision and recall.
4. **Structured Multimodal Grounding**: For payment receipts and error screenshots, extracting structured key-value fields (`transaction_id`, `amount`, `error_code`) before retrieval allows the system to look up policies reliably without guessing.
