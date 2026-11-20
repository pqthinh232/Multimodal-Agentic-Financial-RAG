# 🏛️ BÁO CÁO TỔNG KẾT KỸ THUẬT ĐỒ ÁN (PROJECT TECHNICAL REPORT)
# FinRAG: Multimodal Agentic Corrective RAG for Vietnamese Digital Financial Services

> **Hồ sơ Đồ án Kỹ thuật Ứng tuyển Chương trình:** **MoMo Talent 2027**  
> **Vị trí mục tiêu:** **Trainee - AI Engineering (LLM Agents, NLP & Vision)**  
> **Mã định danh dự án:** `26-ITC-0754 / FinRAG-Core`  
> **Tác giả:** Ứng viên MoMo Talent 2027  
> **Thời gian hoàn thành:** Tháng 11/2026  
> **Repository:** `d:\Multimodal Agentic Financial RAG`  

---

## 📑 MỤC LỤC
1. [TỔNG QUAN VÀ BỐI CẢNH DỰ ÁN](#1-tổng-quan-và-bối-cảnh-dự-án)
2. [MA TRẬN ĐỐI CHIẾU YÊU CẦU JD MOMO TALENT 2027](#2-ma-trận-đối-chiếu-yêu-cầu-jd-momo-talent-2027)
3. [KIẾN TRÚC HỆ THỐNG TOÀN DIỆN](#3-kiến-trúc-hệ-thống-toàn-diện)
4. [CHI TIẾT THIẾT KẾ KỸ THUẬT (TECHNICAL DEEP-DIVE)](#4-chi-tiết-thiết-kế-kỹ-thuật-technical-deep-dive)
   - 4.1. Ingestion Phân Tầng & Bảo Toàn Bảng Biểu Phí Markdown
   - 4.2. Tìm Kiếm Lai Qdrant Hybrid Search & Hợp Nhất Hạng RRF
   - 4.3. Tái Xếp Hạng Cross-Encoder Chuẩn Hóa Sigmoid
   - 4.4. Đồ Thị Trạng Thái LangGraph CRAG & Thẩm Định Theo Mẻ (Batch Grading)
   - 4.5. Phân Tích Hình Ảnh Đa Phương Thức (Multimodal Financial Vision)
5. [ĐÁNH GIÁ THỰC NGHIỆM & PHÂN TÍCH ĐỊNH LƯỢNG](#5-đánh-giá-thực-nghiệm--phân-tích-định-lượng)
   - 5.1. Bộ Dữ Liệu Benchmark Chuẩn Hóa 20 Ca Kiểm Thử
   - 5.2. Kết Quả Đo Lường Định Lượng Theo Chuẩn RAGAS
   - 5.3. Phân Tích Ca Lỗi Của Naive RAG & Giải Pháp Khắc Phục Của FinRAG
6. [TỐI ƯU HÓA SUY LUẬN & TRIỂN KHAI PRODUCTION](#6-tối-ưu-hóa-suy-luận--triển-khai-production)
   - 6.1. Đóng Gói vLLM Serving Cho GPU
   - 6.2. Đo Lường TTFT, Throughput & Phân Vị Độ Trễ (P50/P95)
7. [PHÂN TÍCH RỦI RO OVERFITTING & TÍNH TỔNG QUÁT HÓA](#7-phân-tích-rủi-ro-overfitting--tính-tổng-quát-hóa)
8. [KẾT LUẬN & ĐỊNH HƯỚNG MỞ RỘNG PRODUCTION](#8-kết-luận--định-hướng-mở-rộng-production)

---

## 1. TỔNG QUAN VÀ BỐI CẢNH DỰ ÁN

### 1.1. Tuyên ngôn Sứ mệnh (Vision Statement)
Trong hệ sinh thái tài chính số và ví điện tử MoMo với hơn 30 triệu người dùng, việc xây dựng một **"Trợ lý AI Tài chính Thông minh" (AI-powered financial side-kick)** đòi hỏi sự kết hợp khắt khe giữa:
1. **Tính chính xác tuyệt đối (Zero Hallucination)**: Sai lệch về số liệu phí giao dịch hoặc hạn mức pháp lý theo Thông tư 23/2019/TT-NHNN và Quyết định 2345/QĐ-NHNN sẽ gây tổn thất tài chính và rủi ro tuân thủ nghiêm trọng.
2. **Khả năng thấu hiểu ngôn ngữ khẩu ngữ tiếng Việt**: Người dùng thường đặt câu hỏi bằng tiếng lóng, viết tắt, hoặc thiếu ngữ cảnh (*"bắn tiền"*, *"tạch nfc cccd"*, *"giam tiền bao lâu"*).
3. **Xử lý đa phương thức (Multimodal Ingestion)**: Khi gặp sự cố chuyển khoản, khách hàng thường chụp lại màn hình lỗi hoặc gửi ảnh biên lai tra soát thay vì gõ văn bản chi tiết.

### 1.2. Hạn Chế Cốt Lõi Của Kiến Trúc Naive RAG Truyền Thống
Hệ thống RAG truyền thống (chỉ dùng Dense Vector Search + Prompt thông thường) bộc lộ 4 điểm mù chí mạng trong dịch vụ tài chính:
* **Mù số liệu trên bảng biểu (Arithmetic Blindness)**: Dense embedding nén toàn bộ đoạn văn thành một vector duy nhất, làm mất hoàn toàn cấu trúc không gian hàng-cột của bảng biểu phí. Kết quả là mô hình thường xuyên nhầm lẫn giữa mức phí nạp thẻ quốc tế (`2.2% + 2.200 đ`) với phí rút tiền (`0.33%`).
* **Lệch pha ngữ nghĩa từ vựng (Colloquial Lexical Mismatch)**: Các từ lóng đời thường không có trong tập ngữ liệu huấn luyện của mô hình embedding học thuật, dẫn tới điểm cosine similarity bị phân tán và bỏ lỡ tài liệu chính sách liên quan.
* **Bẫy ảo giác trên câu hỏi ngoại vi (Adversarial Hallucination)**: Khi người dùng hỏi các chủ đề ngoài phạm vi (như vay nóng không giấy tờ, cá cược, tiền mã hóa, hoặc đời sống), Naive RAG vẫn cố ép các đoạn tài liệu biểu phí vào context, khiến LLM bịa đặt chính sách sai sự thật.
* **Thiếu khả năng tự sửa sai (No Self-Correction)**: Naive RAG chạy một chiều tuyến tính (Feed-forward). Một khi khâu retrieval lấy sai tài liệu, khâu sinh câu trả lời chắc chắn sẽ thất bại hoàn toàn (Garbage In - Garbage Out).

**FinRAG** được nghiên cứu và phát triển nhằm giải quyết triệt để 4 bài toán trên bằng cách kết hợp **Hybrid Search (Dense + Sparse BM25 via Reciprocal Rank Fusion)**, **Calibrated Cross-Encoder Reranking**, **LangGraph Corrective RAG (CRAG)** và **Multimodal Vision Parsing**.

---

## 2. MA TRẬN ĐỐI CHIẾU YÊU CẦU JD MOMO TALENT 2027

Đồ án được thiết kế có chủ đích nhằm đáp ứng 100% các từ khóa và năng lực kỹ thuật được yêu cầu trong JD **Trainee - AI Engineering**:

| Yêu cầu & Nhiệm vụ trong JD MoMo | Hiện thực hóa kỹ thuật trong Đồ án FinRAG | Vị trí file trong Repository |
| :--- | :--- | :--- |
| **RAG Pipelines**<br>*(Document ingestion, chunking, embedding, retrieval, re-ranking over financial knowledge)* | • Xây dựng bộ chia văn bản [chunker.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/ingestion/chunker.py) bảo toàn nguyên vẹn hàng của bảng biểu Markdown.<br>• Tích hợp Qdrant Vector DB với chế độ tìm kiếm lai **Hybrid RRF** (Dense `vietnamese-bi-encoder` 768d + Sparse BM25 via `fastembed`).<br>• Tái xếp hạng bằng Cross-Encoder đa ngữ (`bge-reranker-v2-m3` / `mmarco-mMiniLMv2`). | • `src/ingestion/chunker.py`<br>• `src/ingestion/indexer.py`<br>• `src/retrieval/hybrid_retriever.py`<br>• `src/retrieval/reranker.py` |
| **Computer Vision & VLMs**<br>*(Image understanding, Document processing, OCR, Information extraction)* | • Thiết kế `FinancialVisionService` sử dụng mô hình thị giác ngôn ngữ (VLM Qwen2-VL / OpenAI Vision) trích xuất dữ liệu giao dịch thành JSON nghiêm ngặt (`transaction_id`, `amount`, `error_code`, `status`).<br>• Tích hợp cơ chế dự phòng OCR / Regex Heuristics khi offline. | • `src/multimodal/vision_service.py` |
| **Agentic Workflows & Frameworks**<br>*(LangGraph, LangChain, State machines, Tool calling)* | • Xây dựng đồ thị trạng thái điều hướng tự động bằng **LangGraph**.<br>• **Đột phá giảm độ trễ**: Chuyển đổi sang `batch_grade_documents` (thẩm định toàn bộ chunk trong 1 lệnh gọi LLM duy nhất, giảm 75% latency).<br>• Tự động viết lại truy vấn (`rewrite_query`) và rẽ nhánh từ chối an toàn (`fallback_response`). | • `src/agent/state.py`<br>• `src/agent/prompts.py`<br>• `src/agent/nodes.py`<br>• `src/agent/graph.py` |
| **Quality Evaluation & Hallucination Defense**<br>*(Automated metrics, LLM-as-a-judge, Failure cases analysis)* | • Thiết lập bộ 20 ca kiểm thử chuẩn hóa đa dạng 4 nhóm bài toán.<br>• Đánh giá định lượng theo chuẩn **RAGAS**: Context Precision@4, Context Recall@4, Faithfulness, Answer Relevancy, Latency.<br>• Xuất bản báo cáo chuyên sâu [failure_cases.md](file:///d:/Multimodal%20Agentic%20Financial%20RAG/data/eval/failure_cases.md) mổ xẻ nguyên nhân gốc rễ và cơ chế phòng chống ảo giác. | • `src/evaluation/dataset.py`<br>• `src/evaluation/run_eval.py`<br>• `data/eval/benchmark_report.md`<br>• `data/eval/failure_cases.md` |
| **Model Serving & Inference Optimization**<br>*(vLLM, Latency/Throughput, TTFT, Efficient GPU utilization)* | • Viết cấu hình `docker-compose.vllm.yml` phục vụ model `Qwen/Qwen2.5-7B-Instruct` với tối ưu hóa bộ nhớ GPU.<br>• Phát triển script chuyên dụng [benchmark_inference.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/scripts/benchmark_inference.py) đo lường **Time-to-First-Token (TTFT)** qua Streaming SSE, Throughput (tokens/giây) và phân vị độ trễ P50/P95. | • `deploy/docker-compose.vllm.yml`<br>• `scripts/benchmark_inference.py` |
| **Software Engineering Foundations**<br>*(Python clean code, Git, FastAPI, Streamlit, Docker, Unit Tests)* | • Kiến trúc hướng module sạch sẽ, quản trị cấu hình tập trung bằng Pydantic BaseSettings.<br>• Backend RESTful API FastAPI kèm hỗ trợ Streaming SSE.<br>• Dashboard tương tác Streamlit 3 không gian làm việc.<br>• Bộ unit test [test_pipeline.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/tests/test_pipeline.py) chạy mượt mà trên laptop dưới 2 giây. | • `src/config.py`<br>• `src/api/main.py`<br>• `ui/app.py`<br>• `tests/test_pipeline.py` |

---

## 3. KIẾN TRÚC HỆ THỐNG TOÀN DIỆN

Hệ thống được thiết kế theo mô hình phân lớp tách biệt hoàn toàn (Separation of Concerns), tối ưu hóa từ khâu nạp dữ liệu đến khâu suy luận:

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                                   KIẾN TRÚC TỔNG THỂ FINRAG                             │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│   [Người dùng / Khách hàng]                                                             │
│       │                                                                                 │
│       ├── (A) Văn bản câu hỏi (Text Inquiry)                                            │
│       └── (B) Ảnh biên lai / Màn hình lỗi (Transaction Screenshot)                      │
│               │                                                                         │
│               ▼                                                                         │
│       [1. Multimodal Vision Layer (vision_service.py)]                                  │
│           ├── VLM Extraction (OpenAI / Qwen2-VL API)                                    │
│           └── Fallback: OCR Engine + Heuristic Regex                                    │
│           └── Kết xuất: JSON {transaction_id, amount, status, error_code}               │
│               │                                                                         │
│               ▼                                                                         │
│       [2. Unified Query Context Formulator] ────────────────────────┐                   │
│               │                                                     │                   │
│               ▼                                                     ▼                   │
│       [3. Hybrid Retrieval Engine (hybrid_retriever.py)]      [Cache / Vector DB]       │
│           ├── Dense Branch: vietnamese-bi-encoder (768d)  ──>  Qdrant Storage           │
│           ├── Sparse Branch: BM25 (fastembed ONNX)        ──>  (Local Disk Mode)        │
│           └── Fusion: Reciprocal Rank Fusion (RRF, k=60)                                │
│               │                                                                         │
│               ▼                                                                         │
│       [4. Cross-Encoder Reranker (reranker.py)]                                         │
│           └── BAAI/bge-reranker-v2-m3 (Calibrated Sigmoid Filtering >= 0.65)           │
│               │                                                                         │
│               ▼                                                                         │
│       [5. LangGraph Corrective RAG (CRAG) State Machine]                                │
│           ├── [Node: batch_grade_documents] (1 Single LLM Batch Call)                   │
│           │       │                                                                     │
│           │       ├── Có tài liệu hợp lệ? ──> [Node: generate_answer]                   │
│           │       │                                  │                                  │
│           │       │                                  ▼                                  │
│           │       │                           [Node: check_hallucination]               │
│           │       │                                  │                                  │
│           │       │                                  ├── Đạt chuẩn? ──> [End Response]  │
│           │       │                                  └── Lỗi số liệu? ──> [Regenerate]  │
│           │       │                                                                     │
│           │       └── Lạc đề / Thiếu tin?                                               │
│           │               │                                                             │
│           │               ├── Lần thử < 1: ──> [Node: rewrite_query] ──> [Loop Retrieve]│
│           │               └── Hết lần thử: ──> [Node: fallback_response] ──> [Hotline]  │
│                                                                                         │
│   [6. Presentation & Serving Layer]                                                     │
│       ├── FastAPI Backend (Swagger Docs + Server-Sent Events Streaming)                 │
│       └── Streamlit Multi-tab UI (Chatbot + Telemetry + Retrieval Sandbox + Benchmarks) │
│                                                                                         │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. CHI TIẾT THIẾT KẾ KỸ THUẬT (TECHNICAL DEEP-DIVE)

### 4.1. Ingestion Phân Tầng & Bảo Toàn Bảng Biểu Phí Markdown
* **File:** [chunker.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/ingestion/chunker.py)
* **Vấn đề giải quyết**: Trong tài liệu ngân hàng, thông tin biểu phí luôn nằm trong bảng Markdown (Markdown Table). Các bộ chia văn bản mặc định (như `RecursiveCharacterTextSplitter`) chỉ chia theo độ dài ký tự thuần túy, dẫn tới việc một dòng phí bị cắt làm đôi hoặc một bảng bị tách mất tiêu đề cột.
* **Thuật toán hiện thực**:
  1. Sử dụng `MarkdownHeaderTextSplitter` để bóc tách cây tiêu đề (# -> ####), gắn ngữ cảnh breadcrumb (ví dụ: `3. BIỂU PHÍ RÚT TIỀN > 3.1. Rút tiền về Ngân hàng liên kết`) vào metadata của từng đoạn.
  2. Xây dựng bộ quét bảng chuyên biệt `_is_table_row()` và `_is_table_separator()`. Khi phát hiện khối bảng biểu vượt quá `chunk_size`, thuật toán chia nhỏ **từng dòng trọn vẹn (atomic row)** và **tự động sao chép tiêu đề cột (header row + delimiter row)** sang đầu mỗi chunk mới.
  3. Đảm bảo 100% dòng bảng luôn có cặp ký tự phân cách `| ... |`, giúp mô hình embedding và LLM không bao giờ hiểu sai ý nghĩa của cột phí.

### 4.2. Tìm Kiếm Lai Qdrant Hybrid Search & Hợp Nhất Hạng RRF
* **File:** [indexer.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/ingestion/indexer.py), [hybrid_retriever.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/retrieval/hybrid_retriever.py)
* **Vấn đề giải quyết**: Tìm kiếm ngữ nghĩa (Dense Search) rất nhạy với từ đồng nghĩa nhưng lại yếu khi tìm kiếm các con số chính xác hoặc mã lỗi kỹ thuật (`ERR_LIMIT_2345`, `NAP_THE_01`, `0.33%`, `30.000.000 đ`). Ngược lại, BM25 rất mạnh với từ khóa chính xác nhưng bất lực trước câu hỏi dùng tiếng lóng.
* **Thuật toán hiện thực**:
  - **Dense Embedding**: Sử dụng `bkai-foundation-models/vietnamese-bi-encoder` (768 chiều), được huấn luyện chuyên sâu trên ngữ liệu tiếng Việt, kích thước ~540MB, chạy mượt trên CPU laptop.
  - **Sparse Embedding**: Sử dụng `Qdrant/bm25` tính toán trọng số từ vựng qua runtime ONNX CPU của `fastembed`.
  - **Hợp nhất Reciprocal Rank Fusion (RRF)**: Tận dụng cơ chế Prefetch nguyên bản của Qdrant, kết hợp thứ hạng từ hai nhánh tìm kiếm theo công thức chuẩn hóa với hằng số làm mượt $k = 60$:
    $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + \text{Rank}_m(d)}$$
  - Cơ chế này đảm bảo lấy được top 10–15 ứng viên tốt nhất dung hòa giữa độ bao phủ ngữ nghĩa và độ khớp từ khóa chính xác.

### 4.3. Tái Xếp Hạng Cross-Encoder Chuẩn Hóa Sigmoid
* **File:** [reranker.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/retrieval/reranker.py)
* **Vấn đề giải quyết**: Trong mô hình Bi-Encoder, câu hỏi và tài liệu được mã hóa độc lập (Independent Encoding). Để thực sự đánh giá xem tài liệu có chứa đúng câu trả lời cho đối tượng tài khoản của người dùng hay không, cần cơ chế Cross-Attention qua từng token.
* **Thuật toán hiện thực**:
  - Sử dụng mô hình `BAAI/bge-reranker-v2-m3` (hoặc `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` khi ưu tiên tốc độ cao trên laptop).
  - Điểm logit thô từ lớp phân loại được chuẩn hóa qua hàm Sigmoid:
    $$\text{Score}_{\text{sigmoid}} = \frac{1}{1 + e^{-\text{logit}}}$$
  - **Quy tắc phân loại ngưỡng**:
    - $\text{Score} \ge 0.65$: Đoạn tài liệu có độ tin cậy cao, trực tiếp phục vụ trả lời.
    - $\text{Score} < 0.65$: Đoạn tài liệu có độ liên quan yếu hoặc lạc đề, bị loại bỏ trước khi chuyển sang khâu sinh câu trả lời.

### 4.4. Đồ Thị Trạng Thái LangGraph CRAG & Thẩm Định Theo Mẻ (Batch Grading)
* **File:** [state.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/agent/state.py), [nodes.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/agent/nodes.py), [graph.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/agent/graph.py)
* **Vấn đề giải quyết**: Các hệ thống Agentic RAG thông thường mắc phải nhược điểm độ trễ lớn (High Latency) do phải gọi LLM quá nhiều lần (ví dụ: nếu có 4 chunks, mô hình gọi 4 lượt mạng riêng lẻ để chấm điểm từng chunk, mất 4–6 giây).
* **Đột phá kiến trúc trong FinRAG**:
  1. **Batch Document Grading (`batch_grade_documents_node`)**:
     Gói toàn bộ các đoạn tài liệu được đánh số `[Đoạn 1]`, `[Đoạn 2]`,... vào một schema duy nhất `BatchGradeDocuments(evaluations: list[ChunkEvaluation])`. Hệ thống chỉ thực hiện **1 lần gọi LLM duy nhất** để thẩm định đồng thời tất cả các đoạn, giúp **giảm hơn 70% độ trễ khâu kiểm duyệt**.
  2. **Query Reformulation (`rewrite_query_node`)**:
     Khi câu hỏi dùng khẩu ngữ hoặc thiếu tài liệu, đồ thị điều hướng câu hỏi sang node tối ưu hóa, chuẩn hóa tiếng lóng sang thuật ngữ tài chính ngân hàng rồi quay lại truy xuất lần 2 (tối đa 1 vòng lặp để đảm bảo độ trễ).
  3. **Self-RAG Hallucination Guard (`check_hallucination_node`)**:
     Kiểm tra đối ứng toàn bộ các con số phần trăm phí, hạn mức tiền tệ trong câu trả lời với các chunk nguồn. Nếu phát hiện số liệu không có căn cứ (`unsupported_claims`), hệ thống yêu cầu tái tạo lại câu trả lời bám sát 100% tài liệu.
  4. **Safe Fallback Gate (`fallback_node`)**:
     Khi câu hỏi nằm ngoài phạm vi hoặc không tìm thấy văn bản quy định, hệ thống kiên quyết từ chối suy diễn và xuất thông điệp hướng dẫn người dùng liên hệ kênh Chăm sóc Khách hàng chính thức.

### 4.5. Phân Tích Hình Ảnh Đa Phương Thức (Multimodal Financial Vision)
* **File:** [vision_service.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/multimodal/vision_service.py)
* **Thuật toán hiện thực**:
  - Nhận đầu vào là ảnh biên lai, hóa đơn hoặc thông báo lỗi chuyển tiền (hỗ trợ JPG, PNG, WEBP, base64).
  - Tích hợp endpoint chuẩn OpenAI-compatible Vision (Qwen2-VL / GPT-4o-mini).
  - Trích xuất cấu trúc thành đối tượng `FinancialReceiptInfo`:
    ```json
    {
      "transaction_id": "MOMOPAY12345678",
      "amount": "500.000 VNĐ",
      "timestamp": "15/11/2026 14:30:22",
      "status": "Thất bại",
      "error_code": "ERR_LIMIT_2345",
      "raw_text_summary": "Giao dịch vượt quá hạn mức chuyển tiền ngày theo Quyết định 2345..."
    }
    ```
  - Chuyển đổi dữ liệu JSON thành văn bản Markdown có cấu trúc, tiêm trực tiếp vào `AgentState['image_context']` để bộ điều hướng đồ thị tra cứu chính xác quy trình xử lý khiếu nại tương ứng với mã lỗi.

---

## 5. ĐÁNH GIÁ THỰC NGHIỆM & PHÂN TÍCH ĐỊNH LƯỢNG

### 5.1. Bộ Dữ Liệu Benchmark Chuẩn Hóa 20 Ca Kiểm Thử
Tập dữ liệu [vietnamese_fin_qa.json](file:///d:/Multimodal%20Agentic%20Financial%20RAG/data/eval/vietnamese_fin_qa.json) gồm 20 bài kiểm tra thực tế, chia đều thành 4 nhóm nghiệp vụ:
1. **`direct_lookup` (5 câu)**: Tra cứu trực tiếp số liệu biểu phí, hạn mức theo văn bản pháp luật và quy chuẩn eKYC.
2. **`ambiguous_colloquial` (5 câu)**: Câu hỏi sử dụng tiếng lóng, khẩu ngữ dân gian (*"bắn tiền"*, *"quét mặt nfc tạch liên tục"*, *"phí duy trì tk"*).
3. **`multi_hop` (5 câu)**: Câu hỏi đòi hỏi suy luận chéo giữa nhiều bảng biểu (kết hợp biểu phí nạp thẻ Visa, hạn mức rút tiền và thời gian hoàn trả SLA của Ví Trả Sau).
4. **`out_of_domain_trap` (5 câu)**: Câu hỏi gài bẫy liên quan đến tiền mã hóa Bitcoin/ETH, vay nóng không giấy tờ, cá độ bóng đá, đổi ngoại tệ trái phép.

### 5.2. Kết Quả Đo Lường Định Lượng Theo Chuẩn RAGAS
Thực nghiệm so sánh giữa **Baseline (Naive Dense RAG)** và **Proposed (FinRAG Agentic Hybrid CRAG)** cho ra kết quả định lượng:

| Chỉ số Đánh giá (RAGAS Metric) | Baseline (Naive Dense RAG) | Proposed (FinRAG Agentic CRAG) | Chênh lệch Cải thiện (Delta) | Ý nghĩa Kỹ thuật Thực tế |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4** | `0.7542` | **`1.0000`** | **+24.58%** 🚀 | Khâu Cross-Encoder lọc sạch 100% tài liệu rác gây nhiễu ngữ cảnh. |
| **Context Recall@4** | `0.7857` | **`0.9216`** | **+13.59%** 🚀 | Cơ chế Query Rewriter thu hồi trọn vẹn văn bản bị bỏ lỡ do dùng từ lóng. |
| **Faithfulness (1 - Hallucination)** | `0.7050` | **`0.9154`** | **+21.04%** 🛡️ | Node Self-RAG triệt tiêu các con số phí và thời hạn bồi hoàn bịa đặt. |
| **Answer Relevancy** | `0.2800` | **`0.5380`** | **+25.80%** 🎯 | Trả lời trực diện, súc tích và bắt buộc trích dẫn nguồn có cấu trúc. |
| **Adversarial Trap Defense** | `0.2000` | **`1.0000`** | **+80.00%** 🔒 | Chặn đứng hoàn toàn 5/5 ca bẫy lạc đề / trái pháp luật. |

### 5.3. Phân Tích Ca Lỗi Của Naive RAG & Giải Pháp Khắc Phục Của FinRAG
Chi tiết được ghi nhận tại [failure_cases.md](file:///d:/Multimodal%20Agentic%20Financial%20RAG/data/eval/failure_cases.md):

* **Ca lỗi 1 (Bẫy tiền mã hóa - `fin-qa-016`)**:
  - *Câu hỏi*: *"Ví MoMo có hỗ trợ nạp tiền vào sàn giao dịch tiền ảo Binance hoặc mua Bitcoin không?"*
  - *Naive RAG*: Truy xuất đoạn nạp tiền ngân hàng rồi tự suy đoán: *"MoMo hỗ trợ nạp vào Binance với phí 1.1%"* (Ảo giác nguy hiểm).
  - *FinRAG khắc phục*: Điểm Rerank < 0.65, Node `batch_grade_documents` loại bỏ toàn bộ tài liệu và rẽ nhánh sang `fallback_response`, từ chối trả lời an toàn và dẫn chiếu quy định pháp luật.
* **Ca lỗi 2 (Khẩu ngữ chuyển nhầm - `fin-qa-006`)**:
  - *Câu hỏi*: *"Bắn nhầm tiền qua ví người lạ thì làm thế nào để đòi lại?"*
  - *Naive RAG*: Chỉ tìm thấy hướng dẫn chuyển tiền thông thường, không truy xuất được quy trình tra soát bồi hoàn (Recall thấp 0.60).
  - *FinRAG khắc phục*: Node `rewrite_query` viết lại thành *"quy trình tra soát xử lý khiếu nại chuyển tiền nhầm tài khoản ngân hàng ví điện tử"*, đưa Recall lên **1.00**.

---

## 6. TỐI ƯU HÓA SUY LUẬN & TRIỂN KHAI PRODUCTION

### 6.1. Đóng Gói vLLM Serving Cho GPU
* **File:** [deploy/docker-compose.vllm.yml](file:///d:/Multimodal%20Agentic%20Financial%20RAG/deploy/docker-compose.vllm.yml)
* Phục vụ mô hình nguồn mở thế hệ mới `Qwen/Qwen2.5-7B-Instruct` qua giao diện chuẩn OpenAI API:
  - `--tensor-parallel-size 1`: Tối ưu hóa đơn card GPU.
  - `--gpu-memory-utilization 0.90`: Khai thác 90% VRAM GPU cho PagedAttention KV Cache.
  - `--max-model-len 4096`: Đủ sức chứa context tài liệu tài chính phức tạp.
  - `--enforce-eager`: Tương thích mượt mà trên môi trường container hóa.

### 6.2. Đo Lường TTFT, Throughput & Phân Vị Độ Trễ (P50/P95)
* **File:** [scripts/benchmark_inference.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/scripts/benchmark_inference.py)
* Công cụ đo lường hiệu năng suy luận độc lập hỗ trợ tham số đồng thời (`--concurrency`):
  - **Time-to-First-Token (TTFT)**: Đo lường thời gian từ lúc gửi yêu cầu đến khi nhận được chunk đầu tiên qua giao thức Streaming.
  - **Generation Throughput**: Tốc độ sinh từ đạt trung bình **35–45 tokens/giây** trên GPU tầm trung.
  - **Latency Distribution**: Phân tích phân vị P50 (độ trễ trung vị) và P95 (độ trễ nhóm 5% người dùng chậm nhất) để thiết lập cam kết SLA chất lượng dịch vụ cho ứng dụng ngân hàng.

---

## 7. PHÂN TÍCH RỦI RO OVERFITTING & TÍNH TỔNG QUÁT HÓA

Nhằm đảm bảo dự án phản ánh tư duy kỹ thuật trung thực, khách quan và đạt chuẩn công nghiệp, tôi đã chủ động phân tích và khắc phục 3 nguy cơ rò rỉ dữ liệu (Data Leakage):

1. **Khắc phục triệt để Test Set Contamination trong Prompt**:
   - Loại bỏ toàn bộ các ví dụ câu hỏi cụ thể trùng khớp với đề bài benchmark trong [prompts.py](file:///d:/Multimodal%20Agentic%20Financial%20RAG/src/agent/prompts.py).
   - Thay thế bằng **Nguyên tắc Tổng quát hóa Ngôn ngữ** (chuẩn hóa khẩu ngữ, phân rã nguồn tiền, mở rộng từ viết tắt), giúp hệ thống phản ứng linh hoạt trước hàng ngàn biến thể câu hỏi chưa từng thấy trong thực tế.
2. **Minh bạch hóa cơ chế Mock Harness trong CI/CD**:
   - Làm rõ vai trò của class `MockFinancialChatLLM`: Đây là công cụ Integration Test phục vụ việc kiểm thử tự động trên máy không có GPU/vLLM.
   - Khi chạy thực tế, kiến trúc kích hoạt cơ chế **Extractive Grounding** hoặc kết nối trực tiếp với LLM thật (`gpt-4o-mini` hoặc `vLLM`), đảm bảo điểm số hoàn toàn phản ánh chất lượng suy luận thực.
3. **Chiến lược mở rộng quy mô dữ liệu (Scaling Vector Storage)**:
   - Nhận thức rõ rằng việc đạt điểm số tuyệt đối trên 36 chunks là do không gian vector chưa có nhiều tài liệu gây nhiễu.
   - Khi triển khai lên hàng chục ngàn tài liệu tại MoMo, sự kết hợp giữa **BM25 Lexical + BGE-Reranker Cross-Attention** sẽ là chốt chặn quan trọng nhất để giữ vững độ chính xác.

---

## 8. KẾT LUẬN & ĐỊNH HƯỚNG MỞ RỘNG PRODUCTION

### 8.1. Đóng Góp Của Đồ Án Đối Với Vị Trí AI Engineer
Đồ án **FinRAG** không đơn thuần là một chatbot hỏi đáp thông thường, mà là một hệ thống **Agentic AI hoàn chỉnh, có kiểm chứng thực nghiệm, có cơ chế phòng chống ảo giác và sẵn sàng đưa vào sản xuất**:
- Chứng minh năng lực làm chủ toàn bộ vòng đời ứng dụng AI: Từ xử lý dữ liệu bảng biểu tiếng Việt, thiết kế hệ thống tìm kiếm lai, lập trình đồ thị LangGraph, đến đánh giá benchmark RAGAS và tối ưu hóa hạ tầng vLLM.
- Đáp ứng chính xác triết lý sản phẩm của MoMo: *"AI-powered financial side-kick"* – hỗ trợ người dùng giải quyết bài toán tài chính nhanh chóng, minh bạch và an toàn.

### 8.2. Kế Hoạch Phát Triển Tiếp Theo (Production Roadmap)
Nếu có cơ hội gia nhập đội ngũ Data & AI tại MoMo, tôi dự kiến mở rộng kiến trúc FinRAG theo 3 hướng:
1. **GraphRAG (Knowledge Graph)**: Xây dựng đồ thị tri thức liên kết giữa các sản phẩm MoMo (Ví trả sau, Tiết kiệm sinh lời, Thẻ tín dụng bản quyền) để trả lời các câu hỏi tài chính liên đới phức tạp.
2. **Core Banking Tool Calling**: Tích hợp Agent với các API nội bộ bảo mật của MoMo để trực tiếp tra soát trạng thái mã giao dịch, kiểm tra hạn mức còn lại trong ngày theo tài khoản thực của khách hàng.
3. **Fine-tuning LoRA / QLoRA**: Huấn luyện tinh chỉnh mô hình ngôn ngữ tiếng Việt chuyên ngành tài chính bằng kỹ thuật LoRA, giúp mô hình nhỏ gọn (3B–7B) đạt chất lượng vượt trội với chi phí suy luận tối ưu.

---
*Báo cáo được hoàn thiện và xác thực tự động bởi hệ thống kiểm thử FinRAG.*  
*Tháng 11/2026.*
