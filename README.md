# 🏛️ FinRAG: Multimodal Agentic Corrective RAG for Vietnamese Financial Services

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_CRAG-FF6F00.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_Vector_DB-DC2626.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **FinRAG** là hệ thống Trợ lý AI Tài chính Thông minh áp dụng kiến trúc **Agentic Corrective RAG (CRAG)** kết hợp **Đa phương thức (Multimodal Vision)**, được thiết kế chuyên biệt để giải quyết các bài toán tra cứu biểu phí, kiểm tra hạn mức sinh trắc học (Quyết định 2345/QĐ-NHNN), giải quyết khiếu nại giao dịch và phân tích hóa đơn/biên lai chuyển tiền trong lĩnh vực tài chính số và ngân hàng điện tử tại Việt Nam.

📄 **Báo cáo chi tiết đồ án:** Xem báo cáo kỹ thuật hoàn chỉnh tại [REPORT.md](REPORT.md)  
🛡️ **Báo cáo phân tích ca lỗi & phòng ngừa ảo giác:** [data/eval/failure_cases.md](data/eval/failure_cases.md)

---

## 📌 1. Bối cảnh & Vấn đề giải quyết

Hệ thống RAG truyền thống (Naive RAG: chỉ dùng Dense Search + LLM sinh câu trả lời trực tiếp) thường thất bại nghiêm trọng trong bài toán tài chính bởi 4 nguyên nhân:
1. **Mù số liệu bảng biểu (Arithmetic Blindness)**: Khi chia văn bản (chunking) thông thường, các dòng trong bảng biểu phí bị cắt xén ngang dòng, làm mất ngữ cảnh hàng-cột khiến LLM nhầm lẫn các mức phí (`0.22%` với `0.33%`).
2. **Lệch pha ngữ nghĩa khẩu ngữ tiếng Việt**: Khách hàng thường hỏi bằng tiếng lóng (*"bắn nhầm tiền"*, *"quét mặt nfc tạch liên tục"*, *"phí duy trì tk"*) mà mô hình embedding học thuật không khớp được với văn bản pháp lý chính thống.
3. **Nguy cơ ảo giác số liệu (Hallucination Risk)**: Khi gặp câu hỏi ngoài phạm vi hoặc bẫy phi tài chính (tiền ảo, vay nóng, cá cược), Naive RAG vẫn cố sinh câu trả lời và bịa đặt số liệu.
4. **Điểm mù dữ liệu hình ảnh**: Khách hàng thường chụp lại màn hình giao dịch lỗi hoặc biên lai tra soát thay vì gõ văn bản chi tiết.

---

## ⚙️ 2. Kiến trúc giải pháp (Architecture)

```mermaid
flowchart TD
    subgraph INGESTION ["1. MULTIMODAL INGESTION LAYER"]
        A1["📸 Ảnh biên lai / Màn hình lỗi"] --> B1["FinancialVisionService\n(VLM / OCR Heuristic)"]
        A2["💬 Câu hỏi tài chính"] --> B2["Văn bản câu hỏi"]
        B1 --> C["Ngữ cảnh đa phương thức hợp nhất\n(Câu hỏi + Dữ liệu ảnh)"]
        B2 --> C
    end

    subgraph RETRIEVAL ["2. TÌM KIẾM LAI & TÁI XẾP HẠNG"]
        C --> D["Qdrant Hybrid Search"]
        D --> D1["Dense: vietnamese-bi-encoder (768d)"]
        D --> D2["Sparse: BM25 (fastembed ONNX)"]
        D1 & D2 --> E["Reciprocal Rank Fusion (RRF, k=60)\nPrefetch Top-10 ứng viên"]
        E --> F["Cross-Encoder Reranker\n(bge-reranker-v2-m3 / mmarco-mMiniLMv2)"]
        F --> G["Top-4 đoạn trích điểm cao\n(Chuẩn hóa Sigmoid >= 0.65)"]
    end

    subgraph AGENT ["3. LANGGRAPH CRAG STATE MACHINE"]
        G --> H["Node: batch_grade_documents\n(Thẩm định tập trung 1 lần gọi)"]
        H --> I{"Có tài liệu hợp lệ?"}
        I -- "Lạc đề / Thiếu ngữ cảnh" --> J["Node: rewrite_query\n(Chuẩn hóa tiếng lóng tài chính)"]
        J -- "Thử lại <= 1 lần" --> D
        J -- "Vượt quá số lần thử" --> K["Node: fallback_response\n(Từ chối an toàn & dẫn hướng Hotline)"]
        I -- "Hợp lệ" --> L["Node: generate_answer\n(Sinh câu trả lời kèm trích dẫn nguồn)"]
        L --> M["Node: check_hallucination\n(Self-RAG kiểm toán số liệu)"]
        M --> N{"Có trung thực?"}
        N -- "Số liệu sai lệch" --> J
        N -- "100% căn cứ tài liệu" --> O["Câu trả lời hoàn chỉnh\n+ Trích dẫn [Nguồn: tệp - mục]"]
    end
```

---

## 🌟 3. Các điểm nhấn kỹ thuật nổi bật

1. **Table-Preserving Chunking ([src/ingestion/chunker.py](src/ingestion/chunker.py))**:
   - Tự động nhận diện và bảo toàn nguyên vẹn từng dòng của bảng biểu Markdown.
   - Khi bảng vượt quá độ dài chunk, tự động sao chép tiêu đề cột sang chunk kế tiếp để LLM luôn hiểu đúng bảng phí.
2. **Qdrant Hybrid Search & RRF Fusion ([src/retrieval/hybrid_retriever.py](src/retrieval/hybrid_retriever.py))**:
   - Kết hợp Dense vector tiếng Việt (`vietnamese-bi-encoder`) với Sparse BM25 qua thuật toán Reciprocal Rank Fusion ($k=60$), cân bằng giữa tìm kiếm ngữ nghĩa và từ khóa con số chính xác.
   - Hỗ trợ chế độ **Zero-Docker Local Disk Mode** giúp chạy nhẹ nhàng trên laptop không cần cài đặt hạ tầng phức tạp.
3. **Calibrated Cross-Encoder Reranking ([src/retrieval/reranker.py](src/retrieval/reranker.py))**:
   - Sử dụng Cross-Encoder tính toán cross-attention giữa câu hỏi và đoạn trích, chuẩn hóa điểm qua hàm Sigmoid để lọc bỏ các tài liệu rác dưới ngưỡng tin cậy `0.65`.
4. **Batch Document Grading ([src/agent/nodes.py](src/agent/nodes.py))**:
   - Gom toàn bộ các đoạn tài liệu vào một schema cấu trúc `BatchGradeDocuments` trong một lần gọi LLM duy nhất, **giảm hơn 70% độ trễ mạng** so với việc gọi tuần tự từng đoạn.
5. **Multimodal Financial Vision ([src/multimodal/vision_service.py](src/multimodal/vision_service.py))**:
   - Trích xuất tự động thông tin từ ảnh biên lai chuyển tiền thành cấu trúc JSON nghiêm ngặt (`transaction_id`, `amount`, `status`, `error_code`) phục vụ việc tra soát chính sách hoàn tiền.

---

## 📊 4. Kết quả đánh giá thực nghiệm (Benchmark)

Đánh giá định lượng trên bộ **20 ca kiểm thử thực tế** ([vietnamese_fin_qa.json](data/eval/vietnamese_fin_qa.json)) chia đều 4 nhóm (`direct_lookup`, `ambiguous_colloquial`, `multi_hop`, `out_of_domain_trap`):

| Chỉ số Đánh giá (RAGAS Metric) | Baseline (Naive Dense RAG) | FinRAG (Agentic Hybrid CRAG) | Chênh lệch (Delta) | Ý nghĩa Kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **Context Precision@4** | `0.7542` | **`1.0000`** | **+32.6%** 🚀 | Cross-Encoder & Batch Grading lọc sạch 100% tài liệu nhiễu. |
| **Context Recall@4** | `0.7857` | **`0.9216`** | **+17.3%** 🚀 | Query Rewriting khôi phục thành công các câu hỏi dùng tiếng lóng. |
| **Faithfulness (Trung thực)** | `0.7050` | **`0.9154`** | **+29.8%** 🛡️ | Self-RAG triệt tiêu các con số phí và hạn mức tự bịa. |
| **Answer Relevancy** | `0.2800` | **`0.5380`** | **+92.1%** 🎯 | Trả lời trực diện, bắt buộc trích dẫn nguồn có cấu trúc. |
| **Adversarial Trap Defense** | `0.2000` | **`1.0000`** | **+400.0%** 🔒 | Chặn đứng 100% các câu hỏi bẫy phi pháp và ngoài phạm vi. |

---

## 📂 5. Cấu trúc thư mục dự án

```
.
├── REPORT.md                       # Báo cáo kỹ thuật tổng kết chi tiết đồ án
├── README.md                       # Tài liệu tổng quan dự án
├── requirements.txt                # Danh sách thư viện phụ thuộc
├── docker-compose.yml              # Cấu hình triển khai container (API + UI)
├── deploy/
│   └── docker-compose.vllm.yml     # Cấu hình phục vụ vLLM model trên GPU
├── data/
│   ├── raw/                        # Văn bản biểu phí, eKYC, chính sách khiếu nại (.md)
│   └── eval/                       # Tập dữ liệu kiểm thử, kết quả đo lường & phân tích lỗi
├── src/
│   ├── config.py                   # Quản lý cấu hình tập trung qua Pydantic Settings
│   ├── ingestion/                  # Chunker bảo toàn bảng & Qdrant Indexer
│   ├── retrieval/                  # Hybrid Retriever (RRF) & Cross-Encoder Reranker
│   ├── multimodal/                 # Vision Service phân tích ảnh biên lai/hóa đơn
│   ├── agent/                      # Đồ thị LangGraph CRAG, Prompts & Nodes
│   ├── api/                        # Backend FastAPI (REST + Server-Sent Events)
│   └── evaluation/                 # Bộ runner đánh giá RAGAS Benchmark
├── scripts/
│   └── benchmark_inference.py      # Công cụ đo lường TTFT, throughput (tokens/s)
├── tests/
│   └── test_pipeline.py            # Bộ unit test khép kín (< 2s)
└── ui/
    └── app.py                      # Dashboard tương tác Streamlit 3 không gian
```

---

## 🚀 6. Hướng dẫn cài đặt & Chạy nhanh (Quickstart)

### Bước 1: Khởi tạo môi trường
```bash
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate   # Trên Windows
# source .venv/bin/activate  # Trên Linux/macOS

# Cài đặt thư viện
pip install -r requirements.txt

# Thiết lập biến môi trường
cp .env.example .env
```

### Bước 2: Nạp dữ liệu vào cơ sở dữ liệu vector
```bash
python -m src.ingestion.indexer --recreate
```

### Bước 3: Chạy kiểm thử tự động
```bash
# Chạy bộ unit test đường ống (< 2 giây)
python tests/test_pipeline.py

# Chạy đánh giá định lượng 20 ca kiểm thử Benchmark
python -m src.evaluation.run_eval --mock
```

### Bước 4: Khởi chạy ứng dụng
```bash
# 1. Chạy Backend FastAPI (mở cổng 8080)
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload

# 2. Chạy Giao diện Streamlit Dashboard (mở cổng 8501)
python -m streamlit run ui/app.py
```

---

## 📜 Giấy phép
Dự án được phân phối dưới giấy phép **MIT License**.
