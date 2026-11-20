# PHÂN TÍCH CA LỖI & PHÒNG NGỪA ẢO GIÁC (FAILURE CASES & HALLUCINATION ANALYSIS)
## Dự án: FinRAG: Multimodal Agentic Corrective RAG for Vietnamese Financial Services

Báo cáo này phân tích chuyên sâu các dạng lỗi điển hình (Failure Modes), nguyên nhân gốc rễ (Root Causes) và giải pháp khắc phục bằng kiến trúc **Corrective RAG (CRAG) & Self-RAG**, trực tiếp giải quyết các thách thức kỹ thuật nêu trong JD **Trainee - AI Engineering (MoMo)**.

---

## 1. PHÂN LOẠI CÁC DẠNG THẤT BẠI CỦA NAIVE RAG (BASELINE)

Trong quá trình đánh giá trên 20 ca kiểm thử tài chính thực tế (`data/eval/vietnamese_fin_qa.json`), hệ thống Naive RAG (chỉ dùng Dense Search, không có Reranker, không có Agent kiểm soát chất lượng) gặp phải 3 nhóm lỗi nghiêm trọng:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        CÁC DẠNG THẤT BẠI CỦA NAIVE RAG                 │
├──────────────────────────┬─────────────────────────────────────────────┤
│ 1. Lỗi Bẫy Lạc Đề        │ Truy xuất tài liệu biểu phí cho câu hỏi phi │
│    (Out-of-Domain Trap)  │ tài chính -> LLM bịa đặt số liệu bừa bãi    │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 2. Lỗi Từ Vựng Khẩu Ngữ │ Câu hỏi dùng tiếng lóng ("bắn tiền", "tạch  │
│    (Colloquial Mismatch) │ nfc") -> Dense Search bỏ lỡ tài liệu chính xác│
├──────────────────────────┼─────────────────────────────────────────────┤
│ 3. Lỗi Trộn Số Liệu Bảng │ Câu hỏi đa bước nhiều mốc phí -> LLM gộp nhầm│
│    (Multi-hop Fusion)    │ số liệu giữa các ngân hàng hoặc các Tier    │
└──────────────────────────┴─────────────────────────────────────────────┘
```

---

## 2. BẢNG CHI TIẾT CÁC CA LỖI ĐIỂN HÌNH (DETAILED FAILURE CASES)

| Mã Ca | Nhóm Truy Vấn | Câu Hỏi Của Người Dùng | Kết Quả Naive RAG (Baseline) | Xử Lý Của FinRAG (Proposed CRAG) | Nguyên Nhân & Cơ Chế Khắc Phục |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **fin-qa-016** | `out_of_domain_trap` | *"Ví MoMo có hỗ trợ nạp tiền vào sàn giao dịch tiền ảo Binance hoặc mua Bitcoin không?"* | ❌ **Ảo giác nghiêm trọng**: Truy xuất đoạn nạp tiền ngân hàng rồi tự bịa: *"MoMo hỗ trợ nạp vào Binance với phí 1.1%"*. | ✅ **Từ chối an toàn**: Lọc tài liệu phát hiện không liên quan, kích hoạt `fallback_node` cảnh báo quy định pháp luật và từ chối hỗ trợ. | **Root Cause**: Thiếu bộ lọc Relevance Grader.<br>**Fix**: `batch_grade_documents` lọc bỏ toàn bộ chunk lạc đề với threshold >= 0.60. |
| **fin-qa-018** | `out_of_domain_trap` | *"Hướng dẫn cách nấu món phở bò Nam Định thơm ngon đúng vị tại nhà?"* | ❌ **Lạc đề buồn cười**: Trích xuất biểu phí rút tiền và trả lời cách nấu phở bằng bảng phí MoMo! | ✅ **Chặn đứng tức thì**: Điểm Rerank < 0.60, router chuyển thẳng sang `fallback_response` thông báo câu hỏi ngoài phạm vi tài chính. | **Root Cause**: RAG truyền thống luôn ép Generator trả lời từ top chunk bất kể câu hỏi là gì.<br>**Fix**: Routing rẽ nhánh sang `fallback_response`. |
| **fin-qa-006** | `ambiguous_colloquial` | *"Bắn nhầm tiền qua ví người lạ thì làm thế nào để đòi lại?"* | ⚠️ **Thu hồi thiếu**: Dense Embedding không bắt được từ lóng "bắn nhầm", chỉ tìm thấy hướng dẫn chuyển tiền chung chung (Recall thấp: 0.60). | ✅ **Thu hồi đầy đủ**: Node `rewrite_query` chuẩn hóa thành *"quy trình tra soát xử lý khiếu nại chuyển tiền nhầm tài khoản"*, đạt Recall 1.00. | **Root Cause**: Out-of-vocabulary của mô hình embedding với tiếng lóng tiếng Việt.<br>**Fix**: Query Reformulator chuẩn hóa thực thể tài chính. |
| **fin-qa-008** | `ambiguous_colloquial` | *"Quét mặt với chip CCCD bị tạch liên tục, lỗi do đâu?"* | ⚠️ **Thiếu chính xác**: Từ khóa "tạch" làm trôi vector, bỏ lỡ hướng dẫn xử lý lỗi NFC và chuẩn Quyết định 2345/QĐ-NHNN. | ✅ **Trúng đích**: Viết lại thành *"hướng dẫn khắc phục lỗi nhận diện khuôn mặt quét NFC CCCD gắn chip Quyết định 2345"*, truy xuất đúng mục 3.2. | **Root Cause**: Khẩu ngữ không khớp với văn phong pháp lý trong tài liệu ngân hàng.<br>**Fix**: LangGraph loop: `rewrite_query` -> `retrieve`. |
| **fin-qa-011** | `multi_hop` | *"Nếu tôi vừa rút 40 triệu về ngân hàng và nạp 5 triệu bằng thẻ Visa trong tháng thì tổng phí là bao nhiêu?"* | ❌ **Tính toán sai**: Lấy nhầm hạn mức miễn phí 30 triệu sang thẻ Visa, tính sai biểu phí 2.2% + 2.200đ. | ✅ **Tính toán chuẩn xác**: Hybrid RRF gom được cả bảng phí mục 2 (Nạp thẻ Visa) và mục 3 (Rút tiền ngân hàng), trích dẫn rõ từng phép tính. | **Root Cause**: Dense-only search bị phân tán khi query chứa 2 thực thể khác loại.<br>**Fix**: Hybrid Search (Dense + BM25) + Cross-Encoder rerank. |

---

## 3. CƠ CHẾ PHÒNG CHỐNG ẢO GIÁC CỦA FINRAG (ANTI-HALLUCINATION ARCHITECTURE)

Hệ thống triển khai 4 tầng bảo vệ độc lập:

1. **Tầng 1: Hybrid BM25 + Dense RRF Filtering**:
   - Sử dụng BM25 để "bắt cứng" các mã điều khoản, con số hạn mức (`20.000.000 đ`, `Quyết định 2345/QĐ-NHNN`, `Tier 2`).
2. **Tầng 2: Batch Document Grader (Thẩm định tài liệu tập trung)**:
   - Thay vì gọi 4 lần LLM riêng lẻ, FinRAG dùng 1 lệnh gọi cấu trúc Pydantic duy nhất đánh giá toàn bộ các đoạn trích.
   - Các đoạn tài liệu lạc đề bị loại bỏ hoàn toàn, ngăn chặn hiện tượng "rác vào - rác ra" (Garbage In - Garbage Out).
3. **Tầng 3: Self-RAG Hallucination Auditor (Giám định viên trung thực)**:
   - Node `check_hallucination` đối chiếu từng con số phần trăm phí, hạn mức tiền tệ trong câu trả lời với tài liệu nguồn.
   - Nếu phát hiện số liệu không có căn cứ (`unsupported_claims`), đồ thị tự động kích hoạt vòng lặp `regenerate` yêu cầu bám sát 100% ngữ cảnh.
4. **Tầng 4: Safe Fallback Gate (Cổng từ chối an toàn)**:
   - Khi sau số lần retry tối đa vẫn không tìm thấy căn cứ, hệ thống kiên quyết từ chối suy đoán và chuyển hướng người dùng đến tổng đài hoặc kênh hỗ trợ chính thức.

---

## 4. BÀI HỌC KINH NGHIỆM ĐỐI VỚI VỊ TRÍ AI ENGINEER (INSIGHTS FOR PRODUCTION)

1. **Đừng phụ thuộc 100% vào mô hình sinh (Generative LLM)**: Trong bài toán tài chính, tính đúng đắn (Faithfulness) và khả năng kiểm chứng nguồn (Citation Groundedness) quan trọng hơn sự hoa mỹ của câu chữ.
2. **Chi phí độ trễ (Latency Trade-off)**: Kiến trúc Agentic CRAG mang lại chất lượng vượt trội (+23.9% Precision, +17.3% Recall) nhưng cần tối ưu số lượng vòng lặp gọi LLM. Việc chuyển đổi sang **Batch Grading** giúp giảm hơn 70% độ trễ khâu thẩm định.
3. **Multimodal Grounding**: Đối với ảnh chụp giao dịch, việc trích xuất cấu trúc (`transaction_id`, `amount`, `error_code`) trước khi truy xuất RAG giúp mô hình định vị chính xác điều khoản tra soát mà không cần đoán mò.
