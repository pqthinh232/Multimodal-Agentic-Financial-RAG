"""Pydantic request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """User inquiry request payload for financial CRAG pipeline."""

    query: str = Field(
        ...,
        min_length=1,
        description="Câu hỏi hoặc yêu cầu tư vấn tài chính của khách hàng (tiếng Việt)",
        examples=["Hạn mức chuyển tiền tối đa sau khi quét CCCD gắn chip là bao nhiêu?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Mã phiên hội thoại để theo dõi lịch sử và Langfuse tracing",
        examples=["session-finbot-10294"],
    )


class Citation(BaseModel):
    """Referenced document chunk citation supporting grounding and auditability."""

    source_file: str = Field(
        ...,
        description="Tên tệp tài liệu gốc chứa điều khoản/biểu phí",
        examples=["huong_dan_xac_thuc_ekyc_han_muc.md"],
    )
    section: str = Field(
        ...,
        description="Tiêu đề mục hoặc điều khoản trích dẫn",
        examples=["Hạn mức giao dịch chuyển tiền"],
    )
    content_preview: str = Field(
        ...,
        description="Đoạn trích dẫn ngắn từ tài liệu nguồn",
        examples=["Hạn mức tối đa 500.000.000 đ/ngày khi xác thực sinh trắc học cấp 3..."],
    )
    rerank_score: float = Field(
        ...,
        description="Điểm liên quan chuẩn hóa sigmoid từ Cross-Encoder",
        examples=[0.8724],
    )


class AgentTraceStep(BaseModel):
    """Execution step log in the Corrective RAG (CRAG) state machine."""

    node_name: str = Field(
        ...,
        description="Tên node xử lý (retrieve, grade_documents, rewrite_query, generate_answer, check_hallucination)",
        examples=["retrieve"],
    )
    detail: str = Field(
        ...,
        description="Thông tin chi tiết về quyết định hoặc kết quả xử lý của node",
        examples=["Truy xuất 15 ứng viên RRF, rerank lấy top 4 chunks"],
    )
    duration_ms: float = Field(
        default=0.0,
        description="Thời gian thực thi node tính bằng mili-giây",
        examples=[124.5],
    )


class ChatResponse(BaseModel):
    """Complete response payload returned to frontend or client applications."""

    answer: str = Field(
        ...,
        description="Câu trả lời tài chính hoàn chỉnh kèm trích dẫn nguồn chuẩn xác",
    )
    transcribed_query: Optional[str] = Field(
        default=None,
        description="Văn bản tiếng Việt sau khi nhận diện từ giọng nói (đối với voice-chat)",
    )
    extracted_vision_context: Optional[dict[str, Any]] = Field(
        default=None,
        description="Dữ liệu trích xuất từ hóa đơn hoặc ảnh chụp giao dịch (đối với multimodal-chat)",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Danh sách các đoạn tài liệu nguồn đối chiếu",
    )
    rewrite_count: int = Field(
        default=0,
        description="Số lần câu hỏi được viết lại qua Query Rewriter",
    )
    is_grounded: bool = Field(
        default=True,
        description="Đánh giá tính trung thực và không bịa đặt số liệu (Self-RAG check)",
    )
    metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Các chỉ số độ trễ và hiệu năng (retrieval_ms, rerank_ms, generation_ms, rtf)",
    )
    trace_url: Optional[str] = Field(
        default=None,
        description="Đường link trực tiếp đến bản ghi trace trên Langfuse (nếu có)",
    )
    trace_steps: list[AgentTraceStep] = Field(
        default_factory=list,
        description="Nhật ký các bước thực thi state machine cho UI hiển thị",
    )


class HealthResponse(BaseModel):
    """System health check and hardware utilization status."""

    status: Literal["healthy", "degraded", "unhealthy"] = Field(
        ...,
        description="Trạng thái sức khỏe tổng quan của hệ thống",
    )
    qdrant_status: str = Field(
        ...,
        description="Trạng thái kết nối Vector Database Qdrant",
        examples=["connected", "disconnected"],
    )
    vllm_status: str = Field(
        ...,
        description="Trạng thái kết nối máy chủ mô hình ngôn ngữ vLLM",
        examples=["reachable", "offline"],
    )
    gpu_memory: dict[str, Any] = Field(
        default_factory=dict,
        description="Thông số bộ nhớ GPU VRAM hoặc thông tin thiết bị CPU",
    )
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Trạng thái hoạt động của các thành phần con",
    )
    timestamp: str = Field(
        ...,
        description="Thời điểm kiểm tra (ISO 8601)",
    )


class IngestRequest(BaseModel):
    """Request payload to trigger document ingestion."""

    directory_path: Optional[str] = Field(
        default=None,
        description="Đường dẫn thư mục chứa tài liệu markdown (mặc định lấy data/raw/)",
    )
    force_recreate: bool = Field(
        default=False,
        description="Nếu True, xóa và tạo lại collection trước khi nạp tài liệu",
    )


class IngestResponse(BaseModel):
    """Response payload after executing document ingestion pipeline."""

    status: str = Field(..., description="Trạng thái nạp dữ liệu (success/failed)")
    indexed_chunks_count: int = Field(..., description="Số lượng chunks đã được lập chỉ mục")
    collection_name: str = Field(..., description="Tên Qdrant collection")
    duration_ms: float = Field(..., description="Thời gian thực thi pipeline (mili-giây)")
    message: str = Field(..., description="Thông báo kết quả chi tiết")
