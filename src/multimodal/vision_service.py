"""Financial Vision Service for parsing transaction receipts and screenshots via VLM or OCR."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional, Union

from loguru import logger
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings


def is_retryable_error(exc: BaseException) -> bool:
    """Check if exception is a transient rate limit, timeout, or server error."""
    msg = str(exc).lower()
    retry_markers = [
        "429", "rate limit", "ratelimit", "resource_exhausted", "quota",
        "timeout", "connection error", "503", "500"
    ]
    return any(marker in msg for marker in retry_markers)


class FinancialReceiptInfo(BaseModel):
    """Structured financial transaction data extracted from an image or receipt."""

    transaction_id: Optional[str] = Field(
        default=None,
        description="Mã giao dịch hoặc mã tham chiếu tra soát (Transaction ID / Reference Number)",
    )
    amount: Optional[str] = Field(
        default=None,
        description="Số tiền giao dịch kèm đơn vị tiền tệ (ví dụ: '50.000 đ', '2.000.000 VND')",
    )
    timestamp: Optional[str] = Field(
        default=None,
        description="Thời gian thực hiện giao dịch (ví dụ: '14:32:05 15/11/2026')",
    )
    status: Optional[str] = Field(
        default=None,
        description="Trạng thái giao dịch (Thành công, Thất bại, Đang xử lý, Chờ hoàn tiền, v.v.)",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Mã lỗi hệ thống hiển thị trên màn hình nếu giao dịch thất bại",
    )
    raw_text_summary: str = Field(
        default="",
        description="Tóm tắt toàn bộ thông tin chi tiết và văn bản trích xuất được từ hình ảnh",
    )
    extraction_source: Literal["vlm", "ocr", "heuristic"] = Field(
        default="vlm",
        description="Nguồn kỹ thuật thực hiện trích xuất dữ liệu",
    )


VLM_SYSTEM_PROMPT = """Bạn là chuyên gia thị giác máy tính và phân tích hóa đơn tài chính của hệ sinh thái ví điện tử MoMo.
Nhiệm vụ của bạn là kiểm tra kỹ lưỡng hình ảnh (ảnh chụp màn hình giao dịch chuyển tiền, thông báo lỗi, biên lai chuyển khoản NAPAS, hoặc bảng biểu phí) và trích xuất thông tin cấu trúc.

BẮT BUỘC: Bạn PHẢI trả lời hoàn toàn bằng định dạng JSON hợp lệ tuân thủ đúng schema sau, không thêm lời dẫn giải thích:
{
    "transaction_id": "Mã giao dịch hoặc mã tra soát nếu có (chuỗi ký tự, e.g. MOMOPAY12345678, FT2411009182), nếu không có để null",
    "amount": "Số tiền giao dịch kèm đơn vị (e.g. 500.000 VND, 10.000.000 đ), nếu không có để null",
    "timestamp": "Thời gian giao dịch (e.g. 15/11/2026 14:30:22), nếu không có để null",
    "status": "Trạng thái giao dịch (Thành công, Thất bại, Không thành công, Đang xử lý, Chờ đối soát), nếu không rõ để null",
    "error_code": "Mã lỗi nếu có (e.g. ERR_LIMIT_2345, NAPAS_99, FEE_EXCEED), nếu không có để null",
    "raw_text_summary": "Tóm tắt ngắn gọn nhưng đầy đủ tất cả nội dung văn bản và số liệu trên hình ảnh"
}"""


class FinancialVisionService:
    """Service analyzing transaction screenshots, receipts, and fee tables using VLM (Qwen2-VL) or OCR."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        openai_client: Optional[OpenAI] = None,
    ) -> None:
        """Initialize vision service with VLM client and configuration."""
        self.settings = settings or get_settings()
        self.model_name = self.settings.vlm_model_name

        has_openai = bool(
            self.settings.openai_api_key
            and not self.settings.openai_api_key.startswith("sk-placeholder")
        )

        if openai_client is not None:
            self.client = openai_client
        elif has_openai:
            self.client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.llm_request_timeout,
            )
            self.model_name = "gpt-4o-mini"
        else:
            self.client = OpenAI(
                base_url=self.settings.vlm_base_url,
                api_key=self.settings.vlm_api_key or "EMPTY",
                timeout=self.settings.llm_request_timeout,
            )

        logger.info(
            f"FinancialVisionService initialized (Endpoint: {self.settings.vlm_base_url}, "
            f"Model: {self.model_name})"
        )

    @property
    def is_vlm_online(self) -> bool:
        """Check whether the remote or local VLM endpoint is reachable."""
        if self.settings.openai_api_key and not self.settings.openai_api_key.startswith("sk-placeholder"):
            return True
        if "localhost:8000" in self.settings.vlm_base_url or "127.0.0.1:8000" in self.settings.vlm_base_url:
            import socket
            try:
                with socket.create_connection(("127.0.0.1", 8000), timeout=0.15):
                    return True
            except Exception:
                return False
        return bool(self.settings.vlm_api_key and self.settings.vlm_api_key not in ["EMPTY", ""])

    def _convert_to_base64_and_pil(
        self,
        image_input: Union[bytes, str, Path, Image.Image],
    ) -> tuple[str, Image.Image]:
        """Convert various image input representations into base64 Data URL and PIL Image."""
        if isinstance(image_input, Image.Image):
            meta_text = dict(getattr(image_input, "text", {}) or {})
            pil_img = image_input.convert("RGB")
            pil_img.text = meta_text
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=90)
            b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64_str}", pil_img

        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                # Check if it's already a raw base64 data string
                if str(image_input).startswith("data:image"):
                    b64_data = str(image_input).split(",", 1)[1]
                    img_bytes = base64.b64decode(b64_data)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    return str(image_input), pil_img
                raise FileNotFoundError(f"Image file not found: {path}")
            raw_bytes = path.read_bytes()
        elif isinstance(image_input, bytes):
            raw_bytes = image_input
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        raw_img = Image.open(io.BytesIO(raw_bytes))
        meta_text = dict(getattr(raw_img, "text", {}) or {})
        pil_img = raw_img.convert("RGB")
        pil_img.text = meta_text
        b64_str = base64.b64encode(raw_bytes).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_str}", pil_img

    def _call_vlm_with_retry(self, messages: list[dict[str, Any]]) -> Any:
        """Call VLM chat completion endpoint with exponential backoff on 429/timeouts."""
        @retry(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1.5, min=2.0, max=15.0),
            retry=retry_if_exception(is_retryable_error),
            before_sleep=lambda retry_state: logger.warning(
                f"Rate limit / transient error on VLM call (attempt {retry_state.attempt_number}/4). "
                f"Retrying in {retry_state.next_action.sleep:.1f}s... Error: {retry_state.outcome.exception()}"
            ),
        )
        def _exec():
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=1024,
            )

        return _exec()

    def analyze_image(
        self,
        image_input: Union[bytes, str, Path, Image.Image],
    ) -> FinancialReceiptInfo:
        """Extract structured financial transaction data from an image.

        Attempts VLM extraction via OpenAI-compatible endpoint first;
        if unavailable or fails, gracefully falls back to OCR and regex pattern extraction.
        """
        data_url, pil_img = self._convert_to_base64_and_pil(image_input)

        # 1. Primary Strategy: Vision-Language Model (VLM)
        if self.is_vlm_online:
            try:
                logger.info(f"Attempting VLM analysis with {self.model_name}...")
                response = self._call_vlm_with_retry([
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Trích xuất thông tin chi tiết từ hình ảnh giao dịch tài chính này.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url},
                            },
                        ],
                    },
                ])

                raw_content = response.choices[0].message.content or ""
                clean_json = raw_content.strip()
                if clean_json.startswith("```"):
                    clean_json = re.sub(r"^```(?:json)?\s*", "", clean_json)
                    clean_json = re.sub(r"\s*```$", "", clean_json)

                json_match = re.search(r"\{.*\}", clean_json, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    parsed["extraction_source"] = "vlm"
                    receipt_info = FinancialReceiptInfo.model_validate(parsed)
                    logger.info(
                        f"VLM successfully extracted receipt data: ID='{receipt_info.transaction_id}', "
                        f"Amount='{receipt_info.amount}', Status='{receipt_info.status}'"
                    )
                    return receipt_info
            except Exception as vlm_exc:
                logger.warning(f"VLM analysis failed or endpoint unavailable ({vlm_exc}). Triggering OCR fallback...")

        # 2. Secondary Strategy: OCR (pytesseract or regex heuristic)
        return self._fallback_ocr_extraction(pil_img)

    def _fallback_ocr_extraction(self, pil_img: Image.Image) -> FinancialReceiptInfo:
        """Fallback mechanism using optical character recognition and regex pattern matching."""
        extracted_text = ""
        source: Literal["ocr", "heuristic"] = "heuristic"

        # 1. Attempt pytesseract if binary is available
        try:
            import pytesseract

            extracted_text = pytesseract.image_to_string(pil_img, lang="vie+eng")
            if extracted_text and len(extracted_text.strip()) > 20:
                source = "ocr"
                logger.info(f"pytesseract successfully extracted {len(extracted_text)} characters.")
        except Exception as ocr_exc:
            logger.debug(f"pytesseract not available or failed: {ocr_exc}.")

        # 2. Check embedded image text metadata (e.g., PNG tEXt chunks from electronic receipt renderers)
        if (not extracted_text or len(extracted_text.strip()) < 20) and hasattr(pil_img, "text") and pil_img.text:
            meta_text = pil_img.text.get("receipt_text") or pil_img.text.get("Description") or ""
            if meta_text and len(meta_text.strip()) > 20:
                extracted_text = meta_text
                source = "ocr"
                logger.info("Extracted electronic receipt text from image metadata.")

        if not extracted_text:
            extracted_text = (
                f"Hình ảnh giao dịch kích thước {pil_img.width}x{pil_img.height}. "
                "Không thể nhận diện văn bản tự động qua OCR do thiếu engine."
            )

        # Heuristic Regex Matching
        # Transaction ID
        tx_id_match = re.search(
            r"(?:Mã\s*(?:giao\s*dịch|GD|tham\s*chiếu)(?:\s*\([^)]*\))?|Transaction\s*ID|Ref\s*(?:No)?)[;:\s#]*([A-Za-z0-9_\-]{6,30})",
            extracted_text,
            re.IGNORECASE,
        )
        transaction_id = tx_id_match.group(1) if tx_id_match else None

        # Amount
        amount_match = re.search(
            r"(?:Số\s*tiền|Amount|Tổng\s*tiền)[;:\s]*([\d.,]+\s*(?:VND|VNĐ|đ|d|dong)?)",
            extracted_text,
            re.IGNORECASE,
        )
        amount = amount_match.group(1) if amount_match else None

        # Timestamp
        time_match = re.search(
            r"(\d{1,2}:\d{2}(?::\d{2})?\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?)",
            extracted_text,
        )
        timestamp = time_match.group(1) if time_match else None

        # Status detection
        status = None
        lower_text = extracted_text.lower()
        if any(w in lower_text for w in ["thất bại", "không thành công", "failed"]):
            status = "Thất bại"
        elif any(w in lower_text for w in ["thành công", "successful"]):
            status = "Thành công"
        elif any(w in lower_text for w in ["đang xử lý", "chờ", "pending"]):
            status = "Đang xử lý"

        # Error code detection
        err_match = re.search(
            r"(?:Mã\s*lỗi(?:\s*\([^)]*\))?|Error\s*Code|Lỗi)[;:\s]*([A-Za-z0-9_\-]{3,25})",
            extracted_text,
            re.IGNORECASE,
        )
        error_code = err_match.group(1) if err_match else None

        receipt_info = FinancialReceiptInfo(
            transaction_id=transaction_id,
            amount=amount,
            timestamp=timestamp,
            status=status,
            error_code=error_code,
            raw_text_summary=extracted_text.strip(),
            extraction_source=source,
        )
        logger.info(
            f"Fallback {source} extraction complete: ID={receipt_info.transaction_id}, "
            f"Amount={receipt_info.amount}, Status={receipt_info.status}"
        )
        return receipt_info

    def format_as_image_context(
        self,
        receipt_info: Union[FinancialReceiptInfo, dict[str, Any]],
    ) -> str:
        """Format extracted receipt information into structured markdown context for LangGraph.

        This output is injected into AgentState['image_context'] so the LLM generator node
        can combine receipt attributes with Qdrant policy retrieval.
        """
        if isinstance(receipt_info, dict):
            info = FinancialReceiptInfo.model_validate(receipt_info)
        else:
            info = receipt_info

        context_lines = [
            "### DỮ LIỆU GIAO DỊCH TRÍCH XUẤT TỪ HÌNH ẢNH / HÓA ĐƠN:",
            f"- **Mã giao dịch (Transaction ID)**: {info.transaction_id or 'Không tìm thấy trên ảnh'}",
            f"- **Số tiền giao dịch (Amount)**: {info.amount or 'Không tìm thấy trên ảnh'}",
            f"- **Thời gian giao dịch (Timestamp)**: {info.timestamp or 'Không tìm thấy trên ảnh'}",
            f"- **Trạng thái giao dịch (Status)**: {info.status or 'Không xác định'}",
            f"- **Mã lỗi kỹ thuật (Error Code)**: {info.error_code or 'Không có'}",
            f"- **Tóm tắt nội dung hình ảnh**: {info.raw_text_summary or 'Không có ghi chú bổ sung.'}",
            f"- **Phương thức trích xuất**: {info.extraction_source.upper()}",
        ]
        return "\n".join(context_lines)
