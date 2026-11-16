"""Unit and integration tests for Phase 3 Multimodal Services: Vietnamese ASR & Vision."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enable offline mode for Hugging Face Hub during testing
os.environ["HF_HUB_OFFLINE"] = "1"

from src.agent.graph import FinancialAgentEngine
from src.agent.nodes import FinancialAgentNodes
from src.agent.state import AgentState, GradeDocument, GradeHallucination, RewriteQuery
from src.config import Settings
from src.multimodal.asr_service import VietnameseASRService
from src.multimodal.vision_service import FinancialReceiptInfo, FinancialVisionService


def create_synthetic_wav_bytes(
    duration_sec: float = 1.0,
    sampling_rate: int = 16000,
    frequency: float = 440.0,
) -> bytes:
    """Generate in-memory synthetic PCM WAV audio bytes for testing."""
    t = np.linspace(0, duration_sec, int(sampling_rate * duration_sec), endpoint=False, dtype=np.float32)
    # 440Hz sine wave tone
    audio_data = 0.3 * np.sin(2 * np.pi * frequency * t)
    buf = io.BytesIO()
    sf.write(buf, audio_data, sampling_rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def create_synthetic_receipt_image(
    transaction_id: str = "FT2411009182",
    amount: str = "1.500.000 VND",
    status: str = "Giao dịch Thất bại",
    error_code: str = "ERR_LIMIT_2345",
) -> bytes:
    """Generate in-memory synthetic transaction screenshot image."""
    img = Image.new("RGB", (400, 250), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    text = (
        f"VI DIEN TU MOMO\n"
        f"Ma giao dich: {transaction_id}\n"
        f"So tien: {amount}\n"
        f"Trang thai: {status}\n"
        f"Ma loi: {error_code}\n"
        f"Thoi gian: 15/11/2026 14:30:00"
    )
    draw.text((20, 20), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class MockLLMForMultimodal:
    """Mock LLM to test LangGraph integration with image_context."""

    def invoke(self, messages: list[Any]) -> Any:
        response_mock = MagicMock()
        response_mock.content = (
            "Dựa trên hình ảnh giao dịch, mã giao dịch FT2411009182 bị thất bại do lỗi ERR_LIMIT_2345 "
            "(vượt hạn mức giao dịch theo Quyết định 2345/QĐ-NHNN). "
            "Quý khách vui lòng xác thực sinh trắc học CCCD gắn chip để nâng hạn mức. "
            "[Nguồn: huong_dan_xac_thuc_ekyc_han_muc.md - Hạn mức giao dịch]"
        )
        return response_mock

    def with_structured_output(self, schema: type[Any]) -> Any:
        class StructuredInvoker:
            def __init__(self, target_schema: type[Any]) -> None:
                self.target_schema = target_schema

            def invoke(self, messages: list[Any]) -> Any:
                if self.target_schema == GradeDocument:
                    return GradeDocument(binary_score="yes", reasoning="Tài liệu liên quan trực tiếp.")
                elif self.target_schema == GradeHallucination:
                    return GradeHallucination(binary_score="yes", unsupported_claims=[])
                elif self.target_schema == RewriteQuery:
                    return RewriteQuery(improved_query="Hạn mức giao dịch", financial_keywords=[])
                raise ValueError(f"Unknown schema: {self.target_schema}")

        return StructuredInvoker(schema)


def test_vietnamese_asr_service_audio_decoding_and_transcription() -> None:
    """Test VietnameseASRService audio decoding, resampling, and RTF metric computation."""
    print("\nRunning test_vietnamese_asr_service_audio_decoding_and_transcription...")
    settings = Settings(asr_device="cpu")
    asr_service = VietnameseASRService(settings=settings, device="cpu")

    # 1. Test 1.0s 16kHz audio bytes
    wav_16k_bytes = create_synthetic_wav_bytes(duration_sec=1.0, sampling_rate=16000)
    result = asr_service.transcribe(wav_16k_bytes)

    assert isinstance(result, dict)
    assert "text" in result
    assert "audio_duration_sec" in result
    assert "inference_time_sec" in result
    assert "rtf" in result

    assert abs(result["audio_duration_sec"] - 1.0) < 0.05
    assert result["inference_time_sec"] > 0
    assert result["rtf"] > 0
    print(f"ASR result (16kHz): duration={result['audio_duration_sec']}s, RTF={result['rtf']}")

    # 2. Test 44.1kHz audio resampling
    wav_44k_bytes = create_synthetic_wav_bytes(duration_sec=0.5, sampling_rate=44100)
    res_44k = asr_service.transcribe(wav_44k_bytes)
    assert abs(res_44k["audio_duration_sec"] - 0.5) < 0.05
    print(f"ASR result (44.1kHz resampled): duration={res_44k['audio_duration_sec']}s, RTF={res_44k['rtf']}")

    # 3. Test empty audio bytes handling
    empty_error_caught = False
    try:
        asr_service.transcribe(b"")
    except ValueError:
        empty_error_caught = True
    assert empty_error_caught, "Expected ValueError when passing empty audio bytes."

    print("PASS: test_vietnamese_asr_service_audio_decoding_and_transcription")


def test_financial_vision_service_mock_vlm_extraction() -> None:
    """Test FinancialVisionService when VLM endpoint succeeds with structured JSON."""
    print("\nRunning test_financial_vision_service_mock_vlm_extraction...")

    # Mock OpenAI client response for VLM
    mock_openai = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{\n'
        '  "transaction_id": "FT2411009182",\n'
        '  "amount": "1.500.000 VND",\n'
        '  "timestamp": "15/11/2026 14:30:00",\n'
        '  "status": "Thất bại",\n'
        '  "error_code": "ERR_LIMIT_2345",\n'
        '  "raw_text_summary": "Giao dịch chuyển khoản 1.500.000 VND thất bại do lỗi hạn mức."\n'
        '}'
    )
    mock_openai.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

    vision_service = FinancialVisionService(openai_client=mock_openai)
    img_bytes = create_synthetic_receipt_image()

    receipt_info = vision_service.analyze_image(img_bytes)

    assert isinstance(receipt_info, FinancialReceiptInfo)
    assert receipt_info.transaction_id == "FT2411009182"
    assert receipt_info.amount == "1.500.000 VND"
    assert receipt_info.status == "Thất bại"
    assert receipt_info.error_code == "ERR_LIMIT_2345"
    assert receipt_info.extraction_source == "vlm"

    # Test format_as_image_context
    image_context = vision_service.format_as_image_context(receipt_info)
    assert "FT2411009182" in image_context
    assert "1.500.000 VND" in image_context
    assert "ERR_LIMIT_2345" in image_context
    assert "Thất bại" in image_context
    print(f"Generated Image Context:\n{image_context}")
    print("PASS: test_financial_vision_service_mock_vlm_extraction")


def test_financial_vision_service_fallback_on_vlm_failure() -> None:
    """Test FinancialVisionService graceful fallback to OCR/regex heuristic when VLM fails."""
    print("\nRunning test_financial_vision_service_fallback_on_vlm_failure...")

    # Mock OpenAI client raising ConnectionError
    failing_openai = MagicMock()
    failing_openai.chat.completions.create.side_effect = ConnectionError("VLM vLLM server offline")

    vision_service = FinancialVisionService(openai_client=failing_openai)
    img_bytes = create_synthetic_receipt_image()

    receipt_info = vision_service.analyze_image(img_bytes)

    # Should not raise exception; falls back gracefully
    assert isinstance(receipt_info, FinancialReceiptInfo)
    assert receipt_info.extraction_source in ["ocr", "heuristic"]
    assert receipt_info.raw_text_summary != ""

    formatted_context = vision_service.format_as_image_context(receipt_info)
    assert "DỮ LIỆU GIAO DỊCH TRÍCH XUẤT" in formatted_context
    print(f"Fallback context:\n{formatted_context}")
    print("PASS: test_financial_vision_service_fallback_on_vlm_failure")


def test_multimodal_image_context_integration_in_langgraph() -> None:
    """Verify that image_context from FinancialVisionService feeds seamlessly into LangGraph."""
    print("\nRunning test_multimodal_image_context_integration_in_langgraph...")
    from qdrant_client import QdrantClient
    from src.ingestion.indexer import QdrantHybridIndexer
    from src.retrieval.hybrid_retriever import HybridFinancialRetriever

    mem_client = QdrantClient(location=":memory:")
    collection_name = "test_multimodal_col"

    test_settings = Settings(
        qdrant_collection_name=collection_name,
        dense_embedding_model="bkai-foundation-models/vietnamese-bi-encoder",
        sparse_embedding_model="Qdrant/bm25",
        reranker_model_name="BAAI/bge-reranker-v2-m3",
        reranker_device="cpu",
    )

    indexer = QdrantHybridIndexer(
        settings=test_settings,
        client=mem_client,
        collection_name=collection_name,
        device="cpu",
    )
    indexer.index_directory(test_settings.data_raw_dir)

    retriever = HybridFinancialRetriever(
        settings=test_settings,
        client=mem_client,
        collection_name=collection_name,
        top_k=5,
        final_k=2,
    )

    mock_llm = MockLLMForMultimodal()
    nodes = FinancialAgentNodes(settings=test_settings, retriever=retriever, llm=mock_llm)  # type: ignore[arg-type]
    engine = FinancialAgentEngine(settings=test_settings, nodes=nodes)

    # Simulate receipt extraction
    vision_service = FinancialVisionService()
    receipt_info = FinancialReceiptInfo(
        transaction_id="FT2411009182",
        amount="1.500.000 VND",
        status="Thất bại",
        error_code="ERR_LIMIT_2345",
        raw_text_summary="Lỗi vượt hạn mức sinh trắc học khi chuyển khoản.",
        extraction_source="vlm",
    )
    image_context = vision_service.format_as_image_context(receipt_info)

    # Run LangGraph with user query + image_context
    final_state: AgentState = engine.run(
        question="Tại sao giao dịch của tôi bị lỗi và làm sao để khắc phục?",
        image_context=image_context,
    )

    assert final_state["generation"] != ""
    assert final_state["image_context"] == image_context
    assert len(final_state["relevant_docs"]) > 0
    assert final_state["is_grounded"] is True
    print(f"Final Generation with Multimodal Context:\n{final_state['generation']}")
    print("PASS: test_multimodal_image_context_integration_in_langgraph")


if __name__ == "__main__":
    test_vietnamese_asr_service_audio_decoding_and_transcription()
    test_financial_vision_service_mock_vlm_extraction()
    test_financial_vision_service_fallback_on_vlm_failure()
    test_multimodal_image_context_integration_in_langgraph()
    print("\nALL PHASE 3 MULTIMODAL TESTS PASSED SUCCESSFULLY!")
