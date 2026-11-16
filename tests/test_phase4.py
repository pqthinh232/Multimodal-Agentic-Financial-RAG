"""Unit and integration tests for Phase 4: Production FastAPI Backend & Endpoints."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force offline mode for Hub models
os.environ["HF_HUB_OFFLINE"] = "1"

from src.agent.state import AgentState
from src.api.main import app, build_agent_trace_steps, extract_citations_from_docs
from src.api.schemas import (
    AgentTraceStep,
    ChatRequest,
    ChatResponse,
    Citation,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)
from src.config import Settings
from src.multimodal.vision_service import FinancialReceiptInfo


# ==============================================================================
# Synthetic Test Helpers
# ==============================================================================

def create_synthetic_wav_bytes(duration_sec: float = 1.0, sampling_rate: int = 16000) -> bytes:
    """Generate in-memory synthetic PCM WAV audio bytes."""
    t = np.linspace(0, duration_sec, int(sampling_rate * duration_sec), endpoint=False, dtype=np.float32)
    audio_data = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, audio_data, sampling_rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def create_synthetic_image_bytes() -> bytes:
    """Generate in-memory synthetic receipt screenshot image."""
    img = Image.new("RGB", (320, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((10, 10), "Giao dich: FT9823412\nSo tien: 2.000.000 VND\nTrang thai: That bai", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_mock_agent_state(
    question: str = "Rút tiền MoMo có mất phí không?",
    answer: str = (
        "Theo biểu phí dịch vụ MoMo:\n"
        "- Rút tiền về ngân hàng liên kết: Miễn phí 10 lần đầu/tháng "
        "[Nguồn: bieu_phi_dich_vu.md - 3. BIỂU PHÍ RÚT TIỀN]\n"
        "- Từ lần 11 hoặc vượt hạn mức 30.000.000 đ: Áp dụng phí theo quy định."
    ),
    rewrite_count: int = 0,
    is_grounded: bool = True,
) -> AgentState:
    """Create a populated AgentState object mimicking LangGraph output."""
    relevant_doc = {
        "content": "Rút tiền về ngân hàng liên kết miễn phí 10 lần/tháng với hạn mức tối đa 30 triệu đồng.",
        "source_file": "bieu_phi_dich_vu.md",
        "section_title": "3. BIỂU PHÍ RÚT TIỀN",
        "rerank_score": 0.8921,
    }
    return {
        "question": question,
        "original_question": question,
        "image_context": None,
        "retrieved_docs": [relevant_doc],
        "relevant_docs": [relevant_doc],
        "rewrite_count": rewrite_count,
        "generation": answer,
        "is_grounded": is_grounded,
        "is_useful": True,
        "hallucination_feedback": None,
        "metrics": {
            "retrieval_latency_ms": 42.5,
            "rerank_latency_ms": 31.2,
            "generation_ms": 280.0,
            "total_tokens": 150,
        },
    }


# ==============================================================================
# 1. Pydantic Schemas Validation Tests
# ==============================================================================

def test_pydantic_schemas_validation():
    """Verify validation and serialization of API request and response schemas."""
    # ChatRequest valid
    req = ChatRequest(query="Kiểm tra hạn mức", session_id="sess-001")
    assert req.query == "Kiểm tra hạn mức"
    assert req.session_id == "sess-001"

    # ChatRequest empty query raises ValidationError
    try:
        ChatRequest(query="")
        assert False, "Should raise ValidationError on empty query"
    except ValidationError:
        pass

    # Citation schema
    cite = Citation(
        source_file="dieu_khoan.md",
        section="Điều 1",
        content_preview="Nội dung điều khoản...",
        rerank_score=0.91234,
    )
    assert cite.source_file == "dieu_khoan.md"
    assert cite.rerank_score == 0.91234

    # AgentTraceStep schema
    step = AgentTraceStep(node_name="retrieve", detail="Truy xuất 15 chunks", duration_ms=50.2)
    assert step.node_name == "retrieve"
    assert step.duration_ms == 50.2

    # HealthResponse schema
    health = HealthResponse(
        status="healthy",
        qdrant_status="connected",
        vllm_status="reachable",
        gpu_memory={"device": "CPU", "allocated_mb": 0.0},
        components={"indexer": "ready"},
        timestamp="2026-11-16T09:00:00Z",
    )
    assert health.status == "healthy"
    assert health.components["indexer"] == "ready"

    # IngestRequest & IngestResponse
    ingest_req = IngestRequest(directory_path="data/raw", force_recreate=True)
    assert ingest_req.force_recreate is True

    ingest_resp = IngestResponse(
        status="success",
        indexed_chunks_count=55,
        collection_name="financial_docs",
        duration_ms=1240.5,
        message="Thành công",
    )
    assert ingest_resp.indexed_chunks_count == 55

    print("PASS: test_pydantic_schemas_validation")


# ==============================================================================
# 2. Root and Health Endpoint Tests
# ==============================================================================

def test_root_endpoint():
    """Verify GET / returns service information and online status."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "MoMo-FinBot" in data["service"]
    assert data["version"] == "1.0.0"
    print("PASS: test_root_endpoint")


def test_health_endpoint():
    """Verify GET /health returns structured hardware and dependency status."""
    # Mock services in app.state
    mock_indexer = MagicMock()
    mock_indexer.client.get_collections.return_value = ["financial_knowledge_hybrid"]

    app.state.settings = Settings()
    app.state.indexer = mock_indexer
    app.state.retriever = MagicMock()
    app.state.agent_engine = MagicMock()
    app.state.asr_service = MagicMock()
    app.state.vision_service = MagicMock()

    client = TestClient(app)

    # Mock httpx call to vLLM
    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_resp
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["qdrant_status"] == "connected"
    assert data["vllm_status"] == "reachable"
    assert "device" in data["gpu_memory"]
    assert data["components"]["indexer"] == "ready"
    assert data["components"]["agent_engine"] == "ready"
    print("PASS: test_health_endpoint")


def test_health_endpoint_degraded():
    """Verify GET /health gracefully handles Qdrant or vLLM outages with degraded status."""
    mock_indexer = MagicMock()
    mock_indexer.client.get_collections.side_effect = Exception("Connection refused")

    app.state.settings = Settings()
    app.state.indexer = mock_indexer

    client = TestClient(app)

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.side_effect = Exception("Timeout")
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert "disconnected" in data["qdrant_status"]
    assert "offline" in data["vllm_status"]
    print("PASS: test_health_endpoint_degraded")


# ==============================================================================
# 3. Document Ingestion Endpoint Tests
# ==============================================================================

def test_ingest_endpoint_success():
    """Verify POST /api/v1/ingest triggers directory indexing and returns IngestResponse."""
    mock_indexer = MagicMock()
    mock_indexer.collection_name = "financial_knowledge_hybrid"
    mock_indexer.settings.data_raw_dir = Path("data/raw")
    mock_indexer.index_directory.return_value = 84

    app.state.indexer = mock_indexer
    client = TestClient(app)

    payload = {"directory_path": "data/raw", "force_recreate": True}
    response = client.post("/api/v1/ingest", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["indexed_chunks_count"] == 84
    assert data["collection_name"] == "financial_knowledge_hybrid"
    assert "84 chunks" in data["message"]
    mock_indexer.index_directory.assert_called_once_with("data/raw", recreate_collection=True)
    print("PASS: test_ingest_endpoint_success")


def test_ingest_endpoint_failure_handling():
    """Verify POST /api/v1/ingest catches exceptions and returns HTTP 500 with Vietnamese error."""
    mock_indexer = MagicMock()
    mock_indexer.settings.data_raw_dir = Path("data/raw")
    mock_indexer.index_directory.side_effect = RuntimeError("Disk full")

    app.state.indexer = mock_indexer
    client = TestClient(app)

    response = client.post("/api/v1/ingest", json={"force_recreate": False})
    assert response.status_code == 500
    assert "thất bại" in response.json()["detail"]
    print("PASS: test_ingest_endpoint_failure_handling")


# ==============================================================================
# 4. Text Chat Endpoint Tests (CRAG)
# ==============================================================================

def test_chat_endpoint_success():
    """Verify POST /api/v1/chat processes query, returns grounded answer and citations."""
    mock_engine = MagicMock()
    mock_state = create_mock_agent_state(question="Rút tiền MoMo có tốn phí không?")
    mock_engine.run.return_value = mock_state

    app.state.agent_engine = mock_engine
    client = TestClient(app)

    payload = {"query": "Rút tiền MoMo có tốn phí không?", "session_id": "test-session-42"}
    response = client.post("/api/v1/chat", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "Miễn phí 10 lần đầu/tháng" in data["answer"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["source_file"] == "bieu_phi_dich_vu.md"
    assert data["citations"][0]["section"] == "3. BIỂU PHÍ RÚT TIỀN"
    assert data["is_grounded"] is True
    assert len(data["trace_steps"]) >= 3
    assert data["metrics"]["total_api_latency_ms"] >= 0.0

    mock_engine.run.assert_called_once_with(
        question="Rút tiền MoMo có tốn phí không?",
        session_id="test-session-42",
    )
    print("PASS: test_chat_endpoint_success")


def test_chat_endpoint_validation_error():
    """Verify POST /api/v1/chat rejects empty query with HTTP 422."""
    client = TestClient(app)
    response = client.post("/api/v1/chat", json={"query": ""})
    assert response.status_code == 422
    print("PASS: test_chat_endpoint_validation_error")


# ==============================================================================
# 5. Voice Chat Endpoint Tests (PhoWhisper ASR + CRAG)
# ==============================================================================

def test_voice_chat_endpoint_success():
    """Verify POST /api/v1/voice-chat transcribes audio and executes CRAG."""
    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = {
        "text": "Hạn mức chuyển tiền tối đa là bao nhiêu?",
        "audio_duration_sec": 2.5,
        "inference_time_sec": 0.25,
        "rtf": 0.1,
    }

    mock_engine = MagicMock()
    mock_state = create_mock_agent_state(
        question="Hạn mức chuyển tiền tối đa là bao nhiêu?",
        answer="Hạn mức chuyển tiền tối đa là 500.000.000 VNĐ/ngày sau khi xác thực sinh trắc học.",
    )
    mock_engine.run.return_value = mock_state

    app.state.asr_service = mock_asr
    app.state.agent_engine = mock_engine

    client = TestClient(app)
    wav_bytes = create_synthetic_wav_bytes(duration_sec=1.5)

    files = {"file": ("recording.wav", wav_bytes, "audio/wav")}
    data = {"session_id": "voice-sess-1"}
    response = client.post("/api/v1/voice-chat", files=files, data=data)

    assert response.status_code == 200
    resp_data = response.json()
    assert resp_data["transcribed_query"] == "Hạn mức chuyển tiền tối đa là bao nhiêu?"
    assert "500.000.000 VNĐ" in resp_data["answer"]
    assert resp_data["metrics"]["audio_duration_sec"] == 2.5
    assert resp_data["metrics"]["rtf"] == 0.1
    assert "total_api_latency_ms" in resp_data["metrics"]

    mock_asr.transcribe.assert_called_once()
    mock_engine.run.assert_called_once_with(
        question="Hạn mức chuyển tiền tối đa là bao nhiêu?",
        session_id="voice-sess-1",
    )
    print("PASS: test_voice_chat_endpoint_success")


def test_voice_chat_empty_file_error():
    """Verify POST /api/v1/voice-chat rejects empty audio file with HTTP 400."""
    app.state.asr_service = MagicMock()
    app.state.agent_engine = MagicMock()
    client = TestClient(app)

    files = {"file": ("empty.wav", b"", "audio/wav")}
    response = client.post("/api/v1/voice-chat", files=files)
    assert response.status_code == 400
    assert "trống" in response.json()["detail"]
    print("PASS: test_voice_chat_empty_file_error")


def test_voice_chat_silence_handling():
    """Verify POST /api/v1/voice-chat politely asks user to repeat when silence is transcribed."""
    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = {
        "text": "",
        "audio_duration_sec": 1.0,
        "inference_time_sec": 0.1,
        "rtf": 0.1,
    }

    app.state.asr_service = mock_asr
    app.state.agent_engine = MagicMock()

    client = TestClient(app)
    wav_bytes = create_synthetic_wav_bytes(duration_sec=0.5)

    files = {"file": ("silence.wav", wav_bytes, "audio/wav")}
    response = client.post("/api/v1/voice-chat", files=files)

    assert response.status_code == 200
    resp_data = response.json()
    assert "không phát hiện thấy giọng nói" in resp_data["answer"]
    assert resp_data["transcribed_query"] == ""
    print("PASS: test_voice_chat_silence_handling")


# ==============================================================================
# 6. Multimodal Chat Endpoint Tests (Vision + Audio/Text + CRAG)
# ==============================================================================

def test_multimodal_chat_endpoint_with_image_and_text():
    """Verify POST /api/v1/multimodal-chat extracts receipt details and runs agent with image context."""
    mock_vision = MagicMock()
    receipt_info = FinancialReceiptInfo(
        transaction_id="FT2411009182",
        amount="1.500.000 VND",
        timestamp="2026-11-16 09:15:00",
        status="Thất bại",
        error_code="ERR_BIOMETRIC_FAIL",
        raw_text_summary="Lỗi xác thực khuôn mặt sinh trắc học khi chuyển khoản.",
        extraction_source="vlm",
    )
    mock_vision.analyze_image.return_value = receipt_info
    mock_vision.format_as_image_context.return_value = (
        "[THÔNG TIN BIÊN LAI / ẢNH CHỤP GIAO DỊCH]\n- Mã GD: FT2411009182\n- Mã lỗi: ERR_BIOMETRIC_FAIL"
    )

    mock_engine = MagicMock()
    mock_state = create_mock_agent_state(
        question="Tại sao giao dịch này bị lỗi?",
        answer="Giao dịch FT2411009182 thất bại do lỗi sinh trắc học ERR_BIOMETRIC_FAIL.",
    )
    mock_engine.run.return_value = mock_state

    app.state.vision_service = mock_vision
    app.state.agent_engine = mock_engine
    app.state.asr_service = MagicMock()

    client = TestClient(app)
    img_bytes = create_synthetic_image_bytes()

    files = {"image": ("receipt.png", img_bytes, "image/png")}
    data = {"query": "Tại sao giao dịch này bị lỗi?", "session_id": "multi-sess-1"}
    response = client.post("/api/v1/multimodal-chat", files=files, data=data)

    assert response.status_code == 200
    resp_data = response.json()
    assert "ERR_BIOMETRIC_FAIL" in resp_data["answer"]
    assert resp_data["extracted_vision_context"]["transaction_id"] == "FT2411009182"
    assert resp_data["extracted_vision_context"]["error_code"] == "ERR_BIOMETRIC_FAIL"
    assert len(resp_data["citations"]) > 0

    mock_vision.analyze_image.assert_called_once_with(img_bytes)
    mock_engine.run.assert_called_once_with(
        question="Tại sao giao dịch này bị lỗi?",
        image_context="[THÔNG TIN BIÊN LAI / ẢNH CHỤP GIAO DỊCH]\n- Mã GD: FT2411009182\n- Mã lỗi: ERR_BIOMETRIC_FAIL",
        session_id="multi-sess-1",
    )
    print("PASS: test_multimodal_chat_endpoint_with_image_and_text")


def test_multimodal_chat_endpoint_with_image_and_audio():
    """Verify POST /api/v1/multimodal-chat accepts both image and audio query."""
    mock_vision = MagicMock()
    receipt_info = FinancialReceiptInfo(
        transaction_id="FT999",
        amount="500.000 VND",
        status="Thành công",
        error_code=None,
        raw_text_summary="Giao dịch thành công",
        extraction_source="heuristic",
    )
    mock_vision.analyze_image.return_value = receipt_info
    mock_vision.format_as_image_context.return_value = "[THÔNG TIN BIÊN LAI]\n- Mã GD: FT999"

    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = {
        "text": "Kiểm tra biên lai này giúp tôi",
        "audio_duration_sec": 2.0,
        "inference_time_sec": 0.2,
        "rtf": 0.1,
    }

    mock_engine = MagicMock()
    mock_state = create_mock_agent_state(
        question="Kiểm tra biên lai này giúp tôi",
        answer="Biên lai FT999 đã chuyển tiền thành công 500.000 VND.",
    )
    mock_engine.run.return_value = mock_state

    app.state.vision_service = mock_vision
    app.state.asr_service = mock_asr
    app.state.agent_engine = mock_engine

    client = TestClient(app)
    img_bytes = create_synthetic_image_bytes()
    wav_bytes = create_synthetic_wav_bytes(duration_sec=2.0)

    files = {
        "image": ("receipt.png", img_bytes, "image/png"),
        "audio": ("voice_prompt.wav", wav_bytes, "audio/wav"),
    }
    response = client.post("/api/v1/multimodal-chat", files=files)

    assert response.status_code == 200
    resp_data = response.json()
    assert resp_data["transcribed_query"] == "Kiểm tra biên lai này giúp tôi"
    assert resp_data["extracted_vision_context"]["transaction_id"] == "FT999"
    assert resp_data["metrics"]["audio_duration_sec"] == 2.0
    print("PASS: test_multimodal_chat_endpoint_with_image_and_audio")


def test_multimodal_chat_empty_image_error():
    """Verify POST /api/v1/multimodal-chat rejects empty image file with HTTP 400."""
    app.state.vision_service = MagicMock()
    app.state.agent_engine = MagicMock()

    client = TestClient(app)
    files = {"image": ("empty.png", b"", "image/png")}
    response = client.post("/api/v1/multimodal-chat", files=files)
    assert response.status_code == 400
    assert "rỗng" in response.json()["detail"]
    print("PASS: test_multimodal_chat_empty_image_error")


# ==============================================================================
# 7. SSE Streaming Endpoint Tests
# ==============================================================================

def test_chat_stream_endpoint():
    """Verify POST /api/v1/chat/stream emits correct Server-Sent Events (SSE)."""
    mock_engine = MagicMock()
    mock_state = create_mock_agent_state(
        question="Phí duy trì tài khoản MoMo là bao nhiêu?",
        answer="Ví MoMo hoàn toàn không thu phí duy trì tài khoản hàng tháng.",
    )
    mock_engine.run.return_value = mock_state

    app.state.agent_engine = mock_engine
    client = TestClient(app)

    payload = {"query": "Phí duy trì tài khoản MoMo là bao nhiêu?", "session_id": "stream-sess-1"}
    response = client.post("/api/v1/chat/stream", json=payload)

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    # Parse SSE stream text lines
    events: list[dict[str, Any]] = []
    lines = response.text.strip().split("\n\n")
    for block in lines:
        if block.startswith("data: "):
            json_str = block[len("data: ") :]
            event_obj = json.loads(json_str)
            events.append(event_obj)

    event_types = [e["event"] for e in events]
    assert "start" in event_types
    assert "node" in event_types
    assert "token" in event_types
    assert "citations" in event_types
    assert "done" in event_types

    # Verify done event contents
    done_event = next(e for e in events if e["event"] == "done")
    assert "không thu phí duy trì" in done_event["answer"]
    assert done_event["is_grounded"] is True

    print(f"PASS: test_chat_stream_endpoint (streamed {len(events)} events)")


# ==============================================================================
# 8. Uninitialized Service Error Handling Tests
# ==============================================================================

def test_uninitialized_services_return_503():
    """Verify all protected endpoints return HTTP 503 when app.state services are not initialized."""
    # Clear app.state
    app.state.agent_engine = None
    app.state.indexer = None
    app.state.asr_service = None
    app.state.vision_service = None

    client = TestClient(app)

    # Ingest 503
    r = client.post("/api/v1/ingest", json={})
    assert r.status_code == 503

    # Chat 503
    r = client.post("/api/v1/chat", json={"query": "Kiểm tra"})
    assert r.status_code == 503

    # Voice Chat 503
    wav_bytes = create_synthetic_wav_bytes(0.5)
    r = client.post("/api/v1/voice-chat", files={"file": ("test.wav", wav_bytes, "audio/wav")})
    assert r.status_code == 503

    # Multimodal Chat 503
    img_bytes = create_synthetic_image_bytes()
    r = client.post("/api/v1/multimodal-chat", files={"image": ("test.png", img_bytes, "image/png")})
    assert r.status_code == 503

    print("PASS: test_uninitialized_services_return_503")


# ==============================================================================
# Main Test Runner
# ==============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("RUNNING PHASE 4 AUTOMATED TEST SUITE: PRODUCTION FASTAPI BACKEND")
    print("=" * 70)

    test_pydantic_schemas_validation()
    test_root_endpoint()
    test_health_endpoint()
    test_health_endpoint_degraded()
    test_ingest_endpoint_success()
    test_ingest_endpoint_failure_handling()
    test_chat_endpoint_success()
    test_chat_endpoint_validation_error()
    test_voice_chat_endpoint_success()
    test_voice_chat_empty_file_error()
    test_voice_chat_silence_handling()
    test_multimodal_chat_endpoint_with_image_and_text()
    test_multimodal_chat_endpoint_with_image_and_audio()
    test_multimodal_chat_empty_image_error()
    test_chat_stream_endpoint()
    test_uninitialized_services_return_503()

    print("=" * 70)
    print("ALL PHASE 4 FASTAPI BACKEND TESTS PASSED SUCCESSFULLY! (16/16)")
    print("=" * 70)
