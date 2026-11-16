"""Production FastAPI backend for MoMo-FinBot multimodal agentic RAG."""

from __future__ import annotations

import datetime
import io
import json
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

import httpx
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from starlette.responses import StreamingResponse

from src.agent.graph import FinancialAgentEngine
from src.agent.nodes import FinancialAgentNodes
from src.agent.state import AgentState
from src.api.schemas import (
    AgentTraceStep,
    ChatRequest,
    ChatResponse,
    Citation,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)
from src.config import Settings, get_settings
from src.ingestion.indexer import QdrantHybridIndexer
from src.multimodal.asr_service import VietnameseASRService
from src.multimodal.vision_service import FinancialVisionService
from src.retrieval.hybrid_retriever import HybridFinancialRetriever


def extract_citations_from_docs(docs: list[dict[str, Any]]) -> list[Citation]:
    """Extract unique, structured citations from retrieved/relevant document chunks."""
    citations: list[Citation] = []
    seen = set()
    for d in docs:
        key = (d.get("source_file", ""), d.get("section_title", ""))
        if key in seen:
            continue
        seen.add(key)
        raw_text = str(d.get("content") or d.get("text") or "").strip()
        preview = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
        citations.append(
            Citation(
                source_file=str(d.get("source_file", "unknown.md")),
                section=str(d.get("section_title", "Quy định chung")),
                content_preview=preview,
                rerank_score=round(float(d.get("rerank_score", 0.0)), 4),
            )
        )
    return citations


def build_agent_trace_steps(final_state: AgentState) -> list[AgentTraceStep]:
    """Construct structured agent execution step traces from pipeline state."""
    metrics = final_state.get("metrics") or {}
    steps: list[AgentTraceStep] = []

    # 1. Retrieval
    retrieval_ms = float(metrics.get("retrieval_latency_ms", 0.0))
    retrieved_count = len(final_state.get("retrieved_docs", []))
    steps.append(
        AgentTraceStep(
            node_name="retrieve",
            detail=f"Truy xuất {retrieved_count} đoạn tài liệu ứng viên qua Qdrant Hybrid RRF Search",
            duration_ms=retrieval_ms,
        )
    )

    # 2. Rerank & Grading
    rerank_ms = float(metrics.get("rerank_latency_ms", 0.0))
    relevant_count = len(final_state.get("relevant_docs", []))
    steps.append(
        AgentTraceStep(
            node_name="grade_documents",
            detail=f"Cross-Encoder rerank và chọn lọc {relevant_count} đoạn tài liệu phù hợp trực tiếp",
            duration_ms=rerank_ms,
        )
    )

    # 3. Query Rewriting (if triggered)
    rewrite_count = int(final_state.get("rewrite_count", 0))
    if rewrite_count > 0:
        steps.append(
            AgentTraceStep(
                node_name="rewrite_query",
                detail=f"Tối ưu hóa câu hỏi tài chính (Lần {rewrite_count}): '{final_state.get('question')}'",
                duration_ms=0.0,
            )
        )

    # 4. Generation
    gen_ms = float(metrics.get("generation_ms", 0.0))
    steps.append(
        AgentTraceStep(
            node_name="generate_answer",
            detail="Tổng hợp câu trả lời tư vấn tài chính tiếng Việt chuẩn xác kèm trích dẫn nguồn",
            duration_ms=gen_ms,
        )
    )

    # 5. Hallucination Check
    is_grounded = bool(final_state.get("is_grounded", True))
    steps.append(
        AgentTraceStep(
            node_name="check_hallucination",
            detail="Kiểm toán số liệu Self-RAG: "
            + ("Đầy đủ căn cứ, không có số liệu sai lệch" if is_grounded else "Phát hiện nội dung chưa đủ căn cứ"),
            duration_ms=0.0,
        )
    )

    return steps


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan context manager warming up ML models and core engines once at startup."""
    logger.info("Initializing MoMo-FinBot services and warming up models...")
    settings = get_settings()

    # 1. Warm up Qdrant Indexer
    logger.info("Warming up Qdrant Hybrid Indexer...")
    indexer = QdrantHybridIndexer(settings=settings)

    # 2. Warm up Retriever and Cross-Encoder Reranker
    logger.info("Warming up Hybrid Financial Retriever and Reranker...")
    retriever = HybridFinancialRetriever(settings=settings, client=indexer.client)

    # 3. Warm up LangGraph Engine
    logger.info("Compiling and warming up Financial Corrective RAG (CRAG) Agent Engine...")
    nodes = FinancialAgentNodes(settings=settings, retriever=retriever)
    agent_engine = FinancialAgentEngine(settings=settings, nodes=nodes)

    # 4. Warm up Vietnamese PhoWhisper ASR
    logger.info("Warming up Vietnamese ASR Service (PhoWhisper)...")
    asr_service = VietnameseASRService(settings=settings)

    # 5. Warm up Financial Vision Service
    logger.info("Initializing Financial Vision Service...")
    vision_service = FinancialVisionService(settings=settings)

    # Bind active services to application state
    app.state.settings = settings
    app.state.indexer = indexer
    app.state.retriever = retriever
    app.state.agent_engine = agent_engine
    app.state.asr_service = asr_service
    app.state.vision_service = vision_service

    logger.info("MoMo-FinBot services warmed up and ready to serve requests.")
    yield
    logger.info("Shutting down MoMo-FinBot services...")


# Initialize FastAPI Application
app = FastAPI(
    title="MoMo-FinBot: Multimodal Agentic Financial RAG API",
    description="Production-grade Corrective RAG (CRAG) API for Vietnamese Financial Services and E-Wallets.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", summary="API Root", tags=["System"])
async def root() -> dict[str, Any]:
    """Return welcome message and system status overview."""
    return {
        "service": "MoMo-FinBot Multimodal Agentic Financial RAG API",
        "status": "online",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse, summary="System Health & Hardware Status", tags=["System"])
async def health_check() -> HealthResponse:
    """Return health status of Qdrant Vector DB, vLLM endpoint, and GPU/CPU hardware utilization."""
    settings: Settings = getattr(app.state, "settings", get_settings())

    # Check Qdrant connectivity
    qdrant_status = "connected"
    try:
        indexer: Optional[QdrantHybridIndexer] = getattr(app.state, "indexer", None)
        if indexer is not None:
            indexer.client.get_collections()
        else:
            qdrant_status = "uninitialized"
    except Exception as exc:
        logger.warning(f"Qdrant health check failed: {exc}")
        qdrant_status = f"disconnected ({exc})"

    # Check vLLM connectivity
    vllm_status = "offline"
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            vllm_check_url = f"{settings.llm_base_url}/models"
            resp = await client.get(vllm_check_url)
            vllm_status = "reachable" if resp.status_code == 200 else f"degraded (HTTP {resp.status_code})"
    except Exception:
        vllm_status = "offline (endpoint unreachable)"

    # Hardware & GPU memory allocation
    if torch.cuda.is_available():
        gpu_info = {
            "device": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
        }
    else:
        gpu_info = {
            "device": "CPU",
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
        }

    overall_status = "healthy" if qdrant_status == "connected" else "degraded"

    return HealthResponse(
        status=overall_status,  # type: ignore[arg-type]
        qdrant_status=qdrant_status,
        vllm_status=vllm_status,
        gpu_memory=gpu_info,
        components={
            "indexer": "ready" if getattr(app.state, "indexer", None) else "uninitialized",
            "retriever": "ready" if getattr(app.state, "retriever", None) else "uninitialized",
            "agent_engine": "ready" if getattr(app.state, "agent_engine", None) else "uninitialized",
            "asr_service": "ready" if getattr(app.state, "asr_service", None) else "uninitialized",
            "vision_service": "ready" if getattr(app.state, "vision_service", None) else "uninitialized",
        },
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


@app.post("/api/v1/ingest", response_model=IngestResponse, summary="Ingest Financial Documents", tags=["Ingestion"])
async def ingest_documents(request: Optional[IngestRequest] = None) -> IngestResponse:
    """Trigger chunking, embedding generation, and Qdrant upsert for Vietnamese financial documents."""
    indexer: Optional[QdrantHybridIndexer] = getattr(app.state, "indexer", None)
    if indexer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Indexer service is not initialized.",
        )

    req = request or IngestRequest()
    target_dir = req.directory_path or str(indexer.settings.data_raw_dir)

    t0 = time.perf_counter()
    try:
        total_chunks = indexer.index_directory(target_dir, recreate_collection=req.force_recreate)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return IngestResponse(
            status="success",
            indexed_chunks_count=total_chunks,
            collection_name=indexer.collection_name,
            duration_ms=elapsed_ms,
            message=f"Đã lập chỉ mục thành công {total_chunks} chunks vào collection '{indexer.collection_name}'.",
        )
    except Exception as exc:
        logger.error(f"Ingestion failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quá trình nạp dữ liệu thất bại: {exc}",
        ) from exc


@app.post("/api/v1/chat", response_model=ChatResponse, summary="Text Financial Chat (CRAG)", tags=["Agent"])
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """Execute LangGraph Corrective RAG pipeline for customer support text queries."""
    engine: Optional[FinancialAgentEngine] = getattr(app.state, "agent_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent engine is not initialized.",
        )

    t0 = time.perf_counter()
    final_state: AgentState = engine.run(
        question=request.query,
        session_id=request.session_id,
    )
    total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    citations = extract_citations_from_docs(final_state.get("relevant_docs", []))
    trace_steps = build_agent_trace_steps(final_state)

    metrics = dict(final_state.get("metrics") or {})
    metrics["total_api_latency_ms"] = total_latency_ms

    return ChatResponse(
        answer=final_state.get("generation", ""),
        transcribed_query=None,
        extracted_vision_context=None,
        citations=citations,
        rewrite_count=final_state.get("rewrite_count", 0),
        is_grounded=final_state.get("is_grounded", True),
        metrics=metrics,
        trace_url=None,
        trace_steps=trace_steps,
    )


@app.post("/api/v1/voice-chat", response_model=ChatResponse, summary="Voice Financial Chat (ASR + CRAG)", tags=["Agent"])
async def voice_chat_endpoint(
    file: UploadFile = File(..., description="Tệp ghi âm giọng nói (WAV, MP3, OGG, WebM)"),
    session_id: Optional[str] = Form(None, description="Mã phiên hội thoại"),
) -> ChatResponse:
    """Accept audio recording, transcribe via PhoWhisper ASR, and execute the CRAG pipeline."""
    asr: Optional[VietnameseASRService] = getattr(app.state, "asr_service", None)
    engine: Optional[FinancialAgentEngine] = getattr(app.state, "agent_engine", None)

    if asr is None or engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ASR or Agent Engine service is not initialized.",
        )

    # 1. Read and transcribe audio bytes
    audio_bytes = await file.read()
    if len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp âm thanh trống (0 bytes). Vui lòng kiểm tra microphone hoặc tệp tải lên.",
        )

    t0 = time.perf_counter()
    try:
        asr_result = asr.transcribe(audio_bytes)
    except Exception as exc:
        logger.error(f"ASR transcription failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Không thể giải mã hoặc nhận diện âm thanh: {exc}",
        ) from exc

    transcribed_query = asr_result.get("text", "").strip()
    if not transcribed_query:
        return ChatResponse(
            answer="Hệ thống không phát hiện thấy giọng nói hoặc câu hỏi trong đoạn ghi âm của quý khách. "
            "Quý khách vui lòng thử lại với âm lượng to và rõ ràng hơn.",
            transcribed_query="",
            extracted_vision_context=None,
            citations=[],
            rewrite_count=0,
            is_grounded=True,
            metrics={
                "audio_duration_sec": asr_result.get("audio_duration_sec", 0.0),
                "asr_inference_time_sec": asr_result.get("inference_time_sec", 0.0),
                "rtf": asr_result.get("rtf", 0.0),
            },
            trace_url=None,
            trace_steps=[],
        )

    # 2. Execute CRAG state graph using transcribed text
    final_state: AgentState = engine.run(
        question=transcribed_query,
        session_id=session_id,
    )
    total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    citations = extract_citations_from_docs(final_state.get("relevant_docs", []))
    trace_steps = build_agent_trace_steps(final_state)

    # Merge ASR performance metrics with RAG metrics
    metrics = dict(final_state.get("metrics") or {})
    metrics.update(
        {
            "audio_duration_sec": asr_result.get("audio_duration_sec", 0.0),
            "asr_inference_time_sec": asr_result.get("inference_time_sec", 0.0),
            "rtf": asr_result.get("rtf", 0.0),
            "total_api_latency_ms": total_latency_ms,
        }
    )

    return ChatResponse(
        answer=final_state.get("generation", ""),
        transcribed_query=transcribed_query,
        extracted_vision_context=None,
        citations=citations,
        rewrite_count=final_state.get("rewrite_count", 0),
        is_grounded=final_state.get("is_grounded", True),
        metrics=metrics,
        trace_url=None,
        trace_steps=trace_steps,
    )


@app.post(
    "/api/v1/multimodal-chat",
    response_model=ChatResponse,
    summary="Multimodal Chat (Image/Receipt + Text/Audio + CRAG)",
    tags=["Agent"],
)
async def multimodal_chat_endpoint(
    image: UploadFile = File(..., description="Ảnh chụp màn hình lỗi giao dịch, biên lai chuyển khoản hoặc bảng phí"),
    query: Optional[str] = Form(None, description="Câu hỏi văn bản của người dùng (tùy chọn)"),
    audio: Optional[UploadFile] = File(None, description="Tệp âm thanh câu hỏi của người dùng (tùy chọn)"),
    session_id: Optional[str] = Form(None, description="Mã phiên hội thoại"),
) -> ChatResponse:
    """Analyze transaction screenshot via VLM/OCR and answer customer support inquiries grounded in policy docs."""
    vision: Optional[FinancialVisionService] = getattr(app.state, "vision_service", None)
    asr: Optional[VietnameseASRService] = getattr(app.state, "asr_service", None)
    engine: Optional[FinancialAgentEngine] = getattr(app.state, "agent_engine", None)

    if vision is None or engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vision or Agent Engine service is not initialized.",
        )

    t0 = time.perf_counter()

    # 1. Process Image
    image_bytes = await image.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp hình ảnh rỗng (0 bytes). Vui lòng chọn ảnh hợp lệ.",
        )

    receipt_info = vision.analyze_image(image_bytes)
    image_context = vision.format_as_image_context(receipt_info)

    # 2. Determine User Question (from Audio or Text or Default)
    transcribed_query: Optional[str] = None
    asr_metrics: dict[str, Any] = {}

    if audio is not None and asr is not None:
        audio_bytes = await audio.read()
        if len(audio_bytes) > 0:
            asr_res = asr.transcribe(audio_bytes)
            transcribed_query = asr_res.get("text", "").strip()
            asr_metrics = {
                "audio_duration_sec": asr_res.get("audio_duration_sec", 0.0),
                "asr_inference_time_sec": asr_res.get("inference_time_sec", 0.0),
                "rtf": asr_res.get("rtf", 0.0),
            }

    # Priority: explicit text query > transcribed audio query > default query
    effective_question = (
        query
        or transcribed_query
        or "Kiểm tra và giải thích chi tiết trạng thái giao dịch trong hình ảnh/hóa đơn này."
    )

    # 3. Execute LangGraph with multimodal image_context
    final_state: AgentState = engine.run(
        question=effective_question,
        image_context=image_context,
        session_id=session_id,
    )
    total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    citations = extract_citations_from_docs(final_state.get("relevant_docs", []))
    trace_steps = build_agent_trace_steps(final_state)

    metrics = dict(final_state.get("metrics") or {})
    metrics.update(asr_metrics)
    metrics["total_api_latency_ms"] = total_latency_ms

    return ChatResponse(
        answer=final_state.get("generation", ""),
        transcribed_query=transcribed_query,
        extracted_vision_context=receipt_info.model_dump(),
        citations=citations,
        rewrite_count=final_state.get("rewrite_count", 0),
        is_grounded=final_state.get("is_grounded", True),
        metrics=metrics,
        trace_url=None,
        trace_steps=trace_steps,
    )


@app.post("/api/v1/chat/stream", summary="SSE Streaming Financial Chat", tags=["Agent"])
async def chat_stream_endpoint(request: ChatRequest) -> StreamingResponse:
    """Stream LangGraph Corrective RAG node progress and final tokens via Server-Sent Events (SSE)."""
    engine: Optional[FinancialAgentEngine] = getattr(app.state, "agent_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent engine is not initialized.",
        )

    async def event_generator() -> AsyncGenerator[str, None]:
        # 1. Initial event
        yield f"data: {json.dumps({'event': 'start', 'session_id': request.session_id})}\n\n"

        # 2. Retrieval step event
        yield f"data: {json.dumps({'event': 'node', 'node': 'retrieve', 'detail': 'Đang truy xuất kiến thức tài chính qua Qdrant Hybrid RRF...'})}\n\n"

        # Execute agent engine
        final_state: AgentState = engine.run(
            question=request.query,
            session_id=request.session_id,
        )

        # 3. Grading & Rerank step event
        relevant_count = len(final_state.get("relevant_docs", []))
        grade_detail = f"Đã chọn lọc {relevant_count} đoạn điều khoản đối chiếu"
        yield f"data: {json.dumps({'event': 'node', 'node': 'grade_documents', 'detail': grade_detail})}\n\n"

        # 4. Stream answer tokens
        answer = final_state.get("generation", "")
        # Stream chunks of 4-6 words for smooth typewriter effect
        words = answer.split(" ")
        chunk_size = 4
        for i in range(0, len(words), chunk_size):
            token_chunk = " ".join(words[i : i + chunk_size]) + " "
            yield f"data: {json.dumps({'event': 'token', 'token': token_chunk})}\n\n"

        # 5. Citations event
        citations = extract_citations_from_docs(final_state.get("relevant_docs", []))
        citations_data = [c.model_dump() for c in citations]
        yield f"data: {json.dumps({'event': 'citations', 'citations': citations_data})}\n\n"

        # 6. Completed event
        metrics = final_state.get("metrics") or {}
        yield f"data: {json.dumps({'event': 'done', 'answer': answer, 'is_grounded': final_state.get('is_grounded', True), 'metrics': metrics})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
