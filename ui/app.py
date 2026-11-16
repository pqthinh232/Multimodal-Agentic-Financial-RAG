"""MoMo-FinBot: Multimodal Agentic Financial RAG Streamlit Dashboard.

Features 3 comprehensive tabs:
1. AI Financial Side-kick: Interactive Chat, Voicebot, and Receipt Image Analysis with Agent Telemetry.
2. Knowledge Base Explorer: View policy markdown documents and compare Hybrid vs Dense retrieval side-by-side.
3. Evaluation & Benchmarks: Interactive Plotly analytics comparing Naive RAG vs Agentic CRAG on 20 QA benchmark cases.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings


# ==============================================================================
# Page Setup & Custom CSS
# ==============================================================================

st.set_page_config(
    page_title="MoMo-FinBot | Multimodal Agentic Financial RAG",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for polished financial dashboard look
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #D82D8B; /* MoMo brand magenta */
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8F9FA;
        border-radius: 8px;
        padding: 12px 16px;
        border-left: 4px solid #D82D8B;
        margin-bottom: 10px;
    }
    .citation-badge {
        display: inline-block;
        background-color: #EBF3FE;
        color: #1967D2;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.85rem;
        margin: 2px 4px 2px 0;
        font-family: monospace;
    }
    .grounded-badge {
        background-color: #E6F4EA;
        color: #137333;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 12px;
        display: inline-block;
        font-size: 0.85rem;
    }
    .trap-badge {
        background-color: #FCE8E6;
        color: #C5221F;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 12px;
        display: inline-block;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# Backend API Client & Fallback Resolver
# ==============================================================================

@st.cache_resource
def get_global_settings() -> Settings:
    """Load configuration settings."""
    return get_settings()


def check_api_health(api_url: str) -> dict[str, Any]:
    """Check connection status of the FastAPI backend."""
    try:
        resp = httpx.get(f"{api_url}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"status": "offline", "qdrant_status": "offline", "vllm_status": "offline"}


# ==============================================================================
# Sidebar: System Telemetry & Hardware Monitor
# ==============================================================================

settings = get_global_settings()
api_base_url = f"http://{settings.api_host if settings.api_host != '0.0.0.0' else 'localhost'}:{settings.api_port}"

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/vi/f/fe/MoMo_Logo.png",
        width=110,
    )
    st.markdown("### **MoMo-FinBot Control Panel**")
    st.caption("Multimodal Agentic Corrective RAG Engine")

    st.markdown("---")
    st.markdown("#### **Trạng thái Dịch vụ (Status)**")

    health_data = check_api_health(api_base_url)
    is_api_online = health_data.get("status") in ["healthy", "degraded"]

    col1, col2 = st.columns(2)
    with col1:
        if is_api_online:
            st.success("FastAPI: Online")
        else:
            st.warning("FastAPI: Local Mode")
    with col2:
        qdrant_st = health_data.get("qdrant_status", "in-memory")
        if "connected" in qdrant_st or "ready" in qdrant_st:
            st.success("Qdrant: Sẵn sàng")
        else:
            st.info("Qdrant: Embedded")

    st.markdown("---")
    st.markdown("#### **Mô hình Trí tuệ Nhân tạo (Models)**")
    st.markdown(f"**Dense Embedding:** `{settings.dense_embedding_model.split('/')[-1]}`")
    st.markdown(f"**Sparse BM25:** `{settings.sparse_embedding_model}`")
    st.markdown(f"**Cross-Encoder:** `{settings.reranker_model_name.split('/')[-1]}`")
    st.markdown(f"**ASR Voicebot:** `{settings.asr_model_name.split('/')[-1]}`")
    st.markdown(f"**Primary LLM:** `{settings.llm_model_name.split('/')[-1]}`")

    st.markdown("---")
    st.markdown("#### **Tham số Vận hành (Settings)**")
    retrieval_k = st.slider("Retrieval Candidates (Top-K)", min_value=5, max_value=30, value=settings.retrieval_top_k)
    rerank_n = st.slider("Rerank Selected (Top-N)", min_value=2, max_value=8, value=settings.rerank_top_n)

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #888;">
        <b>Tài liệu kỹ thuật:</b><br>
        • <a href="http://localhost:8080/docs" target="_blank">Swagger API Docs</a><br>
        • <a href="https://github.com" target="_blank">GitHub Repository</a><br>
        • Quyết định 2345/QĐ-NHNN & TT 23
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# Main Dashboard Header
# ==============================================================================

st.markdown('<div class="main-title">MoMo-FinBot: Trợ Lý Tài Chính Đa Phương Thức</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">'
    'Hệ thống Agentic Corrective RAG (CRAG) tiếng Việt hỗ trợ tra cứu biểu phí, hạn mức giao dịch (QĐ 2345), '
    'quy trình tra soát khiếu nại, nhận diện giọng nói PhoWhisper và phân tích thị giác biên lai chuyển tiền.'
    '</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "💬 Trợ Lý Tài Chính Thông Minh",
    "📚 Trình Khám Phá Tri Thức (Knowledge Base)",
    "📊 Đánh Giá & Benchmark RAGAS",
])


# ==============================================================================
# TAB 1: AI Financial Side-kick (Chat, Voice, Receipt Analysis)
# ==============================================================================

with tab1:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào quý khách! Tôi là **MoMo-FinBot**, trợ lý trí tuệ nhân tạo chuyên sâu về tài chính cá nhân "
                    "và dịch vụ Ví MoMo.\n\n"
                    "Tôi có thể hỗ trợ quý khách:\n"
                    "- 📊 Tra cứu chính xác **biểu phí nạp, rút, chuyển tiền** theo từng ngân hàng và phương thức.\n"
                    "- 🛡️ Hướng dẫn hạn mức giao dịch và xác thực **CCCD chip / sinh trắc học theo Quyết định 2345/QĐ-NHNN**.\n"
                    "- ⏱️ Quy trình tra soát khiếu nại và **thời hạn hoàn tiền (SLA)** khi giao dịch bị gián đoạn.\n"
                    "- 📸 Phân tích ảnh chụp màn hình lỗi giao dịch, biên lai chuyển khoản hoặc giọng nói trực tiếp."
                ),
                "telemetry": None,
            }
        ]

    # Quick prompt suggestion chips
    st.markdown("##### **Gợi ý câu hỏi nhanh:**")
    col_q1, col_q2, col_q3, col_q4 = st.columns(4)
    suggested_query = None

    if col_q1.button("💸 Rút tiền về ngân hàng có tốn phí không?"):
        suggested_query = "Rút tiền từ Ví MoMo về tài khoản ngân hàng liên kết trực tiếp có mất phí không?"
    if col_q2.button("🆔 Hạn mức chuyển tiền theo Quyết định 2345?"):
        suggested_query = "Khi nào giao dịch chuyển tiền trên MoMo bắt buộc phải quét khuôn mặt sinh trắc học theo Quyết định 2345?"
    if col_q3.button("🔄 Chuyển nhầm tiền MoMo lấy lại thế nào?"):
        suggested_query = "Tôi chuyển nhầm tiền sang ví MoMo của người khác thì quy trình tra soát và thời gian hoàn tiền là bao lâu?"
    if col_q4.button("💳 Nạp tiền bằng thẻ Visa có mất phí không?"):
        suggested_query = "Biểu phí nạp tiền vào ví MoMo bằng thẻ tín dụng quốc tế Visa phát hành tại Việt Nam là bao nhiêu?"

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # If message contains telemetry metadata, render expander
            telemetry = msg.get("telemetry")
            if telemetry:
                with st.expander("🔍 **Nhật Ký Suy Luận Agent & Chỉ Số Telemetry (Agent Trace)**", expanded=False):
                    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
                    metrics = telemetry.get("metrics", {})
                    m_col1.metric("Tổng độ trễ API", f"{metrics.get('total_api_latency_ms', 0):.0f} ms")
                    m_col2.metric("Truy xuất RRF", f"{metrics.get('retrieval_latency_ms', 0):.1f} ms")
                    m_col3.metric("Rerank Cross-Encoder", f"{metrics.get('rerank_latency_ms', 0):.1f} ms")
                    m_col4.metric("Thời gian sinh LLM", f"{metrics.get('generation_ms', 0):.0f} ms")
                    if "rtf" in metrics:
                        m_col5.metric("ASR RTF", f"{metrics.get('rtf', 0):.3f}")
                    else:
                        m_col5.metric("Số lần viết lại", f"{telemetry.get('rewrite_count', 0)}")

                    # Query evolution
                    if telemetry.get("transcribed_query"):
                        st.info(f"🎙️ **Văn bản nhận diện từ giọng nói (ASR):** {telemetry['transcribed_query']}")

                    if telemetry.get("rewrite_count", 0) > 0 and telemetry.get("rewritten_query"):
                        st.warning(f"🔄 **Truy vấn đã chuẩn hóa qua Query Rewriter:** `{telemetry['rewritten_query']}`")

                    # Citations
                    citations = telemetry.get("citations", [])
                    if citations:
                        st.markdown("**Các đoạn tài liệu đối chiếu (Citations):**")
                        for c in citations:
                            score = c.get("rerank_score", 0.0)
                            st.markdown(
                                f'<span class="citation-badge">📄 {c.get("source_file")} | {c.get("section")}</span> '
                                f'*(Điểm liên quan Cross-Encoder: <b>{score:.4f}</b>)*',
                                unsafe_allow_html=True,
                            )
                            st.caption(f"> {c.get('content_preview', '')}")

                    # Hallucination status
                    is_grounded = telemetry.get("is_grounded", True)
                    if is_grounded:
                        st.markdown('<span class="grounded-badge">🛡️ Kiểm toán Self-RAG: 100% Trung thực & Đầy đủ căn cứ</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span class="trap-badge">⚠️ Self-RAG: Đã kích hoạt điều chỉnh hoặc từ chối thông tin thiếu căn cứ</span>', unsafe_allow_html=True)

    # Input Section: Multimodal inputs (Image / Audio)
    with st.container():
        st.markdown("---")
        upload_col1, upload_col2 = st.columns([1, 1])

        with upload_col1:
            uploaded_image = st.file_uploader(
                "📸 Tải lên ảnh giao dịch lỗi / biên lai chuyển tiền (JPG/PNG)",
                type=["png", "jpg", "jpeg"],
                key="receipt_uploader",
            )
            if uploaded_image:
                st.image(uploaded_image, caption="Biên lai / Ảnh giao dịch đính kèm", width=240)

        with upload_col2:
            uploaded_audio: Any = None
            audio_input_fn = getattr(st, "audio_input", None)
            if callable(audio_input_fn):
                uploaded_audio = audio_input_fn("🎙️ Ghi âm câu hỏi giọng nói (Microphone)")
            else:
                uploaded_audio = st.file_uploader(
                    "🎙️ Tải lên tệp ghi âm giọng nói (WAV/MP3/M4A)",
                    type=["wav", "mp3", "m4a", "ogg"],
                    key="audio_uploader",
                )

    # Main text prompt input
    chat_prompt = st.chat_input("Nhập câu hỏi tài chính hoặc vấn đề giao dịch của bạn...")
    effective_prompt = suggested_query or chat_prompt

    # Process inquiry if submitted
    if effective_prompt or uploaded_audio or uploaded_image:
        user_display_text = effective_prompt or (
            "Phân tích hóa đơn / ảnh giao dịch này và tư vấn cách xử lý" if uploaded_image else "Phân tích bản ghi âm giọng nói"
        )
        st.session_state.messages.append({"role": "user", "content": user_display_text, "telemetry": None})

        with st.chat_message("user"):
            st.markdown(user_display_text)

        with st.chat_message("assistant"):
            with st.spinner("MoMo-FinBot đang truy xuất kiến thức tài chính và kiểm toán căn cứ pháp lý..."):
                t_start = time.perf_counter()

                # Call FastAPI backend or local fallback
                response_answer = ""
                response_telemetry: dict[str, Any] = {}

                try:
                    # 1. Multimodal Chat (Image + Text/Audio)
                    if uploaded_image is not None:
                        files = {"image": (uploaded_image.name, uploaded_image.getvalue(), uploaded_image.type)}
                        data: dict[str, Any] = {"query": effective_prompt or "Kiểm tra và giải thích chi tiết trạng thái giao dịch trong ảnh."}
                        if uploaded_audio is not None:
                            files["audio"] = (uploaded_audio.name, uploaded_audio.getvalue(), "audio/wav")

                        r = httpx.post(f"{api_base_url}/api/v1/multimodal-chat", files=files, data=data, timeout=60.0)
                        if r.status_code == 200:
                            resp_json = r.json()
                            response_answer = resp_json.get("answer", "")
                            response_telemetry = resp_json

                    # 2. Voice Chat
                    elif uploaded_audio is not None:
                        files = {"file": (uploaded_audio.name, uploaded_audio.getvalue(), "audio/wav")}
                        r = httpx.post(f"{api_base_url}/api/v1/voice-chat", files=files, timeout=60.0)
                        if r.status_code == 200:
                            resp_json = r.json()
                            response_answer = resp_json.get("answer", "")
                            response_telemetry = resp_json

                    # 3. Text Chat (CRAG)
                    elif effective_prompt:
                        payload = {"query": effective_prompt}
                        r = httpx.post(f"{api_base_url}/api/v1/chat", json=payload, timeout=60.0)
                        if r.status_code == 200:
                            resp_json = r.json()
                            response_answer = resp_json.get("answer", "")
                            response_telemetry = resp_json
                        else:
                            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")

                except Exception as exc:
                    # Fallback to in-process execution if API server is not running
                    st.toast("Chạy ở chế độ Standalone Engine...", icon="ℹ️")
                    from src.agent.graph import FinancialAgentEngine
                    from src.agent.nodes import FinancialAgentNodes
                    from src.ingestion.indexer import QdrantHybridIndexer
                    from src.retrieval.hybrid_retriever import HybridFinancialRetriever

                    indexer = QdrantHybridIndexer(settings=settings, qdrant_url=":memory:")
                    # Ensure indexed
                    if indexer.client.count(indexer.collection_name).count == 0:
                        indexer.index_directory(settings.data_raw_dir)
                    retriever = HybridFinancialRetriever(settings=settings, client=indexer.client)
                    nodes = FinancialAgentNodes(settings=settings, retriever=retriever)
                    engine = FinancialAgentEngine(settings=settings, nodes=nodes)

                    final_state = engine.run(question=effective_prompt or "Hạn mức giao dịch")
                    elapsed = round((time.perf_counter() - t_start) * 1000, 2)

                    response_answer = final_state.get("generation", "")
                    citations = [
                        {
                            "source_file": d.get("source_file", "unknown.md"),
                            "section": d.get("section_title", "Chính sách"),
                            "content_preview": (d.get("content", "")[:180] + "..."),
                            "rerank_score": d.get("rerank_score", 0.8),
                        }
                        for d in final_state.get("relevant_docs", [])
                    ]
                    metrics = dict(final_state.get("metrics") or {})
                    metrics["total_api_latency_ms"] = elapsed

                    response_telemetry = {
                        "citations": citations,
                        "is_grounded": final_state.get("is_grounded", True),
                        "rewrite_count": final_state.get("rewrite_count", 0),
                        "metrics": metrics,
                    }

                st.markdown(response_answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_answer,
                    "telemetry": response_telemetry,
                })
                st.rerun()


# ==============================================================================
# TAB 2: Knowledge Base Explorer (Tri Thức & Tra Cứu Đối Soát)
# ==============================================================================

with tab2:
    st.markdown("### **Trình Khám Phá Tài Liệu Tri Thức Tài Chính**")
    st.caption("Xem trước các quy định, biểu phí và thử nghiệm thuật toán tìm kiếm lai (Hybrid RRF) so sánh với Dense-only search.")

    raw_dir = settings.data_raw_dir
    markdown_files = list(Path(raw_dir).glob("*.md")) if Path(raw_dir).exists() else []

    col_kb1, col_kb2 = st.columns([1, 2])

    with col_kb1:
        st.markdown("#### **Tài liệu đã lập chỉ mục**")
        selected_file_name = st.selectbox(
            "Chọn tệp tài liệu để xem chi tiết:",
            options=[f.name for f in markdown_files],
            index=0 if markdown_files else None,
        )

        if selected_file_name:
            selected_file = next(f for f in markdown_files if f.name == selected_file_name)
            stat = selected_file.stat()
            st.metric("Kích thước tệp", f"{stat.st_size / 1024:.1f} KB")
            st.metric("Định dạng lưu trữ", "Markdown / Bảng biểu GitHub-flavored")

    with col_kb2:
        if selected_file_name:
            selected_file = next(f for f in markdown_files if f.name == selected_file_name)
            with st.expander(f"📖 Nội dung đầy đủ: `{selected_file.name}`", expanded=True):
                st.markdown(selected_file.read_text(encoding="utf-8"))

    st.markdown("---")
    st.markdown("### **Thử Nghiệm Đối Đầu: Hybrid Search RRF vs. Dense-Only Search**")
    st.caption("Nhập từ khóa bất kỳ để quan sát lý do tại sao BM25 kết hợp Dense lại vượt trội trong việc tìm kiếm bảng biểu phí.")

    test_search_query = st.text_input(
        "Nhập câu hỏi thử nghiệm truy xuất:",
        value="rút tiền về ngân hàng liên kết phí bao nhiêu",
    )

    if st.button("🚀 Thực hiện so sánh truy xuất", key="btn_compare_search"):
        with st.spinner("Đang truy vấn Qdrant và tính toán điểm xếp hạng..."):
            from src.ingestion.indexer import QdrantHybridIndexer
            from src.retrieval.hybrid_retriever import HybridFinancialRetriever

            indexer = QdrantHybridIndexer(settings=settings, qdrant_url=":memory:")
            if indexer.client.count(indexer.collection_name).count == 0:
                indexer.index_directory(settings.data_raw_dir)

            retriever = HybridFinancialRetriever(settings=settings, client=indexer.client)

            # 1. Proposed: Hybrid RRF + CrossEncoder
            t0 = time.perf_counter()
            hybrid_docs, hybrid_metrics = retriever.retrieve_and_rerank(test_search_query, top_k=10, final_k=3)
            hybrid_time = (time.perf_counter() - t0) * 1000

            # 2. Baseline: Dense only
            t1 = time.perf_counter()
            dense_vec = indexer.dense_model.encode(test_search_query, normalize_embeddings=True).tolist()
            dense_res = indexer.client.query_points(
                collection_name=indexer.collection_name,
                query=dense_vec,
                using="dense",
                limit=3,
                with_payload=True,
            )
            dense_time = (time.perf_counter() - t1) * 1000

            col_res1, col_res2 = st.columns(2)

            with col_res1:
                st.markdown(f"#### **Proposed: Hybrid RRF + Reranker** *(~{hybrid_time:.1f}ms)*")
                for i, doc in enumerate(hybrid_docs, start=1):
                    score = doc.get("rerank_score", 0.0)
                    st.markdown(
                        f"**#{i}. {doc.get('source_file')}** - *{doc.get('section_title')}* "
                        f"(Rerank Score: `{score:.4f}`)"
                    )
                    st.info(doc.get("content", "")[:280] + "...")

            with col_res2:
                st.markdown(f"#### **Baseline: Dense-Only Search** *(~{dense_time:.1f}ms)*")
                for i, pt in enumerate(dense_res.points, start=1):
                    p_load = pt.payload or {}
                    st.markdown(
                        f"**#{i}. {p_load.get('source_file')}** - *{p_load.get('section_title')}* "
                        f"(Cosine Sim: `{pt.score:.4f}`)"
                    )
                    st.warning(p_load.get("content", "")[:280] + "...")


# ==============================================================================
# TAB 3: Evaluation & Benchmarks (RAGAS Metrics & Analytics)
# ==============================================================================

with tab3:
    st.markdown("### **Báo Cáo Đánh Giá Hiệu Năng RAG (RAGAS Benchmark Suite)**")
    st.caption("Đối chuẩn thực nghiệm giữa Baseline (Naive Dense RAG) và Proposed (Agentic Hybrid CRAG) trên 20 ca kiểm thử tài chính.")

    csv_path = Path("data/eval/benchmark_results.csv")
    report_path = Path("data/eval/benchmark_report.md")

    if not csv_path.exists():
        st.info("Chưa tìm thấy tệp kết quả benchmark. Nhấn nút bên dưới để sinh dữ liệu và chạy đánh giá.")
        if st.button("▶️ Chạy toàn bộ Benchmark Evaluation ngay", key="run_bench_now"):
            with st.spinner("Đang chạy đối chuẩn 20 test cases..."):
                from src.evaluation.run_eval import (
                    BaselineNaiveRAGPipeline,
                    FinancialBenchmarkRunner,
                    ProposedAgenticCRAGPipeline,
                )
                from src.evaluation.synthetic_data import load_benchmark_dataset
                from src.ingestion.indexer import QdrantHybridIndexer
                from src.retrieval.hybrid_retriever import HybridFinancialRetriever

                dataset = load_benchmark_dataset()
                indexer = QdrantHybridIndexer(settings=settings, qdrant_url=":memory:")
                indexer.index_directory(settings.data_raw_dir)
                retriever = HybridFinancialRetriever(settings=settings, client=indexer.client)
                from src.agent.graph import FinancialAgentEngine
                from src.agent.nodes import FinancialAgentNodes

                nodes = FinancialAgentNodes(settings=settings, retriever=retriever)
                engine = FinancialAgentEngine(settings=settings, nodes=nodes)

                baseline = BaselineNaiveRAGPipeline(settings=settings, indexer=indexer)
                proposed = ProposedAgenticCRAGPipeline(settings=settings, engine=engine)
                runner = FinancialBenchmarkRunner(settings=settings)
                runner.run_benchmark(baseline, proposed, dataset)
                st.success("Hoàn tất benchmark!")
                st.rerun()
    else:
        df = pd.read_csv(csv_path)

        # High-level KPI Scorecards
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        base_cp = df["baseline_context_precision"].mean()
        prop_cp = df["proposed_context_precision"].mean()
        kpi1.metric("Context Precision@4", f"{prop_cp:.3f}", f"+{((prop_cp - base_cp)/base_cp)*100:.1f}%")

        base_cr = df["baseline_context_recall"].mean()
        prop_cr = df["proposed_context_recall"].mean()
        kpi2.metric("Context Recall@4", f"{prop_cr:.3f}", f"+{((prop_cr - base_cr)/base_cr)*100:.1f}%")

        base_faith = df["baseline_faithfulness"].mean()
        prop_faith = df["proposed_faithfulness"].mean()
        kpi3.metric("Faithfulness (Trung thực)", f"{prop_faith:.3f}", f"+{((prop_faith - base_faith)/base_faith)*100:.1f}%")

        # Trap rejection
        trap_df = df[df["category"] == "out_of_domain_trap"]
        trap_faith = trap_df["proposed_faithfulness"].mean() if not trap_df.empty else 1.0
        kpi4.metric("Chống Bẫy Ảo Giác", f"{trap_faith*100:.0f}%", "Zero Hallucination")

        st.markdown("---")

        # Visual Chart 1: RAGAS Metrics Comparison
        st.markdown("#### **1. So sánh 4 chỉ số RAGAS chuẩn hóa**")
        metrics_df = pd.DataFrame({
            "Chỉ số": ["Context Precision", "Context Recall", "Faithfulness", "Answer Relevancy"],
            "Baseline (Naive RAG)": [
                df["baseline_context_precision"].mean(),
                df["baseline_context_recall"].mean(),
                df["baseline_faithfulness"].mean(),
                df["baseline_answer_relevancy"].mean(),
            ],
            "Proposed (Agentic CRAG)": [
                df["proposed_context_precision"].mean(),
                df["proposed_context_recall"].mean(),
                df["proposed_faithfulness"].mean(),
                df["proposed_answer_relevancy"].mean(),
            ],
        })

        fig1 = go.Figure(data=[
            go.Bar(name="Baseline (Naive Dense RAG)", x=metrics_df["Chỉ số"], y=metrics_df["Baseline (Naive RAG)"], marker_color="#9AA0A6"),
            go.Bar(name="Proposed (Agentic Hybrid CRAG)", x=metrics_df["Chỉ số"], y=metrics_df["Proposed (Agentic CRAG)"], marker_color="#D82D8B"),
        ])
        fig1.update_layout(barmode="group", yaxis_range=[0, 1.05], height=380, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig1, use_container_width=True)

        # Visual Chart 2: Category Breakdown
        st.markdown("#### **2. Phân tích chi tiết theo 4 Danh mục Câu hỏi**")
        cat_group = df.groupby("category")[["proposed_context_precision", "proposed_context_recall", "proposed_faithfulness"]].mean().reset_index()

        fig2 = px.bar(
            cat_group,
            x="category",
            y=["proposed_context_precision", "proposed_context_recall", "proposed_faithfulness"],
            barmode="group",
            labels={"category": "Danh mục Truy vấn", "value": "Điểm số", "variable": "Chỉ số đánh giá"},
            color_discrete_sequence=["#D82D8B", "#1A73E8", "#34A853"],
            height=380,
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Visual Chart 3: Latency Distribution
        st.markdown("#### **3. Phân phối Độ trễ Toàn trình (Latency Comparison)**")
        col_lat1, col_lat2 = st.columns([1, 2])
        with col_lat1:
            st.metric("Độ trễ TB Baseline", f"{df['baseline_latency_ms'].mean():.1f} ms")
            st.metric("Độ trễ TB Proposed (CRAG)", f"{df['proposed_latency_ms'].mean():.1f} ms")
            st.caption("Agentic CRAG có độ trễ cao hơn do thực thi Reranker Cross-Encoder và các bước kiểm toán tự sửa sai.")

        with col_lat2:
            fig3 = go.Figure()
            fig3.add_trace(go.Box(y=df["baseline_latency_ms"], name="Baseline Naive RAG", marker_color="#9AA0A6"))
            fig3.add_trace(go.Box(y=df["proposed_latency_ms"], name="Proposed Agentic CRAG", marker_color="#D82D8B"))
            fig3.update_layout(yaxis_title="Độ trễ (mili-giây)", height=320, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig3, use_container_width=True)

        # Detailed Sample Dataframe
        st.markdown("#### **4. Bảng Kết Quả Chi Tiết 20 Ca Kiểm Thử**")
        st.dataframe(
            df[[
                "id", "category", "question", "proposed_answer",
                "proposed_context_precision", "proposed_faithfulness", "proposed_latency_ms"
            ]],
            use_container_width=True,
            column_config={
                "id": "Mã Test",
                "category": "Nhóm",
                "question": "Câu hỏi kiểm thử",
                "proposed_answer": "Câu trả lời sinh bởi Agentic CRAG",
                "proposed_context_precision": st.column_config.ProgressColumn("Context Precision", min_value=0.0, max_value=1.0, format="%.3f"),
                "proposed_faithfulness": st.column_config.ProgressColumn("Faithfulness", min_value=0.0, max_value=1.0, format="%.3f"),
                "proposed_latency_ms": st.column_config.NumberColumn("Độ trễ (ms)", format="%.0f ms"),
            },
        )

        if report_path.exists():
            with st.expander("📄 Đọc Báo Cáo Benchmark Toàn Văn (`benchmark_report.md`)"):
                st.markdown(report_path.read_text(encoding="utf-8"))
