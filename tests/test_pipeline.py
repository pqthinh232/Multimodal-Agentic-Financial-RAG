"""End-to-End Unit & Integration Test Suite for FinRAG Pipeline.

Verifies:
1. Markdown Chunker: Header splitting & strict table preservation (never splits rows).
2. Qdrant Hybrid Indexing & Retrieval: In-memory dense + sparse BM25 indexing.
3. Multimodal Vision Service: Receipt info extraction and markdown context formatting.
4. LangGraph CRAG State Machine: Routing logic (direct answer, query rewrite, safe fallback).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
from PIL import Image

from src.agent.graph import build_financial_crag_graph
from src.agent.nodes import FinancialAgentNodes
from src.agent.state import AgentState
from src.config import Settings
from src.ingestion.chunker import VietnameseDocumentChunker
from src.ingestion.indexer import QdrantHybridIndexer
from src.multimodal.vision_service import FinancialReceiptInfo, FinancialVisionService
from src.retrieval.hybrid_retriever import HybridFinancialRetriever


# ==============================================================================
# 1. Chunker & Table Preservation Tests
# ==============================================================================

def test_chunker_preserves_markdown_tables() -> None:
    """Ensure that financial markdown fee tables are kept contiguous and never split mid-row."""
    chunker = VietnameseDocumentChunker(chunk_size=300, chunk_overlap=50)

    sample_doc = """# BIỂU PHÍ DỊCH VỤ

Sau đây là bảng biểu phí chi tiết áp dụng cho khách hàng cá nhân:

| Mức Rút Tiền | Phí Dịch Vụ Áp Dụng | Hạn Mức Tối Đa |
| :--- | :--- | :--- |
| Từ 50.000 đến 1.000.000 VNĐ | 3.300 VNĐ / GD | 10.000.000 VNĐ |
| Trên 1.000.000 đến 5.000.000 VNĐ | 5.500 VNĐ / GD | 20.000.000 VNĐ |
| Trên 5.000.000 đến 20.000.000 VNĐ | 0.22% x Giá trị rút | 30.000.000 VNĐ |
| Trên 20.000.000 VNĐ | 0.33% x Giá trị rút | 50.000.000 VNĐ |

Lưu ý: Mọi giao dịch đều tuân thủ quy định hiện hành của Ngân hàng Nhà nước.
"""
    chunks = chunker.chunk_text(sample_doc, source_file="test_fees.md")

    assert len(chunks) >= 1
    # Verify all table rows are preserved across chunks without mid-row splitting
    all_content = "\n".join(c["content"] for c in chunks)
    assert "3.300 VNĐ / GD" in all_content
    assert "5.500 VNĐ / GD" in all_content
    assert "0.22% x Giá trị rút" in all_content
    assert "0.33% x Giá trị rút" in all_content

    # Verify that in every chunk containing table rows, rows start and end with | (not broken mid-row)
    for c in chunks:
        for line in c["content"].split("\n"):
            line = line.strip()
            if line.startswith("|"):
                assert line.endswith("|"), f"Table row was broken mid-row: '{line}'"


# ==============================================================================
# 2. Qdrant Hybrid Indexer & Retrieval Tests
# ==============================================================================

def test_in_memory_hybrid_indexer_and_retrieval() -> None:
    """Verify that in-memory Qdrant instance correctly indexes chunks and retrieves via RRF."""
    test_settings = Settings(
        qdrant_url=":memory:",
        qdrant_collection_name="test_pipeline_collection",
        retrieval_top_k=5,
        rerank_top_n=2,
    )

    indexer = QdrantHybridIndexer(settings=test_settings)
    chunker = VietnameseDocumentChunker(chunk_size=500, chunk_overlap=50)

    doc_text = """# QUY ĐỊNH HẠN MỨC GIAO DỊCH
Tài khoản Tier 2 đã xác thực NFC chip CCCD có hạn mức giao dịch tối đa 50.000.000 VNĐ / lần.
Hạn mức theo ngày tối đa là 100.000.000 VNĐ / ngày.
"""
    chunks = chunker.chunk_text(doc_text, source_file="test_ekyc.md")
    total_indexed = indexer.index_chunks(chunks)
    assert total_indexed == len(chunks)

    # Initialize retriever on same client
    retriever = HybridFinancialRetriever(
        settings=test_settings,
        client=indexer.client,
        collection_name=test_settings.qdrant_collection_name,
        dense_model=indexer.dense_model,
        sparse_model=indexer.sparse_model,
        top_k=5,
        final_k=2,
    )

    # Test hybrid retrieval with rerank
    docs, metrics = retriever.retrieve_and_rerank("Hạn mức Tier 2 NFC là bao nhiêu?")
    assert len(docs) >= 1
    assert "50.000.000 VNĐ" in docs[0]["content"]
    assert "retrieval_latency_ms" in metrics


# ==============================================================================
# 3. Multimodal Vision Service Tests
# ==============================================================================

def test_vision_service_regex_fallback_and_formatting() -> None:
    """Verify vision service fallback regex parsing and markdown context generation."""
    vision = FinancialVisionService()

    # Generate a small blank in-memory image
    img = Image.new("RGB", (200, 100), color=(255, 255, 255))
    info = vision._fallback_ocr_extraction(img)

    assert isinstance(info, FinancialReceiptInfo)
    assert info.extraction_source in ["ocr", "heuristic"]

    # Verify context formatting
    custom_info = FinancialReceiptInfo(
        transaction_id="MOMOPAY99887766",
        amount="250.000 VNĐ",
        status="Thành công",
        error_code=None,
        raw_text_summary="Giao dịch thanh toán tiền điện thành công.",
        extraction_source="vlm",
    )
    ctx = vision.format_as_image_context(custom_info)
    assert "MOMOPAY99887766" in ctx
    assert "250.000 VNĐ" in ctx
    assert "Thành công" in ctx


# ==============================================================================
# 4. LangGraph CRAG Routing Logic Tests
# ==============================================================================

def test_crag_routing_decisions() -> None:
    """Verify conditional edges in FinancialAgentNodes."""
    from unittest.mock import MagicMock
    nodes = FinancialAgentNodes(retriever=MagicMock())

    # Case A: Has relevant documents -> routes to generate_answer
    state_with_docs: AgentState = {
        "question": "Biểu phí rút tiền?",
        "original_question": "Biểu phí rút tiền?",
        "image_context": None,
        "retrieved_docs": [{"content": "Biểu phí rút tiền 3.300 VNĐ"}],
        "relevant_docs": [{"content": "Biểu phí rút tiền 3.300 VNĐ"}],
        "rewrite_count": 0,
        "generation": "",
        "is_grounded": False,
        "is_useful": False,
        "hallucination_feedback": None,
        "metrics": {},
    }
    assert nodes.decide_to_generate(state_with_docs) == "generate_answer"

    # Case B: No relevant docs -> routes to rewrite_query (if retries remain), or fallback_response
    state_empty_docs: AgentState = {
        "question": "Nấu phở bò?",
        "original_question": "Nấu phở bò?",
        "image_context": None,
        "retrieved_docs": [],
        "relevant_docs": [],
        "rewrite_count": 0,
        "regeneration_count": 0,
        "generation": "",
        "is_grounded": False,
        "is_useful": False,
        "hallucination_feedback": None,
        "metrics": {},
    }
    assert nodes.decide_to_generate(state_empty_docs) == "rewrite_query"
    state_exhausted: AgentState = dict(state_empty_docs)  # type: ignore[arg-type]
    state_exhausted["rewrite_count"] = 2
    assert nodes.decide_to_generate(state_exhausted) == "fallback_response"

    # Case C: Hallucination route
    state_faithful: AgentState = dict(state_with_docs)  # type: ignore[arg-type]
    state_faithful["is_grounded"] = True
    assert nodes.decide_hallucination_route(state_faithful) == "end"

    state_hallucinated: AgentState = dict(state_with_docs)  # type: ignore[arg-type]
    state_hallucinated["is_grounded"] = False
    state_hallucinated["regeneration_count"] = 0
    assert nodes.decide_hallucination_route(state_hallucinated) == "regenerate"

    state_hallucinated_exhausted: AgentState = dict(state_with_docs)  # type: ignore[arg-type]
    state_hallucinated_exhausted["is_grounded"] = False
    state_hallucinated_exhausted["regeneration_count"] = 1
    assert nodes.decide_hallucination_route(state_hallucinated_exhausted) == "fallback_response"


def test_compiled_graph_initialization() -> None:
    """Ensure the LangGraph CRAG workflow compiles cleanly without errors."""
    from unittest.mock import MagicMock
    mock_nodes = MagicMock(spec=FinancialAgentNodes)
    compiled_graph = build_financial_crag_graph(nodes=mock_nodes)
    assert compiled_graph is not None


if __name__ == "__main__":
    print("Running test_chunker_preserves_markdown_tables...")
    test_chunker_preserves_markdown_tables()
    print("Running test_vision_service_regex_fallback_and_formatting...")
    test_vision_service_regex_fallback_and_formatting()
    print("Running test_crag_routing_decisions...")
    test_crag_routing_decisions()
    print("Running test_compiled_graph_initialization...")
    test_compiled_graph_initialization()
    print("\n✅ All unit tests in test_pipeline.py passed successfully!")
