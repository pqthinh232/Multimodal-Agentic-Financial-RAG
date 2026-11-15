"""Automated test suite for Phase 1: Ingestion, Hybrid Search & Reranking."""

import os
import sys
from pathlib import Path

# Enable offline mode for cached Hugging Face models in local test suite
os.environ["HF_HUB_OFFLINE"] = "1"

# Ensure project root is in python path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient
from src.ingestion.chunker import VietnameseDocumentChunker
from src.ingestion.indexer import QdrantHybridIndexer
from src.retrieval.hybrid_retriever import HybridFinancialRetriever
from src.retrieval.reranker import CrossEncoderReranker


def test_chunker_metadata_and_table_preservation():
    """Verify chunker outputs required metadata and preserves markdown tables intact."""
    chunker = VietnameseDocumentChunker(chunk_size=1000, chunk_overlap=150)
    chunks = chunker.split_file("data/raw/bieu_phi_dich_vu.md")

    assert len(chunks) > 0, "Chunker should produce at least one chunk."

    has_table_found = False
    for chunk in chunks:
        meta = chunk["metadata"]
        assert "doc_id" in meta
        assert "source_file" in meta
        assert "section_title" in meta
        assert "chunk_index" in meta
        assert "char_count" in meta
        assert meta["char_count"] == len(chunk["content"])

        if meta.get("has_table"):
            has_table_found = True
            # Check that table lines are not broken in the middle of a row
            lines = [l.strip() for l in chunk["content"].split("\n") if l.strip().startswith("|")]
            for l in lines:
                assert l.endswith("|"), f"Table line must end with '|': {l}"

    assert has_table_found, "At least one chunk must contain a markdown table."


def test_cross_encoder_sigmoid_and_latency():
    """Verify cross-encoder reranker sigmoid scores fall into [0, 1] and tracks latency."""
    reranker = CrossEncoderReranker(device="cpu")
    query = "Phí rút tiền về ngân hàng liên kết MoMo"
    docs = [
        {"content": "Rút tiền về ngân hàng liên kết miễn phí 10 lần đầu tiên trong tháng.", "doc_id": "doc_1"},
        {"content": "Quy định xác thực sinh trắc học NFC CCCD gắn chip theo Quyết định 2345.", "doc_id": "doc_2"},
        {"content": "Thời gian hoàn tiền khi chuyển nhầm ví momo từ 1 đến 2 ngày.", "doc_id": "doc_3"},
    ]

    top_docs, latency_ms = reranker.rerank(query=query, documents=docs, top_k=2)

    assert len(top_docs) == 2
    assert latency_ms > 0.0, "Latency in milliseconds must be measured."
    # Scores must be sorted descending
    assert top_docs[0]["rerank_score"] >= top_docs[1]["rerank_score"]
    # Sigmoid values must be between 0.0 and 1.0
    for d in top_docs:
        assert 0.0 <= d["rerank_score"] <= 1.0
    # Top document should be doc_1 because it's about rút tiền
    assert top_docs[0]["doc_id"] == "doc_1"


def test_indexer_and_hybrid_retriever_in_memory():
    """Verify idempotent indexing and end-to-end hybrid RRF + reranking using in-memory Qdrant."""
    in_memory_client = QdrantClient(location=":memory:")
    collection_name = "test_fin_knowledge"
    dense_model = "bkai-foundation-models/vietnamese-bi-encoder"

    indexer = QdrantHybridIndexer(
        client=in_memory_client,
        collection_name=collection_name,
        dense_model_name=dense_model,
        device="cpu",
    )

    # Ingest document
    total_indexed = indexer.index_directory(raw_data_dir="data/raw", recreate_collection=True)
    assert total_indexed > 0, "Should index at least one chunk."

    # Test idempotency: re-running upsert on same chunks should not increase count
    indexer.index_directory(raw_data_dir="data/raw", recreate_collection=False)
    info = in_memory_client.get_collection(collection_name=collection_name)
    assert info.points_count == total_indexed, "Points count must remain identical (idempotent)."

    # Initialize retriever on same in-memory client
    retriever = HybridFinancialRetriever(
        client=in_memory_client,
        dense_model=indexer.dense_model,
        sparse_model=indexer.sparse_model,
        reranker=CrossEncoderReranker(device="cpu"),
        collection_name=collection_name,
        top_k=10,
        final_k=4,
    )

    query = "Hạn mức giao dịch sau khi xác thực sinh trắc học NFC CCCD là bao nhiêu?"
    results, metrics = retriever.retrieve_and_rerank(query=query)

    assert len(results) > 0, "Retriever must return top results."
    assert "retrieval_latency_ms" in metrics
    assert "rerank_latency_ms" in metrics
    assert "total_latency_ms" in metrics

    for res in results:
        assert "rrf_score" in res, "Candidate must include rrf_score"
        assert "rerank_score" in res, "Candidate must include rerank_score"
        assert 0.0 <= res["rerank_score"] <= 1.0


if __name__ == "__main__":
    print("Running test_chunker_metadata_and_table_preservation...")
    test_chunker_metadata_and_table_preservation()
    print("PASS: test_chunker_metadata_and_table_preservation")

    print("Running test_cross_encoder_sigmoid_and_latency...")
    test_cross_encoder_sigmoid_and_latency()
    print("PASS: test_cross_encoder_sigmoid_and_latency")

    print("Running test_indexer_and_hybrid_retriever_in_memory...")
    test_indexer_and_hybrid_retriever_in_memory()
    print("PASS: test_indexer_and_hybrid_retriever_in_memory")

    print("\nALL PHASE 1 TESTS PASSED SUCCESSFULLY!")
