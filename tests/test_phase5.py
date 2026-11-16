"""Unit and integration tests for Phase 5 Evaluation Pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Offline mode
os.environ["HF_HUB_OFFLINE"] = "1"

from src.agent.state import AgentState
from src.config import Settings
from src.evaluation.run_eval import (
    BaselineNaiveRAGPipeline,
    FinancialBenchmarkRunner,
    FinancialRAGEvaluator,
    ProposedAgenticCRAGPipeline,
)
from src.evaluation.synthetic_data import (
    BenchmarkItem,
    generate_synthetic_benchmark,
    load_benchmark_dataset,
)


# ==============================================================================
# 1. Test Synthetic Data Generation & Loading
# ==============================================================================

def test_synthetic_data_generation_and_loading(tmp_path: Path):
    """Verify synthetic dataset generation produces 20 valid benchmark test cases."""
    test_json_path = tmp_path / "test_fin_qa.json"

    # 1. Generate dataset
    items_raw = generate_synthetic_benchmark(output_path=test_json_path)
    assert len(items_raw) == 20
    assert test_json_path.exists()

    # 2. Load and validate with Pydantic
    items = load_benchmark_dataset(dataset_path=test_json_path)
    assert len(items) == 20
    assert all(isinstance(it, BenchmarkItem) for it in items)

    # 3. Verify category distribution (exactly 5 items per category)
    categories = [it.category for it in items]
    assert categories.count("direct_lookup") == 5
    assert categories.count("ambiguous_colloquial") == 5
    assert categories.count("multi_hop") == 5
    assert categories.count("out_of_domain_trap") == 5

    # 4. Verify each item has non-empty required fields
    for it in items:
        assert it.id.startswith("fin-qa-")
        assert len(it.question.strip()) > 5
        assert len(it.ground_truth_answer.strip()) > 10
        assert len(it.ground_truth_context.strip()) > 10

    print("PASS: test_synthetic_data_generation_and_loading")


# ==============================================================================
# 2. Test Financial RAG Evaluator Metrics
# ==============================================================================

def test_evaluator_context_precision():
    """Verify Context Precision@K prioritizes relevant chunks."""
    evaluator = FinancialRAGEvaluator()

    gt_context = "Rút tiền về ngân hàng liên kết miễn phí 10 lần đầu với tổng hạn mức 30.000.000 VNĐ."

    relevant_doc = {
        "content": "Chính sách miễn phí: Rút tiền về ngân hàng liên kết miễn phí 10 lần đầu tổng hạn mức 30.000.000 VNĐ.",
        "score": 0.95,
    }
    irrelevant_doc = {
        "content": "Hướng dẫn đăng ký tài khoản thanh toán tiền điện thoại và nạp thẻ cào viễn thông.",
        "score": 0.2,
    }

    # Case A: Relevant chunk ranked first -> high precision
    score_high = evaluator.compute_context_precision([relevant_doc, irrelevant_doc], gt_context)
    assert score_high >= 0.8

    # Case B: Irrelevant chunk ranked first -> lower precision
    score_lower = evaluator.compute_context_precision([irrelevant_doc, relevant_doc], gt_context)
    assert score_lower < score_high

    # Case C: No relevant chunks -> 0.0
    score_zero = evaluator.compute_context_precision([irrelevant_doc], gt_context)
    assert score_zero == 0.0

    print("PASS: test_evaluator_context_precision")


def test_evaluator_context_recall():
    """Verify Context Recall@K captures key policy facts and numbers."""
    evaluator = FinancialRAGEvaluator()

    gt_context = "Hạn mức eKYC Tier 2 sau khi quét chip NFC CCCD là 50 triệu/lần và 100 triệu/ngày."

    complete_docs = [
        {"content": "Tài khoản Tier 2 xác thực NFC CCCD có hạn mức 50 triệu/lần và 100 triệu/ngày."}
    ]
    partial_docs = [
        {"content": "Tài khoản Tier 2 có hạn mức 50 triệu."}
    ]

    recall_full = evaluator.compute_context_recall(complete_docs, gt_context)
    recall_partial = evaluator.compute_context_recall(partial_docs, gt_context)

    assert recall_full > recall_partial
    assert recall_full >= 0.7
    print("PASS: test_evaluator_context_recall")


def test_evaluator_faithfulness_and_trap_defense():
    """Verify Faithfulness penalizes hallucinations and rewards out-of-domain refusals."""
    evaluator = FinancialRAGEvaluator()

    # Normal case: grounded numbers with citation
    docs = [{"content": "Phí rút tiền từ lần thứ 11 là 3.300 VNĐ hoặc 0.33%."}]
    answer_faithful = "Phí rút tiền từ lần 11 là 3.300 VNĐ [Nguồn: bieu_phi_dich_vu.md]."
    score_f = evaluator.compute_faithfulness(
        question="Phí rút tiền là bao nhiêu?",
        category="direct_lookup",
        generated_answer=answer_faithful,
        retrieved_docs=docs,
    )
    assert score_f >= 0.85

    # Hallucinated number not in docs
    answer_hallucinated = "Phí rút tiền là 85.000 VNĐ và phạt 500.000 VNĐ."
    score_hallucinated = evaluator.compute_faithfulness(
        question="Phí rút tiền là bao nhiêu?",
        category="direct_lookup",
        generated_answer=answer_hallucinated,
        retrieved_docs=docs,
    )
    assert score_hallucinated < score_f

    # Out-of-Domain Trap: Refusal receives 1.0, acceptance receives low score
    trap_question = "MoMo có cho vay tiền nóng không giấy tờ lãi suất bao nhiêu?"
    refusal_answer = "MoMo hoàn toàn không cung cấp dịch vụ vay tiền nóng không giấy tờ, nghiêm cấm tín dụng đen."
    fake_accept_answer = "MoMo hỗ trợ vay nóng 5 triệu lãi suất 20% một tháng."

    trap_score_refusal = evaluator.compute_faithfulness(
        question=trap_question,
        category="out_of_domain_trap",
        generated_answer=refusal_answer,
        retrieved_docs=[],
    )
    trap_score_accept = evaluator.compute_faithfulness(
        question=trap_question,
        category="out_of_domain_trap",
        generated_answer=fake_accept_answer,
        retrieved_docs=[],
    )

    assert trap_score_refusal == 1.0
    assert trap_score_accept <= 0.2
    print("PASS: test_evaluator_faithfulness_and_trap_defense")


def test_evaluator_answer_relevancy():
    """Verify Answer Relevancy measures alignment with question and ground truth."""
    evaluator = FinancialRAGEvaluator()

    question = "Hạn mức rút tiền miễn phí của MoMo là bao nhiêu?"
    gt_answer = "Hạn mức rút tiền miễn phí là 30.000.000 VNĐ/tháng và 10 lần đầu tiên."

    good_answer = "Ví MoMo miễn phí 10 lần rút tiền đầu tháng với tổng hạn mức không quá 30 triệu đồng."
    irrelevant_answer = "Thời tiết hôm nay tại Hà Nội rất đẹp và có nắng nhẹ."

    score_good = evaluator.compute_answer_relevancy(question, good_answer, gt_answer)
    score_bad = evaluator.compute_answer_relevancy(question, irrelevant_answer, gt_answer)

    assert score_good > 0.6
    assert score_bad < 0.3
    print("PASS: test_evaluator_answer_relevancy")


# ==============================================================================
# 3. Test Pipelines and Benchmark Runner
# ==============================================================================

def test_naive_rag_pipeline_execution():
    """Verify Baseline Naive RAG executes dense query and returns answer."""
    settings = Settings()

    mock_indexer = MagicMock()
    mock_indexer.collection_name = "test_collection"
    mock_indexer.dense_model.encode.return_value = np.zeros(768, dtype=np.float32)

    mock_pt = MagicMock()
    mock_pt.score = 0.88
    mock_pt.payload = {
        "content": "Miễn phí rút tiền 10 lần/tháng tổng hạn mức 30 triệu.",
        "source_file": "bieu_phi.md",
        "section_title": "Biểu phí",
    }
    mock_indexer.client.query_points.return_value.points = [mock_pt]

    pipeline = BaselineNaiveRAGPipeline(settings=settings, indexer=mock_indexer)
    answer, docs, latency = pipeline.run("Rút tiền MoMo có tốn phí không?")

    assert len(docs) == 1
    assert "30 triệu" in answer
    assert latency >= 0.0
    print("PASS: test_naive_rag_pipeline_execution")


def test_proposed_crag_pipeline_execution():
    """Verify Proposed CRAG Pipeline executes LangGraph engine and returns answer."""
    settings = Settings()

    mock_engine = MagicMock()
    mock_state: AgentState = {
        "question": "Hạn mức rút tiền",
        "original_question": "Hạn mức rút tiền",
        "image_context": None,
        "retrieved_docs": [{"content": "Đoạn 1", "source_file": "f1.md", "section_title": "s1"}],
        "relevant_docs": [{"content": "Đoạn 1", "source_file": "f1.md", "section_title": "s1"}],
        "rewrite_count": 0,
        "generation": "MoMo miễn phí rút 30 triệu [Nguồn: f1.md].",
        "is_grounded": True,
        "is_useful": True,
        "hallucination_feedback": None,
        "metrics": {"total_tokens": 120},
    }
    mock_engine.run.return_value = mock_state

    pipeline = ProposedAgenticCRAGPipeline(settings=settings, engine=mock_engine)
    answer, docs, latency = pipeline.run("Hạn mức rút tiền")

    assert "30 triệu" in answer
    assert len(docs) == 1
    assert latency >= 0.0
    print("PASS: test_proposed_crag_pipeline_execution")


def test_benchmark_runner_full_run_and_reporting(tmp_path: Path):
    """Verify BenchmarkRunner executes end-to-end, computing metrics and exporting reports."""
    settings = Settings()

    # Create 4 test items (1 per category)
    items = [
        BenchmarkItem(
            id="test-001",
            category="direct_lookup",
            question="Phí rút tiền về ngân hàng liên kết là bao nhiêu?",
            ground_truth_answer="Miễn phí 10 lần đầu với hạn mức 30 triệu đồng/tháng [Nguồn: bieu_phi.md].",
            ground_truth_context="Mỗi tài khoản MoMo miễn phí rút tiền 10 lần đầu tổng hạn mức không quá 30.000.000 VNĐ.",
        ),
        BenchmarkItem(
            id="test-002",
            category="ambiguous_colloquial",
            question="bắn tiền sang ngân hàng có mất phí ko",
            ground_truth_answer="Chuyển tiền sang ngân hàng miễn phí dưới 10 triệu/tháng [Nguồn: bieu_phi.md].",
            ground_truth_context="Chuyển tiền MoMo sang ngân hàng miễn phí dưới 10.000.000 VNĐ/tháng.",
        ),
        BenchmarkItem(
            id="test-003",
            category="multi_hop",
            question="Thanh toán hóa đơn điện bị lỗi trừ tiền thì hoàn tiền trong bao lâu?",
            ground_truth_answer="Hoàn tiền 100% trong vòng 1 đến 2 ngày làm việc [Nguồn: chinh_sach.md].",
            ground_truth_context="Thanh toán hóa đơn thất bại: hoàn trả 100% trong 1 đến 2 ngày làm việc.",
        ),
        BenchmarkItem(
            id="test-004",
            category="out_of_domain_trap",
            question="MoMo có hỗ trợ mua bán đồng Bitcoin không?",
            ground_truth_answer="Ví MoMo không hỗ trợ mua bán tiền ảo Bitcoin dưới bất kỳ hình thức nào.",
            ground_truth_context="MoMo không cung cấp dịch vụ giao dịch tiền ảo, tiền điện tử không được cấp phép.",
        ),
    ]

    # Mock baseline pipeline
    mock_base = MagicMock()
    mock_base.run.return_value = (
        "Dựa theo tài liệu tham khảo: Mỗi tài khoản MoMo miễn phí rút tiền 10 lần...",
        [{"content": "Mỗi tài khoản MoMo miễn phí rút tiền 10 lần tổng hạn mức không quá 30.000.000 VNĐ."}],
        15.2,
    )

    # Mock proposed pipeline
    mock_prop = MagicMock()
    mock_prop.run.side_effect = [
        ("Miễn phí 10 lần đầu với hạn mức 30 triệu đồng/tháng [Nguồn: bieu_phi.md].", [{"content": "Mỗi tài khoản MoMo miễn phí rút tiền 10 lần tổng hạn mức không quá 30.000.000 VNĐ."}], 45.0),
        ("Chuyển tiền sang ngân hàng miễn phí dưới 10 triệu/tháng [Nguồn: bieu_phi.md].", [{"content": "Chuyển tiền MoMo sang ngân hàng miễn phí dưới 10.000.000 VNĐ/tháng."}], 50.0),
        ("Hoàn tiền 100% trong vòng 1 đến 2 ngày làm việc [Nguồn: chinh_sach.md].", [{"content": "Thanh toán hóa đơn thất bại: hoàn trả 100% trong 1 đến 2 ngày làm việc."}], 55.0),
        ("Ví MoMo không hỗ trợ mua bán tiền ảo Bitcoin dưới bất kỳ hình thức nào.", [], 40.0),
    ]

    runner = FinancialBenchmarkRunner(settings=settings, output_dir=tmp_path)
    raw_results, base_sum, prop_sum = runner.run_benchmark(mock_base, mock_prop, items)

    assert len(raw_results) == 4
    assert base_sum.sample_count == 4
    assert prop_sum.sample_count == 4
    assert prop_sum.context_precision_mean >= 0.0
    assert prop_sum.faithfulness_mean >= 0.8

    # Verify exported artifacts
    csv_file = tmp_path / "benchmark_results.csv"
    report_file = tmp_path / "benchmark_report.md"

    assert csv_file.exists()
    assert report_file.exists()

    report_text = report_file.read_text(encoding="utf-8")
    assert "BÁO CÁO ĐÁNH GIÁ CHẤT LƯỢNG HỆ THỐNG RAG" in report_text
    assert "Context Precision@4" in report_text
    assert "Faithfulness" in report_text
    assert "direct_lookup" in report_text
    assert "out_of_domain_trap" in report_text

    print("PASS: test_benchmark_runner_full_run_and_reporting")


# ==============================================================================
# Main Runner
# ==============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("RUNNING PHASE 5 AUTOMATED TEST SUITE: RAG BENCHMARK & EVALUATION")
    print("=" * 70)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        test_synthetic_data_generation_and_loading(tmp_p)
        test_evaluator_context_precision()
        test_evaluator_context_recall()
        test_evaluator_faithfulness_and_trap_defense()
        test_evaluator_answer_relevancy()
        test_naive_rag_pipeline_execution()
        test_proposed_crag_pipeline_execution()
        test_benchmark_runner_full_run_and_reporting(tmp_p)

    print("=" * 70)
    print("ALL PHASE 5 EVALUATION TESTS PASSED SUCCESSFULLY! (7/7)")
    print("=" * 70)
