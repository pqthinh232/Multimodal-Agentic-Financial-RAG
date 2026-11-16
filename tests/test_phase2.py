"""Automated test suite for Phase 2: LangGraph Corrective RAG (CRAG) & Self-RAG."""

import os
import sys
from pathlib import Path
from typing import Any, List, Optional

# Enable offline mode for cached models
os.environ["HF_HUB_OFFLINE"] = "1"

# Ensure project root is in python path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
from qdrant_client import QdrantClient

from src.agent.graph import FinancialAgentEngine, build_financial_crag_graph, get_langfuse_callback
from src.agent.nodes import FinancialAgentNodes
from src.agent.prompts import (
    DOCUMENT_GRADER_SYSTEM_PROMPT,
    FINANCIAL_GENERATOR_SYSTEM_PROMPT,
    HALLUCINATION_GRADER_SYSTEM_PROMPT,
    QUERY_REWRITER_SYSTEM_PROMPT,
)
from src.agent.state import AgentState, GradeDocument, GradeHallucination, RewriteQuery
from src.ingestion.indexer import QdrantHybridIndexer
from src.retrieval.hybrid_retriever import HybridFinancialRetriever
from src.retrieval.reranker import CrossEncoderReranker


class MockFinancialChatLLM(BaseChatModel):
    """Deterministic Mock LLM simulating vLLM responses for testing agent workflows."""

    model_name: str = Field(default="mock-qwen-financial")

    @property
    def _llm_type(self) -> str:
        return "mock-financial-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_content = ""
        user_content = ""
        for m in messages:
            if m.type == "system":
                sys_content += str(m.content)
            elif m.type == "human":
                user_content += str(m.content)

        # 1. Document Grader response
        if "Document Relevance Grader" in sys_content or "DOCUMENT_GRADER" in sys_content:
            response_json = '{"binary_score": "yes", "reasoning": "Tài liệu chứa quy định chi tiết về biểu phí và hạn mức theo câu hỏi."}'
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_json))])

        # 2. Query Rewriter response
        if "Financial Query Reformulator" in sys_content or "Tối ưu hóa Truy vấn" in sys_content:
            response_json = '{"improved_query": "quy trình tra soát khiếu nại chuyển tiền nhầm ví momo ngân hàng", "financial_keywords": ["tra soát", "khiếu nại", "chuyển nhầm", "hoàn tiền"]}'
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_json))])

        # 3. Hallucination Grader response
        if "Hallucination & Faithfulness Auditor" in sys_content or "Giám định viên Trung thực" in sys_content:
            response_json = '{"binary_score": "yes", "unsupported_claims": []}'
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_json))])

        # 4. Financial Generator response
        answer_text = (
            "Theo quy định hiện hành của Ví MoMo:\n"
            "- Phí rút tiền về tài khoản ngân hàng liên kết: Miễn phí 10 lần đầu tiên trong tháng "
            "(tổng hạn mức không quá 30.000.000 VNĐ/tháng). "
            "[Nguồn: bieu_phi_dich_vu.md - 3. BIỂU PHÍ RÚT TIỀN TỪ VÍ MOMO]\n"
            "- Từ lần thứ 11 hoặc vượt hạn mức: Mức phí từ 3.300 VNĐ đến 0.33% giá trị rút. "
            "[Nguồn: bieu_phi_dich_vu.md - 3.1. Rút tiền về Ngân hàng liên kết]\n"
            "- Mọi thắc mắc xin liên hệ hotline MoMo: 1900 545441."
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer_text))])


def test_agent_state_and_schemas():
    """Verify structured output Pydantic schemas validate expected fields correctly."""
    # GradeDocument
    doc_grade = GradeDocument(binary_score="yes", reasoning="Chứa bảng phí nạp tiền qua thẻ quốc tế.")
    assert doc_grade.binary_score == "yes"
    assert "phí" in doc_grade.reasoning

    # GradeHallucination
    hallu_grade = GradeHallucination(binary_score="no", unsupported_claims=["Phí chuyển tiền 100.000 VNĐ không có trong tài liệu"])
    assert hallu_grade.binary_score == "no"
    assert len(hallu_grade.unsupported_claims) == 1

    # RewriteQuery
    rewrite = RewriteQuery(
        improved_query="biểu phí nạp tiền thẻ tín dụng quốc tế visa mastercard ví momo",
        financial_keywords=["nạp tiền", "visa", "mastercard", "biểu phí"]
    )
    assert "visa" in rewrite.improved_query
    assert len(rewrite.financial_keywords) == 4


def test_prompts_contain_strict_financial_rules():
    """Verify system prompts mandate source citations, zero hallucination, and accurate terms."""
    assert "[Nguồn:" in FINANCIAL_GENERATOR_SYSTEM_PROMPT
    assert "Zero Hallucination" in FINANCIAL_GENERATOR_SYSTEM_PROMPT or "Nghiêm cấm bịa đặt" in FINANCIAL_GENERATOR_SYSTEM_PROMPT
    assert "1900 545441" in FINANCIAL_GENERATOR_SYSTEM_PROMPT
    assert "chuyển nhầm" in QUERY_REWRITER_SYSTEM_PROMPT
    assert "Document Relevance Grader" in DOCUMENT_GRADER_SYSTEM_PROMPT
    assert "Hallucination & Faithfulness Auditor" in HALLUCINATION_GRADER_SYSTEM_PROMPT


def test_agent_nodes_and_conditional_routers():
    """Verify nodes execute correctly with mock LLM and routing branches work as expected."""
    # 1. Setup in-memory vector store with seeded test document
    in_memory_client = QdrantClient(location=":memory:")
    collection_name = "test_agent_nodes_col"

    indexer = QdrantHybridIndexer(
        client=in_memory_client,
        collection_name=collection_name,
        dense_model_name="bkai-foundation-models/vietnamese-bi-encoder",
        device="cpu",
    )
    indexer.index_directory(raw_data_dir="data/raw", recreate_collection=True)

    retriever = HybridFinancialRetriever(
        client=in_memory_client,
        dense_model=indexer.dense_model,
        sparse_model=indexer.sparse_model,
        reranker=CrossEncoderReranker(device="cpu"),
        collection_name=collection_name,
        top_k=5,
        final_k=2,
    )

    mock_llm = MockFinancialChatLLM()
    nodes = FinancialAgentNodes(retriever=retriever, llm=mock_llm)  # type: ignore[arg-type]

    state: AgentState = {
        "question": "Phí rút tiền về ngân hàng MoMo",
        "original_question": "Phí rút tiền về ngân hàng MoMo",
        "image_context": None,
        "retrieved_docs": [],
        "relevant_docs": [],
        "rewrite_count": 0,
        "generation": "",
        "is_grounded": False,
        "is_useful": False,
        "hallucination_feedback": None,
        "metrics": {},
    }

    # 1. Test retrieve_node
    ret_res = nodes.retrieve_node(state)
    assert len(ret_res["retrieved_docs"]) > 0
    state["retrieved_docs"] = ret_res["retrieved_docs"]

    # 2. Test grade_documents_node
    grade_res = nodes.grade_documents_node(state)
    assert "relevant_docs" in grade_res
    state["relevant_docs"] = grade_res["relevant_docs"]

    # 3. Test router: decide_to_generate
    decision = nodes.decide_to_generate(state)
    assert decision == "generate_answer"

    # Test router rewrite branch when relevant_docs is empty
    state_empty_docs: AgentState = dict(state)  # type: ignore[assignment]
    state_empty_docs["relevant_docs"] = []
    state_empty_docs["rewrite_count"] = 0
    assert nodes.decide_to_generate(state_empty_docs) == "rewrite_query"

    state_empty_docs["rewrite_count"] = 2  # max retries reached
    assert nodes.decide_to_generate(state_empty_docs) == "fallback_response"

    # 4. Test rewrite_query_node
    rewrite_res = nodes.rewrite_query_node(state)
    assert rewrite_res["rewrite_count"] == 1
    assert len(rewrite_res["question"]) > 0

    # 5. Test generate_answer_node
    gen_res = nodes.generate_answer_node(state)
    assert len(gen_res["generation"]) > 0
    assert "[Nguồn:" in gen_res["generation"]
    state["generation"] = gen_res["generation"]

    # 6. Test check_hallucination_node
    audit_res = nodes.check_hallucination_node(state)
    assert audit_res["is_grounded"] is True
    state["is_grounded"] = audit_res["is_grounded"]

    # 7. Test router: decide_hallucination_route
    assert nodes.decide_hallucination_route(state) == "end"


def test_compiled_graph_end_to_end():
    """Verify the assembled StateGraph compiles and completes end-to-end flow."""
    in_memory_client = QdrantClient(location=":memory:")
    collection_name = "test_agent_graph_col"

    indexer = QdrantHybridIndexer(
        client=in_memory_client,
        collection_name=collection_name,
        dense_model_name="bkai-foundation-models/vietnamese-bi-encoder",
        device="cpu",
    )
    indexer.index_directory(raw_data_dir="data/raw", recreate_collection=True)

    retriever = HybridFinancialRetriever(
        client=in_memory_client,
        dense_model=indexer.dense_model,
        sparse_model=indexer.sparse_model,
        reranker=CrossEncoderReranker(device="cpu"),
        collection_name=collection_name,
        top_k=5,
        final_k=2,
    )

    mock_llm = MockFinancialChatLLM()
    nodes = FinancialAgentNodes(retriever=retriever, llm=mock_llm)  # type: ignore[arg-type]

    engine = FinancialAgentEngine(nodes=nodes)
    assert engine.graph is not None

    # Run query
    question = "Hạn mức giao dịch chuyển tiền sau khi quét NFC CCCD gắn chip là bao nhiêu?"
    final_state = engine.run(question=question)

    assert final_state["generation"] != ""
    assert final_state["is_grounded"] is True
    assert len(final_state["relevant_docs"]) > 0
    assert "generation_ms" in final_state["metrics"]


if __name__ == "__main__":
    print("Running test_agent_state_and_schemas...")
    test_agent_state_and_schemas()
    print("PASS: test_agent_state_and_schemas")

    print("Running test_prompts_contain_strict_financial_rules...")
    test_prompts_contain_strict_financial_rules()
    print("PASS: test_prompts_contain_strict_financial_rules")

    print("Running test_agent_nodes_and_conditional_routers...")
    test_agent_nodes_and_conditional_routers()
    print("PASS: test_agent_nodes_and_conditional_routers")

    print("Running test_compiled_graph_end_to_end...")
    test_compiled_graph_end_to_end()
    print("PASS: test_compiled_graph_end_to_end")

    print("\nALL PHASE 2 TESTS PASSED SUCCESSFULLY!")
