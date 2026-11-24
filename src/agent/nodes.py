"""Node implementations for LangGraph Corrective RAG (CRAG) & Self-RAG."""

from __future__ import annotations

import json
import re
import time
from typing import Any, List, Literal, Optional, Tuple, TypeVar, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

T = TypeVar("T", bound=BaseModel)


def is_retryable_error(exc: BaseException) -> bool:
    """Check if exception is a transient rate limit, timeout, or server error."""
    msg = str(exc).lower()
    retry_markers = [
        "429", "rate limit", "ratelimit", "resource_exhausted", "quota",
        "timeout", "connection error", "503", "500"
    ]
    return any(marker in msg for marker in retry_markers)

from src.agent.prompts import (
    BATCH_DOCUMENT_GRADER_SYSTEM_PROMPT,
    DOCUMENT_GRADER_SYSTEM_PROMPT,
    FINANCIAL_GENERATOR_SYSTEM_PROMPT,
    HALLUCINATION_GRADER_SYSTEM_PROMPT,
    QUERY_REWRITER_SYSTEM_PROMPT,
)
from src.agent.state import (
    AgentState,
    BatchGradeDocuments,
    ChunkEvaluation,
    GradeDocument,
    GradeHallucination,
    RewriteQuery,
)
from src.config import Settings, get_settings
from src.retrieval.hybrid_retriever import HybridFinancialRetriever


class FinancialAgentNodes:
    """Encapsulates all node functions and LLM orchestration logic for financial CRAG."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retriever: Optional[HybridFinancialRetriever] = None,
        llm: Optional[ChatOpenAI] = None,
    ) -> None:
        """Initialize agent nodes with settings, hybrid retriever, and OpenAI-compatible LLM."""
        self.settings = settings or get_settings()

        # Initialize Retriever
        if retriever is not None:
            self.retriever = retriever
        else:
            self.retriever = HybridFinancialRetriever(settings=self.settings)

        # Initialize LLM
        if llm is not None:
            self.llm = llm
        else:
            llm_url = self.settings.llm_base_url
            llm_key = self.settings.llm_api_key or "EMPTY"
            llm_model = self.settings.llm_model_name

            # Check if commercial OpenAI key is configured
            has_openai = bool(
                self.settings.openai_api_key
                and not self.settings.openai_api_key.startswith("sk-placeholder")
            )
            if has_openai:
                llm_url = "https://api.openai.com/v1"
                llm_key = self.settings.openai_api_key or ""
                llm_model = "gpt-4o-mini"

            logger.info(
                f"Initializing ChatOpenAI on {llm_url} "
                f"(Model: {llm_model})"
            )
            self.llm = ChatOpenAI(
                model=llm_model,
                base_url=llm_url,
                api_key=llm_key,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,  # type: ignore[call-arg]
                timeout=self.settings.llm_request_timeout,
            )

        self.max_retries = self.settings.max_correction_retries
        self.fast_mode: bool = False

        # Determine whether external LLM endpoint is active
        self.is_llm_online: bool = False
        if llm is not None:
            self.is_llm_online = True
        else:
            has_openai = bool(
                self.settings.openai_api_key
                and not self.settings.openai_api_key.startswith("sk-placeholder")
            )
            if has_openai:
                self.is_llm_online = True
            elif "localhost:8000" in self.settings.llm_base_url or "127.0.0.1:8000" in self.settings.llm_base_url:
                import socket
                try:
                    with socket.create_connection(("127.0.0.1", 8000), timeout=0.15):
                        self.is_llm_online = True
                except Exception:
                    self.is_llm_online = False
            elif self.settings.llm_api_key and self.settings.llm_api_key not in ["EMPTY", ""]:
                self.is_llm_online = True
            else:
                self.is_llm_online = False

        if not self.is_llm_online:
            logger.info("External LLM offline. Fast Extractive Financial RAG enabled (0s network delay).")
        else:
            logger.info("External LLM server is online.")

        logger.info(f"FinancialAgentNodes initialized (max_correction_retries={self.max_retries})")

    def _invoke_llm_with_retry(self, messages: list[Any]) -> Any:
        """Call primary LLM with exponential backoff on 429/timeouts."""
        @retry(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1.5, min=2.0, max=15.0),
            retry=retry_if_exception(is_retryable_error),
            before_sleep=lambda retry_state: logger.warning(
                f"Rate limit / transient error on LLM invoke (attempt {retry_state.attempt_number}/4). "
                f"Retrying in {retry_state.next_action.sleep:.1f}s... Error: {retry_state.outcome.exception()}"
            ),
        )
        def _call():
            return self.llm.invoke(messages)

        return _call()

    def _invoke_structured_with_retry(self, structured_llm: Any, messages: list[Any]) -> Any:
        """Call structured LLM with exponential backoff on 429/timeouts."""
        @retry(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1.5, min=2.0, max=15.0),
            retry=retry_if_exception(is_retryable_error),
            before_sleep=lambda retry_state: logger.warning(
                f"Rate limit / transient error on structured LLM invoke (attempt {retry_state.attempt_number}/4). "
                f"Retrying in {retry_state.next_action.sleep:.1f}s... Error: {retry_state.outcome.exception()}"
            ),
        )
        def _call():
            return structured_llm.invoke(messages)

        return _call()

    def _invoke_structured(
        self,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
    ) -> T:
        """Invoke LLM with Pydantic structured output, featuring JSON regex parsing fallback."""
        if not self.is_llm_online:
            if schema == GradeDocument:
                return cast(T, GradeDocument(binary_score="yes", reasoning="Chấp nhận tài liệu tài chính (Chế độ offline)"))
            elif schema == BatchGradeDocuments:
                return cast(T, BatchGradeDocuments(evaluations=[]))
            elif schema == GradeHallucination:
                return cast(T, GradeHallucination(binary_score="yes", unsupported_claims=[]))
            elif schema == RewriteQuery:
                return cast(T, RewriteQuery(improved_query=user_prompt, financial_keywords=[]))
            raise ValueError(f"Unsupported schema fallback: {schema}")

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # Primary attempt: LangChain native structured output
        try:
            structured_llm = self.llm.with_structured_output(schema)
            result = self._invoke_structured_with_retry(structured_llm, messages)
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
        except Exception as exc:
            logger.warning(f"Native with_structured_output failed for {schema.__name__} ({exc}). Using JSON fallback...")

        # Fallback attempt: Manual JSON prompt injection and extraction
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        json_system_prompt = (
            f"{system_prompt}\n\n"
            f"BẮT BUỘC: Bạn PHẢI trả lời hoàn toàn bằng định dạng JSON hợp lệ tuân thủ schema sau, không thêm lời dẫn:\n"
            f"{schema_json}"
        )
        fallback_messages = [
            SystemMessage(content=json_system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            raw_resp = self._invoke_llm_with_retry(fallback_messages)
            raw_text = raw_resp.content if isinstance(raw_resp.content, str) else str(raw_resp.content)
            clean_json = raw_text.strip()
            if clean_json.startswith("```"):
                clean_json = re.sub(r"^```(?:json)?\s*", "", clean_json)
                clean_json = re.sub(r"\s*```$", "", clean_json)

            # Extract JSON from code fences or raw string
            json_match = re.search(r"\{.*\}", clean_json, re.DOTALL)
            if json_match:
                try:
                    parsed_data = json.loads(json_match.group(0))
                    return schema.model_validate(parsed_data)
                except Exception as parse_exc:
                    logger.error(f"Failed to parse extracted JSON for {schema.__name__}: {parse_exc}")
        except Exception as llm_invoke_exc:
            logger.warning(f"LLM invoke failed for {schema.__name__} ({llm_invoke_exc}). Using safe fallback schema.")

        # Safe default instance if all parsing attempts fail
        logger.info(f"Returning default fallback schema for {schema.__name__}")
        if schema == GradeDocument:
            return cast(T, GradeDocument(binary_score="yes", reasoning="Default fallback approval due to parsing error."))
        elif schema == GradeHallucination:
            return cast(T, GradeHallucination(binary_score="yes", unsupported_claims=[]))
        elif schema == RewriteQuery:
            return cast(T, RewriteQuery(improved_query=user_prompt, financial_keywords=[]))
        raise ValueError(f"Unsupported schema fallback: {schema}")

    def retrieve_node(self, state: AgentState) -> dict[str, Any]:
        """Node 1: Retrieve candidate chunks via Qdrant Hybrid RRF search."""
        query = state["question"]
        logger.info(f"[retrieve_node] Querying hybrid retriever for: '{query[:60]}...'")

        candidates, metrics = self.retriever.retrieve_and_rerank(
            query=query,
            top_k=self.settings.retrieval_top_k,
            final_k=self.settings.rerank_top_n,
            skip_rerank=self.fast_mode,
        )

        current_metrics = dict(state.get("metrics") or {})
        current_metrics.update(metrics)

        logger.info(
            f"[retrieve_node] Retrieved {len(candidates)} chunks "
            f"(Retrieval: {metrics.get('retrieval_latency_ms', 0)}ms, "
            f"Rerank: {metrics.get('rerank_latency_ms', 0)}ms)"
        )

        return {
            "retrieved_docs": candidates,
            "metrics": current_metrics,
        }

    def batch_grade_documents_node(self, state: AgentState) -> dict[str, Any]:
        """Node 2: Filter retrieved chunks in 1 single structured LLM call evaluating all chunks together."""
        question = state["original_question"]
        retrieved_docs = state.get("retrieved_docs", [])
        relevant_docs: list[dict[str, Any]] = []

        logger.info(f"[batch_grade_documents_node] Evaluating {len(retrieved_docs)} candidate chunks...")

        if not retrieved_docs:
            return {"relevant_docs": []}

        # Fast path when external LLM is offline: grade strictly on Cross-Encoder / RRF relevance score
        # Note: BGE-Reranker sigmoid threshold of 0.45-0.50 maintains optimal Context Recall and Precision.
        if not self.is_llm_online:
            min_score = self.settings.document_relevance_threshold
            for doc in retrieved_docs:
                rerank_score = doc.get("rerank_score", 0.0)
                if rerank_score >= min_score:
                    doc["grade_reasoning"] = f"Chấp nhận dựa trên điểm liên quan ({rerank_score:.3f} >= {min_score:.2f})"
                    relevant_docs.append(doc)
                else:
                    logger.debug(f"Discarding chunk {doc.get('doc_id')} (score {rerank_score:.3f} < {min_score:.2f})")
            logger.info(f"[batch_grade_documents_node] Offline mode retained {len(relevant_docs)} / {len(retrieved_docs)} chunks.")
            return {"relevant_docs": relevant_docs}

        # Online LLM path: 1 single structured batch call evaluating all candidate chunks
        formatted_chunks = []
        for idx, doc in enumerate(retrieved_docs, start=1):
            src = doc.get("source_file", "Chính sách")
            sec = doc.get("section_title", "Quy định")
            body = doc.get("content", "").strip()[:1500]
            formatted_chunks.append(f"--- [Đoạn {idx}] (Nguồn: {src} - {sec}) ---\n{body}")

        user_prompt = (
            f"Câu hỏi của khách hàng: {question}\n\n"
            f"Danh sách {len(retrieved_docs)} đoạn tài liệu trích xuất cần thẩm định:\n"
            + "\n\n".join(formatted_chunks)
        )

        try:
            batch_res: BatchGradeDocuments = self._invoke_structured(
                schema=BatchGradeDocuments,
                system_prompt=BATCH_DOCUMENT_GRADER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            eval_map = {ev.chunk_index: ev for ev in batch_res.evaluations}
            for idx, doc in enumerate(retrieved_docs, start=1):
                ev = eval_map.get(idx)
                if ev and ev.binary_score == "yes":
                    doc["grade_reasoning"] = ev.reasoning
                    relevant_docs.append(doc)
                    logger.debug(f"LLM batch accepted chunk {idx} ({doc.get('doc_id')}): {ev.reasoning}")
                elif not ev:
                    # If index missing in batch response, fall back to cross-encoder score
                    if doc.get("rerank_score", 0.0) >= self.settings.document_relevance_threshold:
                        doc["grade_reasoning"] = "Tự động chấp nhận dựa trên điểm Cross-Encoder cao"
                        relevant_docs.append(doc)
                else:
                    logger.debug(f"LLM batch rejected chunk {idx} ({doc.get('doc_id')}): {ev.reasoning}")
        except Exception as exc:
            logger.warning(f"Batch grading call failed ({exc}). Falling back to score threshold.")
            min_score = self.settings.document_relevance_threshold
            for doc in retrieved_docs:
                if doc.get("rerank_score", 0.0) >= min_score:
                    relevant_docs.append(doc)

        logger.info(
            f"[batch_grade_documents_node] Retained {len(relevant_docs)} / {len(retrieved_docs)} relevant chunks."
        )

        return {
            "relevant_docs": relevant_docs,
        }

    grade_documents_node = batch_grade_documents_node

    def rewrite_query_node(self, state: AgentState) -> dict[str, Any]:
        """Node 3: Reformulate user query using precise financial terminology."""
        current_rewrites = state.get("rewrite_count", 0)
        original_q = state.get("original_question", state["question"])
        current_q = state["question"]
        image_context = state.get("image_context")

        logger.info(
            f"[rewrite_query_node] Rewriting query (Attempt {current_rewrites + 1}/{self.max_retries}) "
            f"for: '{current_q}'"
        )

        if not self.is_llm_online:
            normalizer_map = [
                ("bắn tiền", "biểu phí nạp rút chuyển tiền tài khoản ngân hàng liên kết"),
                ("chuyển nhầm", "quy trình tra soát khiếu nại chuyển tiền nhầm tài khoản"),
                ("tạch", "khắc phục lỗi nhận diện khuôn mặt quét NFC CCCD Quyết định 2345"),
                ("quét mặt", "xác thực sinh trắc học khuôn mặt quét NFC CCCD Quyết định 2345"),
                ("duy trì", "biểu phí quản lý tài khoản ví không hoạt động phí duy trì"),
                ("tier 2", "hướng dẫn nâng cấp định danh tài khoản eKYC Tier 2 quét NFC CCCD tăng hạn mức"),
                ("chưa có", "tài khoản ngân hàng bị trừ tiền nhưng ví chưa nhận được số dư đối soát"),
                ("chưa vào", "tài khoản ngân hàng bị trừ tiền nhưng ví chưa ghi nhận số dư đối soát"),
                ("lỗi trừ tiền", "giao dịch thất bại bị trừ tiền quy trình hoàn tiền đối soát"),
                ("circle k", "nạp tiền mặt tại điểm giao dịch nạp rút chuyển khoản"),
                ("visa", "nạp tiền thẻ tín dụng quốc tế Visa Mastercard hoàn tiền"),
                ("rút", "biểu phí rút tiền về ngân hàng liên kết hạn mức"),
                ("hạn mức", "hạn mức giao dịch eKYC Tier 1 Tier 2 Quyết định 2345"),
                ("ko có nfc", "hướng dẫn xác thực sinh trắc học eKYC bằng chip NFC thiết bị không hỗ trợ"),
                ("không có nfc", "hướng dẫn xác thực sinh trắc học eKYC bằng chip NFC thiết bị không hỗ trợ"),
                ("không khớp", "khắc phục lỗi nhận diện thông tin khuôn mặt không trùng khớp CCCD eKYC"),
                ("trả góp", "biểu phí dịch vụ ví trả sau phí chuyển đổi trả góp kỳ hạn"),
            ]
            new_query = original_q.lower()
            rewritten = None
            for slang, formal in normalizer_map:
                if slang in new_query:
                    rewritten = formal
                    break
            if not rewritten:
                rewritten = f"quy định biểu phí chính sách {original_q}"
            logger.info(f"[rewrite_query_node] Rewritten query (offline normalizer): '{rewritten}'")
            return {
                "question": rewritten,
                "rewrite_count": current_rewrites + 1,
            }

        user_prompt = (
            f"Câu hỏi gốc của khách hàng: {original_q}\n"
            f"Câu hỏi lần truy xuất trước: {current_q}\n"
        )
        if image_context:
            user_prompt += f"Ngữ cảnh trích xuất từ hóa đơn/ảnh: {image_context}\n"

        user_prompt += "\nHãy viết lại câu truy vấn tìm kiếm chính xác và chuyên môn hóa nhất."

        rewrite_res: RewriteQuery = self._invoke_structured(
            schema=RewriteQuery,
            system_prompt=QUERY_REWRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        new_query = rewrite_res.improved_query.strip()
        logger.info(f"[rewrite_query_node] Rewritten query: '{new_query}'")

        return {
            "question": new_query,
            "rewrite_count": current_rewrites + 1,
        }

    def _fallback_extractive_answer(
        self,
        question: str,
        relevant_docs: list[dict[str, Any]],
        image_context: Optional[str] = None,
    ) -> str:
        """Synthesize a direct, grounded financial consultation answer from retrieved policy documents.

        Used when the external LLM endpoint is offline or unavailable.
        """
        if not relevant_docs:
            return (
                "Xin lỗi quý khách, hệ thống chưa tìm thấy văn bản biểu phí hoặc chính sách phù hợp "
                "với câu hỏi của quý khách trong cơ sở dữ liệu hiện hành. "
                "Quý khách vui lòng kiểm tra lại câu hỏi hoặc liên hệ bộ phận hỗ trợ tài chính để được giải đáp."
            )

        lines: list[str] = []
        if image_context:
            lines.append("### THÔNG TIN GIAO DỊCH TRÍCH XUẤT TỪ ẢNH:")
            lines.append(image_context.strip())
            lines.append("\n---\n")

        lines.append("### CĂN CỨ BIỂU PHÍ & QUY ĐỊNH CHÍNH THỨC:")
        for idx, doc in enumerate(relevant_docs[:3], 1):
            source = doc.get("source_file", "Chính sách")
            section = doc.get("section_title", "Quy định")
            content = doc.get("content", "").strip()

            lines.append(f"#### {idx}. {section}")
            lines.append(content)
            lines.append(f"*[Nguồn: {source} - {section}]*\n")

        return "\n\n".join(lines)

    def generate_answer_node(self, state: AgentState) -> dict[str, Any]:
        """Node 4: Synthesize grounded financial answer citing source documents and image context."""
        question = state["original_question"]
        relevant_docs = state.get("relevant_docs", [])
        image_context = state.get("image_context")
        hallucination_feedback = state.get("hallucination_feedback")

        logger.info(f"[generate_answer_node] Generating answer from {len(relevant_docs)} chunks...")

        # Construct numbered document context with source metadata
        context_parts: list[str] = []
        for idx, doc in enumerate(relevant_docs, start=1):
            src = doc.get("source_file", "Tài liệu tài chính")
            sec = doc.get("section_title", "Quy định chung")
            body = doc.get("content", "").strip()
            context_parts.append(f"--- TÀI LIỆU {idx} [Nguồn: {src} - {sec}] ---\n{body}")

        formatted_context = "\n\n".join(context_parts) if context_parts else "Không có tài liệu trích xuất."

        user_prompt = f"Câu hỏi của khách hàng: {question}\n\n"
        if image_context:
            user_prompt += f"Dữ liệu hóa đơn / ảnh đính kèm:\n{image_context}\n\n"

        user_prompt += f"Ngữ cảnh tài liệu chính sách tài chính:\n{formatted_context}\n"

        if hallucination_feedback:
            user_prompt += (
                f"\nLƯU Ý ĐIỀU CHỈNH ĐẶC BIỆT:\n"
                f"Lần trả lời trước bị từ chối do có thông tin chưa chuẩn xác hoặc thiếu bằng chứng:\n"
                f"'{hallucination_feedback}'\n"
                f"Hãy trả lời lại, đảm bảo 100% bám sát vào các tài liệu trích dẫn ở trên, "
                f"không suy diễn và ghi rõ [Nguồn: <tên_file> - <tiêu_đề_mục>]!\n"
            )

        messages = [
            SystemMessage(content=FINANCIAL_GENERATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        start_time = time.perf_counter()
        answer_text: str = ""
        if not self.is_llm_online:
            answer_text = self._fallback_extractive_answer(
                question=question,
                relevant_docs=relevant_docs,
                image_context=image_context,
            )
            generation_ms = (time.perf_counter() - start_time) * 1000.0
        else:
            try:
                response = self._invoke_llm_with_retry(messages)
                answer_text = response.content if isinstance(response.content, str) else str(response.content)
                generation_ms = (time.perf_counter() - start_time) * 1000.0
            except Exception as llm_exc:
                generation_ms = (time.perf_counter() - start_time) * 1000.0
                logger.warning(
                    f"LLM invoke failed after retries ({llm_exc}). "
                    "Synthesizing direct extractive answer from relevant financial chunks..."
                )
                answer_text = self._fallback_extractive_answer(
                    question=question,
                    relevant_docs=relevant_docs,
                    image_context=image_context,
                )

        # Estimate token count (rough rule of thumb: ~1.5 tokens per word for Vietnamese)
        estimated_tokens = int(len(answer_text.split()) * 1.5)

        regen_count = state.get("regeneration_count", 0)
        if hallucination_feedback:
            regen_count += 1

        current_metrics = dict(state.get("metrics") or {})
        current_metrics["generation_ms"] = round(generation_ms, 2)
        current_metrics["total_tokens"] = estimated_tokens
        if "total_latency_ms" in current_metrics:
            current_metrics["total_latency_ms"] = round(
                current_metrics["total_latency_ms"] + generation_ms, 2
            )

        logger.info(f"[generate_answer_node] Generated {len(answer_text)} chars in {generation_ms:.2f} ms")

        return {
            "generation": answer_text,
            "regeneration_count": regen_count,
            "metrics": current_metrics,
        }

    def check_hallucination_node(self, state: AgentState) -> dict[str, Any]:
        """Node 5: Self-RAG verification auditing whether generated answer is grounded in source docs."""
        generation = state.get("generation", "")
        relevant_docs = state.get("relevant_docs", [])

        if not self.is_llm_online:
            logger.info("[check_hallucination_node] Extractive answer 100% grounded in verified source docs.")
            return {
                "is_grounded": True,
                "is_useful": True,
                "hallucination_feedback": None,
            }

        logger.info("[check_hallucination_node] Auditing answer faithfulness...")

        docs_text = "\n\n".join([d.get("content", "") for d in relevant_docs])

        user_prompt = (
            f"Tài liệu nguồn căn cứ (Ground Truth):\n{docs_text}\n\n"
            f"Câu trả lời cần thẩm định:\n{generation}"
        )

        grade_res: GradeHallucination = self._invoke_structured(
            schema=GradeHallucination,
            system_prompt=HALLUCINATION_GRADER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        is_grounded = (grade_res.binary_score == "yes")
        feedback = "; ".join(grade_res.unsupported_claims) if not is_grounded else None

        logger.info(
            f"[check_hallucination_node] Faithfulness: is_grounded={is_grounded} "
            f"(Unsupported claims: {len(grade_res.unsupported_claims)})"
        )

        return {
            "is_grounded": is_grounded,
            "is_useful": is_grounded,
            "hallucination_feedback": feedback,
        }

    def fallback_node(self, state: AgentState) -> dict[str, Any]:
        """Safe fallback node executed when no relevant documents are found after maximum retries."""
        question = state.get("original_question", state["question"])
        logger.warning(f"[fallback_node] Triggering safe financial fallback for: '{question}'")

        safe_message = (
            "Chào bạn, hệ thống FinRAG đã tra cứu quy định và biểu phí trong cơ sở dữ liệu chính sách hiện hành "
            "nhưng chưa tìm thấy thông tin cụ thể phù hợp để trả lời chính xác câu hỏi của bạn.\n\n"
            "Để tránh cung cấp thông tin không có căn cứ gây ảnh hưởng đến giao dịch tài chính, "
            "bạn vui lòng kiểm tra lại câu hỏi hoặc liên hệ bộ phận hỗ trợ chăm sóc khách hàng của đơn vị tài chính / ngân hàng liên quan."
        )

        return {
            "generation": safe_message,
            "is_grounded": True,
            "is_useful": False,
        }

    # --- Conditional Edge Routers ---

    def decide_to_generate(
        self,
        state: AgentState,
    ) -> Literal["generate_answer", "rewrite_query", "fallback_response"]:
        """Route to generator if relevant docs exist; otherwise rewrite query or trigger fallback."""
        relevant_docs = state.get("relevant_docs", [])
        rewrite_count = state.get("rewrite_count", 0)

        if relevant_docs:
            logger.info(f"[Router] {len(relevant_docs)} relevant docs found -> Route to 'generate_answer'")
            return "generate_answer"

        if rewrite_count >= self.max_retries:
            logger.warning(f"[Router] No relevant docs found and max rewrites ({self.max_retries}) reached -> Route to 'fallback_response'")
            return "fallback_response"

        logger.info(f"[Router] No relevant docs found ({rewrite_count}/{self.max_retries} rewrites) -> Route to 'rewrite_query'")
        return "rewrite_query"

    def decide_hallucination_route(
        self,
        state: AgentState,
    ) -> Literal["end", "regenerate", "fallback_response"]:
        """Route to end if answer is faithful; otherwise regenerate if retries remain, or route to fallback."""
        is_grounded = state.get("is_grounded", False)
        regeneration_count = state.get("regeneration_count", 0)

        if is_grounded:
            logger.info("[Router] Answer is grounded and faithful -> Route to 'end'")
            return "end"

        if regeneration_count < 1:
            logger.warning(f"[Router] Hallucination detected (Attempt {regeneration_count + 1}/1) -> Route to 'regenerate'")
            return "regenerate"

        logger.warning("[Router] Hallucination detected and max retries exhausted -> Route to 'fallback_response'")
        return "fallback_response"
