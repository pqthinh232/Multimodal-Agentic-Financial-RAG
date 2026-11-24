"""State definitions and structured output schemas for LangGraph Corrective RAG."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class AgentState(TypedDict):
    """Execution state tracked across nodes in the LangGraph Corrective RAG state machine."""

    # Core user query and query evolution
    question: str
    original_question: str

    # Optional multimodal visual context extracted from receipts/invoices/documents
    image_context: Optional[str]

    # Retrieved candidate documents from Qdrant hybrid search
    retrieved_docs: list[dict[str, Any]]

    # Filtered relevant documents meeting policy relevance thresholds
    relevant_docs: list[dict[str, Any]]

    # Iteration counter for query rewrites to prevent infinite loops
    rewrite_count: int

    # Iteration counter for answer regeneration on detected hallucination
    regeneration_count: int

    # Final generated response text
    generation: str

    # Self-RAG evaluation flags
    is_grounded: bool
    is_useful: bool

    # Hallucination feedback if regenerated
    hallucination_feedback: Optional[str]

    # Performance and latency metrics
    metrics: dict[str, Any]


class GradeDocument(BaseModel):
    """Binary relevance assessment of a retrieved document chunk with reasoning."""

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document chunk contains relevant policy, fees, or procedural information to answer the question ('yes' or 'no')."
    )
    reasoning: str = Field(
        description="Brief justification in Vietnamese explaining why the document is relevant or irrelevant."
    )


class ChunkEvaluation(BaseModel):
    """Individual relevance grading for a single chunk inside a batch evaluation."""

    chunk_index: int = Field(
        description="Index of the document chunk evaluated (1-based index, e.g. 1, 2, 3, 4)."
    )
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the chunk contains relevant financial policy/fee data, 'no' otherwise."
    )
    reasoning: str = Field(
        description="Brief justification in Vietnamese explaining why the chunk is relevant or irrelevant."
    )


class BatchGradeDocuments(BaseModel):
    """Batch relevance grading evaluating all retrieved candidate chunks in a single LLM invocation."""

    evaluations: list[ChunkEvaluation] = Field(
        default_factory=list,
        description="List of relevance assessments corresponding to each candidate chunk.",
    )


class GradeHallucination(BaseModel):
    """Self-RAG faithfulness check evaluating whether generated claims are grounded in source documents."""

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the generated answer is completely grounded in and supported by the relevant documents ('yes' if faithful, 'no' if hallucinated)."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of specific statements, figures, or fee numbers present in the answer that lack evidence in the source documents.",
    )


class RewriteQuery(BaseModel):
    """Query reformulation translating colloquial user inquiries into standardized financial terminology."""

    improved_query: str = Field(
        description="Optimized search query formulated using formal Vietnamese financial terms, fee schedules, or banking policies."
    )
    financial_keywords: list[str] = Field(
        default_factory=list,
        description="Key financial entities, e-wallet terms, or regulation codes identified in the query.",
    )
