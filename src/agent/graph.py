"""LangGraph Corrective RAG (CRAG) & Self-RAG compilation with Langfuse observability."""

from __future__ import annotations

import os
import uuid
from typing import Any, Optional, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from loguru import logger

from src.agent.nodes import FinancialAgentNodes
from src.agent.state import AgentState
from src.config import Settings, get_settings


def get_langfuse_callback(settings: Optional[Settings] = None) -> Optional[Any]:
    """Instantiate Langfuse CallbackHandler for end-to-end tracing if configured.

    Langfuse v2/v3 CallbackHandler reads secret_key and host from environment variables
    while public_key is passed to the constructor.
    """
    cfg = settings or get_settings()
    if not cfg.has_langfuse:
        logger.debug("Langfuse is not configured or disabled. Tracing callback omitted.")
        return None

    try:
        # Populate environment variables for Langfuse client
        if cfg.langfuse_public_key:
            os.environ["LANGFUSE_PUBLIC_KEY"] = cfg.langfuse_public_key
        if cfg.langfuse_secret_key:
            os.environ["LANGFUSE_SECRET_KEY"] = cfg.langfuse_secret_key
        if cfg.langfuse_host:
            os.environ["LANGFUSE_HOST"] = cfg.langfuse_host

        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler(public_key=cfg.langfuse_public_key)
        logger.info(f"Langfuse tracing enabled. Target host: {cfg.langfuse_host}")
        return handler
    except ImportError:
        logger.warning("Langfuse is not installed or langfuse.langchain could not be imported.")
        return None
    except Exception as exc:
        logger.warning(f"Failed to initialize Langfuse callback handler: {exc}")
        return None


def build_financial_crag_graph(
    nodes: Optional[FinancialAgentNodes] = None,
    settings: Optional[Settings] = None,
) -> CompiledStateGraph:
    """Build, configure, and compile the financial CRAG StateGraph.

    Architecture:
    [retrieve] -> [grade_documents] -> (has relevant docs?)
                                   ├── Yes ──> [generate_answer] -> [check_hallucination] -> (faithful?)
                                   │                                                      ├── Yes ──> (END)
                                   │                                                      └── No  ──> [generate_answer]
                                   ├── No  ──> (within retry limit?)
                                   │         ├── Yes ──> [rewrite_query] -> [retrieve]
                                   │         └── No  ──> [fallback_response] -> (END)
    """
    cfg = settings or get_settings()
    agent_nodes = nodes or FinancialAgentNodes(settings=cfg)

    # 1. Initialize StateGraph with typed schema
    workflow = StateGraph(AgentState)

    # 2. Register all active nodes
    workflow.add_node("retrieve", agent_nodes.retrieve_node)
    workflow.add_node("grade_documents", agent_nodes.grade_documents_node)
    workflow.add_node("rewrite_query", agent_nodes.rewrite_query_node)
    workflow.add_node("generate_answer", agent_nodes.generate_answer_node)
    workflow.add_node("check_hallucination", agent_nodes.check_hallucination_node)
    workflow.add_node("fallback_response", agent_nodes.fallback_node)

    # 3. Define Entrypoint and Sequential Transitions
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # 4. Conditional Edge after Document Grading
    workflow.add_conditional_edges(
        "grade_documents",
        agent_nodes.decide_to_generate,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_response": "fallback_response",
        },
    )

    # 5. Query Rewrite Loop back to Retrieve
    workflow.add_edge("rewrite_query", "retrieve")

    # 6. Generation to Hallucination Check
    workflow.add_edge("generate_answer", "check_hallucination")

    # 7. Conditional Edge after Self-RAG Hallucination Audit
    workflow.add_conditional_edges(
        "check_hallucination",
        agent_nodes.decide_hallucination_route,
        {
            "end": END,
            "regenerate": "generate_answer",
            "fallback_response": "fallback_response",
        },
    )

    # 8. Fallback to End
    workflow.add_edge("fallback_response", END)

    # Compile the workflow
    compiled_app = workflow.compile()
    logger.info("Compiled Financial Corrective RAG (CRAG) StateGraph successfully.")
    return compiled_app


class FinancialAgentEngine:
    """Production wrapper providing high-level execution API with observability tracing."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        nodes: Optional[FinancialAgentNodes] = None,
    ) -> None:
        """Initialize engine with compiled graph and configuration."""
        self.settings = settings or get_settings()
        self.nodes = nodes or FinancialAgentNodes(settings=self.settings)
        self.graph = build_financial_crag_graph(nodes=self.nodes, settings=self.settings)

    def run(
        self,
        question: str,
        image_context: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> AgentState:
        """Execute the CRAG pipeline for a user question.

        Args:
            question: User inquiry in Vietnamese.
            image_context: Optional text extracted from uploaded invoice/receipt.
            session_id: Optional session identifier for tracing.

        Returns:
            AgentState: Final state containing generation, source documents, and metrics.
        """
        run_id = session_id or str(uuid.uuid4())
        logger.info(f"Executing FinancialAgentEngine for question: '{question[:60]}...' (Run ID: {run_id})")

        # Initial state setup
        initial_state: AgentState = {
            "question": question,
            "original_question": question,
            "image_context": image_context,
            "retrieved_docs": [],
            "relevant_docs": [],
            "rewrite_count": 0,
            "regeneration_count": 0,
            "generation": "",
            "is_grounded": False,
            "is_useful": False,
            "hallucination_feedback": None,
            "metrics": {
                "retrieval_latency_ms": 0.0,
                "rerank_latency_ms": 0.0,
                "generation_ms": 0.0,
                "total_tokens": 0,
            },
        }

        # Setup Langfuse callbacks if enabled
        callbacks = []
        langfuse_handler = get_langfuse_callback(self.settings)
        if langfuse_handler:
            callbacks.append(langfuse_handler)

        config: RunnableConfig = {
            "configurable": {"session_id": run_id},
        }
        if callbacks:
            config["callbacks"] = callbacks

        raw_state = self.graph.invoke(initial_state, config=config)
        final_state: AgentState = cast(AgentState, raw_state)
        logger.info(
            f"Pipeline finished for question: '{question[:40]}...'. "
            f"Grounded: {final_state.get('is_grounded')}, Useful: {final_state.get('is_useful')}"
        )
        return final_state
