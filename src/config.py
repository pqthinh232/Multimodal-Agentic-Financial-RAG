"""Application configuration management using Pydantic Settings.

Provides strongly typed configuration loading from environment variables
and `.env` files with validation, defaults, and helper accessors.
"""

import os
# Ensure Hugging Face loads local cached models without DNS retries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for FinRAG services and agent workflows."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- System & Application Settings ---
    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Runtime environment identifier",
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    api_host: str = Field(
        default="0.0.0.0",
        description="FastAPI binding host",
    )
    api_port: int = Field(
        default=8080,
        description="FastAPI port",
    )
    streamlit_port: int = Field(
        default=8501,
        description="Streamlit UI port",
    )

    # --- Project Paths ---
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent,
        description="Absolute path to repository root directory",
    )

    @property
    def data_raw_dir(self) -> Path:
        """Directory holding raw financial markdown and PDF documents."""
        path = self.project_root / "data" / "raw"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def data_eval_dir(self) -> Path:
        """Directory holding evaluation benchmarks and golden QA datasets."""
        path = self.project_root / "data" / "eval"
        path.mkdir(parents=True, exist_ok=True)
        return path

    # --- Qdrant Vector Database ---
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="URL of the Qdrant vector database",
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        description="Optional API key for Qdrant Cloud or secure instance",
    )
    qdrant_collection_name: str = Field(
        default="momo_fin_knowledge",
        description="Qdrant collection name for financial documents",
    )
    qdrant_vector_size: int = Field(
        default=1024,
        description="Vector dimension for dense embeddings (1024 for BAAI/bge-m3)",
    )
    qdrant_distance: str = Field(
        default="Cosine",
        description="Distance metric for vector similarity (Cosine, Dot, Euclid)",
    )
    qdrant_timeout: int = Field(
        default=30,
        description="Timeout in seconds for Qdrant operations",
    )

    # --- Embedding & Reranking Models ---
    dense_embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="Hugging Face model ID for dense semantic vector representation",
    )
    sparse_embedding_model: str = Field(
        default="Qdrant/bm25",
        description="Sparse model ID for BM25 term frequency representation",
    )
    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-encoder model for high-precision reranking",
    )
    reranker_device: str = Field(
        default="cuda",
        description="Device for reranker inference (cuda, cpu)",
    )
    retrieval_top_k: int = Field(
        default=15,
        description="Initial number of candidate chunks to retrieve per search modality",
    )
    rerank_top_n: int = Field(
        default=5,
        description="Number of top chunks retained after cross-encoder reranking",
    )

    # --- Primary LLM Serving (vLLM / OpenAI-compatible endpoint) ---
    llm_base_url: str = Field(
        default="http://localhost:8000/v1",
        description="Base URL for OpenAI-compatible vLLM server",
    )
    llm_api_key: str = Field(
        default="EMPTY",
        description="API key for vLLM or OpenAI service",
    )
    llm_model_name: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        description="LLM checkpoint identifier",
    )
    llm_temperature: float = Field(
        default=0.1,
        description="Sampling temperature for deterministic financial QA",
    )
    llm_max_tokens: int = Field(
        default=2048,
        description="Maximum tokens generated per response",
    )
    llm_request_timeout: float = Field(
        default=60.0,
        description="HTTP client timeout in seconds for LLM invocations",
    )

    # --- Fallback LLM Providers ---
    fallback_llm_provider: Literal["ollama", "openai"] = Field(
        default="ollama",
        description="Fallback LLM provider when primary vLLM is unavailable",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server endpoint for local fallback",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key for hosted commercial fallback",
    )

    # --- Multimodal: Vision-Language Model (VLM / OCR) ---
    vlm_base_url: Optional[str] = Field(
        default=None,
        description="Base URL for OpenAI-compatible vision-language endpoint",
    )
    vlm_api_key: Optional[str] = Field(
        default=None,
        description="API key for VLM endpoint",
    )
    vlm_model_name: Optional[str] = Field(
        default=None,
        description="Vision model checkpoint for receipt and invoice analysis",
    )
    ocr_engine: str = Field(
        default="tesseract",
        description="OCR engine identifier (tesseract, easyocr)",
    )
    ocr_languages: str = Field(
        default="vie+eng",
        description="Languages to extract via OCR",
    )

    # --- Evaluation & LLM-as-a-Judge ---
    judge_base_url: Optional[str] = Field(
        default=None,
        description="Base URL for OpenAI-compatible LLM Judge endpoint",
    )
    judge_api_key: Optional[str] = Field(
        default=None,
        description="API key for LLM Judge endpoint",
    )
    judge_model: Optional[str] = Field(
        default=None,
        description="Model identifier for LLM Judge",
    )
    eval_sleep_sec: float = Field(
        default=1.5,
        description="Delay in seconds between evaluation LLM calls to prevent 429 rate limits",
    )

    def model_post_init(self, __context: Any) -> None:
        """Resolve fallbacks for VLM and Judge settings to primary LLM configuration."""
        if not self.vlm_base_url:
            self.vlm_base_url = self.llm_base_url
        if not self.vlm_api_key or self.vlm_api_key == "EMPTY":
            self.vlm_api_key = self.llm_api_key
        if not self.vlm_model_name:
            self.vlm_model_name = self.llm_model_name

        if not self.judge_base_url:
            self.judge_base_url = self.llm_base_url
        if not self.judge_api_key or self.judge_api_key == "EMPTY":
            self.judge_api_key = self.llm_api_key
        if not self.judge_model:
            self.judge_model = self.llm_model_name

    # --- Observability (Langfuse) ---
    enable_langfuse: bool = Field(
        default=True,
        description="Flag indicating whether to export traces to Langfuse",
    )
    langfuse_public_key: Optional[str] = Field(
        default=None,
        description="Langfuse public project key",
    )
    langfuse_secret_key: Optional[str] = Field(
        default=None,
        description="Langfuse secret project key",
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse server host URL",
    )

    # --- Corrective RAG (CRAG) Parameters ---
    document_relevance_threshold: float = Field(
        default=0.45,
        description="Threshold score determining whether retrieved document is relevant (calibrated via ablation)",
    )
    rerank_score_threshold: float = Field(
        default=0.45,
        description="Calibrated Sigmoid cutoff threshold for cross-encoder reranker",
    )
    max_correction_retries: int = Field(
        default=2,
        description="Maximum query rewrite & retrieval iterations before falling back",
    )

    @property
    def has_langfuse(self) -> bool:
        """Check whether Langfuse is fully configured and enabled."""
        return (
            self.enable_langfuse
            and bool(self.langfuse_public_key)
            and bool(self.langfuse_secret_key)
            and not self.langfuse_public_key.startswith("pk-lf-placeholder")
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retrieve cached application settings singleton instance.

    Returns:
        Settings: Validated configuration loaded from environment or defaults.
    """
    return Settings()
