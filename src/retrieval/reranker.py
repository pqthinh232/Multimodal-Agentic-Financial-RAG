"""Cross-Encoder Reranker for Vietnamese Financial Retrieval.

Wraps BAAI/bge-reranker-v2-m3 with FP16 CUDA acceleration and CPU fallback,
producing calibrated sigmoid relevance scores and execution latency benchmarks.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger
from sentence_transformers import CrossEncoder

from src.config import Settings, get_settings


class CrossEncoderReranker:
    """High-precision cross-encoder reranker for financial document candidates."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ) -> None:
        """Initialize the cross-encoder model with device selection and dtype setup.

        Args:
            settings: Optional application settings.
            model_name: Hugging Face model identifier (defaults to BAAI/bge-reranker-v2-m3).
            device: Compute device ('cuda' or 'cpu').
            use_fp16: Whether to enable FP16 half-precision on CUDA.
        """
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.reranker_model_name

        # Resolve device
        if device is not None:
            self.device = device
        elif self.settings.reranker_device:
            self.device = self.settings.reranker_device if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.use_fp16 = use_fp16 and (self.device == "cuda")

        logger.info(
            f"Loading CrossEncoderReranker: '{self.model_name}' "
            f"on device='{self.device}', fp16={self.use_fp16}"
        )

        model_kwargs: dict[str, Any] = {}
        if self.use_fp16:
            model_kwargs["torch_dtype"] = torch.float16

        try:
            self.model = CrossEncoder(
                model_name_or_path=self.model_name,
                device=self.device,
                model_kwargs=model_kwargs,
                trust_remote_code=True,
            )
            logger.info("Cross-Encoder reranker model loaded successfully.")
        except Exception as exc:
            logger.warning(f"Standard model download/check failed ({exc}). Retrying with local_files_only=True...")
            try:
                self.model = CrossEncoder(
                    model_name_or_path=self.model_name,
                    device=self.device,
                    model_kwargs=model_kwargs,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                logger.info("Cross-Encoder reranker loaded successfully from local cache.")
            except Exception as cache_exc:
                logger.error(
                    f"Failed to load CrossEncoder with device='{self.device}', falling back to CPU: {cache_exc}"
                )
                self.device = "cpu"
                self.use_fp16 = False
                try:
                    self.model = CrossEncoder(
                        model_name_or_path=self.model_name,
                        device="cpu",
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                except Exception:
                    self.model = CrossEncoder(
                        model_name_or_path=self.model_name,
                        device="cpu",
                        trust_remote_code=True,
                    )
                logger.info("Cross-Encoder model loaded successfully on CPU fallback.")

    @staticmethod
    def _compute_sigmoid(logits: np.ndarray) -> np.ndarray:
        """Compute stable sigmoid transformation mapping raw logits to [0.0, 1.0]."""
        # Clip logits to avoid numerical overflow in exp
        clipped = np.clip(logits, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 4,
        batch_size: int = 16,
    ) -> tuple[list[dict[str, Any]], float]:
        """Rerank candidate documents against query using cross-encoder scoring.

        Args:
            query: Input user financial query or rewritten question.
            documents: Candidate chunks, each containing 'content' and metadata.
            top_k: Maximum number of top-scoring documents to return.
            batch_size: Batch size for cross-encoder inference.

        Returns:
            tuple[list[dict[str, Any]], float]:
                - Sorted list of top_k document dicts with added 'rerank_score'.
                - Execution latency in milliseconds.
        """
        if not query or not query.strip():
            logger.warning("Empty query provided to CrossEncoderReranker.")
            return [], 0.0

        if not documents:
            logger.debug("Empty document list passed to CrossEncoderReranker.")
            return [], 0.0

        # Construct (query, text) pairs for cross-encoder scoring
        pairs: list[tuple[str, str]] = []
        for doc in documents:
            content = doc.get("content", "")
            pairs.append((query, content))

        start_time = time.perf_counter()
        try:
            raw_scores = self.model.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            logger.error(f"Inference failure during CrossEncoder reranking: {exc}")
            raise RuntimeError(f"CrossEncoder prediction error: {exc}") from exc

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # Normalize raw logits to calibrated probabilities [0, 1] via sigmoid
        normalized_scores = self._compute_sigmoid(raw_scores)

        # Attach rerank_score to document copies
        ranked_docs: list[dict[str, Any]] = []
        for doc, score in zip(documents, normalized_scores):
            item = dict(doc)
            item["rerank_score"] = float(score)
            ranked_docs.append(item)

        # Sort descending by rerank_score
        ranked_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
        top_docs = ranked_docs[:top_k]

        top_score = top_docs[0]["rerank_score"] if top_docs else 0.0
        logger.info(
            f"Reranked {len(documents)} candidates -> Top {len(top_docs)} in {latency_ms:.2f} ms "
            f"(Highest score: {top_score:.4f})"
        )

        return top_docs, latency_ms
