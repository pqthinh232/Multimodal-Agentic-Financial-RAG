"""Hybrid Financial Retriever for Vietnamese Finance & E-Wallet Support.

Combines Qdrant Hybrid Search (Dense + Sparse BM25 via Reciprocal Rank Fusion)
with Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) to deliver high-precision,
hallucination-resistant chunks with RRF and rerank scores.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
from fastembed import SparseTextEmbedding
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingestion.indexer import get_or_create_local_qdrant_client
from src.retrieval.reranker import CrossEncoderReranker


class HybridFinancialRetriever:
    """Production hybrid retriever fusing dense semantic vectors and sparse BM25 in Qdrant."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[QdrantClient] = None,
        dense_model: Optional[SentenceTransformer] = None,
        sparse_model: Optional[SparseTextEmbedding] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        collection_name: Optional[str] = None,
        top_k: int = 15,
        final_k: int = 4,
    ) -> None:
        """Initialize hybrid retriever with Qdrant client, models, and candidate thresholds.

        Args:
            settings: Application settings.
            client: Pre-configured QdrantClient instance (or built from settings).
            dense_model: Pre-loaded dense embedding model.
            sparse_model: Pre-loaded BM25 sparse model.
            reranker: Pre-loaded CrossEncoderReranker instance.
            collection_name: Target Qdrant collection name.
            top_k: Number of candidate chunks to prefetch via RRF fusion (default: 15).
            final_k: Number of top chunks to retain after cross-encoder reranking (default: 4).
        """
        self.settings = settings or get_settings()
        self.collection_name = collection_name or self.settings.qdrant_collection_name
        self.top_k = top_k or self.settings.retrieval_top_k
        self.final_k = final_k or self.settings.rerank_top_n

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Initialize Qdrant Client
        if client is not None:
            self.client = client
        elif self.settings.qdrant_url in [":memory:", "memory"]:
            self.client = QdrantClient(location=":memory:")
            logger.info("Retriever connected to in-memory Qdrant instance.")
        elif (
            self.settings.qdrant_url in ["local", "storage"]
            or self.settings.qdrant_url.startswith("local:")
            or self.settings.qdrant_url.startswith("path:")
            or not self.settings.qdrant_url.startswith("http")
        ):
            storage_path = (
                "data/qdrant_storage"
                if self.settings.qdrant_url in ["local", "storage"]
                else self.settings.qdrant_url.replace("local:", "").replace("path:", "")
            )
            self.client = get_or_create_local_qdrant_client(storage_path)
            logger.info(f"Retriever connected to local persistent Qdrant at '{storage_path}'.")
        else:
            try:
                test_client = QdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key,
                    timeout=2,
                )
                test_client.get_collections()
                self.client = test_client
                logger.info(f"Retriever connected to Qdrant at {self.settings.qdrant_url}")
            except Exception as exc:
                if "localhost" in self.settings.qdrant_url or "127.0.0.1" in self.settings.qdrant_url:
                    storage_path = "data/qdrant_storage"
                    logger.warning(
                        f"Qdrant server at '{self.settings.qdrant_url}' is not running ({exc}). "
                        f"Retriever falling back to local persistent disk storage at '{storage_path}'."
                    )
                    self.client = get_or_create_local_qdrant_client(storage_path)
                else:
                    logger.error(f"Retriever failed to connect to Qdrant: {exc}")
                    raise ConnectionError(f"Qdrant connection failure in retriever: {exc}") from exc

        # Initialize dense model
        if dense_model is not None:
            self.dense_model = dense_model
        else:
            logger.info(f"Retriever loading dense model: {self.settings.dense_embedding_model}")
            try:
                self.dense_model = SentenceTransformer(
                    self.settings.dense_embedding_model,
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                self.dense_model = SentenceTransformer(
                    self.settings.dense_embedding_model,
                    device=device,
                )

        # Initialize sparse model
        if sparse_model is not None:
            self.sparse_model = sparse_model
        else:
            logger.info(f"Retriever loading sparse model: {self.settings.sparse_embedding_model}")
            self.sparse_model = SparseTextEmbedding(
                model_name=self.settings.sparse_embedding_model
            )

        # Initialize reranker
        if reranker is not None:
            self.reranker = reranker
        else:
            logger.info("Initializing default CrossEncoderReranker...")
            self.reranker = CrossEncoderReranker(settings=self.settings)

        logger.info(
            f"HybridFinancialRetriever ready (collection='{self.collection_name}', "
            f"prefetch_top_k={self.top_k}, final_k={self.final_k})"
        )

    def retrieve_candidates(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Query Qdrant using RRF fusion over dense and sparse vectors.

        Args:
            query: User financial question or search query.
            top_k: Number of candidates to prefetch.

        Returns:
            tuple[list[dict[str, Any]], float]: List of candidate chunks and retrieval latency (ms).
        """
        k = top_k or self.top_k
        if not query or not query.strip():
            logger.warning("Empty query passed to retrieve_candidates.")
            return [], 0.0

        start_time = time.perf_counter()

        # Step 1: Compute query dense embedding
        dense_vec = self.dense_model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        # Step 2: Compute query sparse BM25 embedding
        sparse_res_list = list(self.sparse_model.embed([query]))
        if not sparse_res_list:
            logger.warning(f"Sparse model returned empty embeddings for query: '{query}'")
            return [], 0.0

        sparse_res = sparse_res_list[0]
        sparse_vec = SparseVector(
            indices=sparse_res.indices.tolist(),
            values=sparse_res.values.tolist(),
        )

        # Step 3: Query Qdrant with Reciprocal Rank Fusion (RRF)
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    Prefetch(
                        query=dense_vec,
                        using="dense",
                        limit=k,
                    ),
                    Prefetch(
                        query=sparse_vec,
                        using="sparse",
                        limit=k,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        except Exception as exc:
            logger.error(f"Error querying Qdrant points with RRF: {exc}")
            raise RuntimeError(f"Qdrant RRF query failed: {exc}") from exc

        retrieval_latency_ms = (time.perf_counter() - start_time) * 1000.0

        candidates: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            candidates.append({
                "doc_id": payload.get("doc_id", str(point.id)),
                "content": payload.get("content", ""),
                "source_file": payload.get("source_file", "unknown.md"),
                "section_title": payload.get("section_title", ""),
                "rrf_score": float(point.score) if point.score is not None else 0.0,
                "metadata": payload,
            })

        logger.info(
            f"Retrieved {len(candidates)} candidate chunks via RRF in {retrieval_latency_ms:.2f} ms"
        )
        return candidates, retrieval_latency_ms

    def retrieve_and_rerank(
        self,
        query: str,
        top_k: Optional[int] = None,
        final_k: Optional[int] = None,
        skip_rerank: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Execute end-to-end retrieval: RRF prefetch followed by Cross-Encoder reranking.

        Args:
            query: Input financial question or search prompt.
            top_k: Candidate prefetch limit (defaults to self.top_k).
            final_k: Number of reranked documents to return (defaults to self.final_k).
            skip_rerank: If True, bypass Cross-Encoder and return top RRF results directly (ultra-fast < 0.5s).

        Returns:
            tuple[list[dict[str, Any]], dict[str, float]]:
                - List of top final_k document dicts with content, metadata, rrf_score, and rerank_score.
                - Dictionary containing latency breakdown in milliseconds.
        """
        k_prefetch = top_k or self.top_k
        k_final = final_k or self.final_k

        # 1. Hybrid Prefetch via Qdrant RRF
        candidates, retrieval_ms = self.retrieve_candidates(query=query, top_k=k_prefetch)

        if not candidates:
            logger.warning(f"No candidate documents found in Qdrant for query: '{query}'")
            return [], {
                "retrieval_latency_ms": retrieval_ms,
                "rerank_latency_ms": 0.0,
                "total_latency_ms": retrieval_ms,
            }

        if skip_rerank:
            for doc in candidates[:k_final]:
                doc["rerank_score"] = float(doc.get("rrf_score", 0.85))
            return candidates[:k_final], {
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "rerank_latency_ms": 0.0,
                "total_latency_ms": round(retrieval_ms, 2),
            }

        # 2. Cross-Encoder Reranking
        reranked_docs, rerank_ms = self.reranker.rerank(
            query=query,
            documents=candidates,
            top_k=k_final,
        )

        total_ms = retrieval_ms + rerank_ms

        metrics = {
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "rerank_latency_ms": round(rerank_ms, 2),
            "total_latency_ms": round(total_ms, 2),
        }

        logger.info(
            f"End-to-end hybrid retrieval complete for '{query[:40]}...': "
            f"{len(reranked_docs)} chunks returned in {total_ms:.2f} ms"
        )
        return reranked_docs, metrics

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        final_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Convenience method returning reranked documents directly."""
        docs, _ = self.retrieve_and_rerank(query=query, top_k=top_k, final_k=final_k)
        return docs

    def retrieve_dense_only(
        self,
        query: str,
        top_k: int = 4,
    ) -> tuple[list[dict[str, Any]], float]:
        """Baseline retrieval querying only dense semantic embeddings (no sparse BM25, no reranker).

        Used as the Baseline Naive RAG comparison in the benchmarking suite.
        """
        if not query or not query.strip():
            return [], 0.0

        start_time = time.perf_counter()
        dense_vec = self.dense_model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="dense",
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            logger.error(f"Error querying dense points: {exc}")
            return [], 0.0

        retrieval_latency_ms = (time.perf_counter() - start_time) * 1000.0
        candidates: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            candidates.append({
                "doc_id": payload.get("doc_id", str(point.id)),
                "content": payload.get("content", ""),
                "source_file": payload.get("source_file", "unknown.md"),
                "section_title": payload.get("section_title", ""),
                "score": float(point.score) if point.score is not None else 0.0,
                "metadata": payload,
            })

        return candidates, retrieval_latency_ms
