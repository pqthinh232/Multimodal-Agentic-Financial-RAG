"""Qdrant Hybrid Indexer for Vietnamese Financial Documents.

Configures Qdrant collections with Named Dense Vectors (BAAI/bge-m3 or
bkai-foundation-models/vietnamese-bi-encoder) and Named Sparse Vectors (Qdrant/bm25)
and provides idempotent batch upserts.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any, List, Optional

import torch
from fastembed import SparseTextEmbedding
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingestion.chunker import VietnameseDocumentChunker


class QdrantHybridIndexer:
    """Manages dense and sparse vector indexing into Qdrant for financial RAG."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[QdrantClient] = None,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_name: Optional[str] = None,
        dense_model_name: Optional[str] = None,
        sparse_model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initialize indexer with vector models and Qdrant client connection."""
        self.settings = settings or get_settings()
        self.qdrant_url = qdrant_url or self.settings.qdrant_url
        self.qdrant_api_key = qdrant_api_key or self.settings.qdrant_api_key
        self.collection_name = collection_name or self.settings.qdrant_collection_name
        self.dense_model_name = dense_model_name or self.settings.dense_embedding_model
        self.sparse_model_name = sparse_model_name or self.settings.sparse_embedding_model

        # Determine target compute device
        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(
            f"Initializing QdrantHybridIndexer on {self.qdrant_url} "
            f"(Collection: {self.collection_name}, Device: {self.device})"
        )

        # Initialize Qdrant Client
        if client is not None:
            self.client = client
            logger.info("Using supplied QdrantClient instance.")
        elif self.qdrant_url in [":memory:", "memory"]:
            self.client = QdrantClient(location=":memory:")
            logger.info("Using in-memory QdrantClient.")
        else:
            try:
                self.client = QdrantClient(
                    url=self.qdrant_url,
                    api_key=self.qdrant_api_key,
                    timeout=int(self.settings.qdrant_timeout),
                )
                logger.info("Successfully connected to Qdrant server.")
            except Exception as exc:
                logger.error(f"Failed to connect to Qdrant at {self.qdrant_url}: {exc}")
                raise ConnectionError(f"Cannot connect to Qdrant: {exc}") from exc

        # Initialize dense embedding model
        logger.info(f"Loading dense embedding model: {self.dense_model_name}")
        try:
            self.dense_model = SentenceTransformer(
                self.dense_model_name,
                device=self.device,
            )
        except Exception as exc:
            logger.warning(f"Standard dense model load failed ({exc}), attempting local_files_only...")
            try:
                self.dense_model = SentenceTransformer(
                    self.dense_model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception as inner_exc:
                logger.error(f"Failed to load dense model '{self.dense_model_name}': {inner_exc}")
                raise RuntimeError(f"Error loading dense embedding model: {inner_exc}") from inner_exc

        self.dense_dim = self.dense_model.get_sentence_embedding_dimension()
        logger.info(f"Dense model loaded. Embedding dimension: {self.dense_dim}")

        # Initialize sparse embedding model
        logger.info(f"Loading sparse BM25 model: {self.sparse_model_name}")
        try:
            self.sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
            logger.info("Sparse BM25 model loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load sparse model '{self.sparse_model_name}': {exc}")
            raise RuntimeError(f"Error loading sparse embedding model: {exc}") from exc

    def create_collection(self, recreate: bool = False) -> None:
        """Create or recreate the Qdrant hybrid collection with named vectors.

        Args:
            recreate: If True, delete existing collection before recreating.
        """
        try:
            exists = self.client.collection_exists(collection_name=self.collection_name)
        except Exception as exc:
            logger.error(f"Failed to check collection existence for '{self.collection_name}': {exc}")
            raise

        if exists and recreate:
            logger.warning(f"Recreating collection '{self.collection_name}'. Deleting previous...")
            self.client.delete_collection(collection_name=self.collection_name)
            exists = False

        if not exists:
            logger.info(
                f"Creating collection '{self.collection_name}' with dense (dim={self.dense_dim}) "
                f"and sparse BM25 vectors..."
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(
                        size=int(self.dense_dim or 768),
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                },
            )
            logger.info(f"Collection '{self.collection_name}' successfully created.")
        else:
            logger.info(f"Collection '{self.collection_name}' already exists. Skipping creation.")

    def embed_dense(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Compute normalized dense vector embeddings.

        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for model inference.

        Returns:
            list[list[float]]: List of float vector embeddings.
        """
        if not texts:
            return []

        embeddings = self.dense_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_sparse(self, texts: list[str]) -> list[SparseVector]:
        """Compute sparse BM25 vector representations using fastembed.

        Args:
            texts: List of text strings to embed.

        Returns:
            list[SparseVector]: List of Qdrant SparseVector objects.
        """
        if not texts:
            return []

        sparse_embeddings = list(self.sparse_model.embed(texts))
        sparse_vectors: list[SparseVector] = []
        for emb in sparse_embeddings:
            sparse_vectors.append(
                SparseVector(
                    indices=emb.indices.tolist(),
                    values=emb.values.tolist(),
                )
            )
        return sparse_vectors

    def upsert_documents(
        self,
        chunks: list[dict[str, Any]],
        batch_size: int = 32,
    ) -> int:
        """Embed and upsert document chunks into Qdrant idempotently.

        Args:
            chunks: List of chunk dictionaries with 'content' and 'metadata'.
            batch_size: Number of records to process per batch.

        Returns:
            int: Number of points successfully upserted.
        """
        if not chunks:
            logger.warning("No chunks provided to upsert.")
            return 0

        self.create_collection(recreate=False)

        total_upserted = 0
        total_chunks = len(chunks)
        logger.info(f"Starting ingestion of {total_chunks} chunks (batch_size={batch_size})...")

        for idx in range(0, total_chunks, batch_size):
            batch = chunks[idx : idx + batch_size]
            texts = [c["content"] for c in batch]

            # Compute dense and sparse embeddings
            dense_vectors = self.embed_dense(texts, batch_size=batch_size)
            sparse_vectors = self.embed_sparse(texts)

            points: list[PointStruct] = []
            for j, chunk in enumerate(batch):
                doc_id = chunk["metadata"].get("doc_id", f"chunk_{idx + j}")
                # Generate deterministic UUID for idempotent upserts
                point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id))

                payload: dict[str, Any] = {
                    "content": chunk["content"],
                    **chunk["metadata"],
                }

                point = PointStruct(
                    id=point_uuid,
                    vector={
                        "dense": dense_vectors[j],
                        "sparse": sparse_vectors[j],
                    },
                    payload=payload,
                )
                points.append(point)

            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )
                total_upserted += len(points)
                logger.debug(
                    f"Upserted batch {idx // batch_size + 1}: {len(points)} points "
                    f"({total_upserted}/{total_chunks})"
                )
            except Exception as exc:
                logger.error(f"Failed to upsert batch starting at index {idx}: {exc}")
                raise RuntimeError(f"Error during Qdrant batch upsert: {exc}") from exc

        logger.info(f"Successfully upserted {total_upserted} points into '{self.collection_name}'.")
        return total_upserted

    def index_directory(
        self,
        raw_data_dir: Optional[Path | str] = None,
        recreate_collection: bool = False,
        batch_size: int = 32,
    ) -> int:
        """End-to-end pipeline: read directory markdown files, chunk, and index to Qdrant.

        Args:
            raw_data_dir: Directory containing raw markdown documents.
            recreate_collection: If True, drops previous collection.
            batch_size: Ingestion batch size.

        Returns:
            int: Total points indexed.
        """
        data_path = Path(raw_data_dir) if raw_data_dir else self.settings.data_raw_dir
        if not data_path.exists():
            logger.error(f"Data directory does not exist: {data_path}")
            raise FileNotFoundError(f"Directory not found: {data_path}")

        logger.info(f"Initiating document ingestion pipeline from: {data_path}")
        chunker = VietnameseDocumentChunker()
        chunks = chunker.split_directory(directory_path=data_path, pattern="*.md")

        if not chunks:
            logger.warning(f"No markdown documents found or chunks generated from {data_path}.")
            return 0

        if recreate_collection:
            self.create_collection(recreate=True)

        count = self.upsert_documents(chunks=chunks, batch_size=batch_size)
        return count


def main() -> None:
    """CLI entrypoint for executing Qdrant ingestion."""
    parser = argparse.ArgumentParser(
        description="MoMo-FinBot: Index Vietnamese financial documents into Qdrant Hybrid Collection."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to directory containing raw markdown files (defaults to data/raw).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the Qdrant collection from scratch (clears existing data).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding calculation and Qdrant upsert (default: 32).",
    )

    args = parser.parse_args()

    try:
        indexer = QdrantHybridIndexer()
        total = indexer.index_directory(
            raw_data_dir=args.data_dir,
            recreate_collection=args.recreate,
            batch_size=args.batch_size,
        )
        logger.info(f"Indexing completed successfully. Total vectors indexed: {total}")
    except Exception as exc:
        logger.exception(f"Ingestion process terminated with error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
