"""Ingestion module for document chunking, embeddings, and Qdrant indexing."""

from typing import TYPE_CHECKING, Any

from src.ingestion.chunker import VietnameseDocumentChunker

if TYPE_CHECKING:
    from src.ingestion.indexer import QdrantHybridIndexer

__all__ = ["VietnameseDocumentChunker", "QdrantHybridIndexer"]


def __getattr__(name: str) -> Any:
    """Lazy import for indexer to allow running CLI without runpy warnings."""
    if name == "QdrantHybridIndexer":
        from src.ingestion.indexer import QdrantHybridIndexer
        return QdrantHybridIndexer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
