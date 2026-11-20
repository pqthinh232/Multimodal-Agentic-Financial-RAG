"""Evaluation package for FinRAG financial RAG benchmark and metrics."""

from src.evaluation.synthetic_data import (
    BenchmarkItem,
    generate_synthetic_benchmark,
    load_benchmark_dataset,
)

__all__ = [
    "BenchmarkItem",
    "generate_synthetic_benchmark",
    "load_benchmark_dataset",
]
