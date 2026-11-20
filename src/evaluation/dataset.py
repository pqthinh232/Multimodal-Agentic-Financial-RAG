"""Vietnamese Financial QA Evaluation Dataset and Loader.

Conforms to SPEC.md target directory structure.
Provides 20 curated Vietnamese financial QA test cases across 4 categories:
1. direct_lookup (exact fee and limit lookups)
2. ambiguous_colloquial (slang, abbreviations, and informal queries)
3. multi_hop (cross-table reasoning and policy lookups)
4. out_of_domain_trap (adversarial and non-financial queries)
"""

from __future__ import annotations

from src.evaluation.synthetic_data import (
    BenchmarkCategory,
    BenchmarkItem,
    SYNTHETIC_QA_CASES,
    generate_synthetic_benchmark,
    load_benchmark_dataset,
)

__all__ = [
    "BenchmarkCategory",
    "BenchmarkItem",
    "SYNTHETIC_QA_CASES",
    "generate_synthetic_benchmark",
    "load_benchmark_dataset",
]
