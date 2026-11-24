"""Reranker Sigmoid Threshold Ablation Study.

Evaluates how varying the Cross-Encoder relevance score threshold
affects Context Precision@4, Context Recall@4, and F1 across Vietnamese financial queries.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import numpy as np
from typing import Any
from src.config import get_settings
from src.evaluation.synthetic_data import load_benchmark_dataset
from src.ingestion.indexer import QdrantHybridIndexer
from src.retrieval.hybrid_retriever import HybridFinancialRetriever
from src.evaluation.run_eval import FinancialRAGEvaluator


def update_latest_metrics(key: str, data: dict[str, Any]) -> None:
    """Save ablation results into data/eval/latest_metrics.json."""
    settings = get_settings()
    metrics_path = settings.project_root / "data" / "eval" / "latest_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing[key] = data
    existing["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def run_threshold_ablation(thresholds: list[float] = [0.30, 0.45, 0.50, 0.58, 0.65]) -> dict[str, dict[str, float]]:
    settings = get_settings()
    dataset = load_benchmark_dataset(settings.project_root / "data" / "eval" / "vietnamese_fin_qa.json")
    indexer = QdrantHybridIndexer(settings=settings)
    retriever = HybridFinancialRetriever(settings=settings, client=indexer.client)
    evaluator = FinancialRAGEvaluator(settings=settings)

    print(f"\nPre-retrieving candidate chunks for {len(dataset)} items once...")
    item_candidates: list[tuple[Any, list[dict[str, Any]]]] = []
    for idx, item in enumerate(dataset, 1):
        docs = retriever.retrieve(item.question, top_k=4)
        item_candidates.append((item, docs))
        if idx % 8 == 0 or idx == len(dataset):
            print(f"  Retrieved {idx}/{len(dataset)} items...")

    print(f"\nEvaluating candidate thresholds strictly on in-domain (24) vs trap (8) items: {thresholds}\n")
    results_table: dict[str, dict[str, float]] = {}

    for thresh in thresholds:
        precisions = []
        recalls = []
        trap_rejections = []

        for item, docs in item_candidates:
            # Filter by candidate threshold
            filtered_docs = [d for d in docs if d.get("rerank_score", 0.0) >= thresh]

            if item.category != "out_of_domain_trap":
                # In-domain metrics evaluated strictly on genuine financial questions (24 cases)
                cp = evaluator.compute_context_precision(filtered_docs, item.ground_truth_context, category=item.category)
                cr = evaluator.compute_context_recall(filtered_docs, item.ground_truth_context, category=item.category)
                precisions.append(cp)
                recalls.append(cr)
            else:
                # Out-of-domain traps evaluated strictly via Trap Rejection Rate (8 cases)
                # Successfully rejected if no noisy chunks passed threshold
                trap_rejections.append(1.0 if not filtered_docs else 0.0)

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        mean_r = float(np.mean(recalls)) if recalls else 0.0
        mean_f1 = (2 * mean_p * mean_r) / max(1e-6, mean_p + mean_r)
        mean_trap = float(np.mean(trap_rejections)) if trap_rejections else 0.0

        key = f"{thresh:.2f}"
        results_table[key] = {
            "precision": round(mean_p, 4),
            "recall": round(mean_r, 4),
            "f1": round(mean_f1, 4),
            "trap_rejection": round(mean_trap, 4),
        }
        print(f"Threshold {thresh:.2f} -> In-Domain Precision: {mean_p:.4f} | Recall: {mean_r:.4f} | F1: {mean_f1:.4f} | Trap Rejection: {mean_trap:.4f}")

    # Update Single Source of Truth
    update_latest_metrics("reranker_threshold_ablation", results_table)
    print("\nUpdated latest_metrics.json with calibrated ablation results.")

    return results_table


if __name__ == "__main__":
    run_threshold_ablation()
