"""Phase 8: IR evaluation metrics (P@K, R@K, MRR@K, nDCG@K) and ablation benchmarking."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.config import (
    EVAL_CATEGORY_CSV_PATH,
    EVAL_CHARTS_DIR,
    EVAL_COMPARISON_CSV_PATH,
    EVAL_LATEX_PATH,
    EVAL_QUERIES_PATH,
    EVAL_RESULTS_PATH,
    EVAL_SIGNIFICANCE_CSV_PATH,
)
from src.phase9_stats import (
    compute_significance_tests,
    generate_latex_tables,
    generate_paper_charts,
)
from src.storage import read_jsonl, write_json


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Fraction of all relevant items captured in top-k."""
    if not relevant_ids or k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(len(relevant_ids))


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Reciprocal rank of the first relevant item within top-k."""
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at k."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def score_query_ranking(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 10,
) -> dict[str, float]:
    """Compute P@K, R@K, MRR@K, and nDCG@K for a single query."""
    return {
        f"precision@{k}": precision_at_k(retrieved_ids, relevant_ids, k=k),
        f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k=k),
        f"mrr@{k}": mrr_at_k(retrieved_ids, relevant_ids, k=k),
        f"ndcg@{k}": ndcg_at_k(retrieved_ids, relevant_ids, k=k),
    }


def _mean_metrics(rows: list[dict[str, float]], k: int = 10) -> dict[str, float]:
    if not rows:
        return {f"precision@{k}": 0.0, f"recall@{k}": 0.0, f"mrr@{k}": 0.0, f"ndcg@{k}": 0.0}
    keys = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    return {metric: round(sum(r[metric] for r in rows) / len(rows), 4) for metric in keys}


def evaluate_models(
    hybrid_retriever: Any,
    queries: list[dict[str, Any]] | None = None,
    queries_path: Path = EVAL_QUERIES_PATH,
    k: int = 10,
    granularity: str = "chunk",
) -> dict[str, Any]:
    """Benchmark Raw BM25, Normalized BM25, Semantic E5, and Hybrid RRF across all queries."""
    eval_queries = queries if queries is not None else read_jsonl(queries_path)
    id_field = "chunk_id" if granularity == "chunk" else "doc_id"
    qrel_field = "relevant_chunk_ids" if granularity == "chunk" else "relevant_doc_ids"

    systems = [
        ("bm25_raw", "BM25 (Raw Baseline)", "bm25", False),
        ("bm25_normalized", "BM25 + Phonetic/Dialect", "bm25", True),
        ("semantic_e5", "Multilingual-E5 Semantic", "semantic", True),
        ("hybrid_rrf", "Proposed Hybrid RRF", "hybrid", True),
    ]
    if getattr(hybrid_retriever, "reranker", None) is not None:
        systems.append(("hybrid_rerank", "Hybrid RRF + Reranker", "hybrid_rerank", True))

    summary_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    per_system_details: dict[str, Any] = {}
    per_query_scores: dict[str, list[dict[str, float]]] = {}

    for sys_key, sys_label, mode, use_norm in systems:
        all_scores: list[dict[str, float]] = []
        by_type: dict[str, list[dict[str, float]]] = {}
        latencies_ms: list[float] = []

        iterator = (
            tqdm(eval_queries, desc=sys_label, unit="q")
            if len(eval_queries) >= 50
            else eval_queries
        )
        for qrec in iterator:
            resp = hybrid_retriever.search(
                query=qrec["query"],
                top_k=k,
                mode=mode,
                use_normalization=use_norm,
            )
            latencies_ms.append(float(resp.get("elapsed_ms", 0.0)))

            # Deduplicate doc_ids while preserving rank order if evaluating at doc level
            raw_ids = [r[id_field] for r in resp["results"]]
            if granularity == "doc":
                seen: set[str] = set()
                retrieved_ids = []
                for rid in raw_ids:
                    if rid not in seen:
                        seen.add(rid)
                        retrieved_ids.append(rid)
            else:
                retrieved_ids = raw_ids

            rel_set = set(qrec[qrel_field])
            metrics = score_query_ranking(retrieved_ids, rel_set, k=k)
            all_scores.append(metrics)
            by_type.setdefault(qrec["query_type"], []).append(metrics)

        overall = _mean_metrics(all_scores, k=k)
        avg_latency = round(sum(latencies_ms) / max(1, len(latencies_ms)), 2)

        summary_rows.append(
            {
                "system_key": sys_key,
                "system": sys_label,
                "num_queries": len(eval_queries),
                **overall,
                "avg_latency_ms": avg_latency,
            }
        )

        cat_breakdown: dict[str, dict[str, float]] = {}
        for qtype, qrows in sorted(by_type.items()):
            cat_metrics = _mean_metrics(qrows, k=k)
            cat_breakdown[qtype] = cat_metrics
            category_rows.append(
                {
                    "system_key": sys_key,
                    "system": sys_label,
                    "query_type": qtype,
                    "num_queries": len(qrows),
                    **cat_metrics,
                }
            )

        per_query_scores[sys_key] = all_scores
        per_system_details[sys_key] = {
            "label": sys_label,
            "overall": overall,
            "avg_latency_ms": avg_latency,
            "by_query_type": cat_breakdown,
        }

    # Compute relative gains of Proposed Hybrid RRF (and Hybrid+Rerank if enabled)
    by_key = {row["system_key"]: row for row in summary_rows}
    improvements: dict[str, dict[str, float]] = {}
    target_keys = [k_name for k_name in ("hybrid_rrf", "hybrid_rerank") if k_name in by_key]
    for tgt_key in target_keys:
        tgt = by_key[tgt_key]
        prefix = "" if tgt_key == "hybrid_rrf" else "rerank_"
        for base_key in ("bm25_raw", "bm25_normalized", "semantic_e5", "hybrid_rrf"):
            if base_key == tgt_key or base_key not in by_key:
                continue
            base = by_key[base_key]
            improvements[f"{prefix}vs_{base_key}"] = {
                metric: round(
                    ((tgt[metric] - base[metric]) / base[metric] * 100.0)
                    if base[metric] > 0
                    else 0.0,
                    2,
                )
                for metric in (f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}")
            }

    significance_rows = compute_significance_tests(per_query_scores, k=k)

    return {
        "k": k,
        "granularity": granularity,
        "num_queries": len(eval_queries),
        "summary": summary_rows,
        "per_category": category_rows,
        "improvements_pct": improvements,
        "significance": significance_rows,
        "details": per_system_details,
    }


def save_evaluation_reports(
    report: dict[str, Any],
    json_path: Path = EVAL_RESULTS_PATH,
    comparison_csv_path: Path = EVAL_COMPARISON_CSV_PATH,
    category_csv_path: Path = EVAL_CATEGORY_CSV_PATH,
    significance_csv_path: Path = EVAL_SIGNIFICANCE_CSV_PATH,
    latex_path: Path = EVAL_LATEX_PATH,
    charts_dir: Path = EVAL_CHARTS_DIR,
    export_paper_artifacts: bool = True,
) -> None:
    """Persist Phase 8-9 benchmark JSON, CSV tables, LaTeX tables, and PNG charts."""
    write_json(json_path, report)
    comparison_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report["summary"]).to_csv(comparison_csv_path, index=False, encoding="utf-8")
    pd.DataFrame(report["per_category"]).to_csv(category_csv_path, index=False, encoding="utf-8")
    sig_rows = report.get("significance", [])
    if sig_rows:
        pd.DataFrame(sig_rows).to_csv(significance_csv_path, index=False, encoding="utf-8")
    if export_paper_artifacts:
        generate_latex_tables(report, sig_rows, latex_path)
        generate_paper_charts(report, charts_dir)
