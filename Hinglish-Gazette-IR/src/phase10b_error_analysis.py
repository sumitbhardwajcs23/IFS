"""Phase 10B: Diagnostic error & failure-mode analysis across Hinglish query styles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import EVAL_CHARTS_DIR, EVAL_DIR, EVAL_QUERIES_PATH
from src.phase8_eval import mrr_at_k, ndcg_at_k
from src.storage import read_jsonl, write_json

ERROR_ANALYSIS_JSON_PATH = EVAL_DIR / "error_analysis.json"


def _classify_failure_mode(query_rec: dict[str, Any], norm_dict: dict[str, Any]) -> str:
    """Categorize a failed query into a root-cause bucket without fabrication."""
    qtype = query_rec.get("query_type", "")
    expansions = norm_dict.get("dialect_expansions") or {}
    corrections = norm_dict.get("phonetic_corrections") or {}
    if qtype == "dialect_regional" and not expansions:
        return "oov_regional_dialect"
    if qtype == "phonetic_typo" and not corrections:
        return "unmapped_phonetic_spelling"
    if len((norm_dict.get("bm25_tokens") or [])) <= 2:
        return "underspecified_short_query"
    return "formal_statutory_vocabulary_gap"


def run_error_analysis(
    hybrid_retriever: Any,
    queries: list[dict[str, Any]] | None = None,
    queries_path: Path = EVAL_QUERIES_PATH,
    k: int = 10,
    include_rerank: bool = False,
) -> dict[str, Any]:
    """Run per-query failure, top-1 accuracy, and rescue diagnostics across 200 queries."""
    eval_queries = queries if queries is not None else read_jsonl(queries_path)
    systems = [
        ("bm25_raw", "BM25 (Raw)", "bm25", False),
        ("bm25_normalized", "BM25 + Norm", "bm25", True),
        ("semantic_e5", "Multilingual-E5", "semantic", True),
        ("hybrid_rrf", "Hybrid RRF", "hybrid", True),
    ]
    if include_rerank and getattr(hybrid_retriever, "reranker", None) is not None:
        systems.append(("hybrid_rerank", "Hybrid + Rerank", "hybrid_rerank", True))

    per_query_records: list[dict[str, Any]] = []
    sys_counts: dict[str, dict[str, int]] = {
        key: {"zero_hit": 0, "top1_hit": 0, "top10_hit": 0, "total": 0}
        for key, _, _, _ in systems
    }
    by_style: dict[str, dict[str, dict[str, int]]] = {}

    for qrec in eval_queries:
        qtype = qrec.get("query_type", "unknown")
        rel_set = set(qrec.get("relevant_chunk_ids", []))
        row: dict[str, Any] = {
            "query_id": qrec.get("query_id", ""),
            "query": qrec["query"],
            "query_type": qtype,
            "num_relevant": len(rel_set),
            "systems": {},
        }
        norm_dict: dict[str, Any] = {}
        for sys_key, _, mode, use_norm in systems:
            resp = hybrid_retriever.search(
                query=qrec["query"],
                top_k=k,
                mode=mode,
                use_normalization=use_norm,
            )
            if use_norm and not norm_dict:
                norm_dict = resp.get("normalization", {})
            retrieved = [r["chunk_id"] for r in resp["results"]]
            mrr = mrr_at_k(retrieved, rel_set, k=k)
            ndcg = ndcg_at_k(retrieved, rel_set, k=k)
            row["systems"][sys_key] = {
                "mrr@10": round(mrr, 4),
                "ndcg@10": round(ndcg, 4),
                "top_doc": resp["results"][0]["doc_id"] if resp["results"] else "",
            }

            bucket = sys_counts[sys_key]
            style_bucket = by_style.setdefault(qtype, {}).setdefault(
                sys_key, {"zero_hit": 0, "top1_hit": 0, "top10_hit": 0, "total": 0}
            )
            for target in (bucket, style_bucket):
                target["total"] += 1
                if mrr == 0.0:
                    target["zero_hit"] += 1
                else:
                    target["top10_hit"] += 1
                if mrr == 1.0:
                    target["top1_hit"] += 1

        row["norm_summary"] = {
            "dialect_expansions": len(norm_dict.get("dialect_expansions") or {}),
            "phonetic_corrections": len(norm_dict.get("phonetic_corrections") or {}),
            "failure_cause": (
                _classify_failure_mode(qrec, norm_dict)
                if row["systems"]["hybrid_rrf"]["mrr@10"] == 0.0
                else "none"
            ),
        }
        per_query_records.append(row)

    total_q = max(1, len(eval_queries))
    summary_rates: list[dict[str, Any]] = []
    for sys_key, label, _, _ in systems:
        c = sys_counts[sys_key]
        summary_rates.append(
            {
                "system_key": sys_key,
                "system": label,
                "total": c["total"],
                "zero_hit_count": c["zero_hit"],
                "zero_hit_rate_pct": round(100.0 * c["zero_hit"] / total_q, 2),
                "top1_hit_count": c["top1_hit"],
                "top1_rate_pct": round(100.0 * c["top1_hit"] / total_q, 2),
                "top10_hit_count": c["top10_hit"],
                "top10_rate_pct": round(100.0 * c["top10_hit"] / total_q, 2),
            }
        )

    # Rescues & Failure Causes for Hybrid RRF
    rescued_from_raw = [
        r
        for r in per_query_records
        if r["systems"]["bm25_raw"]["mrr@10"] == 0.0
        and r["systems"]["hybrid_rrf"]["mrr@10"] > 0.0
    ]
    still_failed = [
        r for r in per_query_records if r["systems"]["hybrid_rrf"]["mrr@10"] == 0.0
    ]
    failure_causes: dict[str, int] = {}
    for rec in still_failed:
        cause = rec["norm_summary"]["failure_cause"]
        failure_causes[cause] = failure_causes.get(cause, 0) + 1

    style_zero_rates: list[dict[str, Any]] = []
    for qtype, sys_map in sorted(by_style.items()):
        entry: dict[str, Any] = {"query_type": qtype}
        for sys_key, _, _, _ in systems:
            c = sys_map.get(sys_key, {"zero_hit": 0, "total": 1})
            entry[f"{sys_key}_zero_pct"] = round(100.0 * c["zero_hit"] / max(1, c["total"]), 2)
        style_zero_rates.append(entry)

    return {
        "num_queries": len(eval_queries),
        "k": k,
        "system_rates": summary_rates,
        "style_zero_hit_rates": style_zero_rates,
        "hybrid_rescued_from_raw_count": len(rescued_from_raw),
        "hybrid_zero_hit_count": len(still_failed),
        "failure_causes": failure_causes,
        "sample_rescued_queries": [
            {
                "query_id": r["query_id"],
                "query": r["query"],
                "query_type": r["query_type"],
                "bm25_raw_mrr": r["systems"]["bm25_raw"]["mrr@10"],
                "hybrid_rrf_mrr": r["systems"]["hybrid_rrf"]["mrr@10"],
            }
            for r in sorted(
                rescued_from_raw,
                key=lambda x: x["systems"]["hybrid_rrf"]["mrr@10"],
                reverse=True,
            )[:6]
        ],
        "sample_failed_queries": [
            {
                "query_id": r["query_id"],
                "query": r["query"],
                "query_type": r["query_type"],
                "failure_cause": r["norm_summary"]["failure_cause"],
            }
            for r in still_failed[:6]
        ],
    }


def generate_error_analysis_chart(
    analysis: dict[str, Any],
    charts_dir: Path = EVAL_CHARTS_DIR,
) -> Path:
    """Plot Top-1 Hit Rate vs. Zero-Hit Failure Rate (%) across systems."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    rates = analysis.get("system_rates", [])
    labels = [r["system"] for r in rates]
    top1_vals = [r["top1_rate_pct"] for r in rates]
    zero_vals = [r["zero_hit_rate_pct"] for r in rates]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    b1 = ax.bar(x - width / 2, top1_vals, width, label="Top-1 Hit Rate (%)", color="#0f766e")
    b2 = ax.bar(x + width / 2, zero_vals, width, label="Zero-Hit Failure Rate (%)", color="#dc2626")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Percentage of 200 Queries (%)")
    ax.set_title("Retrieval Precision vs. Failure Rate (Top-1 Hit vs. Zero-Hit @10)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    ax.set_ylim(0, max(top1_vals + zero_vals + [45]) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()

    out_path = charts_dir / "error_analysis_breakdown.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def save_error_analysis(
    analysis: dict[str, Any],
    json_path: Path = ERROR_ANALYSIS_JSON_PATH,
    charts_dir: Path = EVAL_CHARTS_DIR,
) -> tuple[Path, Path]:
    write_json(json_path, analysis)
    chart_path = generate_error_analysis_chart(analysis, charts_dir=charts_dir)
    return json_path, chart_path
