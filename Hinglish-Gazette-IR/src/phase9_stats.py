"""Phase 9A: Statistical significance testing, publication charts, and LaTeX paper tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def _sig_stars(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def compute_significance_tests(
    per_query_scores: dict[str, list[dict[str, float]]],
    k: int = 10,
) -> list[dict[str, Any]]:
    """Run paired t-test and Wilcoxon signed-rank test across system pairs."""
    pairs = [
        ("hybrid_rrf", "bm25_raw", "Hybrid RRF vs. BM25 (Raw)"),
        ("hybrid_rrf", "bm25_normalized", "Hybrid RRF vs. BM25 (Normalized)"),
        ("hybrid_rrf", "semantic_e5", "Hybrid RRF vs. Multilingual-E5"),
        ("hybrid_rerank", "bm25_raw", "Hybrid+Rerank vs. BM25 (Raw)"),
        ("hybrid_rerank", "semantic_e5", "Hybrid+Rerank vs. Multilingual-E5"),
        ("hybrid_rerank", "hybrid_rrf", "Hybrid+Rerank vs. Hybrid RRF"),
    ]
    metrics = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    rows: list[dict[str, Any]] = []

    for sys_a, sys_b, label in pairs:
        if sys_a not in per_query_scores or sys_b not in per_query_scores:
            continue
        scores_a = per_query_scores[sys_a]
        scores_b = per_query_scores[sys_b]
        if len(scores_a) != len(scores_b) or not scores_a:
            continue

        for metric in metrics:
            arr_a = np.array([r[metric] for r in scores_a], dtype=np.float64)
            arr_b = np.array([r[metric] for r in scores_b], dtype=np.float64)
            diff = arr_a - arr_b
            mean_a = float(np.mean(arr_a))
            mean_b = float(np.mean(arr_b))
            delta = mean_a - mean_b
            delta_pct = (delta / mean_b * 100.0) if mean_b > 0 else 0.0

            if np.allclose(diff, 0.0):
                t_stat, t_p = 0.0, 1.0
                w_stat, w_p = 0.0, 1.0
            else:
                t_res = stats.ttest_rel(arr_a, arr_b)
                t_stat = float(t_res.statistic)
                t_p = float(t_res.pvalue)
                try:
                    w_res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox")
                    w_stat = float(w_res.statistic)
                    w_p = float(w_res.pvalue)
                except ValueError:
                    w_stat, w_p = 0.0, 1.0

            rows.append(
                {
                    "comparison": label,
                    "system_a": sys_a,
                    "system_b": sys_b,
                    "metric": metric,
                    "mean_a": round(mean_a, 4),
                    "mean_b": round(mean_b, 4),
                    "delta": round(delta, 4),
                    "delta_pct": round(delta_pct, 2),
                    "t_stat": round(t_stat, 4),
                    "t_pvalue": float(f"{t_p:.3e}"),
                    "w_stat": round(w_stat, 2),
                    "w_pvalue": float(f"{w_p:.3e}"),
                    "significance": _sig_stars(t_p),
                }
            )

    return rows


def generate_paper_charts(report: dict[str, Any], charts_dir: Path) -> list[Path]:
    """Generate 300-DPI publication figures for research evaluation."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    k = int(report.get("k", 10))
    summary_df = pd.DataFrame(report["summary"])
    cat_df = pd.DataFrame(report["per_category"])
    created: list[Path] = []

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cbd5e1"})

    # 1. Overall comparison bar chart
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    metrics = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    labels = ["Precision@10", "Recall@10", "MRR@10", "nDCG@10"]
    x = np.arange(len(metrics))
    n_sys = len(summary_df)
    width = 0.8 / max(1, n_sys)
    palette = ["#64748b", "#0ea5e9", "#6366f1", "#2563eb", "#0f766e"]

    for idx, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (idx - (n_sys - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=row["system"], color=palette[idx % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=45,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, min(1.0, float(summary_df[metrics].values.max()) * 1.25))
    ax.set_title(f"Retrieval Performance Across {report['num_queries']} Hinglish Gazette Queries (@K={k})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)
    fig.tight_layout()
    p1 = charts_dir / "overall_metrics_comparison.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(p1)

    # 2. Query-type nDCG@10 breakdown
    if not cat_df.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
        qtypes = sorted(cat_df["query_type"].unique())
        systems = list(summary_df["system"])
        xq = np.arange(len(qtypes))
        width = 0.8 / max(1, len(systems))

        for idx, sys_name in enumerate(systems):
            sub = cat_df[cat_df["system"] == sys_name].set_index("query_type")
            vals = [float(sub.loc[qt, f"ndcg@{k}"]) if qt in sub.index else 0.0 for qt in qtypes]
            offset = (idx - (len(systems) - 1) / 2.0) * width
            ax.bar(xq + offset, vals, width, label=sys_name, color=palette[idx % len(palette)])

        ax.set_xticks(xq)
        ax.set_xticklabels([qt.replace("_", "\n") for qt in qtypes])
        ax.set_ylabel(f"nDCG@{k}")
        ax.set_title(f"nDCG@{k} by Hinglish Query Style (50 Queries Each)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", frameon=True, fontsize=7.5)
        fig.tight_layout()
        p2 = charts_dir / "query_type_ndcg_comparison.png"
        fig.savefig(p2, dpi=300)
        plt.close(fig)
        created.append(p2)

    # 3. Latency vs nDCG@10 trade-off
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    for idx, (_, row) in enumerate(summary_df.iterrows()):
        lat = float(row["avg_latency_ms"])
        ndcg = float(row[f"ndcg@{k}"])
        ax.scatter(lat, ndcg, s=110, color=palette[idx % len(palette)], zorder=3)
        ax.annotate(
            row["system"],
            xy=(lat, ndcg),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("Average Query Latency (ms)")
    ax.set_ylabel(f"nDCG@{k}")
    ax.set_title(f"Accuracy vs. Latency Trade-off (@K={k})")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = charts_dir / "latency_vs_ndcg_tradeoff.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(p3)

    return created


def generate_latex_tables(
    report: dict[str, Any],
    sig_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Export publication-ready LaTeX (booktabs) tables for research reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    k = int(report.get("k", 10))
    summary = report["summary"]
    cat_rows = report["per_category"]

    metrics = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    best_vals = {m: max(r[m] for r in summary) for m in metrics}

    lines = [
        "% Auto-generated by Hinglish-Gazette-IR Phase 9A",
        "% Requires \\usepackage{booktabs}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Overall Retrieval Comparison across {report['num_queries']} Hinglish Gazette Queries (@K={k}).}}",
        "\\label{tab:overall_results}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        f"System & P@{k} & R@{k} & MRR@{k} & nDCG@{k} & Latency (ms) \\\\",
        "\\midrule",
    ]
    for r in summary:
        cells = []
        for m in metrics:
            val_str = f"{r[m]:.4f}"
            cells.append(f"\\textbf{{{val_str}}}" if abs(r[m] - best_vals[m]) < 1e-9 else val_str)
        sys_tex = r["system"].replace("&", "\\&")
        lines.append(f"{sys_tex} & {' & '.join(cells)} & {r['avg_latency_ms']:.2f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 2: Per-query-type nDCG@10
    if cat_rows:
        cat_df = pd.DataFrame(cat_rows)
        qtypes = sorted(cat_df["query_type"].unique())
        qt_headers = " & ".join(qt.replace("_", "\\_") for qt in qtypes)
        lines.extend(
            [
                "\\begin{table}[t]",
                "\\centering",
                f"\\caption{{nDCG@{k} Breakdown by Hinglish Query Style (50 Queries per Style).}}",
                "\\label{tab:query_type_ndcg}",
                f"\\begin{{tabular}}{{l{'c' * len(qtypes)}}}",
                "\\toprule",
                f"System & {qt_headers} \\\\",
                "\\midrule",
            ]
        )
        for r in summary:
            sys_name = r["system"]
            sub = cat_df[cat_df["system"] == sys_name].set_index("query_type")
            vals = [f"{float(sub.loc[qt, f'ndcg@{k}']):.4f}" if qt in sub.index else "0.0000" for qt in qtypes]
            lines.append(f"{sys_name.replace('&', '\\&')} & {' & '.join(vals)} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # Table 3: Statistical Significance
    if sig_rows:
        lines.extend(
            [
                "\\begin{table}[t]",
                "\\centering",
                "\\caption{Paired Statistical Significance Tests (Two-Sided Paired $t$-test and Wilcoxon Signed-Rank).}",
                "\\label{tab:significance}",
                "\\begin{tabular}{llcccc}",
                "\\toprule",
                "Comparison & Metric & $\\Delta$ (\\%) & $t$-stat & $p$-value & Sig. \\\\",
                "\\midrule",
            ]
        )
        for row in sig_rows:
            if row["metric"] not in {f"mrr@{k}", f"ndcg@{k}"}:
                continue
            comp = row["comparison"].replace("&", "\\&")
            met = row["metric"].replace("@", "@")
            lines.append(
                f"{comp} & {met} & {row['delta_pct']:+.2f}\\% & {row['t_stat']:.2f} & {row['t_pvalue']:.2e} & {row['significance']} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
