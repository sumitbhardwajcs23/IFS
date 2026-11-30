"""Phase 9A CLI runner: 5-system evaluation with Cross-Encoder Reranker, significance tests, LaTeX tables & charts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHUNKS_JSONL_PATH,
    EVAL_CATEGORY_CSV_PATH,
    EVAL_CHARTS_DIR,
    EVAL_COMPARISON_CSV_PATH,
    EVAL_LATEX_PATH,
    EVAL_QUERIES_PATH,
    EVAL_RESULTS_PATH,
    EVAL_SIGNIFICANCE_CSV_PATH,
    RERANKER_MODEL_NAME,
)
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from src.phase8_dataset import build_eval_dataset
from src.phase8_eval import evaluate_models, save_evaluation_reports
from src.phase9_reranker import CrossEncoderReranker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 9A full research evaluation & export paper artifacts.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--reranker-model", default=RERANKER_MODEL_NAME)
    parser.add_argument("--no-reranker", action="store_true", help="Skip Stage-2 Cross-Encoder reranker.")
    args = parser.parse_args()

    if EVAL_QUERIES_PATH.exists():
        from src.storage import read_jsonl

        queries = read_jsonl(EVAL_QUERIES_PATH)
    else:
        queries = build_eval_dataset(chunks_path=CHUNKS_JSONL_PATH, output_path=EVAL_QUERIES_PATH)

    print(f"[Phase 9A] Loaded {len(queries)} Hinglish evaluation queries.")

    bm25 = BM25Retriever.load()
    semantic = SemanticRetriever.load()
    _ = semantic.model

    reranker = None
    if not args.no_reranker:
        print(f"[Phase 9A] Loading multilingual Cross-Encoder reranker ({args.reranker_model})...")
        reranker = CrossEncoderReranker(model_name=args.reranker_model)
        _ = reranker.model

    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic, reranker=reranker)

    print(f"[Phase 9A] Running full benchmark @K={args.k}...")
    report = evaluate_models(hybrid_retriever=hybrid, queries=queries, k=args.k, granularity="chunk")
    save_evaluation_reports(
        report,
        json_path=EVAL_RESULTS_PATH,
        comparison_csv_path=EVAL_COMPARISON_CSV_PATH,
        category_csv_path=EVAL_CATEGORY_CSV_PATH,
        significance_csv_path=EVAL_SIGNIFICANCE_CSV_PATH,
        latex_path=EVAL_LATEX_PATH,
        charts_dir=EVAL_CHARTS_DIR,
        export_paper_artifacts=True,
    )

    print("\n=== OVERALL 5-SYSTEM BENCHMARK ===")
    print(pd.DataFrame(report["summary"]).drop(columns=["system_key"]).to_string(index=False))

    print("\n=== STATISTICAL SIGNIFICANCE TESTS ===")
    sig_df = pd.DataFrame(report["significance"])
    if not sig_df.empty:
        cols = ["comparison", "metric", "delta_pct", "t_stat", "t_pvalue", "w_pvalue", "significance"]
        print(sig_df[cols].to_string(index=False))

    print(f"\n[Phase 9A] Exported LaTeX tables -> {EVAL_LATEX_PATH}")
    print(f"[Phase 9A] Exported PNG charts   -> {EVAL_CHARTS_DIR}")


if __name__ == "__main__":
    main()
