"""Tests for Phase 10B: Error & failure-mode analysis, chart generation, and research paper export."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import EVAL_RESULTS_PATH, EXTRACTION_SUMMARY_PATH
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from src.phase10b_error_analysis import generate_error_analysis_chart, run_error_analysis
from scripts.generate_research_paper import build_latex_source, build_paper_html
from tests.test_phases_2_to_7 import _DummyEmbeddingModel, _sample_chunks


def test_phase10b_error_analysis_metrics_and_chart(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever.build_from_chunks(chunks)
    semantic = SemanticRetriever.build_from_chunks(chunks, model=_DummyEmbeddingModel())
    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic)

    queries = [
        {
            "query_id": "q1",
            "query": "Mahila ko maternity benifit chutti ke rules",
            "query_type": "phonetic_typo",
            "relevant_chunk_ids": [chunks[0]["chunk_id"]],
        },
        {
            "query_id": "q2",
            "query": "Jameen adhigrahan muavja",
            "query_type": "dialect_regional",
            "relevant_chunk_ids": [chunks[1]["chunk_id"]],
        },
        {
            "query_id": "q3",
            "query": "Nonexistent unrelated topic xyz123",
            "query_type": "informal_question",
            "relevant_chunk_ids": ["missing_chunk_id"],
        },
    ]
    analysis = run_error_analysis(hybrid_retriever=hybrid, queries=queries, k=3)
    assert analysis["num_queries"] == 3
    assert len(analysis["system_rates"]) == 4
    rates = {r["system_key"]: r for r in analysis["system_rates"]}
    assert rates["hybrid_rrf"]["top10_hit_count"] >= 2
    assert rates["hybrid_rrf"]["zero_hit_count"] == 1
    assert analysis["hybrid_zero_hit_count"] == 1
    assert analysis["sample_failed_queries"][0]["query_id"] == "q3"

    chart_path = generate_error_analysis_chart(analysis, charts_dir=tmp_path)
    assert chart_path.exists()
    assert chart_path.stat().st_size > 1000


def test_phase10b_research_paper_builders() -> None:
    if not EVAL_RESULTS_PATH.exists() or not EXTRACTION_SUMMARY_PATH.exists():
        return
    eval_data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    ext_summary = json.loads(EXTRACTION_SUMMARY_PATH.read_text(encoding="utf-8"))
    dummy_err = {
        "system_rates": [
            {"system_key": "bm25_raw", "system": "BM25 (Raw)", "top1_hit_count": 50, "top1_rate_pct": 25.0, "top10_hit_count": 120, "top10_rate_pct": 60.0, "zero_hit_count": 80, "zero_hit_rate_pct": 40.0},
            {"system_key": "hybrid_rrf", "system": "Hybrid RRF", "top1_hit_count": 90, "top1_rate_pct": 45.0, "top10_hit_count": 160, "top10_rate_pct": 80.0, "zero_hit_count": 40, "zero_hit_rate_pct": 20.0},
        ],
        "hybrid_rescued_from_raw_count": 40,
        "hybrid_zero_hit_count": 40,
        "failure_causes": {"formal_statutory_vocabulary_gap": 40},
        "sample_rescued_queries": [],
        "sample_failed_queries": [],
    }
    tex = build_latex_source(eval_data, ext_summary, dummy_err, total_clauses=100, total_chunks=200)
    html_doc = build_paper_html(eval_data, ext_summary, dummy_err, total_clauses=100, total_chunks=200)
    assert r"\documentclass[conference]{IEEEtran}" in tex
    assert "Hinglish-Gazette-IR" in html_doc
    assert "Qualitative Error" in html_doc
