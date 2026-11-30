"""Tests for Phase 9A: Multilingual Cross-Encoder Reranker, Significance Tests, Charts & LaTeX Tables."""

from __future__ import annotations

from pathlib import Path

from src.api import SearchRequest, create_app
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from src.phase8_eval import evaluate_models, save_evaluation_reports
from src.phase9_reranker import CrossEncoderReranker
from src.phase9_stats import compute_significance_tests, generate_latex_tables, generate_paper_charts
from tests.test_phases_2_to_7 import _DummyEmbeddingModel, _sample_chunks


class _DummyCrossEncoder:
    """Deterministic lightweight cross-encoder scorer for offline tests."""

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        scores = []
        for q, p in pairs:
            ql = q.lower()
            pl = p.lower()
            overlap = sum(1 for tok in ql.split() if len(tok) > 3 and tok in pl)
            scores.append(float(overlap) + (2.0 if "maternity" in ql and "maternity" in pl else 0.0))
        return scores


def test_phase9_reranker_and_hybrid_mode() -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever.build_from_chunks(chunks)
    semantic = SemanticRetriever.build_from_chunks(chunks, model=_DummyEmbeddingModel())
    reranker = CrossEncoderReranker(model=_DummyCrossEncoder())
    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic, reranker=reranker)

    res = hybrid.search("Mahila maternity leave", top_k=3, mode="hybrid_rerank")
    assert res["results"][0]["heading"] == "Maternity Benefit Rules"
    assert "rerank_score" in res["results"][0]
    assert res["results"][0]["rerank_rank"] == 1

    app = create_app(retriever=hybrid)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    api_res = routes["/search"](
        SearchRequest(query="Mahila maternity leave", top_k=2, mode="hybrid_rerank")
    )
    assert len(api_res["results"]) == 2
    assert api_res["results"][0]["rerank_rank"] == 1


def test_phase9_significance_charts_and_latex(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever.build_from_chunks(chunks)
    semantic = SemanticRetriever.build_from_chunks(chunks, model=_DummyEmbeddingModel())
    reranker = CrossEncoderReranker(model=_DummyCrossEncoder())
    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic, reranker=reranker)

    queries = [
        {
            "query_id": "Q1",
            "topic_id": "T1",
            "query_type": "normal_hinglish",
            "query": "Mahila maternity leave",
            "relevant_chunk_ids": ["d1__chk0001"],
            "relevant_doc_ids": ["d1"],
        },
        {
            "query_id": "Q2",
            "topic_id": "T2",
            "query_type": "dialect_regional",
            "query": "Jameen adhigrahan",
            "relevant_chunk_ids": ["d1__chk0002"],
            "relevant_doc_ids": ["d1"],
        },
        {
            "query_id": "Q3",
            "topic_id": "T3",
            "query_type": "phonetic_typo",
            "query": "Padonnati vetan pay matrix",
            "relevant_chunk_ids": ["d1__chk0003"],
            "relevant_doc_ids": ["d1"],
        },
    ]

    report = evaluate_models(hybrid, queries=queries, k=3, granularity="chunk")
    assert len(report["summary"]) == 5
    assert any(r["system_key"] == "hybrid_rerank" for r in report["summary"])
    assert len(report["significance"]) >= 4

    charts_dir = tmp_path / "charts"
    latex_path = tmp_path / "paper_tables.tex"
    save_evaluation_reports(
        report,
        json_path=tmp_path / "eval_results.json",
        comparison_csv_path=tmp_path / "comparison.csv",
        category_csv_path=tmp_path / "cat.csv",
        significance_csv_path=tmp_path / "sig.csv",
        latex_path=latex_path,
        charts_dir=charts_dir,
        export_paper_artifacts=True,
    )

    assert latex_path.exists()
    tex_text = latex_path.read_text(encoding="utf-8")
    assert "\\begin{table}" in tex_text
    assert "Hybrid RRF + Reranker" in tex_text

    assert (charts_dir / "overall_metrics_comparison.png").exists()
    assert (charts_dir / "query_type_ndcg_comparison.png").exists()
    assert (charts_dir / "latency_vs_ndcg_tradeoff.png").exists()


def test_compute_significance_tests_detects_improvement() -> None:
    per_query = {
        "bm25_raw": [{"precision@10": 0.1, "recall@10": 0.2, "mrr@10": 0.2, "ndcg@10": 0.2} for _ in range(10)],
        "hybrid_rrf": [{"precision@10": 0.3, "recall@10": 0.6, "mrr@10": 0.8, "ndcg@10": 0.7} for _ in range(10)],
    }
    rows = compute_significance_tests(per_query, k=10)
    assert len(rows) == 4
    assert all(r["delta"] > 0 and r["t_pvalue"] < 0.001 for r in rows)
