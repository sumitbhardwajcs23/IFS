"""Tests for Phase 10A: Grounded Extractive Answer Synthesis & /answer API endpoint."""

from __future__ import annotations

from src.api import SearchRequest, create_app
from src.phase10_qa import detect_query_intent, synthesize_grounded_answer
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from tests.test_phases_2_to_7 import _DummyEmbeddingModel, _sample_chunks


def test_phase10_detect_query_intent() -> None:
    assert detect_query_intent(["kitna", "paisa", "refund"]) == "quantitative"
    assert detect_query_intent(["padonnati", "niyam", "eligibility"]) == "rule_eligibility"
    assert detect_query_intent(["bharti", "aadesh", "recruitment"]) == "order_notification"
    assert detect_query_intent(["uttar", "pradesh", "gazette"]) == "general"


def test_phase10_grounded_answer_with_citations_and_figures() -> None:
    results = [
        {
            "rank": 1,
            "doc_id": "C_20261030_DEMO",
            "chunk_id": "C_20261030_DEMO__k0001",
            "page_start": 4,
            "page_end": 4,
            "category": "Rules and Regulations",
            "ministry": "AWAS EVAM SHAHRI NIYOJAN VIBHAG",
            "heading": "Building Plan Fee Refund",
            "notification_no": "No. 45/2026",
            "gazette_date": "2026-10-30",
            "text": (
                "Ghar ka naksha pass na hone par jama shulk ka 80% amount wapas kiya jayega. "
                "Application processing charge Rs. 1500 katoti ke baad 30 days ke bhitar refund hoga."
            ),
        },
        {
            "rank": 2,
            "doc_id": "C_20261031_OTHER",
            "chunk_id": "C_20261031_OTHER__k0002",
            "page_start": 9,
            "page_end": 9,
            "category": "Government Notification",
            "ministry": "FINANCE",
            "heading": "Unrelated Revenue Order",
            "notification_no": "No. 99/2026",
            "gazette_date": "2026-10-31",
            "text": "General treasury holiday schedule notified for the state calendar.",
        },
    ]
    ans = synthesize_grounded_answer(
        query="Ghar ka naksha pass na hone par jama paisa kitna wapas milega",
        results=results,
    )
    assert ans["intent"] == "quantitative"
    assert ans["confidence"] in {"high", "medium"}
    assert len(ans["citations"]) >= 1
    assert ans["citations"][0]["doc_id"] == "C_20261030_DEMO"
    assert "[1]" in ans["direct_answer"]
    assert any("80%" in f for f in ans["key_facts"]["figures"])


def test_phase10_empty_results_never_hallucinates() -> None:
    ans = synthesize_grounded_answer(query="Karmchari vetan matrix", results=[])
    assert ans["confidence"] == "low"
    assert ans["confidence_score"] == 0.0
    assert ans["citations"] == []
    assert "No matching Gazette clauses" in ans["direct_answer"]


def test_phase10_api_answer_and_search_integration() -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever.build_from_chunks(chunks)
    semantic = SemanticRetriever.build_from_chunks(chunks, model=_DummyEmbeddingModel())
    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic)

    application = create_app(retriever=hybrid)
    routes = {route.path: route.endpoint for route in application.routes if hasattr(route, "endpoint")}
    assert "/answer" in routes

    answer_payload = routes["/answer"](
        SearchRequest(query="Mahila maternity chhutti ke niyam", top_k=2, mode="hybrid")
    )
    assert "answer" in answer_payload
    assert answer_payload["answer"]["citations"]
    assert answer_payload["answer"]["citations"][0]["doc_id"] == "d1"

    search_without_ans = routes["/search"](
        SearchRequest(query="Mahila maternity", top_k=2, mode="hybrid", include_answer=False)
    )
    assert "answer" not in search_without_ans
