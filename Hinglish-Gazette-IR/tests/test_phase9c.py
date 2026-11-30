"""Tests for Phase 9C: Highlighting, snippets, PDF page preview, and deployment configs."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import yaml

from src.api import create_app
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from src.phase9c_ux import (
    extract_best_snippet,
    extract_highlight_terms,
    highlight_clause_html,
    render_pdf_page_png,
)
from tests.test_phases_2_to_7 import _DummyEmbeddingModel, _sample_chunks


def test_extract_highlight_terms_and_html_safety() -> None:
    norm = {
        "tokens": ["Mahila", "benifit"],
        "corrected_tokens": ["mahila", "benefit"],
        "bm25_tokens": ["mahila", "women", "महिला", "ph_mhla"],
    }
    terms = extract_highlight_terms(norm)
    assert "women" in terms
    assert "महिला" in terms
    assert not any(t.startswith("ph_") for t in terms)

    html_out = highlight_clause_html("<script>alert(1)</script> महिला women benefits", terms)
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<mark" in html_out


def test_extract_best_snippet_centers_on_match() -> None:
    long_text = ("filler text here " * 40) + "Maternity Benefit Rules apply to staff " + ("more filler " * 20)
    snippet = extract_best_snippet(long_text, ["maternity"], max_chars=120)
    assert "Maternity" in snippet
    assert len(snippet) <= 130


def test_render_pdf_page_png_and_api_endpoint(tmp_path: Path, monkeypatch) -> None:
    pdf_path = tmp_path / "sample_doc.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Gazette Page Preview Test")
    doc.save(pdf_path)
    doc.close()

    png_bytes = render_pdf_page_png("sample_doc", page_number=1, dpi=100, raw_dir=tmp_path)
    assert png_bytes is not None
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert render_pdf_page_png("sample_doc", page_number=99, raw_dir=tmp_path) is None

    monkeypatch.setattr("src.api.RAW_PDF_DIR", tmp_path)
    chunks = _sample_chunks()
    bm25 = BM25Retriever.build_from_chunks(chunks)
    sem = SemanticRetriever.build_from_chunks(chunks, model=_DummyEmbeddingModel())
    hybrid = HybridRetriever(bm25_retriever=bm25, semantic_retriever=sem)

    app = create_app(retriever=hybrid)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    assert "/documents/{doc_id}/pages/{page_number}.png" in routes

    resp = routes["/documents/{doc_id}/pages/{page_number}.png"]("sample_doc", 1)
    assert resp.media_type == "image/png"
    assert resp.body[:8] == b"\x89PNG\r\n\x1a\n"


def test_docker_and_launcher_files_exist_and_valid() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / "Dockerfile").is_file()
    assert (root / "docker-compose.yml").is_file()
    assert (root / ".dockerignore").is_file()
    assert (root / "start.ps1").is_file()

    compose_cfg = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "services" in compose_cfg
    assert {"api", "ui"}.issubset(compose_cfg["services"].keys())
