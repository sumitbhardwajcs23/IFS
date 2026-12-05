"""Phase 7 & 9C: Civic Archival Streamlit UI for Hinglish Government Gazette Search & Research Demo."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import sys
from typing import Any

import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATEGORY_TARGETS,
    CHUNKS_JSONL_PATH,
    DOCUMENTS_JSONL_PATH,
    EVAL_CATEGORY_CSV_PATH,
    EVAL_CHARTS_DIR,
    EVAL_COMPARISON_CSV_PATH,
    EVAL_LATEX_PATH,
    EVAL_RESULTS_PATH,
    EVAL_SIGNIFICANCE_CSV_PATH,
    MANIFEST_PATH,
)
from src.phase1_dataset import dataset_target_progress
from src.phase4_bm25 import BM25Retriever
from src.phase5_semantic import SemanticRetriever
from src.phase6_hybrid import HybridRetriever
from src.phase9_reranker import CrossEncoderReranker
from src.phase9c_ux import (
    extract_best_snippet,
    extract_highlight_terms,
    highlight_clause_html,
    render_pdf_page_png,
)
from src.phase10_qa import synthesize_grounded_answer
from src.storage import read_jsonl

API_URL = os.environ.get("GAZETTE_API_URL", "http://127.0.0.1:8000")

SAMPLE_QUERIES = [
    ("Promotion & Pay Matrix", "Sarkari karmchari ki padonnati aur vetan matrix ke niyam"),
    ("Land Acquisition (Dialect)", "Jameen adhigrahan aur bhumi rajaswa notification"),
    ("Probation & Transfer (Typo)", "Pariviksha avadhi me chikitsak sthanantaran anumanya"),
    ("Rampur Scheme (Phonetic)", "Rampur Vyomkesh residenshal skim land akuisition"),
    ("Mahila Kalyan Bharti", "Mahila kalyan vibhag bharti aur chayan aadesh"),
    ("House Map Fee (Question)", "Ghar ka naksha pass na hone par jama paisa kitna wapas milega"),
]

PIPELINE_DESCRIPTIONS = {
    "hybrid": "Reciprocal Rank Fusion (RRF) combining Normalized BM25 + Multilingual-E5.",
    "hybrid_rerank": "Stage-1 RRF candidates reranked with multilingual Cross-Encoder for peak accuracy.",
    "bm25": "Lexical keyword matching enhanced with phonetic, dialect & Devanagari expansion.",
    "semantic": "Dense vector similarity via Multilingual-E5 embeddings over FAISS index.",
}


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Devanagari:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-paper: #FAF9F6;
            --bg-surface: #FFFFFF;
            --bg-subtle: #F2EFE9;
            --ink-primary: #141A24;
            --ink-secondary: #475569;
            --ink-muted: #64748B;
            --border-archival: #E2DDD3;
            --border-strong: #CBD5E1;
            --navy: #1B365D;
            --navy-hover: #142847;
            --navy-soft: #EEF3FA;
            --navy-border: #C7D7EE;
            --brass: #B45309;
            --brass-soft: #FEF7EC;
            --brass-border: #FDE68A;
            --emerald: #047857;
            --emerald-soft: #ECFDF5;
            --emerald-border: #A7F3D0;
            --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.05), 0 8px 24px rgba(15, 23, 42, 0.04);
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Noto Sans Devanagari', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ink-primary);
        }

        code, pre, .mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
        }

        /* Clean Streamlit chrome */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(250, 249, 246, 0.88);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(226, 221, 211, 0.6);
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {
            background-color: #F4F1EA;
            border-right: 1px solid var(--border-archival);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        .sidebar-brand {
            padding: 0.25rem 0 0.9rem 0;
            margin-bottom: 0.9rem;
            border-bottom: 1px solid var(--border-archival);
        }
        .sidebar-brand-kicker {
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--brass);
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .sidebar-brand-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--navy);
            line-height: 1.2;
        }
        .sidebar-note {
            background: #FFFFFF;
            border: 1px solid var(--border-archival);
            border-left: 3px solid var(--navy);
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            font-size: 0.79rem;
            line-height: 1.45;
            color: var(--ink-secondary);
            margin: 0.2rem 0 0.85rem 0;
        }
        .sidebar-bench-card {
            background: #FFFFFF;
            border: 1px solid var(--border-archival);
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .sidebar-bench-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ink-muted);
            font-weight: 600;
        }
        .sidebar-bench-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--navy);
            margin: 0.1rem 0 0.2rem 0;
        }
        .sidebar-bench-delta {
            display: inline-block;
            background: var(--emerald-soft);
            color: var(--emerald);
            border: 1px solid var(--emerald-border);
            border-radius: 999px;
            padding: 0.08rem 0.45rem;
            font-size: 0.72rem;
            font-weight: 600;
        }

        /* Official Gazette Masthead */
        .masthead {
            background: var(--bg-surface);
            border: 1px solid var(--border-archival);
            border-top: 4px solid var(--navy);
            border-radius: 12px;
            padding: 1.35rem 1.65rem 1.15rem 1.65rem;
            margin-bottom: 1.15rem;
            box-shadow: var(--shadow-card);
            position: relative;
        }
        .masthead::after {
            content: "";
            display: block;
            position: absolute;
            left: 0;
            right: 0;
            top: 3px;
            height: 1px;
            background: rgba(180, 83, 9, 0.35);
        }
        .masthead-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.75rem;
            margin-bottom: 0.5rem;
        }
        .masthead-kicker {
            font-size: 0.73rem;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: var(--brass);
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .masthead-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 2rem;
            font-weight: 700;
            color: var(--navy);
            letter-spacing: -0.02em;
            line-height: 1.1;
            margin: 0;
        }
        .masthead-hindi {
            font-family: 'Noto Sans Devanagari', sans-serif;
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--ink-secondary);
            margin-top: 0.2rem;
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid var(--border-archival);
            background: var(--bg-paper);
            color: var(--ink-primary);
            white-space: nowrap;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .status-dot-api { background: #10B981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18); }
        .status-dot-local { background: #D97706; box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.18); }

        .masthead-sub {
            font-size: 0.93rem;
            color: var(--ink-secondary);
            line-height: 1.5;
            margin: 0.15rem 0 0.9rem 0;
            max-width: 860px;
        }
        .masthead-telemetry {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            padding-top: 0.85rem;
            border-top: 1px solid var(--border-archival);
        }
        .telemetry-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: var(--bg-paper);
            border: 1px solid var(--border-archival);
            border-radius: 8px;
            padding: 0.28rem 0.65rem;
            font-size: 0.78rem;
            color: var(--ink-secondary);
        }
        .telemetry-pill strong {
            font-family: 'JetBrains Mono', monospace;
            color: var(--navy);
            font-weight: 600;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--border-archival);
            padding-bottom: 0;
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            padding: 0 1.05rem;
            border-radius: 8px 8px 0 0;
            font-weight: 600;
            font-size: 0.88rem;
            color: var(--ink-secondary);
            background: transparent;
            border: 1px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            background: var(--bg-surface) !important;
            color: var(--navy) !important;
            border: 1px solid var(--border-archival) !important;
            border-bottom-color: var(--bg-surface) !important;
        }

        /* Buttons & Inputs */
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.84rem;
            border: 1px solid var(--border-archival);
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"] {
            background-color: var(--navy);
            border-color: var(--navy);
            color: #FFFFFF;
            height: 2.75rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: var(--navy-hover);
            border-color: var(--navy-hover);
        }
        div.stButton > button[kind="secondary"] {
            background-color: var(--bg-surface);
            color: var(--ink-primary);
            padding: 0.35rem 0.65rem;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: var(--navy);
            color: var(--navy);
            background-color: var(--navy-soft);
        }

        /* Grounded Answer Dossier */
        .answer-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-archival);
            border-left: 5px solid var(--emerald);
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            margin: 0.65rem 0 1rem 0;
            box-shadow: var(--shadow-card);
        }
        .answer-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            padding-bottom: 0.7rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-archival);
        }
        .answer-kicker {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--emerald);
            font-weight: 700;
            margin-bottom: 0.12rem;
        }
        .answer-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--ink-primary);
            margin: 0;
        }
        .answer-badges-right {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.4rem;
        }
        .conf-pill {
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }
        .conf-high { background: var(--emerald-soft); color: #065F46; border: 1px solid var(--emerald-border); }
        .conf-medium { background: var(--brass-soft); color: #92400E; border: 1px solid var(--brass-border); }
        .conf-low { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }

        .answer-bullet {
            margin: 0.45rem 0;
            padding: 0.45rem 0.65rem;
            background: var(--bg-paper);
            border-radius: 8px;
            color: var(--ink-primary);
            font-size: 0.92rem;
            line-height: 1.6;
        }
        .cite-inline {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: var(--ink-muted);
            margin-left: 0.35rem;
        }
        .cite-badge {
            display: inline-block;
            background: var(--navy-soft);
            color: var(--navy);
            border: 1px solid var(--navy-border);
            border-radius: 6px;
            padding: 0.14rem 0.52rem;
            font-size: 0.74rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            margin: 0.2rem 0.3rem 0 0;
        }

        /* Normalization Chips */
        .norm-chip {
            display: inline-block;
            background: var(--navy-soft);
            border: 1px solid var(--navy-border);
            color: var(--navy);
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            margin: 0.18rem 0.28rem 0.18rem 0;
        }
        .norm-chip-rev {
            background: var(--emerald-soft);
            border-color: var(--emerald-border);
            color: #065F46;
        }
        .norm-chip-ph {
            background: var(--brass-soft);
            border-color: var(--brass-border);
            color: #92400E;
        }

        /* Result Clause Card */
        .result-header-row {
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            margin-bottom: 0.45rem;
        }
        .rank-badge {
            font-family: 'JetBrains Mono', monospace;
            background: var(--navy);
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.28rem 0.55rem;
            border-radius: 7px;
            line-height: 1.1;
            flex-shrink: 0;
            margin-top: 0.12rem;
        }
        .result-heading {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--ink-primary);
            line-height: 1.3;
        }
        .meta-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.38rem;
            margin: 0.25rem 0 0.55rem 0;
        }
        .meta-badge {
            background: var(--bg-subtle);
            border: 1px solid var(--border-archival);
            color: var(--ink-secondary);
            padding: 0.16rem 0.52rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 500;
        }
        .meta-badge-cat {
            background: var(--navy-soft);
            border-color: var(--navy-border);
            color: var(--navy);
            font-weight: 600;
        }
        .meta-badge-ref {
            font-family: 'JetBrains Mono', monospace;
            background: var(--brass-soft);
            border-color: var(--brass-border);
            color: #92400E;
        }

        /* Score telemetry strip */
        .score-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.35rem 0 0.65rem 0;
        }
        .score-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: var(--bg-paper);
            border: 1px solid var(--border-archival);
            border-radius: 7px;
            padding: 0.22rem 0.6rem;
            font-size: 0.75rem;
        }
        .score-chip-k {
            color: var(--ink-muted);
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            font-size: 0.68rem;
        }
        .score-chip-v {
            font-family: 'JetBrains Mono', monospace;
            color: var(--ink-primary);
            font-weight: 600;
        }
        .score-chip-primary {
            background: var(--navy-soft);
            border-color: var(--navy-border);
        }
        .score-chip-primary .score-chip-k,
        .score-chip-primary .score-chip-v {
            color: var(--navy);
        }

        .snippet-box {
            background: var(--bg-paper);
            border: 1px solid var(--border-archival);
            border-left: 4px solid var(--navy);
            padding: 0.78rem 1rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.92rem;
            line-height: 1.62;
            color: var(--ink-primary);
            margin: 0.45rem 0 0.65rem 0;
        }

        /* Comparison arena cards */
        .cmp-col-header {
            background: var(--bg-surface);
            border: 1px solid var(--border-archival);
            border-top: 3px solid var(--navy);
            border-radius: 8px;
            padding: 0.5rem 0.7rem;
            font-weight: 700;
            font-size: 0.85rem;
            color: var(--navy);
            margin-bottom: 0.55rem;
            text-align: center;
        }
        .cmp-mini-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-archival);
            border-radius: 9px;
            padding: 0.7rem 0.78rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .cmp-mini-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.35rem;
            margin-bottom: 0.3rem;
        }
        .cmp-rank {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            background: var(--navy-soft);
            color: var(--navy);
            padding: 0.1rem 0.4rem;
            border-radius: 5px;
        }
        .cmp-doc {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: var(--ink-muted);
        }
        .cmp-heading {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--ink-primary);
            margin-bottom: 0.32rem;
            line-height: 1.3;
        }
        .cmp-text {
            font-size: 0.78rem;
            color: var(--ink-secondary);
            line-height: 1.48;
        }

        /* Benchmark KPI Cards */
        .kpi-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-archival);
            border-top: 3px solid var(--emerald);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow-card);
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ink-muted);
            font-weight: 600;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--emerald);
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.74rem;
            color: var(--ink-secondary);
            margin-top: 0.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading BM25 + Multilingual-E5 + FAISS indices...")
def load_local_retriever() -> HybridRetriever:
    bm25 = BM25Retriever.load()
    semantic = SemanticRetriever.load()
    reranker = CrossEncoderReranker()
    return HybridRetriever(bm25_retriever=bm25, semantic_retriever=semantic, reranker=reranker)


@st.cache_data(show_spinner=False)
def _corpus_stats() -> dict[str, int]:
    docs = len(read_jsonl(DOCUMENTS_JSONL_PATH)) if DOCUMENTS_JSONL_PATH.exists() else 0
    chunks = sum(1 for _ in CHUNKS_JSONL_PATH.open("r", encoding="utf-8")) if CHUNKS_JSONL_PATH.exists() else 0
    pages = sum(d.get("page_count", 0) for d in read_jsonl(DOCUMENTS_JSONL_PATH)) if DOCUMENTS_JSONL_PATH.exists() else 0
    return {"docs": docs, "pages": pages, "chunks": chunks}


def _api_is_available() -> bool:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=1.2)
        return resp.status_code == 200
    except Exception:
        return False


def _run_search(
    query: str,
    top_k: int,
    mode: str,
    use_normalization: bool,
    category: str | None,
    prefer_api: bool,
    include_answer: bool = True,
) -> tuple[dict[str, Any], str]:
    if prefer_api:
        try:
            resp = httpx.post(
                f"{API_URL}/search",
                json={
                    "query": query,
                    "top_k": top_k,
                    "mode": mode,
                    "use_normalization": use_normalization,
                    "category": category,
                    "include_answer": include_answer,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            if include_answer and "answer" not in payload:
                payload["answer"] = synthesize_grounded_answer(
                    query=query,
                    results=payload.get("results", []),
                    normalization=payload.get("normalization"),
                )
            return payload, "FastAPI Backend"
        except Exception:
            pass

    retriever = load_local_retriever()
    payload = retriever.search(
        query=query,
        top_k=top_k,
        mode=mode,
        use_normalization=use_normalization,
        category=category,
    )
    if include_answer:
        payload["answer"] = synthesize_grounded_answer(
            query=query,
            results=payload.get("results", []),
            normalization=payload.get("normalization"),
        )
    return payload, "Local Python Engine"


def _run_compare(
    query: str,
    top_k: int,
    category: str | None,
    prefer_api: bool,
    include_rerank: bool = False,
) -> dict[str, Any]:
    if prefer_api and not include_rerank:
        try:
            resp = httpx.post(
                f"{API_URL}/compare",
                json={"query": query, "top_k": top_k, "category": category},
                timeout=45.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception:
            pass

    retriever = load_local_retriever()
    if include_rerank:
        return retriever.compare(query=query, top_k=top_k, category=category)
    return {
        "query": query,
        "normalization": retriever.normalizer.normalize(query).to_dict(),
        "bm25_raw": retriever.search(query, top_k=top_k, mode="bm25", use_normalization=False, category=category)["results"],
        "bm25_normalized": retriever.search(query, top_k=top_k, mode="bm25", use_normalization=True, category=category)["results"],
        "semantic": retriever.search(query, top_k=top_k, mode="semantic", use_normalization=True, category=category)["results"],
        "hybrid_rrf": retriever.search(query, top_k=top_k, mode="hybrid", use_normalization=True, category=category)["results"],
    }


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_page_preview(doc_id: str, page_number: int, prefer_api: bool) -> bytes | None:
    if prefer_api:
        try:
            resp = httpx.get(f"{API_URL}/documents/{doc_id}/pages/{page_number}.png", timeout=10.0)
            if resp.status_code == 200:
                return resp.content
        except Exception:
            pass
    return render_pdf_page_png(doc_id=doc_id, page_number=page_number)


def _set_sample_query(sample_q: str) -> None:
    st.session_state["search_query"] = sample_q


def _render_answer_card(answer: dict[str, Any], highlight_terms: list[str] | None = None) -> None:
    if not answer:
        return
    citations = answer.get("citations") or []
    conf = str(answer.get("confidence", "low")).lower()
    conf_score = float(answer.get("confidence_score", 0.0))
    intent_map = {
        "quantitative": "Fee / Amount / Timeline",
        "rule_eligibility": "Rule / Eligibility",
        "order_notification": "Order / Transfer / Notice",
        "general": "General Gazette Query",
    }
    intent_label = intent_map.get(str(answer.get("intent", "general")), "Gazette Query")
    conf_cls = f"conf-{conf}" if conf in {"high", "medium", "low"} else "conf-low"

    bullets_html: list[str] = []
    cite_badges: list[str] = []
    terms = highlight_terms or []
    for cite in citations:
        cid = cite["citation_id"]
        doc_id = cite.get("doc_id", "")
        page_s = cite.get("page_start", 1)
        hl_txt = highlight_clause_html(cite.get("evidence_text", ""), terms)
        bullets_html.append(
            f"<div class='answer-bullet'><strong>[{cid}]</strong> {hl_txt} "
            f"<span class='cite-inline'>&mdash; {html.escape(doc_id)} (p. {page_s})</span></div>"
        )
        cite_badges.append(
            f"<span class='cite-badge'>[{cid}] {html.escape(doc_id)} &middot; p.{page_s}</span>"
        )

    if not bullets_html:
        bullets_html.append(
            f"<div class='answer-bullet'>{html.escape(answer.get('direct_answer', ''))}</div>"
        )

    facts = answer.get("key_facts") or {}
    fact_pills: list[str] = []
    for fig in (facts.get("figures") or [])[:4]:
        fact_pills.append(f"<span class='meta-badge meta-badge-ref'>Figure: {html.escape(str(fig))}</span>")
    for notif in (facts.get("notifications") or [])[:2]:
        fact_pills.append(f"<span class='meta-badge'>Ref: {html.escape(str(notif))}</span>")
    for cat in (facts.get("categories") or [])[:2]:
        fact_pills.append(f"<span class='meta-badge meta-badge-cat'>{html.escape(str(cat))}</span>")

    st.markdown(
        f"""
        <div class="answer-card">
          <div class="answer-header">
            <div>
              <div class="answer-kicker">Citation-Grounded Extractive Dossier</div>
              <div class="answer-title">Gazette Answer &amp; Clause Summary</div>
            </div>
            <div class="answer-badges-right">
              <span class="meta-badge">{html.escape(intent_label)}</span>
              <span class="conf-pill {conf_cls}">{conf.title()} Confidence ({conf_score:.2f})</span>
            </div>
          </div>
          {''.join(bullets_html)}
          <div style="margin-top:0.65rem;">{''.join(cite_badges)}</div>
          <div class="meta-badges" style="margin-top:0.45rem;">{''.join(fact_pills)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_normalization_panel(norm: dict[str, Any], query: str) -> None:
    explanations = norm.get("explanation") or []
    chips_html: list[str] = []
    for step in explanations:
        if step.startswith("Reverse transliteration"):
            cls = "norm-chip norm-chip-rev"
        elif step.startswith("Phonetic/spelling"):
            cls = "norm-chip norm-chip-ph"
        else:
            cls = "norm-chip"
        chips_html.append(f"<span class='{cls}'>{html.escape(step)}</span>")

    with st.expander("Query Normalization & Cross-Script Explainability", expanded=False):
        if chips_html:
            st.markdown("".join(chips_html), unsafe_allow_html=True)
        else:
            st.caption("No phonetic or dialect rewrites triggered; using direct lexical and semantic tokens.")
        c1, c2 = st.columns(2)
        c1.markdown(f"**BM25 Tokens:** `{' '.join(norm.get('bm25_tokens', [])[:20])}`")
        c2.markdown(f"**Semantic E5 Query:** `{norm.get('semantic_query', query)}`")


def _render_result_card(
    item: dict[str, Any],
    highlight_terms: list[str] | None = None,
    prefer_api: bool = False,
    show_scores: bool = True,
) -> None:
    rank = item.get("rank", "-")
    rank_label = f"{int(rank):02d}" if str(rank).isdigit() else str(rank)
    heading = item.get("heading") or item.get("title") or "Gazette Clause"
    title = item.get("title") or item.get("doc_id")
    category = item.get("category", "Unknown")
    ministry = item.get("ministry", "")
    notif_no = item.get("notification_no", "")
    page_start = int(item.get("page_start") or 1)
    page_end = int(item.get("page_end") or page_start)
    pages = f"p. {page_start}" if page_start == page_end else f"p. {page_start}–{page_end}"

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="result-header-row">
              <div class="rank-badge">#{rank_label}</div>
              <div class="result-heading">{html.escape(heading[:150])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        badges = [
            f"<span class='meta-badge meta-badge-cat'>{html.escape(category)}</span>",
            f"<span class='meta-badge'>{html.escape(str(title))}</span>",
            f"<span class='meta-badge'>{html.escape(pages)}</span>",
        ]
        if ministry:
            badges.append(f"<span class='meta-badge'>{html.escape(ministry)}</span>")
        if notif_no:
            badges.append(f"<span class='meta-badge meta-badge-ref'>Ref: {html.escape(notif_no)}</span>")
        st.markdown(f"<div class='meta-badges'>{''.join(badges)}</div>", unsafe_allow_html=True)

        if show_scores:
            score_chips: list[str] = []
            if item.get("rrf_score") is not None:
                score_chips.append(
                    f"<span class='score-chip score-chip-primary'>"
                    f"<span class='score-chip-k'>RRF</span>"
                    f"<span class='score-chip-v'>{item['rrf_score']:.4f}</span></span>"
                )
            if item.get("bm25_rank"):
                score_chips.append(
                    f"<span class='score-chip'>"
                    f"<span class='score-chip-k'>BM25</span>"
                    f"<span class='score-chip-v'>#{item['bm25_rank']} · {item['bm25_score']:.2f}</span></span>"
                )
            if item.get("semantic_rank"):
                score_chips.append(
                    f"<span class='score-chip'>"
                    f"<span class='score-chip-k'>E5 Semantic</span>"
                    f"<span class='score-chip-v'>#{item['semantic_rank']} · {item['semantic_score']:.3f}</span></span>"
                )
            if item.get("rerank_score") is not None:
                score_chips.append(
                    f"<span class='score-chip score-chip-primary'>"
                    f"<span class='score-chip-k'>Cross-Encoder</span>"
                    f"<span class='score-chip-v'>#{item['rerank_rank']} · {item['rerank_score']:.2f}</span></span>"
                )
            if score_chips:
                st.markdown(f"<div class='score-strip'>{''.join(score_chips)}</div>", unsafe_allow_html=True)

        raw_text = item.get("text", "")
        terms = highlight_terms or []
        snippet = extract_best_snippet(raw_text, terms)
        st.markdown(
            f"<div class='snippet-box'>{highlight_clause_html(snippet, terms)}</div>",
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            if len(raw_text) > len(snippet) + 20:
                with st.expander("Read Full Clause Text"):
                    st.markdown(highlight_clause_html(raw_text, terms), unsafe_allow_html=True)
        with col_b:
            show_pdf = st.toggle(
                f"Preview Original Gazette Scan (p. {page_start})",
                key=f"pdf_prev_{item.get('chunk_id', rank)}_{rank}",
            )

        if show_pdf:
            png_bytes = _cached_page_preview(item["doc_id"], page_start, prefer_api=prefer_api)
            if png_bytes:
                st.image(png_bytes, caption=f"{item['doc_id']}.pdf — Page {page_start}", use_container_width=True)
            else:
                st.info("Original PDF page image unavailable.")


def main() -> None:
    st.set_page_config(
        page_title="Hinglish-Gazette-IR | Bilingual Legal Retrieval",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    api_up = _api_is_available()
    stats = _corpus_stats()
    status_cls = "status-dot-api" if api_up else "status-dot-local"
    engine_label = f"FastAPI Active · {API_URL.replace('http://', '')}" if api_up else "Local Python Engine"

    st.markdown(
        f"""
        <div class="masthead">
          <div class="masthead-top">
            <div>
              <div class="masthead-kicker">Official Gazette Digital Archive &middot; Cross-Script Retrieval</div>
              <h1 class="masthead-title">Hinglish-Gazette-IR</h1>
              <div class="masthead-hindi">उत्तर प्रदेश राजपत्र &middot; Phonetic &amp; Dialect-Aware Bilingual Search</div>
            </div>
            <div class="status-badge">
              <span class="status-dot {status_cls}"></span>
              <span>{html.escape(engine_label)}</span>
            </div>
          </div>
          <p class="masthead-sub">
            Citation-grounded legal retrieval over formal Hindi &amp; English Government Gazettes. Supports code-mixed Hinglish,
            regional dialects, spelling typos, and Kruti Dev Unicode archives.
          </p>
          <div class="masthead-telemetry">
            <span class="telemetry-pill"><strong>{stats['docs']}</strong> UP Gazettes</span>
            <span class="telemetry-pill"><strong>{stats['pages']:,}</strong> Pages Decoded</span>
            <span class="telemetry-pill"><strong>{stats['chunks']:,}</strong> Clause Chunks</span>
            <span class="telemetry-pill">Pipeline: <strong>BM25 + Multilingual-E5 + RRF + Cross-Encoder</strong></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-brand-kicker">Retrieval Workbench</div>
              <div class="sidebar-brand-title">Search Controls</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        mode = st.selectbox(
            "Retrieval Pipeline",
            options=["hybrid", "hybrid_rerank", "bm25", "semantic"],
            format_func=lambda m: {
                "hybrid": "Hybrid RRF (Fast Stage-1 Fusion)",
                "hybrid_rerank": "Hybrid RRF + Cross-Encoder",
                "bm25": "BM25 Lexical Only",
                "semantic": "Multilingual-E5 Semantic Only",
            }[m],
        )
        st.markdown(
            f"<div class='sidebar-note'>{html.escape(PIPELINE_DESCRIPTIONS[mode])}</div>",
            unsafe_allow_html=True,
        )

        use_norm = st.toggle("Phonetic & Dialect Normalization", value=True)
        show_answer_card = st.toggle("Grounded Answer Synthesis", value=True)

        categories = ["All"] + list(CATEGORY_TARGETS.keys())
        selected_cat = st.selectbox("Gazette Category", options=categories)
        category_filter = None if selected_cat == "All" else selected_cat
        top_k = st.slider("Top-K Clauses", min_value=3, max_value=20, value=6)

        st.divider()
        st.markdown(
            "<div class='sidebar-brand-kicker' style='margin-bottom:0.45rem;'>200-Query Benchmark</div>",
            unsafe_allow_html=True,
        )
        if EVAL_RESULTS_PATH.exists():
            _ev = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            _by_k = {r["system_key"]: r for r in _ev.get("summary", [])}
            _imp = _ev.get("improvements_pct", {})
            if "hybrid_rrf" in _by_k:
                _mrr = _by_k["hybrid_rrf"]["mrr@10"]
                _mrr_g = _imp.get("vs_bm25_raw", {}).get("mrr@10", 0.0)
                st.markdown(
                    f"""
                    <div class="sidebar-bench-card">
                      <div class="sidebar-bench-label">Hybrid RRF MRR@10</div>
                      <div class="sidebar-bench-val">{_mrr:.4f}</div>
                      <span class="sidebar-bench-delta">+{_mrr_g:.1f}% vs Raw BM25</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if "hybrid_rerank" in _by_k:
                _ndcg = _by_k["hybrid_rerank"]["ndcg@10"]
                _ndcg_g = _imp.get("rerank_vs_bm25_raw", {}).get("ndcg@10", 0.0)
                st.markdown(
                    f"""
                    <div class="sidebar-bench-card">
                      <div class="sidebar-bench-label">Reranked nDCG@10</div>
                      <div class="sidebar-bench-val">{_ndcg:.4f}</div>
                      <span class="sidebar-bench-delta">+{_ndcg_g:.1f}% vs Raw BM25</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    tab_search, tab_compare, tab_eval, tab_corpus = st.tabs(
        [
            "Search Gazettes",
            "Model Comparison",
            "Benchmark & Research (200 Queries)",
            "Corpus & Manifest",
        ]
    )

    with tab_search:
        if "search_query" not in st.session_state:
            st.session_state["search_query"] = SAMPLE_QUERIES[0][1]

        with st.container(border=True):
            s_col1, s_col2 = st.columns([5.3, 1.1], vertical_alignment="bottom")
            with s_col1:
                query = st.text_input(
                    "Search Official Gazettes (Hinglish, Hindi, English, or dialect)",
                    key="search_query",
                    placeholder="e.g., Sarkari karmchari ki padonnati aur vetan matrix ke niyam",
                )
            with s_col2:
                search_clicked = st.button("Search", type="primary", use_container_width=True)

            st.caption("Quick Sample Queries (Hinglish, typos, dialect & questions):")
            ex_cols = st.columns(3)
            for idx, (chip_label, sample_q) in enumerate(SAMPLE_QUERIES):
                ex_cols[idx % 3].button(
                    chip_label,
                    key=f"sample_{idx}",
                    help=sample_q,
                    use_container_width=True,
                    on_click=_set_sample_query,
                    args=(sample_q,),
                )

        if search_clicked or query:
            if query.strip():
                with st.spinner("Retrieving relevant Gazette clauses..."):
                    payload, source_label = _run_search(
                        query=query.strip(),
                        top_k=top_k,
                        mode=mode,
                        use_normalization=use_norm,
                        category=category_filter,
                        prefer_api=api_up,
                        include_answer=show_answer_card,
                    )

                norm = payload.get("normalization", {})
                hl_terms = extract_highlight_terms(norm)
                if show_answer_card and payload.get("answer"):
                    _render_answer_card(payload["answer"], highlight_terms=hl_terms)
                _render_normalization_panel(norm, query)

                results = payload.get("results", [])
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:baseline;margin:0.9rem 0 0.5rem 0;">
                      <h3 style="font-family:'Fraunces',Georgia,serif;margin:0;color:#141A24;">
                        Retrieved Clauses ({len(results)})
                      </h3>
                      <span style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#64748B;">
                        {payload.get('elapsed_ms', 0)} ms &middot; {html.escape(source_label)}
                      </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if not results:
                    st.info("No matching Gazette clauses found. Try clearing the category filter or broadening your query.")
                for item in results:
                    _render_result_card(item, highlight_terms=hl_terms, prefer_api=api_up)

    with tab_compare:
        st.markdown("Evaluate how each retrieval stage ranks clauses side-by-side for the same Hinglish query.")
        with st.container(border=True):
            c_col1, c_col2, c_col3 = st.columns([4.4, 1.3, 1.2], vertical_alignment="bottom")
            with c_col1:
                cmp_query = st.text_input(
                    "Query for Side-by-Side Pipeline Comparison",
                    value=st.session_state.get("search_query", SAMPLE_QUERIES[0][1]),
                    key="cmp_query",
                )
            with c_col2:
                cmp_k = st.slider("Top-K", min_value=3, max_value=8, value=4, key="cmp_k")
            with c_col3:
                cmp_clicked = st.button("Compare", type="primary", use_container_width=True)
            include_rerank = st.toggle("Include Stage-2 Cross-Encoder Reranker (5th column, ~1s)", value=False)

        if cmp_clicked:
            if cmp_query.strip():
                with st.spinner("Running multi-model comparison..."):
                    cmp_data = _run_compare(
                        query=cmp_query.strip(),
                        top_k=cmp_k,
                        category=category_filter,
                        prefer_api=api_up,
                        include_rerank=include_rerank,
                    )
                cmp_terms = extract_highlight_terms(cmp_data.get("normalization"))
                panels = [
                    ("01 · Raw BM25", cmp_data["bm25_raw"]),
                    ("02 · Normalized BM25", cmp_data["bm25_normalized"]),
                    ("03 · Multilingual-E5", cmp_data["semantic"]),
                    ("04 · Hybrid RRF", cmp_data["hybrid_rrf"]),
                ]
                if include_rerank and "hybrid_rerank" in cmp_data:
                    panels.append(("05 · Hybrid + Rerank", cmp_data["hybrid_rerank"]))

                cols = st.columns(len(panels))
                for col, (label, hits) in zip(cols, panels):
                    with col:
                        st.markdown(f"<div class='cmp-col-header'>{html.escape(label)}</div>", unsafe_allow_html=True)
                        if not hits:
                            st.info("No hits")
                        for h in hits:
                            snippet = extract_best_snippet(h.get("text") or "", cmp_terms, max_chars=185)
                            hl_snippet = highlight_clause_html(snippet, cmp_terms)
                            heading_short = html.escape((h.get("heading") or "Gazette Clause")[:80])
                            st.markdown(
                                f"""
                                <div class="cmp-mini-card">
                                  <div class="cmp-mini-top">
                                    <span class="cmp-rank">#{h.get('rank', '-')}</span>
                                    <span class="cmp-doc">{html.escape(str(h['doc_id']))} &middot; p.{h['page_start']}</span>
                                  </div>
                                  <div class="cmp-heading">{heading_short}</div>
                                  <div class="cmp-text">{hl_snippet}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    with tab_eval:
        if EVAL_COMPARISON_CSV_PATH.exists() and EVAL_CATEGORY_CSV_PATH.exists():
            if EVAL_RESULTS_PATH.exists():
                eval_json = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
                gains = eval_json.get("improvements_pct", {}).get("rerank_vs_bm25_raw") or eval_json.get(
                    "improvements_pct", {}
                ).get("vs_bm25_raw", {})
                if gains:
                    st.markdown("#### Hybrid + Reranker Gain vs. Raw BM25 Baseline (200 Hinglish Queries)")
                    gcols = st.columns(4)
                    kpi_specs = [
                        ("Precision@10", gains.get("precision@10", 0.0)),
                        ("Recall@10", gains.get("recall@10", 0.0)),
                        ("MRR@10", gains.get("mrr@10", 0.0)),
                        ("nDCG@10", gains.get("ndcg@10", 0.0)),
                    ]
                    for gcol, (k_lbl, k_val) in zip(gcols, kpi_specs):
                        gcol.markdown(
                            f"""
                            <div class="kpi-card">
                              <div class="kpi-label">{k_lbl} Lift</div>
                              <div class="kpi-value">+{k_val:.1f}%</div>
                              <div class="kpi-sub">Over unnormalized BM25</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.write("")

            st.subheader("5-System Benchmark — Chunk-Level @10")
            comp_df = pd.read_csv(EVAL_COMPARISON_CSV_PATH)
            st.dataframe(comp_df.drop(columns=["system_key"]), use_container_width=True, hide_index=True)

            chart_files = [
                ("Overall Metrics Comparison", EVAL_CHARTS_DIR / "overall_metrics_comparison.png"),
                ("nDCG@10 by Query Style", EVAL_CHARTS_DIR / "query_type_ndcg_comparison.png"),
                ("Accuracy vs. Latency Trade-off", EVAL_CHARTS_DIR / "latency_vs_ndcg_tradeoff.png"),
            ]
            available_charts = [(lbl, p) for lbl, p in chart_files if p.exists()]
            if available_charts:
                st.subheader("Research Figures (300 DPI)")
                c_left, c_right = st.columns(2)
                with c_left:
                    with st.container(border=True):
                        st.image(str(available_charts[0][1]), caption=available_charts[0][0], use_container_width=True)
                if len(available_charts) > 1:
                    with c_right:
                        with st.container(border=True):
                            st.image(str(available_charts[1][1]), caption=available_charts[1][0], use_container_width=True)
                if len(available_charts) > 2:
                    with st.container(border=True):
                        st.image(str(available_charts[2][1]), caption=available_charts[2][0], width=720)

            st.subheader("Breakdown by Hinglish Query Style (50 Queries Each)")
            cat_df = pd.read_csv(EVAL_CATEGORY_CSV_PATH)
            st.dataframe(cat_df.drop(columns=["system_key"]), use_container_width=True, hide_index=True)

            if EVAL_SIGNIFICANCE_CSV_PATH.exists():
                st.subheader("Paired Statistical Significance Tests (t-test & Wilcoxon)")
                sig_df = pd.read_csv(EVAL_SIGNIFICANCE_CSV_PATH)
                st.dataframe(sig_df, use_container_width=True, hide_index=True)

            if EVAL_LATEX_PATH.exists():
                tex_src = EVAL_LATEX_PATH.read_text(encoding="utf-8")
                with st.expander("LaTeX Paper Tables (booktabs)", expanded=False):
                    st.code(tex_src, language="latex")
                    st.download_button(
                        "Download paper_tables.tex",
                        data=tex_src,
                        file_name="paper_tables.tex",
                        mime="text/plain",
                    )
        else:
            st.info("Run `python scripts/run_phase9_research.py` to generate the benchmark report.")

    with tab_corpus:
        if MANIFEST_PATH.exists():
            manifest_df = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")
            progress = dataset_target_progress(manifest_df)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Collected PDFs", f"{progress['total_current']} / {progress['total_target']}")
            m2.metric("Total Pages", f"{stats['pages']:,}")
            m3.metric("Retrieval Chunks", f"{stats['chunks']:,}")
            pct = int(round((progress["total_current"] / max(progress["total_target"], 1)) * 100))
            m4.metric("Target Coverage", f"{pct}%")

            st.subheader("Gazette Manifest Catalog")
            f1, f2 = st.columns([2.5, 1.5])
            manifest_search = f1.text_input("Filter manifest by title, doc_id, or ministry", placeholder="Search manifest...")
            cat_options = ["All Categories"] + sorted([c for c in manifest_df.get("category", pd.Series(dtype=str)).unique() if c])
            manifest_cat = f2.selectbox("Category", options=cat_options, key="manifest_cat")

            filtered_df = manifest_df.copy()
            if manifest_cat != "All Categories" and "category" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["category"] == manifest_cat]
            if manifest_search.strip():
                needle = manifest_search.strip().lower()
                mask = filtered_df.apply(
                    lambda row: row.astype(str).str.lower().str.contains(needle, regex=False).any(),
                    axis=1,
                )
                filtered_df = filtered_df[mask]

            st.caption(f"Showing {len(filtered_df)} of {len(manifest_df)} Gazette records")
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Run `python scripts/run_phase1.py` first to populate the dataset manifest.")


if __name__ == "__main__":
    main()
