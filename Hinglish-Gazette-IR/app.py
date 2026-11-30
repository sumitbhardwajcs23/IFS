"""Phase 7 & 9C: Polished Streamlit UI for Hinglish Government Gazette Search & Research Demo."""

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


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 62%, #0f766e 100%);
            color: #ffffff;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        }
        .hero-kicker {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93c5fd;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-sub {
            font-size: 0.94rem;
            color: #e2e8f0;
            margin: 0 0 0.85rem 0;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .hero-pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #f8fafc;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
        }
        .norm-chip {
            display: inline-block;
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e3a8a;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.8rem;
            margin: 0.18rem 0.25rem 0.18rem 0;
        }
        .norm-chip-rev {
            background: #ecfdf5;
            border-color: #a7f3d0;
            color: #065f46;
        }
        .norm-chip-ph {
            background: #fefce8;
            border-color: #fde047;
            color: #854d0e;
        }
        .meta-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin: 0.25rem 0 0.6rem 0;
        }
        .meta-badge {
            background: #f1f5f9;
            border: 1px solid #cbd5e1;
            color: #334155;
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 500;
        }
        .meta-badge-cat {
            background: #dbeafe;
            border-color: #93c5fd;
            color: #1e40af;
        }
        .snippet-box {
            background: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 0.7rem 0.9rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.93rem;
            line-height: 1.55;
            color: #0f172a;
            margin: 0.45rem 0 0.6rem 0;
        }
        .answer-card {
            background: linear-gradient(135deg, #f0fdf4 0%, #eff6ff 100%);
            border: 1px solid #bfdbfe;
            border-left: 5px solid #0f766e;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.6rem 0 1.0rem 0;
        }
        .answer-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.55rem;
        }
        .answer-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0f172a;
        }
        .conf-pill {
            padding: 0.16rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .conf-high { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
        .conf-medium { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }
        .conf-low { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
        .answer-bullet {
            margin: 0.35rem 0;
            color: #1e293b;
            font-size: 0.93rem;
            line-height: 1.5;
        }
        .cite-badge {
            display: inline-block;
            background: #e0e7ff;
            color: #1e3a8a;
            border: 1px solid #c7d2fe;
            border-radius: 6px;
            padding: 0.12rem 0.48rem;
            font-size: 0.75rem;
            font-weight: 600;
            margin: 0.2rem 0.3rem 0 0;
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
            f"<div class='answer-bullet'><b>[{cid}]</b> {hl_txt} "
            f"<span style='color:#475569;font-size:0.82rem;'>&mdash; <code>{html.escape(doc_id)}</code> (p. {page_s})</span></div>"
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
        fact_pills.append(f"<span class='meta-badge'>Figure: {html.escape(str(fig))}</span>")
    for notif in (facts.get("notifications") or [])[:2]:
        fact_pills.append(f"<span class='meta-badge'>Ref: {html.escape(str(notif))}</span>")
    for cat in (facts.get("categories") or [])[:2]:
        fact_pills.append(f"<span class='meta-badge meta-badge-cat'>{html.escape(str(cat))}</span>")

    st.markdown(
        f"""
        <div class="answer-card">
          <div class="answer-header">
            <div class="answer-title">Grounded Gazette Answer &amp; Clause Summary</div>
            <div>
              <span class="meta-badge">{html.escape(intent_label)}</span>
              <span class="conf-pill {conf_cls}">{conf.title()} Confidence ({conf_score:.2f})</span>
            </div>
          </div>
          {''.join(bullets_html)}
          <div style="margin-top:0.55rem;">{''.join(cite_badges)}</div>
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

    with st.expander("Query Normalization & Cross-Script Explainability", expanded=True):
        if chips_html:
            st.markdown("".join(chips_html), unsafe_allow_html=True)
        else:
            st.caption("No phonetic/dialect rewrites triggered; using direct lexical + semantic tokens.")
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
    heading = item.get("heading") or item.get("title") or "Gazette Clause"
    title = item.get("title") or item.get("doc_id")
    category = item.get("category", "Unknown")
    ministry = item.get("ministry", "")
    notif_no = item.get("notification_no", "")
    page_start = int(item.get("page_start") or 1)
    page_end = int(item.get("page_end") or page_start)
    pages = f"p. {page_start}" if page_start == page_end else f"p. {page_start}–{page_end}"

    with st.container(border=True):
        st.markdown(f"#### #{rank} &middot; {html.escape(heading[:140])}")

        badges = [
            f"<span class='meta-badge meta-badge-cat'>{html.escape(category)}</span>",
            f"<span class='meta-badge'>{html.escape(str(title))}</span>",
            f"<span class='meta-badge'>{html.escape(pages)}</span>",
        ]
        if ministry:
            badges.append(f"<span class='meta-badge'>{html.escape(ministry)}</span>")
        if notif_no:
            badges.append(f"<span class='meta-badge'>Ref: {html.escape(notif_no)}</span>")
        st.markdown(f"<div class='meta-badges'>{''.join(badges)}</div>", unsafe_allow_html=True)

        if show_scores:
            has_rerank = item.get("rerank_score") is not None
            cols = st.columns(4 if has_rerank else 3)
            cols[0].metric("RRF Score", f"{item['rrf_score']:.4f}" if item.get("rrf_score") is not None else "—")
            bm25_label = f"#{item['bm25_rank']} ({item['bm25_score']:.2f})" if item.get("bm25_rank") else "—"
            sem_label = f"#{item['semantic_rank']} ({item['semantic_score']:.3f})" if item.get("semantic_rank") else "—"
            cols[1].metric("BM25", bm25_label)
            cols[2].metric("Semantic (E5)", sem_label)
            if has_rerank:
                cols[3].metric("Cross-Encoder", f"#{item['rerank_rank']} ({item['rerank_score']:.2f})")

        raw_text = item.get("text", "")
        terms = highlight_terms or []
        snippet = extract_best_snippet(raw_text, terms)
        st.markdown(
            f"<div class='snippet-box'>{highlight_clause_html(snippet, terms)}</div>",
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns([1, 1])
        with col_a:
            if len(raw_text) > len(snippet) + 20:
                with st.expander("View Full Clause Text"):
                    st.markdown(highlight_clause_html(raw_text, terms), unsafe_allow_html=True)
        with col_b:
            show_pdf = st.checkbox(
                f"Preview Original Gazette PDF (p. {page_start})",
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
        page_title="Hinglish-Gazette-IR | AI Search Demo",
        page_icon="📜",
        layout="wide",
    )
    _inject_custom_css()

    api_up = _api_is_available()
    stats = _corpus_stats()
    engine_label = f"FastAPI Connected ({API_URL})" if api_up else "Direct Local Engine"

    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-kicker">Phonetic &amp; Dialect-Aware Hybrid Information Retrieval</div>
          <div class="hero-title">Hinglish-Gazette-IR</div>
          <p class="hero-sub">
            Search formal bilingual Government Gazettes using Hinglish, regional dialects, typos, or Hindi/English queries.
          </p>
          <div class="hero-pills">
            <span class="hero-pill">{stats['docs']} UP Gazettes</span>
            <span class="hero-pill">{stats['pages']:,} Pages (Kruti Dev + English)</span>
            <span class="hero-pill">{stats['chunks']:,} Clause Chunks</span>
            <span class="hero-pill">BM25 + Multilingual-E5 + RRF + Cross-Encoder</span>
            <span class="hero-pill">{html.escape(engine_label)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Search Configuration")
        mode = st.selectbox(
            "Retrieval Pipeline",
            options=["hybrid", "hybrid_rerank", "bm25", "semantic"],
            format_func=lambda m: {
                "hybrid": "Hybrid RRF (Fast Stage-1 Fusion)",
                "hybrid_rerank": "Hybrid RRF + Reranker (Highest Accuracy)",
                "bm25": "BM25 Keyword Only",
                "semantic": "Multilingual-E5 Semantic Only",
            }[m],
        )
        use_norm = st.checkbox("Phonetic, Dialect & Reverse Transliteration", value=True)
        show_answer_card = st.checkbox("Synthesize Grounded Answer Card", value=True)
        categories = ["All"] + list(CATEGORY_TARGETS.keys())
        selected_cat = st.selectbox("Gazette Category Filter", options=categories)
        category_filter = None if selected_cat == "All" else selected_cat
        top_k = st.slider("Top-K Results", min_value=3, max_value=20, value=6)

        st.divider()
        st.subheader("200-Query Benchmark")
        if EVAL_RESULTS_PATH.exists():
            _ev = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            _by_k = {r["system_key"]: r for r in _ev.get("summary", [])}
            _imp = _ev.get("improvements_pct", {})
            if "hybrid_rrf" in _by_k:
                _mrr = _by_k["hybrid_rrf"]["mrr@10"]
                _mrr_g = _imp.get("vs_bm25_raw", {}).get("mrr@10", 0.0)
                st.metric("Hybrid RRF MRR@10", f"{_mrr:.4f}", f"+{_mrr_g:.1f}% vs Raw BM25")
            if "hybrid_rerank" in _by_k:
                _ndcg = _by_k["hybrid_rerank"]["ndcg@10"]
                _ndcg_g = _imp.get("rerank_vs_bm25_raw", {}).get("ndcg@10", 0.0)
                st.metric("Reranked nDCG@10", f"{_ndcg:.4f}", f"+{_ndcg_g:.1f}% vs Raw BM25")
        st.caption(f"Mode: {'FastAPI REST' if api_up else 'Embedded Python'}")

    tab_search, tab_compare, tab_eval, tab_corpus = st.tabs(
        [
            "Search Gazettes",
            "Model Comparison",
            "Benchmark & Research (200 Queries)",
            "Corpus & Manifest",
        ]
    )

    with tab_search:
        st.markdown("**Quick Demo Queries (click to test Hinglish, typos, dialect & questions):**")
        ex_cols = st.columns(3)
        if "search_query" not in st.session_state:
            st.session_state["search_query"] = SAMPLE_QUERIES[0][1]
        for idx, (chip_label, sample_q) in enumerate(SAMPLE_QUERIES):
            if ex_cols[idx % 3].button(chip_label, key=f"sample_{idx}", help=sample_q, use_container_width=True):
                st.session_state["search_query"] = sample_q

        s_col1, s_col2 = st.columns([5, 1])
        with s_col1:
            query = st.text_input(
                "Ask in Hinglish, Hindi, English, or regional dialect:",
                key="search_query",
                placeholder="e.g., Sarkari karmchari ki padonnati aur vetan matrix ke niyam",
            )
        with s_col2:
            st.write("")
            st.write("")
            search_clicked = st.button("Search", type="primary", use_container_width=True)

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
                    f"### Top {len(results)} Relevant Clauses "
                    f"<span style='font-size:0.85rem;color:#64748b;'>({payload.get('elapsed_ms', 0)} ms &middot; {source_label})</span>",
                    unsafe_allow_html=True,
                )
                if not results:
                    st.info("No matching Gazette clauses found. Try clearing the category filter or broadening your query.")
                for item in results:
                    _render_result_card(item, highlight_terms=hl_terms, prefer_api=api_up)

    with tab_compare:
        st.markdown("Compare how each pipeline stage ranks clauses for the same Hinglish query:")
        c_col1, c_col2 = st.columns([4, 1])
        with c_col1:
            cmp_query = st.text_input(
                "Query for Side-by-Side Comparison:",
                value=st.session_state.get("search_query", SAMPLE_QUERIES[0][1]),
                key="cmp_query",
            )
        with c_col2:
            cmp_k = st.slider("Top-K", min_value=3, max_value=8, value=4, key="cmp_k")

        include_rerank = st.checkbox("Include Stage-2 Cross-Encoder Reranker (5th column, ~1s)", value=False)
        if st.button("Run Comparison", type="primary"):
            if cmp_query.strip():
                with st.spinner("Running multi-model comparison..."):
                    cmp_data = _run_compare(
                        query=cmp_query.strip(),
                        top_k=cmp_k,
                        category=category_filter,
                        prefer_api=api_up,
                        include_rerank=include_rerank,
                    )
                panels = [
                    ("1. Raw BM25", cmp_data["bm25_raw"]),
                    ("2. Normalized BM25", cmp_data["bm25_normalized"]),
                    ("3. Multilingual-E5", cmp_data["semantic"]),
                    ("4. Hybrid RRF", cmp_data["hybrid_rrf"]),
                ]
                if include_rerank and "hybrid_rerank" in cmp_data:
                    panels.append(("5. Hybrid + Rerank", cmp_data["hybrid_rerank"]))

                cols = st.columns(len(panels))
                for col, (label, hits) in zip(cols, panels):
                    with col:
                        st.markdown(f"#### {label}")
                        if not hits:
                            st.info("No hits")
                        for h in hits:
                            with st.container(border=True):
                                st.markdown(f"**#{h.get('rank', '-')}** &middot; `{h['doc_id']}` (p.{h['page_start']})")
                                st.caption((h.get("heading") or "")[:85])
                                st.write((h.get("text") or "")[:200] + "...")

    with tab_eval:
        if EVAL_COMPARISON_CSV_PATH.exists() and EVAL_CATEGORY_CSV_PATH.exists():
            st.subheader("5-System Benchmark — 200 Hinglish Queries (Chunk-Level @10)")
            comp_df = pd.read_csv(EVAL_COMPARISON_CSV_PATH)
            st.dataframe(comp_df.drop(columns=["system_key"]), use_container_width=True)

            if EVAL_RESULTS_PATH.exists():
                eval_json = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
                gains = eval_json.get("improvements_pct", {}).get("rerank_vs_bm25_raw") or eval_json.get(
                    "improvements_pct", {}
                ).get("vs_bm25_raw", {})
                if gains:
                    st.markdown("**Hybrid + Reranker Gain vs. Raw BM25 Baseline:**")
                    gcols = st.columns(4)
                    gcols[0].metric("Precision@10", f"+{gains.get('precision@10', 0):.1f}%")
                    gcols[1].metric("Recall@10", f"+{gains.get('recall@10', 0):.1f}%")
                    gcols[2].metric("MRR@10", f"+{gains.get('mrr@10', 0):.1f}%")
                    gcols[3].metric("nDCG@10", f"+{gains.get('ndcg@10', 0):.1f}%")

            chart_files = [
                ("Overall Metrics Comparison", EVAL_CHARTS_DIR / "overall_metrics_comparison.png"),
                ("nDCG@10 by Query Style", EVAL_CHARTS_DIR / "query_type_ndcg_comparison.png"),
                ("Accuracy vs. Latency Trade-off", EVAL_CHARTS_DIR / "latency_vs_ndcg_tradeoff.png"),
            ]
            available_charts = [(lbl, p) for lbl, p in chart_files if p.exists()]
            if available_charts:
                st.subheader("Research Figures (300 DPI)")
                c_left, c_right = st.columns(2)
                c_left.image(str(available_charts[0][1]), caption=available_charts[0][0], use_container_width=True)
                if len(available_charts) > 1:
                    c_right.image(str(available_charts[1][1]), caption=available_charts[1][0], use_container_width=True)
                if len(available_charts) > 2:
                    st.image(str(available_charts[2][1]), caption=available_charts[2][0], width=680)

            st.subheader("Breakdown by Hinglish Query Style (50 Queries Each)")
            cat_df = pd.read_csv(EVAL_CATEGORY_CSV_PATH)
            st.dataframe(cat_df.drop(columns=["system_key"]), use_container_width=True)

            if EVAL_SIGNIFICANCE_CSV_PATH.exists():
                st.subheader("Paired Statistical Significance Tests (t-test & Wilcoxon)")
                sig_df = pd.read_csv(EVAL_SIGNIFICANCE_CSV_PATH)
                st.dataframe(sig_df, use_container_width=True)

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
            m1, m2, m3 = st.columns(3)
            m1.metric("Collected PDFs", f"{progress['total_current']} / {progress['total_target']}")
            m2.metric("Total Pages", f"{stats['pages']:,}")
            m3.metric("Retrieval Chunks", f"{stats['chunks']:,}")
            st.subheader("Gazette Manifest Catalog")
            st.dataframe(manifest_df, use_container_width=True)
        else:
            st.warning("Run `python scripts/run_phase1.py` first to populate the dataset manifest.")


if __name__ == "__main__":
    main()
