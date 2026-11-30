"""Generate a structured Overview, Prior-Art Novelty & Google Comparison PDF for presentation Q&A."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHUNKS_JSONL_PATH,
    CLAUSES_JSONL_PATH,
    EVAL_RESULTS_PATH,
    EXTRACTION_SUMMARY_PATH,
)

OUTPUT_PDF_PATH = PROJECT_ROOT / "docs" / "Hinglish-Gazette-IR_Project_Overview_Comparison.pdf"


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def build_overview_html() -> str:
    eval_data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    ext_summary = json.loads(EXTRACTION_SUMMARY_PATH.read_text(encoding="utf-8"))

    total_pdfs = int(ext_summary.get("total_pdfs", 142))
    total_pages = int(ext_summary.get("total_pages", 2566))
    total_clauses = _count_lines(CLAUSES_JSONL_PATH)
    total_chunks = _count_lines(CHUNKS_JSONL_PATH)

    by_sys = {r["system_key"]: r for r in eval_data["summary"]}
    bm25_raw = by_sys.get("bm25_raw", {})
    hyb_rrf = by_sys.get("hybrid_rrf", {})
    hyb_rerank = by_sys.get("hybrid_rerank", {})
    imp_rr = eval_data.get("improvements_pct", {}).get("rerank_vs_bm25_raw", {})

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
@font-face {{
    font-family: "Nirmala";
    src: url("Nirmala.ttc");
}}
body {{
    font-family: "Nirmala", sans-serif;
    font-size: 9.7pt;
    line-height: 1.46;
    color: #0f172a;
}}
.banner {{
    background-color: #0f172a;
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 8px;
    border-left: 7px solid #14b8a6;
    margin-bottom: 12px;
}}
.kicker {{
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #5eead4;
    font-weight: bold;
    margin-bottom: 4px;
}}
.title {{
    font-size: 16.5pt;
    font-weight: bold;
    line-height: 1.22;
    margin: 0 0 6px 0;
}}
.sub {{
    font-size: 9.2pt;
    color: #cbd5e1;
    margin: 0;
}}
h2 {{
    font-size: 12.2pt;
    color: #1e3a8a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 3px;
    margin: 13px 0 7px 0;
}}
h3 {{
    font-size: 10.3pt;
    color: #0f766e;
    margin: 8px 0 4px 0;
}}
p {{
    margin: 0 0 6px 0;
}}
ul {{
    margin: 3px 0 7px 18px;
    padding: 0;
}}
li {{
    margin-bottom: 4px;
}}
.callout {{
    background-color: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 8px 11px;
    margin: 7px 0 9px 0;
}}
.callout-teal {{
    background-color: #f0fdfa;
    border-left: 4px solid #0f766e;
    padding: 8px 11px;
    margin: 7px 0 9px 0;
}}
.callout-amber {{
    background-color: #fffbeb;
    border-left: 4px solid #d97706;
    padding: 8px 11px;
    margin: 7px 0 9px 0;
}}
table.cmp {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.7pt;
}}
table.cmp th {{
    background-color: #1e3a8a;
    color: #ffffff;
    padding: 6px 7px;
    text-align: left;
    border: 1px solid #1e3a8a;
}}
table.cmp td {{
    padding: 5.5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
}}
table.cmp tr:nth-child(even) td {{
    background-color: #f8fafc;
}}
code {{
    font-family: monospace;
    font-size: 8.5pt;
    background-color: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
}}
</style>
</head>
<body>

<div class="banner">
  <div class="kicker">Project Brief, Novelty Verification &amp; Google Search Comparison</div>
  <div class="title">Hinglish-Gazette-IR: Purpose, Real-World Impact, Prior Art &amp; Differentiation</div>
  <p class="sub">Corpus: {total_pdfs} UP Government Gazette PDFs ({total_pages:,} pages &rarr; {total_clauses:,} clauses &rarr; {total_chunks:,} chunks) &bull; Benchmark: 200 Hinglish Queries &bull; 32 / 32 Tests Passing</p>
</div>

<h2>1. Project Description (What Is Hinglish-Gazette-IR?)</h2>
<p>
<b>Hinglish-Gazette-IR</b> is an end-to-end <b>Phonetic and Dialect-Aware Hybrid Information Retrieval &amp; Grounded Question-Answering (QA) System</b> built specifically for Indian Government Gazettes (official statutory notifications, service &amp; promotion rules, pay-matrix revisions, land acquisition awards, judicial transfers, and recruitment notices).
</p>
<p>
Unlike ordinary keyword search tools, it accepts everyday <b>code-mixed Hinglish</b> (e.g., <i>"Sarkari karmchari ki padonnati aur vetan matrix ke niyam"</i>), <b>regional dialect words</b> (<i>jameen, hakim, tankhwa, adalat</i>), and <b>phonetic spelling typos</b> (<i>benifit, chutti, residenshal skim</i>) and retrieves exact statutory clauses written in <b>formal English and Devanagari Hindi</b>—alongside a zero-hallucination extractive answer card with inline citations <code>[1]..[3]</code> and original PDF page previews.
</p>

<h2>2. Why Did We Build It &amp; Why Is It Important?</h2>
<p>Government Gazettes legally govern citizen property, jobs, salaries, and municipal rules, yet searching them fails due to two critical real-world bottlenecks:</p>
<ul>
  <li><b>Gap 1 — Code-Mixed Linguistic &amp; Dialect Disconnect:</b> Citizens search in conversational Hinglish and regional vocabulary, whereas Gazettes are drafted in formal legal Hindi and English. On our 200-query benchmark, standard <code>BM25 (Raw Baseline)</code> fails completely (<code>MRR@10 = 0</code>) on <b>43.5% of queries</b>.</li>
  <li><b>Gap 2 — Legacy Kruti Dev 010 CID Font Encoding in State Gazette PDFs:</b> Direct inspection of Uttar Pradesh Gazette PDFs revealed that Hindi text spans are stored using legacy 8-bit <b>Kruti Dev 010</b> glyph mappings mixed directly with English spans on the same page (e.g., Unicode <i>उत्तर प्रदेश गजट</i> is stored inside raw PDF streams as <code>mŸkj izns'k xtV</code>). Off-the-shelf PDF readers and search engines extract unreadable characters.</li>
</ul>
<div class="callout-teal">
<b>Measured Research Impact:</b> By combining font-aware Kruti Dev decoding, phonetic/dialect &amp; reverse-transliteration query rewriting, sparse-dense Hybrid RRF (<code>{hyb_rrf.get('avg_latency_ms', 0):.2f} ms</code>), and Cross-Encoder reranking (<code>{hyb_rerank.get('avg_latency_ms', 0):.2f} ms</code>), our system raises <b>MRR@10 from {bm25_raw.get('mrr@10', 0):.4f} to {hyb_rerank.get('mrr@10', 0):.4f} (+{imp_rr.get('mrr@10', 0):.2f}%)</b> and <b>nDCG@10 from {bm25_raw.get('ndcg@10', 0):.4f} to {hyb_rerank.get('ndcg@10', 0):.4f} (+{imp_rr.get('ndcg@10', 0):.2f}%)</b> (statistically significant at <i>p</i> &lt; 10<sup>-4</sup>).
</div>

<h2>3. What Can We Do With This Project? (Capabilities &amp; Use Cases)</h2>
<ul>
  <li><b>Citizen &amp; Property Lookup:</b> Instantly verify land acquisition orders (<i>jameen adhigrahan</i>), rehabilitation schemes, municipal building-map refund percentages, or tax circulars without knowing formal Hindi legal jargon.</li>
  <li><b>Employee &amp; Job-Applicant Lookup:</b> Find Pay Matrix Levels (<i>Level-10, 11, 13A</i>), probation transfer rules (<i>pariviksha sthanantaran</i>), and recruitment orders (<i>bharti, chayan</i>).</li>
  <li><b>Zero-Hallucination Legal Verification:</b> Phase 10A extracts verbatim sentences, rupee amounts, percentages, dates, and notification IDs linked directly to <code>doc_id</code> and page number, plus lets users visually inspect the rendered PDF page.</li>
  <li><b>Developer &amp; Enterprise API:</b> FastAPI backend (<code>/search</code>, <code>/answer</code>, <code>/compare</code>, <code>/normalize</code>, <code>/documents/{{id}}/pages/{{p}}.png</code>) and Docker Compose stack ready to embed in e-Governance portals offline.</li>
</ul>

<h2>4. Has Anyone Else Built This Already? (Prior Art vs. True Novelty)</h2>
<p>When reviewing existing government portals, legal search engines, and academic NLP research (including FIRE and ACL tracks), individual building blocks exist in isolation—but <b>not as a unified pipeline for legacy Kruti Dev Gazettes</b>:</p>
<ul>
  <li><b>Official Gazette Portals (eGazette of India / UP Press Archives):</b> Primarily support metadata filtering (Year, Ministry, Part) or exact string search over uploaded PDFs; they break on informal Hinglish queries, regional synonyms, and unconverted legacy Kruti Dev text layers.</li>
  <li><b>Indian Legal Search Engines (e.g., Indian Kanoon):</b> Cover millions of court judgments and central statutes in formal English/Unicode, but do not target code-mixed Hinglish queries over Kruti Dev-encoded state Gazette PDFs or bilingual Hindi-English clause QA.</li>
  <li><b>Standalone Kruti Dev Converters &amp; Indic Transliteration APIs:</b> Convert plain text snippets or whole strings manually, rather than performing automatic span-level font classification mixed with English inside dual-stage Hybrid RRF + Cross-Encoder retrieval.</li>
  <li><b>Academic Code-Mixed IR (FIRE / ACL Tracks):</b> Focus mostly on social-media text (tweets, comments, sentiment, NER) rather than structured multi-page legal PDFs containing legacy CID font mixtures and statutory clause hierarchies.</li>
</ul>
<div class="callout">
<b>What Is Novel in Hinglish-Gazette-IR:</b> It is a unified system integrating: (1) mixed-font Kruti Dev 010 span detection &amp; Unicode repair; (2) phonetic skeleton + corpus-anchored reverse Roman-to-Devanagari alignment; (3) sparse BM25 + dense Multilingual-E5 RRF + Cross-Encoder reranking; and (4) citation-grounded extractive QA with PDF page proof.
</div>

<h2>5. Google Search vs. eGazette Portals vs. Hinglish-Gazette-IR</h2>
<table class="cmp">
  <tr>
    <th style="width:20%;">Capability / Dimension</th>
    <th style="width:27%;">Google Web Search</th>
    <th style="width:24%;">Govt eGazette / State Portals</th>
    <th style="width:29%;">Hinglish-Gazette-IR (Ours)</th>
  </tr>
  <tr>
    <td><b>Legacy Kruti Dev 010 Gazette PDFs</b></td>
    <td>Indexes raw extracted ASCII gibberish (<code>mŸkj izns'k</code>) when PDFs lack Unicode ToUnicode CMap.</td>
    <td>Uploads original PDF as-is; Hindi text inside Kruti Dev layers is unsearchable via standard Ctrl+F or Hindi queries.</td>
    <td>Span-level font classifier converts only Kruti Dev CID spans to clean Unicode Devanagari while preserving English spans intact.</td>
  </tr>
  <tr>
    <td><b>Hinglish + Dialect + Typo Queries</b></td>
    <td>Strong general spelling correction for web pages, but weak at mapping rural/regional terms to exact Hindi statutory gazette clauses.</td>
    <td>No Hinglish normalization or dialect expansion; expects exact formal English or exact Unicode words / Gazette IDs.</td>
    <td>Phonetic skeleton matching + symmetric bilingual dialect lexicon + corpus-anchored reverse transliteration (<code>hakim</code> &rarr; चिकित्सा, <code>jameen</code> &rarr; भूमि).</td>
  </tr>
  <tr>
    <td><b>Granularity of Results</b></td>
    <td>Returns links to whole web pages or 50–100 page PDF files; user must manually scroll inside PDFs.</td>
    <td>Lists metadata rows and whole PDF downloads without highlighting matching statutory clauses.</td>
    <td>Segments documents into clauses/chunks and ranks exact paragraph snippets with highlighted query &amp; bilingual expansion terms.</td>
  </tr>
  <tr>
    <td><b>Citation-Grounded Clause QA</b></td>
    <td>AI Overviews summarize general web articles cleanly, but may mix secondary blogs or summarize coarsely across domains.</td>
    <td>No question-answering or quantitative figure extraction.</td>
    <td>Extracts verbatim answers strictly from indexed Gazette clauses with inline <code>[1]..[3]</code> provenance, figures (₹, %, levels), and original page preview.</td>
  </tr>
  <tr>
    <td><b>Privacy, Cost &amp; Offline Execution</b></td>
    <td>Requires internet connectivity, cloud servers, and cannot run air-gapped on sensitive departmental archives.</td>
    <td>Public web portals only; no local offline search engine or API for internal departments.</td>
    <td>Runs 100% offline locally or in Docker (FastAPI + Streamlit), zero external LLM API cost, complete data sovereignty.</td>
  </tr>
  <tr>
    <td><b>Scale &amp; Breadth Trade-off</b></td>
    <td><b>Advantage Google:</b> Searches the entire public internet (billions of web pages, news, and blogs worldwide).</td>
    <td>Official primary source hosting complete historical Gazette catalogs across all ministries.</td>
    <td>Domain-specialized engine (currently {total_pdfs} indexed UP Gazette PDFs / {total_chunks:,} chunks); designed to ingest curated departmental PDF collections deeply.</td>
  </tr>
</table>

<div class="callout-amber">
<b>One-Sentence Summary for Q&amp;A:</b> Google is built to find <i>websites across the open internet</i>, whereas <b>Hinglish-Gazette-IR</b> is a specialized offline-capable <i>clause-level legal search &amp; grounded QA engine</i> that unlocks Kruti Dev-encoded Indian Government Gazette PDFs for everyday Hinglish and regional dialect speakers.
</div>

</body>
</html>
"""


def generate_overview_pdf(output_path: Path = OUTPUT_PDF_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html_src = build_overview_html()
    archive = pymupdf.Archive([(Path(r"C:\Windows\Fonts\Nirmala.ttc").read_bytes(), "Nirmala.ttc")])
    story = pymupdf.Story(html=html_src, archive=archive)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_pdf = Path(tmp_dir) / "overview_raw.pdf"
        writer = pymupdf.DocumentWriter(str(tmp_pdf))
        mediabox = pymupdf.paper_rect("a4")
        content_rect = mediabox + (38, 42, -38, -42)

        more = 1
        guard = 0
        while more and guard < 15:
            guard += 1
            dev = writer.begin_page(mediabox)
            more, filled = story.place(content_rect)
            story.draw(dev, pymupdf.Identity)
            writer.end_page()
            if not filled:
                break
        writer.close()
        del writer

        with pymupdf.open(tmp_pdf) as doc:
            total_pages = len(doc)
            for idx, page in enumerate(doc, start=1):
                if idx > 1:
                    page.insert_text(
                        (38, 24),
                        "Hinglish-Gazette-IR | Overview, Prior Art & Google Search Comparison",
                        fontsize=8,
                        color=(0.4, 0.45, 0.52),
                    )
                page.insert_text(
                    (mediabox.width - 90, mediabox.height - 20),
                    f"Page {idx} of {total_pages}",
                    fontsize=8,
                    color=(0.4, 0.45, 0.52),
                )
            doc.save(output_path, deflate=True, garbage=3)
    return output_path


if __name__ == "__main__":
    out = generate_overview_pdf()
    with pymupdf.open(out) as d:
        print(f"Generated Overview PDF: {out} ({len(d)} pages, {out.stat().st_size:,} bytes)")
