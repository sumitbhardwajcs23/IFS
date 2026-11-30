# Hinglish-Gazette-IR

Phonetic and Dialect-Aware Hybrid Information Retrieval & Citation-Grounded QA System for Code-Mixed (Hinglish) Queries over Formal Government Gazettes.

## Presentation & Documentation Artifacts

- **Presentation Deck (10 Slides, 16:9)**: `docs/Hinglish-Gazette-IR_Presentation_Deck.pdf` (`python scripts/generate_presentation_pdf.py`)
- **Live Speaker & Demo Script**: `docs/PRESENTATION_DEMO_GUIDE.md`
- **Detailed MVP Report (9 Pages)**: `docs/Hinglish-Gazette-IR_MVP_Detailed_Report.pdf` (`python scripts/generate_mvp_pdf.py`)
- **IEEEtran Research Paper & PDF**: `docs/research_paper.tex` & `docs/Hinglish-Gazette-IR_Research_Paper.pdf` (`python scripts/generate_research_paper.py`)

## Project Structure

- `data/raw/` — Raw UP Government Gazette PDFs (142 collected issues across 2,566 pages).
- `data/manifest.csv` — Dataset catalog tracking document IDs, categories, sources, page counts, and processing status.
- `data/extracted/` — Page-level raw text & OCR provenance JSONL files (`pages.jsonl`, `extraction_summary.json`).
- `data/cleaned/` — Cleaned Gazette documents (`documents.jsonl`), parsed clauses (`clauses.jsonl`), and SQLite database (`gazettes.db`).
- `data/processed/` — Clause-aware retrieval chunks (`chunks.jsonl`, 6,111 chunks).
- `data/index/` — Persisted BM25 (`bm25.pkl`) and Multilingual-E5 FAISS (`faiss.index`, `semantic_meta.json`) indices.
- `data/eval/` — 200-query Hinglish evaluation benchmark (`queries_200.jsonl`), error analysis (`error_analysis.json`), and ablation reports (`eval_results.json`, `comparison_table.csv`, `per_category_metrics.csv`, `paper_tables.tex`, `charts/`).
- `src/` — Pipeline modules (`config.py`, `krutidev.py`, `phase1_*`, `phase2_chunker.py`, `phase3_normalizer.py`, `phase4_bm25.py`, `phase5_semantic.py`, `phase6_hybrid.py`, `phase8_*`, `phase9_reranker.py`, `phase9_stats.py`, `phase9c_ux.py`, `phase10_qa.py`, `phase10b_error_analysis.py`, `api.py`, `storage.py`).
- `scripts/` — CLI entrypoints (`collect_up_gazettes.py`, `run_phase1.py`, `build_indices.py`, `run_phase9_research.py`, `generate_mvp_pdf.py`, `generate_research_paper.py`, `generate_presentation_pdf.py`).
- `app.py` — Streamlit search (with Grounded Answer Card), comparison, benchmark & corpus UI.
- `tests/` — 32 automated tests (`test_phase1.py`, `test_phases_2_to_7.py`, `test_phase8.py`, `test_phase9.py`, `test_phase9c.py`, `test_phase9d.py`, `test_phase10.py`, `test_phase10b.py`).

## Quickstart (Phases 1–10C)

```powershell
# One-click launch (FastAPI + Streamlit)
.\start.ps1

# Or Streamlit standalone (offline-friendly)
.\start.ps1 -UiOnly -Offline

# Docker Compose (API :8000 + UI :8501)
docker compose up --build
```

Manual steps:

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Phase 1: Extract, decode Kruti Dev, clean, and structure Gazettes
python scripts/run_phase1.py

# 2. Phases 2-5: Clause-aware chunking + BM25 + Multilingual-E5 FAISS indices
python scripts/build_indices.py

# 3. Phase 7: Start FastAPI backend (Terminal 1) and Streamlit frontend (Terminal 2)
uvicorn src.api:app --host 127.0.0.1 --port 8000
streamlit run app.py

# 4. Phase 8-9A: Run 200-query benchmark, significance tests, LaTeX tables & charts
python scripts/run_phase9_research.py

# 5. Run all automated tests
pytest
```
