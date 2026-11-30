# Hinglish-Gazette-IR — Live Presentation & Demo Guide

## 1. Pre-Presentation Checklist (2 Minutes Before Presenting)
1. **Verify Live Localhost Servers**:
   - Open Streamlit UI in Chrome/Edge: **http://localhost:8501**
   - Verify FastAPI Health endpoint: **http://127.0.0.1:8000/health** (should show `status: ok`, `documents_count: 142`, `chunks_count: 6111`).
   - If servers ever stopped between sessions, run one command in PowerShell:
     ```powershell
     cd "C:\Users\Nitish Rajpoot\Desktop\IFS\IFS\Hinglish-Gazette-IR"
     .\start.ps1 -Offline
     ```
2. **Open Supporting PDFs Ready to Show**:
   - **Presentation Slides (16:9, 10 slides)**: `docs/Hinglish-Gazette-IR_Presentation_Deck.pdf` (press `Ctrl+L` or Fullscreen in browser/PDF viewer)
   - **Detailed MVP Report (9 pages)**: `docs/Hinglish-Gazette-IR_MVP_Detailed_Report.pdf`
   - **Research Paper Draft (4 pages)**: `docs/Hinglish-Gazette-IR_Research_Paper.pdf` (LaTeX: `docs/research_paper.tex`)

---

## 2. 6-Minute Slide-by-Slide Speaking Script (Hinglish / English)

- **Slide 1 (Title & KPIs — 30s)**:
  *"Aaj hum present kar rahe hain **Hinglish-Gazette-IR** — ek phonetic aur dialect-aware Hybrid Information Retrieval & Grounded QA system jo Indian Government Gazettes par kaam karta hai. Humne 142 official UP Government Gazette PDFs (2,566 pages, 6,111 clause chunks) index kiye hain, aur 200-query benchmark par Raw BM25 ke comparison mein +40.70% MRR@10 aur +27.93% nDCG@10 gain achieve kiya hai."*
- **Slide 2 (Problem & Kruti Dev Discovery — 45s)**:
  *"Do badi challenges thi: pehli, citizens Hinglish, typos (`benifit`, `chutti`), aur regional dialect (`jameen`, `hakim`) mein search karte hain. Doosri aur sabse critical discovery yeh thi ki UP Gazettes ke Hindi spans legacy **Kruti Dev 010 CID font** mein hain (`mŸkj izns'k xtV`). Standard PDF extractors garbage nikalte hain—humne span-level font classification aur deterministic Kruti Dev Unicode decoder build kiya."*
- **Slide 3 & 4 (Pipeline & Normalization — 60s)**:
  *"Offline humne PDFs ko clean karke clause-aware chunking ki aur dual indices banaye: BM25Okapi + `multilingual-e5-small` FAISS. Query time par hamara Phase 3/9D/10C normalizer char steps chalata hai: stopword removal, phonetic skeleton hashing (`bh->b`, `ee->i`), symmetric bilingual lexicon expansion, aur corpus-anchored reverse transliteration (`chandaosi -> चन्दौसी`)."*
- **Slide 5 (Grounded QA & UI — 30s)**:
  *"Phase 10A mein humne zero-hallucination Extractive Grounded Answer Card add kiya jo exact Gazette clauses se inline `[1]..[3]` citations aur figures (rupee fees, percentages, pay levels) nikalta hai, saath mein original PDF page preview bhi dikhata hai."*
- **Slide 6, 7 & 8 (Benchmark & Error Analysis — 60s)**:
  *"200 queries across 4 linguistic styles (`dialect_regional`, `informal_question`, `normal_hinglish`, `phonetic_typo`) par Stage-1 Hybrid RRF `102.46 ms` mein **0.5385 MRR@10** deta hai aur Raw BM25 ke 39 zero-hit queries rescue karta hai. Stage-2 Cross-Encoder reranker (`mmarco-mMiniLMv2`) Phase 10C optimization ke baad `715.65 ms` mein **0.5469 MRR@10** aur **0.4663 nDCG@10** achieve karta hai ($p < 10^{-4}$)."*

---

## 3. Live Demo Click Sequence (`http://localhost:8501`)

1. **Tab 1 — Search Gazettes**:
   - Click chip **`Promotion & Pay Matrix`** (`Sarkari karmchari ki padonnati aur vetan matrix ke niyam`):
     - Show **Grounded Gazette Answer Card** (High Confidence, Pay Level + inline citations `[1]..[3]`).
     - Expand **Query Normalization & Cross-Script Explainability** (`sarkari -> सरकारी`, `karmchari -> कर्मचारी`, `padonnati -> पदोन्नति`).
     - Scroll to Result `#1`, check **`Preview Original Gazette PDF`** to prove decoded Hindi matches the live scanned/PDF Gazette page!
   - Click chip **`Rampur Scheme (Phonetic)`** (`Rampur Vyomkesh residenshal skim land akuisition`):
     - Highlight phonetic corrections + reverse transliteration rescuing spelling typos.
2. **Tab 2 — Model Comparison**:
   - Keep query and click **`Run Comparison`** (check 5th column checkbox to show Reranker):
     - Contrast Column 1 (`Raw BM25`) vs. Column 4 (`Hybrid RRF`) vs. Column 5 (`Hybrid + Rerank`).
3. **Tab 3 — Benchmark & Research (200 Queries)**:
   - Briefly show 5-system comparison table, 300-DPI research charts, and paired statistical significance table (`***`).
4. **Tab 4 — Corpus & Manifest**:
   - Show `142 / 100 Collected PDFs`, `2,566 Pages`, `6,111 Chunks`.

---

## 4. Expected Q&A Defense Cheat Sheet

- **Q: Why use Hybrid RRF instead of dense semantic embeddings alone?**
  *A:* On the 200-query benchmark, `Multilingual-E5 Semantic` alone gets `0.3357` nDCG@10 (`0.4137` MRR@10) because dense embeddings miss exact statutory IDs, notification numbers, and rare local place names, whereas Hybrid RRF fuses exact sparse tokens + dense semantics to achieve `0.4529` nDCG@10 and `0.5385` MRR@10 ($p < 10^{-9}$ vs. semantic alone).
- **Q: Why extractive Grounded QA instead of calling a generative LLM?**
  *A:* Legal Gazette queries cannot tolerate hallucinated rupee figures, dates, or eligibility rules. Extractive synthesis guarantees 100% verbatim provenance tied to `[1]..[3]` chunk IDs and page numbers, runs completely offline in milliseconds, and refuses cleanly on zero matches.
- **Q: How fast is it for real users?**
  *A:* Stage-1 `Hybrid RRF` averages **102.46 ms** per query across 6,111 chunks; Stage-2 `Hybrid RRF + Reranker` averages **715.65 ms** after Phase 10C `max_length=160` & candidate-pool tuning (2.37x faster than `1,697.77 ms`).
- **Q: How did you validate correctness?**
  *A:* `32 / 32` automated `pytest` tests cover Kruti Dev decoding, chunking, phonetic alignment, reverse transliteration, grounded QA citations, FastAPI endpoints, error analysis, and evaluation metrics.
