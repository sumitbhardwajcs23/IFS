"""Generate 100 Viva / Interview Questions & Answers in Markdown and PDF for Hinglish-Gazette-IR."""

from __future__ import annotations

import html
from pathlib import Path
import sys
import tempfile

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_MD_PATH = PROJECT_ROOT / "docs" / "VIVA_100_QA.md"
OUTPUT_PDF_PATH = PROJECT_ROOT / "docs" / "Hinglish-Gazette-IR_100_Viva_Interview_QA.pdf"

# 10 categories x 10 curated questions = 100 Viva/Interview Q&As
QA_SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "1. Project Selection, Motivation & Problem Statement (Q1–Q10)",
        [
            (
                "Why did you choose Hinglish-Gazette-IR as your project?",
                "Government Gazettes legally affect jobs, land, salaries, and municipal rights, yet searching them in India breaks for everyday users who type Hinglish or regional words. Solving this bridges real civic accessibility with bilingual NLP and IR research.",
            ),
            (
                "What exact problem does Hinglish-Gazette-IR solve?",
                "It bridges the lexical, script, and phonetic gap between informal code-mixed user queries (Hinglish, typos, regional dialect) and formal English/Hindi statutory text inside Government Gazette PDFs, while returning citation-grounded answers.",
            ),
            (
                "What was the most critical real-world discovery you made during Phase 1?",
                "Inspection of Uttar Pradesh Gazette PDFs showed Hindi spans are embedded using legacy Kruti Dev 010 ASCII CID glyphs (e.g., 'mŸkj izns'k xtV' for 'उत्तर प्रदेश गजट') mixed directly with English spans on the same page.",
            ),
            (
                "Who are the primary target users of this system?",
                "Ordinary citizens checking land or fee notices, government employees checking pay-matrix/promotion/transfer rules, job aspirants tracking recruitment notifications, and legal clerks or researchers auditing statutory clauses.",
            ),
            (
                "Why is standard keyword search insufficient for Government Gazettes?",
                "Standard BM25 requires exact token overlap. On our 200-query benchmark over 142 Gazettes, Raw BM25 fails completely (MRR@10 = 0) on 43.5% of queries because Hinglish spellings and dialect terms do not appear in formal text.",
            ),
            (
                "Why do citizens type Hinglish instead of Unicode Hindi when searching law?",
                "Most users search on English QWERTY keyboards using phonetic Romanized spellings ('karmchari', 'padonnati', 'jameen') mixed with English terms ('transfer rules', 'pay matrix', 'notification'), often with inconsistent spelling.",
            ),
            (
                "Why not simply translate the entire user query to Hindi using an online translator?",
                "External machine translation often alters legal nouns, loses exact Act/notification identifiers, fails on severe phonetic typos ('residenshal skim'), requires cloud APIs, and fails if the underlying Gazette text is locked in Kruti Dev.",
            ),
            (
                "What makes Hinglish legal search harder than Hinglish social-media NLP?",
                "Legal Gazettes contain multi-page PDF layouts, legacy CID fonts, statutory hierarchy (sections/clauses), numeric notification IDs, pay levels, and strict zero-tolerance for fabricated facts.",
            ),
            (
                "Can this system handle pure English or pure Devanagari queries too?",
                "Yes. Devanagari tokens pass directly into BM25 and Multilingual-E5 alongside cross-script phonetic keys, while pure English terms trigger symmetric Devanagari expansions and dense cross-lingual matching.",
            ),
            (
                "What is the high-level end-to-end outcome of your system?",
                "Across 142 UP Gazette PDFs (2,566 pages, 6,111 chunks), Stage-1 Hybrid RRF delivers results in 102.46 ms (+38.53% MRR@10 over Raw BM25), and Stage-2 Reranking reaches 0.5469 MRR@10 (+40.70%) and 0.4663 nDCG@10 (+27.93%) with grounded QA.",
            ),
        ],
    ),
    (
        "2. Dataset Collection, Categories & Phase 1 Ingestion (Q11–Q20)",
        [
            (
                "How large is your dataset and where did you collect it from?",
                "We collected 142 official Uttar Pradesh Extraordinary & Ordinary Gazette PDFs (133.9 MB, 2,566 pages) from Archive.org's official Gazette of India collection using scripts/collect_up_gazettes.py, since official dpsup.up.gov.in subpages timed out.",
            ),
            (
                "How did you validate downloaded PDFs during collection?",
                "Every downloaded file in collect_up_gazettes.py was opened with PyMuPDF and validated for readability and sufficient text content (sample_chars >= 80) before adding it to data/raw/.",
            ),
            (
                "What five Gazette categories does the manifest track?",
                "Government Notification, Rules and Regulations, Ministry Order, Recruitment Notification, and Other Circular—tracked against target quotas in data/manifest.csv via src/phase1_dataset.py.",
            ),
            (
                "What is the current category distribution across your 142 PDFs?",
                "Government Notification: 86, Rules and Regulations: 45, Ministry Order: 6, Recruitment Notification: 5, and Other Circular: 0.",
            ),
            (
                "How do you prevent duplicate PDF ingestion in data/manifest.csv?",
                "src/phase1_dataset.py computes a SHA-256 hash prefix for every PDF in data/raw/ and tracks document IDs, inferred dates, page counts, and extraction status in data/manifest.csv.",
            ),
            (
                "How are Gazette dates and notification metadata extracted?",
                "Dates are inferred from filenames (e.g., C_YYYYMMDD...) and page headers via regex in phase1_cleaner.py, alongside extracted ministry/department names, notification numbers, titles, and language mix.",
            ),
            (
                "Why did you store Phase 1 outputs in both JSONL and SQLite?",
                "JSONL streams (pages.jsonl, documents.jsonl, clauses.jsonl) make batch chunking and index building simple and inspectable, while SQLite (gazettes.db) enables structured relational queries and provenance auditing.",
            ),
            (
                "How many pages and clauses were produced from the 142 PDFs?",
                "Phase 1 (run_phase1.py) extracted 2,566 pages across 142 documents and segmented them into 3,451 statutory clauses.",
            ),
            (
                "How does the pipeline classify document language mix?",
                "After decoding Kruti Dev spans and extracting native English spans, it measures Devanagari vs. Latin script character ratios per document to label each Gazette as hindi, english, or bilingual.",
            ),
            (
                "Is your data collection script reproducible and resumable?",
                "Yes. collect_up_gazettes.py uses multithreaded workers (--workers 6) with --target-total and checks existing valid PDFs in data/raw/ before downloading new issues.",
            ),
        ],
    ),
    (
        "3. Kruti Dev 010 Decoding, Cleaning & OCR Fallback (Q21–Q30)",
        [
            (
                "What is Kruti Dev 010 and why does it break PDF extraction?",
                "Kruti Dev 010 is a non-Unicode legacy 8-bit font mapping Devanagari glyph strokes onto standard Latin ASCII codepoints. Raw text extractors read ASCII punctuation/letters instead of Unicode Devanagari.",
            ),
            (
                "How do you avoid corrupting English words on bilingual pages containing Kruti Dev?",
                "classify_document_fonts() in src/phase1_extractor.py inspects each embedded CID/font separately using Kruti Dev character markers vs. English lexical cues; only Kruti Dev spans are decoded while English spans stay untouched.",
            ),
            (
                "What linguistic/visual reordering challenges exist when decoding Kruti Dev to Unicode?",
                "Pre-base short-i matra ('f' in Kruti Dev) must reorder after the following consonant cluster, post-base reph ('Z') must move ahead of its base syllable as 'र्', and conjunct half-forms must combine cleanly.",
            ),
            (
                "How did you handle numeric formatting quirks inside Kruti Dev?",
                "Our decoder in src/krutidev.py explicitly repairs Kruti Dev decimal/numeric hyphens (e.g., '0-01' -> '0.01') and normalizes legacy Hindi abbreviations like 'सं0' to 'सं०'.",
            ),
            (
                "How does OCR fallback work for scanned or image-only PDFs?",
                "If a page yields fewer than MIN_PAGE_CHARS_FOR_NATIVE_TEXT (40 chars) or >15% unmapped glyphs, _ocr_page() renders the page at 250 DPI and calls Tesseract OCR with 'eng+hin'.",
            ),
            (
                "Where is Tesseract OCR installed if someone runs the app via Docker vs. Windows?",
                "Tesseract OCR (eng+hin) is bundled inside the project's Dockerfile for containerized deployment; on local Windows, run_phase1.py supports --no-ocr when native text is already present.",
            ),
            (
                "How does phase1_cleaner.py remove repeating Gazette headers and footers?",
                "It strips known boilerplate regexes (e.g., 'उत्तर प्रदेश गजट...'), bare page numbers, and any line appearing on >=35% of pages within a document (REPEATED_LINE_MIN_PAGE_RATIO = 0.35).",
            ),
            (
                "Why is Unicode NFC normalization important after extraction?",
                "Devanagari nukta characters and combined vowel signs can appear in decomposed forms; NFC normalization ensures identical surface strings across queries and indexed chunks.",
            ),
            (
                "How does clause segmentation work in Phase 1?",
                "Cleaned document text is split at statutory section/rule markers, notification headers, and structural paragraph boundaries into labeled clauses (e.g., 'अनुभाग-1') with tracked page_start and page_end.",
            ),
            (
                "How did you verify that Kruti Dev decoding works accurately?",
                "We built unit tests in tests/test_phase1.py validating real UP Gazette phrases, English-span separation, header stripping, abbreviation normalization, and end-to-end synthetic PDF-to-SQLite extraction.",
            ),
        ],
    ),
    (
        "4. Clause-Aware Chunking & Data Modeling (Q31–Q40)",
        [
            (
                "Why did you choose clause-aware chunking instead of fixed 500-token sliding windows?",
                "Fixed character windows slice mid-sentence across distinct Gazette rules and lose notification headings. Clause-aware chunking preserves legal boundaries and propagates document + clause metadata to every chunk.",
            ),
            (
                "What happens to very short heading-only clauses (<140 characters)?",
                "phase2_chunker.py merges tiny stub clauses (< MIN_CHUNK_CHARS = 140) forward into the following body clause within the same document so no retrieval unit lacks context.",
            ),
            (
                "How are overly long clauses (>1,200 characters) handled?",
                "They are split along sentence boundaries—respecting Hindi purna viram ('।'), '.', and newlines—into chunks <= 1,200 chars with a 180-character overlap to fit Multilingual-E5's context window safely.",
            ),
            (
                "What metadata does every chunk in chunks.jsonl carry?",
                "doc_id, chunk_id, clause_id, title, heading, category, ministry, notification_no, gazette_date, language_mix, page_start, page_end, text, and char_count.",
            ),
            (
                "Why include title and ministry when indexing chunks in BM25?",
                "Citizens often search by department or Gazette issue ('mahila kalyan vibhag', 'awas niyojan'). Including title and ministry alongside clause text ensures department-level queries match immediately.",
            ),
            (
                "How many chunks were generated from the 3,451 clauses?",
                "Phase 2 (build_indices.py) generated 6,111 enriched chunks stored in data/processed/chunks.jsonl.",
            ),
            (
                "Why use 180 characters of overlap when splitting long clauses?",
                "Overlap ensures statutory conditions spanning a split boundary (e.g., exception clause or numeric threshold mentioned near the split point) remain searchable in adjacent chunks.",
            ),
            (
                "How does chunk granularity benefit the Phase 10A Grounded QA engine?",
                "Smaller clause-aligned chunks let both the Cross-Encoder and extractive QA focus tightly on relevant rules without exceeding transformer token limits or mixing unrelated sections.",
            ),
            (
                "How do you ensure chunking never merges clauses across two different Gazette PDFs?",
                "phase2_chunker.py groups clauses strictly by doc_id before applying forward stub merging or splitting, preventing cross-document contamination.",
            ),
            (
                "How fast is index rebuilding when new PDFs are added?",
                "Extraction + cleaning + chunking + BM25 + FAISS encoding across all 142 PDFs (2,566 pages, 6,111 chunks, 191 E5 batches) runs end-to-end on local CPU in minutes.",
            ),
        ],
    ),
    (
        "5. Phonetic Normalization, Dialect Lexicon & Cross-Script Alignment (Q41–Q50)",
        [
            (
                "How does hinglish_phonetic_key() normalize Hinglish spelling variants?",
                "It strips non-alphanumeric chars and collapses aspirated stop pairs (bh->b, kh->k, ph->f, gh->g, jh->j, th->t, dh->d, chh->c, sh->s) plus long/short vowels (ee/ii->i, oo/uu->u, aa->a) into a canonical skeleton.",
            ),
            (
                "Give an example where phonetic skeleton matching fixes a typo.",
                "'benifit' and 'benefit' collapse to the same skeleton, and 'chhutti' and 'chutti' align identically, matching the lexicon entry even without exact character match.",
            ),
            (
                "How does fuzzy fallback complement phonetic hashing?",
                "For tokens >=5 characters that miss exact and phonetic keys (like 'matrnity' or 'notificaton'), difflib.get_close_matches finds lexicon keys at >=0.80 sequence similarity.",
            ),
            (
                "What does the Hinglish Dialect Lexicon do?",
                "HINGLISH_GAZETTE_LEXICON maps informal, Urdu-origin, and regional terms into formal English and Devanagari legal equivalents (e.g., 'jameen' -> land, area, भूमि, क्षेत्रफल; 'hakim' -> medical, चिकित्सा).",
            ),
            (
                "What is Phase 9D Reverse Transliteration and why is it better than blind transliteration?",
                "build_devanagari_phonetic_vocab extracts Devanagari words occurring >=2 times in the corpus and indexes them by devanagari_to_phonetic_key(). Queries then match ONLY verified corpus words sharing the skeleton (e.g., 'chandaosi' -> 'चन्दौसी').",
            ),
            (
                "Why did you add symmetric English-to-Devanagari lexicon mappings in Phase 10C?",
                "In code-mixed queries like 'Ayurved medical officer transfer rules', English words also need to match Hindi-only clauses ('चिकित्साधिकारी', 'स्थानान्तरण', 'नियमावली'). Adding symmetric mappings boosted BM25 + Norm Top-1 hits to 40.0%.",
            ),
            (
                "What are 'ph_*' tokens in BM25?",
                "Both indexed Gazette text (Hindi + English via devanagari_to_phonetic_key / hinglish_phonetic_key) and normalized queries emit 'ph_<skeleton>' tokens so Romanized and Devanagari words can match directly inside BM25.",
            ),
            (
                "Why does semantic_query keep stopwords whereas bm25_tokens strips them?",
                "BM25 benefits from removing high-frequency postpositions ('ki', 'ke', 'mein', 'par') so IDF focuses on content nouns, while Multilingual-E5 uses natural sentence context and question framing ('kya hoga', 'kitna milega').",
            ),
            (
                "How do you make query rewriting transparent/explainable to users?",
                "HinglishNormalizer returns a NormalizedQuery dataclass containing phonetic_corrections, dialect_expansions, bm25_tokens, semantic_query, and step-by-step explanation strings shown directly in the Streamlit UI.",
            ),
            (
                "How did you handle proper place names like 'Lakhnau' or 'Chandaosi'?",
                "Because proper nouns are rarely in fixed dictionaries, Phase 9D cross-script alignment guarantees hinglish_phonetic_key('lakhnau') == devanagari_to_phonetic_key('लखनऊ') and maps them directly to corpus Devanagari tokens.",
            ),
        ],
    ),
    (
        "6. Tech Stack & Retrieval Architecture (BM25, E5, FAISS, RRF — Q51–Q60)",
        [
            (
                "List the complete technology stack used in Hinglish-Gazette-IR.",
                "Python 3.12, PyMuPDF, pytesseract, pandas, numpy, scipy, matplotlib, rank-bm25, sentence-transformers (Multilingual-E5 + mMARCO Cross-Encoder), faiss-cpu, FastAPI, Uvicorn, Streamlit, pytest, and Docker Compose.",
            ),
            (
                "Why use a Hybrid architecture (BM25 + Dense Semantic) instead of Semantic-only search?",
                "Multilingual-E5 alone achieves 0.3357 nDCG@10 because dense vectors blur rare notification IDs, section numbers, and local place names; BM25 captures exact IDs while E5 captures paraphrased intent.",
            ),
            (
                "Which dense embedding model did you use and what is its dimensionality?",
                "intfloat/multilingual-e5-small, which produces 384-dimensional multilingual embeddings supporting both English and Devanagari Hindi.",
            ),
            (
                "Why must E5 use 'passage: ' and 'query: ' prefixes?",
                "Multilingual-E5 is trained with asymmetric task instructions; prefixing indexed chunks with 'passage: ' and search strings with 'query: ' prevents representation collapse and maximizes retrieval quality.",
            ),
            (
                "Why did you use faiss.IndexFlatIP with L2-normalized vectors?",
                "Inner product (IndexFlatIP) on L2-normalized vectors is mathematically equivalent to exact cosine similarity, with zero approximate quantization loss over 6,111 chunks.",
            ),
            (
                "Explain Reciprocal Rank Fusion (RRF) and why k = 60 is used.",
                "RRF scores each document by sum(w_i / (k + rank_i)) across sparse and dense lists. Unlike raw score summation, RRF is scale-invariant (BM25 scores 0..30 vs. cosine 0.6..0.9), and k=60 dampens extreme rank-1 outliers.",
            ),
            (
                "Why did you avoid raw weighted sum of BM25 + cosine scores?",
                "BM25 scores are unbounded and vary sharply by query length, whereas FAISS cosine similarities sit in a narrow band; rank-based RRF fuses both cleanly without per-corpus min-max calibration.",
            ),
            (
                "How is category filtering handled in both BM25 and FAISS?",
                "Both retrievers support optional category filtering on chunk metadata—fetching deeper candidate pools and filtering matching categories before assigning final ranks.",
            ),
            (
                "How do you run sentence-transformers completely offline without network hangs?",
                "Setting HF_HUB_OFFLINE='1' forces HuggingFace Hub and sentence-transformers to load locally cached model weights immediately.",
            ),
            (
                "What latency does Stage-1 Hybrid RRF achieve across 6,111 chunks?",
                "Stage-1 Hybrid RRF averages 102.46 ms per query across the 200-query benchmark (BM25 raw: 34.60 ms, Semantic E5: 30.14 ms).",
            ),
        ],
    ),
    (
        "7. Cross-Encoder Reranking, Grounded QA & Optimization (Q61–Q70)",
        [
            (
                "What is the difference between a Bi-Encoder (E5) and a Cross-Encoder (mMARCO)?",
                "A Bi-Encoder embeds query and passage independently for fast FAISS indexing; a Cross-Encoder attends jointly across [query; passage] token pairs, capturing fine lexical/semantic interaction at higher accuracy.",
            ),
            (
                "Which Cross-Encoder model do you use and why?",
                "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1—a multilingual Cross-Encoder trained on mMARCO covering both English and Hindi passages.",
            ),
            (
                "How does Stage-2 combine Cross-Encoder ranks with Stage-1 RRF?",
                "CrossEncoderReranker rescores the top-K Stage-1 RRF candidates and computes a blended Stage-2 RRF score: 1/(60 + stage1_rank) + 1.5/(60 + rerank_rank) so strong exact matches are never discarded.",
            ),
            (
                "How did Phase 10C speed up the Cross-Encoder reranker by 2.37x?",
                "By reducing RERANK_CANDIDATE_K from 15 to 12, tightening max_length from 256 to 160, trimming passage text[:420]/query[:180], and wrapping inference in torch.inference_mode()—cutting average latency from 1,697.77 ms to 715.65 ms.",
            ),
            (
                "How does Phase 10A Grounded Extractive QA prevent hallucinations?",
                "src/phase10_qa.py never generates freeform LLM text; it splits top retrieved clauses into sentences, scores overlap with normalized Hinglish/Devanagari terms, and emits verbatim extracts tied strictly to [1]..[3] doc/page citations.",
            ),
            (
                "What happens in Phase 10A if no relevant Gazette clauses are retrieved?",
                "It sets confidence='low' (0.0), empty citations, and outputs a clear fallback message refusing to invent any answer.",
            ),
            (
                "How does Grounded QA extract key numbers like fees, percentages, or pay levels?",
                "_extract_figures applies regex patterns over verified evidence sentences to surface Rs./₹ amounts, percentages (%), Pay Matrix Levels, and durations (days/months/years/वर्ष/माह).",
            ),
            (
                "How does Phase 10A detect query intent?",
                "detect_query_intent classifies queries into quantitative ('kitna', 'fee', 'vetan'), rule_eligibility ('niyam', 'patrata'), order_notification ('bharti', 'transfer'), or general.",
            ),
            (
                "How do you prevent duplicate sentences from repeating in the top-3 grounded summary?",
                "synthesize_grounded_answer computes token Jaccard similarity between candidates (rejecting >=0.70 overlap) and prefers picking top evidence across distinct chunks first.",
            ),
            (
                "Why expose both Fast Hybrid RRF and Hybrid+Reranker modes in the UI?",
                "Users can pick sub-200 ms interactive search via Hybrid RRF or toggle Hybrid+Reranker (~715 ms) when highest precision@10 and MRR@10 matter.",
            ),
        ],
    ),
    (
        "8. Evaluation Benchmark, Significance Tests & Error Analysis (Q71–Q80)",
        [
            (
                "How was the 200-query evaluation benchmark constructed?",
                "phase8_dataset.py defines 50 real statutory UP Gazette topics, each expressed in 4 linguistic styles (normal_hinglish, phonetic_typo, dialect_regional, informal_question) = 200 queries mapped to chunk-level qrels.",
            ),
            (
                "Define Precision@10, Recall@10, MRR@10, and nDCG@10.",
                "P@10 is relevant fraction in top 10; R@10 is fraction of all relevant chunks found in top 10; MRR@10 averages 1/rank of the first hit; nDCG@10 measures rank-discounted relevance normalized against ideal ordering.",
            ),
            (
                "Why are MRR@10 and nDCG@10 especially important for Gazette search?",
                "Legal users want the governing rule in positions #1–#3 immediately rather than reading 10 chunks. MRR@10 rewards placing the first true clause at #1.",
            ),
            (
                "Summarize the final 5-system benchmark results on the 142-PDF corpus.",
                "BM25 Raw: 0.3887 MRR / 0.3645 nDCG; BM25+Norm: 0.4766 / 0.4359; E5 Semantic: 0.4137 / 0.3357; Hybrid RRF: 0.5385 / 0.4529; Hybrid+Rerank: 0.5469 MRR@10 / 0.4663 nDCG@10 (P@10: 0.2200, R@10: 0.5141).",
            ),
            (
                "Which statistical tests confirm your improvements are not due to chance?",
                "Two-sided paired t-test and non-parametric Wilcoxon signed-rank test (src/phase9_stats.py) over all 200 queries. Hybrid+Rerank vs Raw BM25 yields p = 5.08e-7 (MRR@10) and p = 1.95e-5 (nDCG@10) (***).",
            ),
            (
                "Does Hybrid+Rerank significantly beat Stage-1 Hybrid RRF as well?",
                "Yes on Precision@10 (+11.39%, 0.1975 -> 0.2200, t-test p = 4.26e-4 ***) while also lifting MRR@10 (0.5469) and nDCG@10 (0.4663).",
            ),
            (
                "What did Phase 10B Error Analysis reveal about Zero-Hit failures?",
                "Raw BM25 failed completely (MRR=0) on 87/200 queries (43.5%). Hybrid RRF cut zero-hit failures down to 53/200 (26.5%) and rescued 39 queries where Raw BM25 scored 0.0.",
            ),
            (
                "What are the main root causes of the remaining failed queries?",
                "Diagnosed automatically in error_analysis.json: 47 formal_statutory_vocabulary_gap (multi-clause statutory dilution), 5 unmapped_phonetic_spelling, and 1 oov_regional_dialect.",
            ),
            (
                "Which query style benefited most from Cross-Script & Dialect Normalization?",
                "dialect_regional and informal_question saw major lifts: BM25+Norm + Hybrid RRF cut informal_question zero-hit rate from 46.0% down to 20.0%.",
            ),
            (
                "What research artifacts does the evaluation pipeline export automatically?",
                "eval_results.json, comparison_table.csv, per_category_metrics.csv, significance_tests.csv, error_analysis.json, booktabs paper_tables.tex, four 300-DPI PNG figures, and IEEEtran research_paper.tex + PDF.",
            ),
        ],
    ),
    (
        "9. Software Engineering, API, UI & Deployment (Q81–Q90)",
        [
            (
                "List the REST API endpoints exposed by src/api.py.",
                "GET /health, GET /documents, GET /documents/{doc_id}/pages/{page_number}.png, POST /normalize, POST /search, POST /answer, and POST /compare.",
            ),
            (
                "How can FastAPI routes be tested cleanly without loading gigabytes of models in unit tests?",
                "create_app(retriever=...) uses dependency injection via lifespan/app.state so pytest injects an in-memory retriever with _DummyEmbeddingModel, while lazy-importing SentenceTransformer.",
            ),
            (
                "What are the four interactive tabs in app.py (Streamlit UI)?",
                "1) Search Gazettes (with Grounded Answer Card & PDF page preview), 2) Model Comparison (side-by-side 4/5 columns), 3) Benchmark & Research (200-query charts, stats & LaTeX download), and 4) Corpus & Manifest.",
            ),
            (
                "How do you safely render highlighted Hindi & English snippets without XSS risks?",
                "src/phase9c_ux.py escapes all document text via html.escape() BEFORE wrapping matched query/expansion tokens inside <mark> tags.",
            ),
            (
                "How does original PDF page preview work in the UI?",
                "Clicking 'Preview Original Gazette PDF' fetches PNG bytes rendered at 140 DPI from GET /documents/{doc_id}/pages/{page}.png (or render_pdf_page_png locally) with st.cache_data.",
            ),
            (
                "How is the project packaged for one-click local or containerized deployment?",
                "start.ps1 launches FastAPI (:8000) + Streamlit (:8501) on Windows (-Offline / -UiOnly flags), and Dockerfile + docker-compose.yml provide multi-service deployment with bundled Tesseract OCR.",
            ),
            (
                "What Windows-specific FAISS / OpenMP engineering challenge did you solve?",
                "phase5_semantic.py sets KMP_DUPLICATE_LIB_OK='TRUE' and imports numpy before faiss to prevent OpenMP runtime collisions, alongside running pytest outside restrictive sandbox DLL blocks.",
            ),
            (
                "What happens in the Streamlit sidebar benchmark card when the corpus expands?",
                "Sidebar metrics read dynamically from data/eval/eval_results.json, and MVP/Paper generators parse live JSON/CSV/test counts—never going stale on corpus updates.",
            ),
            (
                "How many automated tests are in the repository and what do they cover?",
                "32 passing pytest tests across 8 modules covering Phase 1 extraction/Kruti Dev, Phase 2–7 chunking/RRF/API, Phase 8 eval metrics, Phase 9 reranker/stats, Phase 9C UX/Docker, Phase 9D reverse transliteration, Phase 10A QA, and Phase 10B error analysis.",
            ),
            (
                "How did you handle git commits safely for 142 PDFs + research docs?",
                "All data, indices, scripts, tests, presentation deck, and LaTeX/PDF papers are versioned cleanly in sumitbhardwajcs23/IFS with modular phases.",
            ),
        ],
    ),
    (
        "10. Prior Art, Google Comparison, Limitations & Future Growth (Q91–Q100)",
        [
            (
                "How is Hinglish-Gazette-IR different from Google Search?",
                "Google crawls billions of open websites but indexes raw unconverted Kruti Dev layers as gibberish and returns whole PDFs; ours decodes Kruti Dev spans, expands Hinglish/dialects, retrieves exact clauses offline, and outputs cited extractive answers.",
            ),
            (
                "Where is Google Search stronger than our system?",
                "Google excels at global multi-billion-page web coverage, live news, and cross-domain knowledge across the entire internet; our engine is a specialized vertical retrieval & QA system for Indian Government Gazette PDFs.",
            ),
            (
                "How is this different from govt portals like egazette.gov.in?",
                "eGazette portals rely mostly on metadata (year, department) or exact-match PDF search and lack phonetic/dialect Hinglish normalization, reverse transliteration, hybrid reranking, or grounded clause QA.",
            ),
            (
                "How does it compare to Indian Kanoon?",
                "Indian Kanoon indexes court judgments and Central Acts predominantly in clean HTML/English; it does not solve legacy Kruti Dev state Gazette PDFs or noisy code-mixed Hinglish citizen QA.",
            ),
            (
                "Why use Extractive Grounded QA instead of GPT/Llama generative RAG?",
                "Generative LLMs risk hallucinating statutory dates, rupee penalties, or eligibility clauses and require GPU/cloud APIs. Extractive QA runs on CPU in ~10 ms with 100% verbatim provenance.",
            ),
            (
                "What are the current limitations of the system?",
                "1) Ministry Order (6/20), Recruitment (5/15), and Circular (0/15) categories need more PDFs; 2) Stage-2 CPU reranking takes ~715 ms; 3) 47 queries still miss top-10 due to deep statutory phrasing gaps.",
            ),
            (
                "How can Stage-2 Reranker latency be reduced below 150 ms in the future?",
                "By exporting the Cross-Encoder to ONNX Runtime with INT8 quantization, distilling to a TinyBERT/MiniLM 4-layer reranker, or using GPU/bfloat16 batching.",
            ),
            (
                "How can this project scale to all 28 Indian states + Central eGazette?",
                "Adding a universal legacy font decoder registry (Kruti Dev, DevLys, Chanakya, Shusha), state-specific Tesseract OCR ingestion workers, and distributed Qdrant/Milvus/FAISS-IVFPQ vector sharding.",
            ),
            (
                "How could Query Feedback and Active Learning improve accuracy over time?",
                "Logging user click-throughs on [1]..[3] citations enables hard-negative mining to fine-tune Multilingual-E5 and the Cross-Encoder directly on real Indian legal Hinglish pairs.",
            ),
            (
                "Summarize your project's future research & startup potential in one minute.",
                "It can power state e-Governance citizen portals, RTI/legal-aid WhatsApp & voice bots (connecting ASR -> Hinglish-Gazette-IR), district court clerk assistants, and multilingual compliance SaaS across India.",
            ),
        ],
    ),
]


def build_markdown() -> str:
    lines: list[str] = [
        "# Hinglish-Gazette-IR — 100 Viva & Interview Questions & Answers\n",
        "**Verified System Context:** `142` UP Gazette PDFs (`2,566` pages, `3,451` clauses, `6,111` chunks) | `200`-query benchmark (`+40.70%` MRR@10, `+27.93%` nDCG@10, `p < 10^-4`) | `32 / 32` `pytest` tests passing.\n",
    ]
    q_num = 1
    for sec_title, items in QA_SECTIONS:
        lines.append(f"\n---\n\n## {sec_title}\n")
        for q, a in items:
            lines.append(f"**Q{q_num}. {q}**  \n*Ans:* {a}\n")
            q_num += 1
    return "\n".join(lines)


def build_html() -> str:
    sec_blocks: list[str] = []
    q_num = 1
    for sec_title, items in QA_SECTIONS:
        cards: list[str] = [f"<h2>{html.escape(sec_title)}</h2>"]
        for q, a in items:
            cards.append(
                f"<div class='qa'>"
                f"<div class='q'>Q{q_num}. {html.escape(q)}</div>"
                f"<div class='a'><b>Ans:</b> {html.escape(a)}</div>"
                f"</div>"
            )
            q_num += 1
        sec_blocks.append("\n".join(cards))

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
    font-size: 9pt;
    line-height: 1.38;
    color: #0f172a;
}}
.banner {{
    background-color: #0f172a;
    color: #ffffff;
    padding: 16px 20px;
    border-radius: 8px;
    border-left: 7px solid #14b8a6;
    margin-bottom: 10px;
}}
.kicker {{
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #5eead4;
    font-weight: bold;
    margin-bottom: 3px;
}}
.title {{
    font-size: 16pt;
    font-weight: bold;
    margin: 0 0 4px 0;
}}
.sub {{
    font-size: 8.6pt;
    color: #cbd5e1;
    margin: 0;
}}
h2 {{
    font-size: 11pt;
    color: #1e3a8a;
    border-bottom: 1.5px solid #2563eb;
    padding-bottom: 2px;
    margin: 12px 0 6px 0;
}}
.qa {{
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3.5px solid #0f766e;
    padding: 5px 8px;
    margin-bottom: 5.5px;
    border-radius: 3px;
}}
.q {{
    font-weight: bold;
    color: #0f172a;
    margin-bottom: 2px;
}}
.a {{
    color: #334155;
}}
</style>
</head>
<body>
<div class="banner">
  <div class="kicker">Complete Viva Voce &amp; Technical Interview Prep Bank</div>
  <div class="title">Hinglish-Gazette-IR: 100 Viva / Interview Questions &amp; Answers</div>
  <p class="sub">142 UP Gazette PDFs (2,566 pages &rarr; 6,111 chunks) &bull; 200-Query Benchmark (+40.70% MRR@10) &bull; 32/32 Tests Passed &bull; Coverage: Motivation, Kruti Dev, Tech Stack, Dataset, Research Stats, Google Diff &amp; Future Growth</p>
</div>
{''.join(sec_blocks)}
</body>
</html>
"""


def generate_viva_docs() -> tuple[Path, Path]:
    total_q = sum(len(items) for _, items in QA_SECTIONS)
    if total_q != 100:
        raise ValueError(f"Expected 100 questions, got {total_q}")

    OUTPUT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD_PATH.write_text(build_markdown(), encoding="utf-8")

    html_src = build_html()
    archive = pymupdf.Archive([(Path(r"C:\Windows\Fonts\Nirmala.ttc").read_bytes(), "Nirmala.ttc")])
    story = pymupdf.Story(html=html_src, archive=archive)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_pdf = Path(tmp_dir) / "viva_raw.pdf"
        writer = pymupdf.DocumentWriter(str(tmp_pdf))
        mediabox = pymupdf.paper_rect("a4")
        content_rect = mediabox + (36, 40, -36, -40)

        more = 1
        guard = 0
        while more and guard < 40:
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
                        (36, 22),
                        "Hinglish-Gazette-IR | 100 Viva & Technical Interview Questions & Answers",
                        fontsize=8,
                        color=(0.4, 0.45, 0.52),
                    )
                page.insert_text(
                    (mediabox.width - 92, mediabox.height - 18),
                    f"Page {idx} of {total_pages}",
                    fontsize=8,
                    color=(0.4, 0.45, 0.52),
                )
            doc.save(OUTPUT_PDF_PATH, deflate=True, garbage=3)
    return OUTPUT_MD_PATH, OUTPUT_PDF_PATH


if __name__ == "__main__":
    md_p, pdf_p = generate_viva_docs()
    with pymupdf.open(pdf_p) as d:
        print(f"Generated Markdown: {md_p} ({md_p.stat().st_size:,} bytes)")
        print(f"Generated Viva PDF: {pdf_p} ({len(d)} pages, {pdf_p.stat().st_size:,} bytes)")
