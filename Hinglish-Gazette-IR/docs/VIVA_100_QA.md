# Hinglish-Gazette-IR — 100 Viva & Interview Questions & Answers

**Verified System Context:** `142` UP Gazette PDFs (`2,566` pages, `3,451` clauses, `6,111` chunks) | `200`-query benchmark (`+40.70%` MRR@10, `+27.93%` nDCG@10, `p < 10^-4`) | `32 / 32` `pytest` tests passing.


---

## 1. Project Selection, Motivation & Problem Statement (Q1–Q10)

**Q1. Why did you choose Hinglish-Gazette-IR as your project?**  
*Ans:* Government Gazettes legally affect jobs, land, salaries, and municipal rights, yet searching them in India breaks for everyday users who type Hinglish or regional words. Solving this bridges real civic accessibility with bilingual NLP and IR research.

**Q2. What exact problem does Hinglish-Gazette-IR solve?**  
*Ans:* It bridges the lexical, script, and phonetic gap between informal code-mixed user queries (Hinglish, typos, regional dialect) and formal English/Hindi statutory text inside Government Gazette PDFs, while returning citation-grounded answers.

**Q3. What was the most critical real-world discovery you made during Phase 1?**  
*Ans:* Inspection of Uttar Pradesh Gazette PDFs showed Hindi spans are embedded using legacy Kruti Dev 010 ASCII CID glyphs (e.g., 'mŸkj izns'k xtV' for 'उत्तर प्रदेश गजट') mixed directly with English spans on the same page.

**Q4. Who are the primary target users of this system?**  
*Ans:* Ordinary citizens checking land or fee notices, government employees checking pay-matrix/promotion/transfer rules, job aspirants tracking recruitment notifications, and legal clerks or researchers auditing statutory clauses.

**Q5. Why is standard keyword search insufficient for Government Gazettes?**  
*Ans:* Standard BM25 requires exact token overlap. On our 200-query benchmark over 142 Gazettes, Raw BM25 fails completely (MRR@10 = 0) on 43.5% of queries because Hinglish spellings and dialect terms do not appear in formal text.

**Q6. Why do citizens type Hinglish instead of Unicode Hindi when searching law?**  
*Ans:* Most users search on English QWERTY keyboards using phonetic Romanized spellings ('karmchari', 'padonnati', 'jameen') mixed with English terms ('transfer rules', 'pay matrix', 'notification'), often with inconsistent spelling.

**Q7. Why not simply translate the entire user query to Hindi using an online translator?**  
*Ans:* External machine translation often alters legal nouns, loses exact Act/notification identifiers, fails on severe phonetic typos ('residenshal skim'), requires cloud APIs, and fails if the underlying Gazette text is locked in Kruti Dev.

**Q8. What makes Hinglish legal search harder than Hinglish social-media NLP?**  
*Ans:* Legal Gazettes contain multi-page PDF layouts, legacy CID fonts, statutory hierarchy (sections/clauses), numeric notification IDs, pay levels, and strict zero-tolerance for fabricated facts.

**Q9. Can this system handle pure English or pure Devanagari queries too?**  
*Ans:* Yes. Devanagari tokens pass directly into BM25 and Multilingual-E5 alongside cross-script phonetic keys, while pure English terms trigger symmetric Devanagari expansions and dense cross-lingual matching.

**Q10. What is the high-level end-to-end outcome of your system?**  
*Ans:* Across 142 UP Gazette PDFs (2,566 pages, 6,111 chunks), Stage-1 Hybrid RRF delivers results in 102.46 ms (+38.53% MRR@10 over Raw BM25), and Stage-2 Reranking reaches 0.5469 MRR@10 (+40.70%) and 0.4663 nDCG@10 (+27.93%) with grounded QA.


---

## 2. Dataset Collection, Categories & Phase 1 Ingestion (Q11–Q20)

**Q11. How large is your dataset and where did you collect it from?**  
*Ans:* We collected 142 official Uttar Pradesh Extraordinary & Ordinary Gazette PDFs (133.9 MB, 2,566 pages) from Archive.org's official Gazette of India collection using scripts/collect_up_gazettes.py, since official dpsup.up.gov.in subpages timed out.

**Q12. How did you validate downloaded PDFs during collection?**  
*Ans:* Every downloaded file in collect_up_gazettes.py was opened with PyMuPDF and validated for readability and sufficient text content (sample_chars >= 80) before adding it to data/raw/.

**Q13. What five Gazette categories does the manifest track?**  
*Ans:* Government Notification, Rules and Regulations, Ministry Order, Recruitment Notification, and Other Circular—tracked against target quotas in data/manifest.csv via src/phase1_dataset.py.

**Q14. What is the current category distribution across your 142 PDFs?**  
*Ans:* Government Notification: 86, Rules and Regulations: 45, Ministry Order: 6, Recruitment Notification: 5, and Other Circular: 0.

**Q15. How do you prevent duplicate PDF ingestion in data/manifest.csv?**  
*Ans:* src/phase1_dataset.py computes a SHA-256 hash prefix for every PDF in data/raw/ and tracks document IDs, inferred dates, page counts, and extraction status in data/manifest.csv.

**Q16. How are Gazette dates and notification metadata extracted?**  
*Ans:* Dates are inferred from filenames (e.g., C_YYYYMMDD...) and page headers via regex in phase1_cleaner.py, alongside extracted ministry/department names, notification numbers, titles, and language mix.

**Q17. Why did you store Phase 1 outputs in both JSONL and SQLite?**  
*Ans:* JSONL streams (pages.jsonl, documents.jsonl, clauses.jsonl) make batch chunking and index building simple and inspectable, while SQLite (gazettes.db) enables structured relational queries and provenance auditing.

**Q18. How many pages and clauses were produced from the 142 PDFs?**  
*Ans:* Phase 1 (run_phase1.py) extracted 2,566 pages across 142 documents and segmented them into 3,451 statutory clauses.

**Q19. How does the pipeline classify document language mix?**  
*Ans:* After decoding Kruti Dev spans and extracting native English spans, it measures Devanagari vs. Latin script character ratios per document to label each Gazette as hindi, english, or bilingual.

**Q20. Is your data collection script reproducible and resumable?**  
*Ans:* Yes. collect_up_gazettes.py uses multithreaded workers (--workers 6) with --target-total and checks existing valid PDFs in data/raw/ before downloading new issues.


---

## 3. Kruti Dev 010 Decoding, Cleaning & OCR Fallback (Q21–Q30)

**Q21. What is Kruti Dev 010 and why does it break PDF extraction?**  
*Ans:* Kruti Dev 010 is a non-Unicode legacy 8-bit font mapping Devanagari glyph strokes onto standard Latin ASCII codepoints. Raw text extractors read ASCII punctuation/letters instead of Unicode Devanagari.

**Q22. How do you avoid corrupting English words on bilingual pages containing Kruti Dev?**  
*Ans:* classify_document_fonts() in src/phase1_extractor.py inspects each embedded CID/font separately using Kruti Dev character markers vs. English lexical cues; only Kruti Dev spans are decoded while English spans stay untouched.

**Q23. What linguistic/visual reordering challenges exist when decoding Kruti Dev to Unicode?**  
*Ans:* Pre-base short-i matra ('f' in Kruti Dev) must reorder after the following consonant cluster, post-base reph ('Z') must move ahead of its base syllable as 'र्', and conjunct half-forms must combine cleanly.

**Q24. How did you handle numeric formatting quirks inside Kruti Dev?**  
*Ans:* Our decoder in src/krutidev.py explicitly repairs Kruti Dev decimal/numeric hyphens (e.g., '0-01' -> '0.01') and normalizes legacy Hindi abbreviations like 'सं0' to 'सं०'.

**Q25. How does OCR fallback work for scanned or image-only PDFs?**  
*Ans:* If a page yields fewer than MIN_PAGE_CHARS_FOR_NATIVE_TEXT (40 chars) or >15% unmapped glyphs, _ocr_page() renders the page at 250 DPI and calls Tesseract OCR with 'eng+hin'.

**Q26. Where is Tesseract OCR installed if someone runs the app via Docker vs. Windows?**  
*Ans:* Tesseract OCR (eng+hin) is bundled inside the project's Dockerfile for containerized deployment; on local Windows, run_phase1.py supports --no-ocr when native text is already present.

**Q27. How does phase1_cleaner.py remove repeating Gazette headers and footers?**  
*Ans:* It strips known boilerplate regexes (e.g., 'उत्तर प्रदेश गजट...'), bare page numbers, and any line appearing on >=35% of pages within a document (REPEATED_LINE_MIN_PAGE_RATIO = 0.35).

**Q28. Why is Unicode NFC normalization important after extraction?**  
*Ans:* Devanagari nukta characters and combined vowel signs can appear in decomposed forms; NFC normalization ensures identical surface strings across queries and indexed chunks.

**Q29. How does clause segmentation work in Phase 1?**  
*Ans:* Cleaned document text is split at statutory section/rule markers, notification headers, and structural paragraph boundaries into labeled clauses (e.g., 'अनुभाग-1') with tracked page_start and page_end.

**Q30. How did you verify that Kruti Dev decoding works accurately?**  
*Ans:* We built unit tests in tests/test_phase1.py validating real UP Gazette phrases, English-span separation, header stripping, abbreviation normalization, and end-to-end synthetic PDF-to-SQLite extraction.


---

## 4. Clause-Aware Chunking & Data Modeling (Q31–Q40)

**Q31. Why did you choose clause-aware chunking instead of fixed 500-token sliding windows?**  
*Ans:* Fixed character windows slice mid-sentence across distinct Gazette rules and lose notification headings. Clause-aware chunking preserves legal boundaries and propagates document + clause metadata to every chunk.

**Q32. What happens to very short heading-only clauses (<140 characters)?**  
*Ans:* phase2_chunker.py merges tiny stub clauses (< MIN_CHUNK_CHARS = 140) forward into the following body clause within the same document so no retrieval unit lacks context.

**Q33. How are overly long clauses (>1,200 characters) handled?**  
*Ans:* They are split along sentence boundaries—respecting Hindi purna viram ('।'), '.', and newlines—into chunks <= 1,200 chars with a 180-character overlap to fit Multilingual-E5's context window safely.

**Q34. What metadata does every chunk in chunks.jsonl carry?**  
*Ans:* doc_id, chunk_id, clause_id, title, heading, category, ministry, notification_no, gazette_date, language_mix, page_start, page_end, text, and char_count.

**Q35. Why include title and ministry when indexing chunks in BM25?**  
*Ans:* Citizens often search by department or Gazette issue ('mahila kalyan vibhag', 'awas niyojan'). Including title and ministry alongside clause text ensures department-level queries match immediately.

**Q36. How many chunks were generated from the 3,451 clauses?**  
*Ans:* Phase 2 (build_indices.py) generated 6,111 enriched chunks stored in data/processed/chunks.jsonl.

**Q37. Why use 180 characters of overlap when splitting long clauses?**  
*Ans:* Overlap ensures statutory conditions spanning a split boundary (e.g., exception clause or numeric threshold mentioned near the split point) remain searchable in adjacent chunks.

**Q38. How does chunk granularity benefit the Phase 10A Grounded QA engine?**  
*Ans:* Smaller clause-aligned chunks let both the Cross-Encoder and extractive QA focus tightly on relevant rules without exceeding transformer token limits or mixing unrelated sections.

**Q39. How do you ensure chunking never merges clauses across two different Gazette PDFs?**  
*Ans:* phase2_chunker.py groups clauses strictly by doc_id before applying forward stub merging or splitting, preventing cross-document contamination.

**Q40. How fast is index rebuilding when new PDFs are added?**  
*Ans:* Extraction + cleaning + chunking + BM25 + FAISS encoding across all 142 PDFs (2,566 pages, 6,111 chunks, 191 E5 batches) runs end-to-end on local CPU in minutes.


---

## 5. Phonetic Normalization, Dialect Lexicon & Cross-Script Alignment (Q41–Q50)

**Q41. How does hinglish_phonetic_key() normalize Hinglish spelling variants?**  
*Ans:* It strips non-alphanumeric chars and collapses aspirated stop pairs (bh->b, kh->k, ph->f, gh->g, jh->j, th->t, dh->d, chh->c, sh->s) plus long/short vowels (ee/ii->i, oo/uu->u, aa->a) into a canonical skeleton.

**Q42. Give an example where phonetic skeleton matching fixes a typo.**  
*Ans:* 'benifit' and 'benefit' collapse to the same skeleton, and 'chhutti' and 'chutti' align identically, matching the lexicon entry even without exact character match.

**Q43. How does fuzzy fallback complement phonetic hashing?**  
*Ans:* For tokens >=5 characters that miss exact and phonetic keys (like 'matrnity' or 'notificaton'), difflib.get_close_matches finds lexicon keys at >=0.80 sequence similarity.

**Q44. What does the Hinglish Dialect Lexicon do?**  
*Ans:* HINGLISH_GAZETTE_LEXICON maps informal, Urdu-origin, and regional terms into formal English and Devanagari legal equivalents (e.g., 'jameen' -> land, area, भूमि, क्षेत्रफल; 'hakim' -> medical, चिकित्सा).

**Q45. What is Phase 9D Reverse Transliteration and why is it better than blind transliteration?**  
*Ans:* build_devanagari_phonetic_vocab extracts Devanagari words occurring >=2 times in the corpus and indexes them by devanagari_to_phonetic_key(). Queries then match ONLY verified corpus words sharing the skeleton (e.g., 'chandaosi' -> 'चन्दौसी').

**Q46. Why did you add symmetric English-to-Devanagari lexicon mappings in Phase 10C?**  
*Ans:* In code-mixed queries like 'Ayurved medical officer transfer rules', English words also need to match Hindi-only clauses ('चिकित्साधिकारी', 'स्थानान्तरण', 'नियमावली'). Adding symmetric mappings boosted BM25 + Norm Top-1 hits to 40.0%.

**Q47. What are 'ph_*' tokens in BM25?**  
*Ans:* Both indexed Gazette text (Hindi + English via devanagari_to_phonetic_key / hinglish_phonetic_key) and normalized queries emit 'ph_<skeleton>' tokens so Romanized and Devanagari words can match directly inside BM25.

**Q48. Why does semantic_query keep stopwords whereas bm25_tokens strips them?**  
*Ans:* BM25 benefits from removing high-frequency postpositions ('ki', 'ke', 'mein', 'par') so IDF focuses on content nouns, while Multilingual-E5 uses natural sentence context and question framing ('kya hoga', 'kitna milega').

**Q49. How do you make query rewriting transparent/explainable to users?**  
*Ans:* HinglishNormalizer returns a NormalizedQuery dataclass containing phonetic_corrections, dialect_expansions, bm25_tokens, semantic_query, and step-by-step explanation strings shown directly in the Streamlit UI.

**Q50. How did you handle proper place names like 'Lakhnau' or 'Chandaosi'?**  
*Ans:* Because proper nouns are rarely in fixed dictionaries, Phase 9D cross-script alignment guarantees hinglish_phonetic_key('lakhnau') == devanagari_to_phonetic_key('लखनऊ') and maps them directly to corpus Devanagari tokens.


---

## 6. Tech Stack & Retrieval Architecture (BM25, E5, FAISS, RRF — Q51–Q60)

**Q51. List the complete technology stack used in Hinglish-Gazette-IR.**  
*Ans:* Python 3.12, PyMuPDF, pytesseract, pandas, numpy, scipy, matplotlib, rank-bm25, sentence-transformers (Multilingual-E5 + mMARCO Cross-Encoder), faiss-cpu, FastAPI, Uvicorn, Streamlit, pytest, and Docker Compose.

**Q52. Why use a Hybrid architecture (BM25 + Dense Semantic) instead of Semantic-only search?**  
*Ans:* Multilingual-E5 alone achieves 0.3357 nDCG@10 because dense vectors blur rare notification IDs, section numbers, and local place names; BM25 captures exact IDs while E5 captures paraphrased intent.

**Q53. Which dense embedding model did you use and what is its dimensionality?**  
*Ans:* intfloat/multilingual-e5-small, which produces 384-dimensional multilingual embeddings supporting both English and Devanagari Hindi.

**Q54. Why must E5 use 'passage: ' and 'query: ' prefixes?**  
*Ans:* Multilingual-E5 is trained with asymmetric task instructions; prefixing indexed chunks with 'passage: ' and search strings with 'query: ' prevents representation collapse and maximizes retrieval quality.

**Q55. Why did you use faiss.IndexFlatIP with L2-normalized vectors?**  
*Ans:* Inner product (IndexFlatIP) on L2-normalized vectors is mathematically equivalent to exact cosine similarity, with zero approximate quantization loss over 6,111 chunks.

**Q56. Explain Reciprocal Rank Fusion (RRF) and why k = 60 is used.**  
*Ans:* RRF scores each document by sum(w_i / (k + rank_i)) across sparse and dense lists. Unlike raw score summation, RRF is scale-invariant (BM25 scores 0..30 vs. cosine 0.6..0.9), and k=60 dampens extreme rank-1 outliers.

**Q57. Why did you avoid raw weighted sum of BM25 + cosine scores?**  
*Ans:* BM25 scores are unbounded and vary sharply by query length, whereas FAISS cosine similarities sit in a narrow band; rank-based RRF fuses both cleanly without per-corpus min-max calibration.

**Q58. How is category filtering handled in both BM25 and FAISS?**  
*Ans:* Both retrievers support optional category filtering on chunk metadata—fetching deeper candidate pools and filtering matching categories before assigning final ranks.

**Q59. How do you run sentence-transformers completely offline without network hangs?**  
*Ans:* Setting HF_HUB_OFFLINE='1' forces HuggingFace Hub and sentence-transformers to load locally cached model weights immediately.

**Q60. What latency does Stage-1 Hybrid RRF achieve across 6,111 chunks?**  
*Ans:* Stage-1 Hybrid RRF averages 102.46 ms per query across the 200-query benchmark (BM25 raw: 34.60 ms, Semantic E5: 30.14 ms).


---

## 7. Cross-Encoder Reranking, Grounded QA & Optimization (Q61–Q70)

**Q61. What is the difference between a Bi-Encoder (E5) and a Cross-Encoder (mMARCO)?**  
*Ans:* A Bi-Encoder embeds query and passage independently for fast FAISS indexing; a Cross-Encoder attends jointly across [query; passage] token pairs, capturing fine lexical/semantic interaction at higher accuracy.

**Q62. Which Cross-Encoder model do you use and why?**  
*Ans:* cross-encoder/mmarco-mMiniLMv2-L12-H384-v1—a multilingual Cross-Encoder trained on mMARCO covering both English and Hindi passages.

**Q63. How does Stage-2 combine Cross-Encoder ranks with Stage-1 RRF?**  
*Ans:* CrossEncoderReranker rescores the top-K Stage-1 RRF candidates and computes a blended Stage-2 RRF score: 1/(60 + stage1_rank) + 1.5/(60 + rerank_rank) so strong exact matches are never discarded.

**Q64. How did Phase 10C speed up the Cross-Encoder reranker by 2.37x?**  
*Ans:* By reducing RERANK_CANDIDATE_K from 15 to 12, tightening max_length from 256 to 160, trimming passage text[:420]/query[:180], and wrapping inference in torch.inference_mode()—cutting average latency from 1,697.77 ms to 715.65 ms.

**Q65. How does Phase 10A Grounded Extractive QA prevent hallucinations?**  
*Ans:* src/phase10_qa.py never generates freeform LLM text; it splits top retrieved clauses into sentences, scores overlap with normalized Hinglish/Devanagari terms, and emits verbatim extracts tied strictly to [1]..[3] doc/page citations.

**Q66. What happens in Phase 10A if no relevant Gazette clauses are retrieved?**  
*Ans:* It sets confidence='low' (0.0), empty citations, and outputs a clear fallback message refusing to invent any answer.

**Q67. How does Grounded QA extract key numbers like fees, percentages, or pay levels?**  
*Ans:* _extract_figures applies regex patterns over verified evidence sentences to surface Rs./₹ amounts, percentages (%), Pay Matrix Levels, and durations (days/months/years/वर्ष/माह).

**Q68. How does Phase 10A detect query intent?**  
*Ans:* detect_query_intent classifies queries into quantitative ('kitna', 'fee', 'vetan'), rule_eligibility ('niyam', 'patrata'), order_notification ('bharti', 'transfer'), or general.

**Q69. How do you prevent duplicate sentences from repeating in the top-3 grounded summary?**  
*Ans:* synthesize_grounded_answer computes token Jaccard similarity between candidates (rejecting >=0.70 overlap) and prefers picking top evidence across distinct chunks first.

**Q70. Why expose both Fast Hybrid RRF and Hybrid+Reranker modes in the UI?**  
*Ans:* Users can pick sub-200 ms interactive search via Hybrid RRF or toggle Hybrid+Reranker (~715 ms) when highest precision@10 and MRR@10 matter.


---

## 8. Evaluation Benchmark, Significance Tests & Error Analysis (Q71–Q80)

**Q71. How was the 200-query evaluation benchmark constructed?**  
*Ans:* phase8_dataset.py defines 50 real statutory UP Gazette topics, each expressed in 4 linguistic styles (normal_hinglish, phonetic_typo, dialect_regional, informal_question) = 200 queries mapped to chunk-level qrels.

**Q72. Define Precision@10, Recall@10, MRR@10, and nDCG@10.**  
*Ans:* P@10 is relevant fraction in top 10; R@10 is fraction of all relevant chunks found in top 10; MRR@10 averages 1/rank of the first hit; nDCG@10 measures rank-discounted relevance normalized against ideal ordering.

**Q73. Why are MRR@10 and nDCG@10 especially important for Gazette search?**  
*Ans:* Legal users want the governing rule in positions #1–#3 immediately rather than reading 10 chunks. MRR@10 rewards placing the first true clause at #1.

**Q74. Summarize the final 5-system benchmark results on the 142-PDF corpus.**  
*Ans:* BM25 Raw: 0.3887 MRR / 0.3645 nDCG; BM25+Norm: 0.4766 / 0.4359; E5 Semantic: 0.4137 / 0.3357; Hybrid RRF: 0.5385 / 0.4529; Hybrid+Rerank: 0.5469 MRR@10 / 0.4663 nDCG@10 (P@10: 0.2200, R@10: 0.5141).

**Q75. Which statistical tests confirm your improvements are not due to chance?**  
*Ans:* Two-sided paired t-test and non-parametric Wilcoxon signed-rank test (src/phase9_stats.py) over all 200 queries. Hybrid+Rerank vs Raw BM25 yields p = 5.08e-7 (MRR@10) and p = 1.95e-5 (nDCG@10) (***).

**Q76. Does Hybrid+Rerank significantly beat Stage-1 Hybrid RRF as well?**  
*Ans:* Yes on Precision@10 (+11.39%, 0.1975 -> 0.2200, t-test p = 4.26e-4 ***) while also lifting MRR@10 (0.5469) and nDCG@10 (0.4663).

**Q77. What did Phase 10B Error Analysis reveal about Zero-Hit failures?**  
*Ans:* Raw BM25 failed completely (MRR=0) on 87/200 queries (43.5%). Hybrid RRF cut zero-hit failures down to 53/200 (26.5%) and rescued 39 queries where Raw BM25 scored 0.0.

**Q78. What are the main root causes of the remaining failed queries?**  
*Ans:* Diagnosed automatically in error_analysis.json: 47 formal_statutory_vocabulary_gap (multi-clause statutory dilution), 5 unmapped_phonetic_spelling, and 1 oov_regional_dialect.

**Q79. Which query style benefited most from Cross-Script & Dialect Normalization?**  
*Ans:* dialect_regional and informal_question saw major lifts: BM25+Norm + Hybrid RRF cut informal_question zero-hit rate from 46.0% down to 20.0%.

**Q80. What research artifacts does the evaluation pipeline export automatically?**  
*Ans:* eval_results.json, comparison_table.csv, per_category_metrics.csv, significance_tests.csv, error_analysis.json, booktabs paper_tables.tex, four 300-DPI PNG figures, and IEEEtran research_paper.tex + PDF.


---

## 9. Software Engineering, API, UI & Deployment (Q81–Q90)

**Q81. List the REST API endpoints exposed by src/api.py.**  
*Ans:* GET /health, GET /documents, GET /documents/{doc_id}/pages/{page_number}.png, POST /normalize, POST /search, POST /answer, and POST /compare.

**Q82. How can FastAPI routes be tested cleanly without loading gigabytes of models in unit tests?**  
*Ans:* create_app(retriever=...) uses dependency injection via lifespan/app.state so pytest injects an in-memory retriever with _DummyEmbeddingModel, while lazy-importing SentenceTransformer.

**Q83. What are the four interactive tabs in app.py (Streamlit UI)?**  
*Ans:* 1) Search Gazettes (with Grounded Answer Card & PDF page preview), 2) Model Comparison (side-by-side 4/5 columns), 3) Benchmark & Research (200-query charts, stats & LaTeX download), and 4) Corpus & Manifest.

**Q84. How do you safely render highlighted Hindi & English snippets without XSS risks?**  
*Ans:* src/phase9c_ux.py escapes all document text via html.escape() BEFORE wrapping matched query/expansion tokens inside <mark> tags.

**Q85. How does original PDF page preview work in the UI?**  
*Ans:* Clicking 'Preview Original Gazette PDF' fetches PNG bytes rendered at 140 DPI from GET /documents/{doc_id}/pages/{page}.png (or render_pdf_page_png locally) with st.cache_data.

**Q86. How is the project packaged for one-click local or containerized deployment?**  
*Ans:* start.ps1 launches FastAPI (:8000) + Streamlit (:8501) on Windows (-Offline / -UiOnly flags), and Dockerfile + docker-compose.yml provide multi-service deployment with bundled Tesseract OCR.

**Q87. What Windows-specific FAISS / OpenMP engineering challenge did you solve?**  
*Ans:* phase5_semantic.py sets KMP_DUPLICATE_LIB_OK='TRUE' and imports numpy before faiss to prevent OpenMP runtime collisions, alongside running pytest outside restrictive sandbox DLL blocks.

**Q88. What happens in the Streamlit sidebar benchmark card when the corpus expands?**  
*Ans:* Sidebar metrics read dynamically from data/eval/eval_results.json, and MVP/Paper generators parse live JSON/CSV/test counts—never going stale on corpus updates.

**Q89. How many automated tests are in the repository and what do they cover?**  
*Ans:* 32 passing pytest tests across 8 modules covering Phase 1 extraction/Kruti Dev, Phase 2–7 chunking/RRF/API, Phase 8 eval metrics, Phase 9 reranker/stats, Phase 9C UX/Docker, Phase 9D reverse transliteration, Phase 10A QA, and Phase 10B error analysis.

**Q90. How did you handle git commits safely for 142 PDFs + research docs?**  
*Ans:* All data, indices, scripts, tests, presentation deck, and LaTeX/PDF papers are versioned cleanly in sumitbhardwajcs23/IFS with modular phases.


---

## 10. Prior Art, Google Comparison, Limitations & Future Growth (Q91–Q100)

**Q91. How is Hinglish-Gazette-IR different from Google Search?**  
*Ans:* Google crawls billions of open websites but indexes raw unconverted Kruti Dev layers as gibberish and returns whole PDFs; ours decodes Kruti Dev spans, expands Hinglish/dialects, retrieves exact clauses offline, and outputs cited extractive answers.

**Q92. Where is Google Search stronger than our system?**  
*Ans:* Google excels at global multi-billion-page web coverage, live news, and cross-domain knowledge across the entire internet; our engine is a specialized vertical retrieval & QA system for Indian Government Gazette PDFs.

**Q93. How is this different from govt portals like egazette.gov.in?**  
*Ans:* eGazette portals rely mostly on metadata (year, department) or exact-match PDF search and lack phonetic/dialect Hinglish normalization, reverse transliteration, hybrid reranking, or grounded clause QA.

**Q94. How does it compare to Indian Kanoon?**  
*Ans:* Indian Kanoon indexes court judgments and Central Acts predominantly in clean HTML/English; it does not solve legacy Kruti Dev state Gazette PDFs or noisy code-mixed Hinglish citizen QA.

**Q95. Why use Extractive Grounded QA instead of GPT/Llama generative RAG?**  
*Ans:* Generative LLMs risk hallucinating statutory dates, rupee penalties, or eligibility clauses and require GPU/cloud APIs. Extractive QA runs on CPU in ~10 ms with 100% verbatim provenance.

**Q96. What are the current limitations of the system?**  
*Ans:* 1) Ministry Order (6/20), Recruitment (5/15), and Circular (0/15) categories need more PDFs; 2) Stage-2 CPU reranking takes ~715 ms; 3) 47 queries still miss top-10 due to deep statutory phrasing gaps.

**Q97. How can Stage-2 Reranker latency be reduced below 150 ms in the future?**  
*Ans:* By exporting the Cross-Encoder to ONNX Runtime with INT8 quantization, distilling to a TinyBERT/MiniLM 4-layer reranker, or using GPU/bfloat16 batching.

**Q98. How can this project scale to all 28 Indian states + Central eGazette?**  
*Ans:* Adding a universal legacy font decoder registry (Kruti Dev, DevLys, Chanakya, Shusha), state-specific Tesseract OCR ingestion workers, and distributed Qdrant/Milvus/FAISS-IVFPQ vector sharding.

**Q99. How could Query Feedback and Active Learning improve accuracy over time?**  
*Ans:* Logging user click-throughs on [1]..[3] citations enables hard-negative mining to fine-tune Multilingual-E5 and the Cross-Encoder directly on real Indian legal Hinglish pairs.

**Q100. Summarize your project's future research & startup potential in one minute.**  
*Ans:* It can power state e-Governance citizen portals, RTI/legal-aid WhatsApp & voice bots (connecting ASR -> Hinglish-Gazette-IR), district court clerk assistants, and multilingual compliance SaaS across India.
