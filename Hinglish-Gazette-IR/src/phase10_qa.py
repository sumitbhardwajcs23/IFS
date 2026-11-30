"""Phase 10A: Grounded Extractive Answer Synthesis & Clause Summarizer (zero-hallucination)."""

from __future__ import annotations

import re
from typing import Any

from src.phase3_normalizer import HinglishNormalizer

_WORD_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]+")


def _tokenize_words(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text or "")]

# Intent keyword sets (Romanized Hinglish + English + Devanagari)
_QUANTITATIVE_HINTS = {
    "kitna",
    "kitni",
    "kitne",
    "fee",
    "fees",
    "shulk",
    "paisa",
    "rupay",
    "rupees",
    "amount",
    "refund",
    "wapas",
    "percent",
    "percentage",
    "pratishat",
    "vetan",
    "pay",
    "salary",
    "tankhwa",
    "level",
    "matrix",
    "umar",
    "age",
    "aayu",
    "avadhi",
    "avdhi",
    "duration",
    "days",
    "din",
    "month",
    "maah",
    "year",
    "varsh",
    "tariff",
    "rate",
    "dar",
    "muavja",
    "compensation",
}

_RULE_HINTS = {
    "niyam",
    "niyamawali",
    "rule",
    "rules",
    "patrata",
    "eligibility",
    "yogyata",
    "shart",
    "condition",
    "leave",
    "chhutti",
    "chutti",
    "benefit",
    "labh",
    "promotion",
    "padonnati",
    "adhiniyam",
    "act",
    "section",
    "dhara",
}

_ORDER_HINTS = {
    "aadesh",
    "order",
    "bharti",
    "recruitment",
    "appointment",
    "niyukti",
    "transfer",
    "sthanantaran",
    "adhigrahan",
    "acquisition",
    "notification",
    "adhisuchna",
    "chayan",
    "selection",
}

_BOILERPLATE_RE = re.compile(
    r"^(?:उत्तर\s*प्रदेश\s*गजट|uttar\s*pradesh\s*gazette|असाधारण|extraordinary|भाग\s*[-–\d]+|"
    r"part\s*[-–ivx\d]+|सरकारी\s*गजट|no\.?\s*\d+)$",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।.!?])\s+|\n+")

_FIGURE_PATTERNS = [
    re.compile(r"(?:Rs\.?|INR|₹|रु\.?)\s*[\d,]+(?:\.\d+)?(?:\s*(?:लाख|करोड़|हजार|lakh|crore|thousand))?", re.IGNORECASE),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|(?:प्रतिशत|percent)\b)", re.IGNORECASE),
    re.compile(r"\b(?:Pay\s*Level|Level|पे[\s-]*मैट्रिक्स\s*लेवल|लेवल)\s*[-–:]?\s*\d+[A-Z]?", re.IGNORECASE),
    re.compile(r"\b\d+\s*(?:days?|months?|years?|दिन|माह|महीने|वर्ष|साल)\b", re.IGNORECASE),
]


def detect_query_intent(tokens: list[str]) -> str:
    """Classify the user's Hinglish query into a high-level legal information intent."""
    tok_set = {t.lower() for t in tokens}
    if tok_set & _QUANTITATIVE_HINTS:
        return "quantitative"
    if tok_set & _RULE_HINTS:
        return "rule_eligibility"
    if tok_set & _ORDER_HINTS:
        return "order_notification"
    return "general"


def _clean_sentence(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u00a0", " ")).strip(" \t\r\n-–•|")


def _split_candidate_sentences(text: str) -> list[str]:
    """Split a Gazette clause chunk into readable sentence/sub-clause candidates."""
    cleaned_raw = (text or "").strip()
    if not cleaned_raw:
        return []

    parts = [_clean_sentence(p) for p in _SENTENCE_SPLIT_RE.split(cleaned_raw)]
    candidates: list[str] = []
    for part in parts:
        if len(part) < 28:
            continue
        if _BOILERPLATE_RE.match(part):
            continue
        # Skip lines that are predominantly punctuation/digits
        alpha_chars = sum(1 for ch in part if ch.isalpha())
        if alpha_chars < 14:
            continue
        if len(part) > 360:
            # Trim overly long run-on clause sentences cleanly on word boundary
            part = part[:357].rsplit(" ", 1)[0].rstrip(",;:") + "..."
        candidates.append(part)

    if not candidates:
        fallback = _clean_sentence(cleaned_raw)
        if fallback:
            candidates.append(fallback[:360] + ("..." if len(fallback) > 360 else ""))
    return candidates


def _extract_figures(texts: list[str], max_items: int = 6) -> list[str]:
    """Extract verified monetary amounts, percentages, pay levels, and durations."""
    seen: set[str] = set()
    figures: list[str] = []
    for txt in texts:
        for pattern in _FIGURE_PATTERNS:
            for match in pattern.findall(txt or ""):
                val = _clean_sentence(match)
                key = val.lower()
                if len(val) >= 2 and key not in seen:
                    seen.add(key)
                    figures.append(val)
                    if len(figures) >= max_items:
                        return figures
    return figures


def _token_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union) if union else 0.0


def _score_sentence(
    sentence: str,
    query_terms: set[str],
    devanagari_terms: set[str],
    chunk_rank: int,
    intent: str,
) -> tuple[float, int]:
    """Score how well a candidate clause sentence answers the normalized query."""
    sent_tokens = _tokenize_words(sentence)
    sent_set = set(sent_tokens)
    if not sent_set:
        return 0.0, 0

    exact_matches = sent_set & query_terms
    match_count = len(exact_matches)

    # Catch Devanagari compound/inflected forms (e.g. पदोन्नति in पदोन्नतियां)
    lowered = sentence.lower()
    substr_hits = 0
    for term in devanagari_terms:
        if len(term) >= 3 and term not in exact_matches and term in lowered:
            substr_hits += 1

    total_hits = match_count + 0.7 * substr_hits
    coverage = total_hits / max(len(query_terms), 1)
    rank_prior = 1.0 / (1.0 + 0.30 * max(0, chunk_rank - 1))

    figure_bonus = 0.0
    if any(p.search(sentence) for p in _FIGURE_PATTERNS):
        figure_bonus = 0.28 if intent == "quantitative" else 0.10

    length_bonus = 0.12 if 50 <= len(sentence) <= 300 else 0.04
    score = (coverage * 1.6) + (rank_prior * 0.45) + figure_bonus + length_bonus
    return round(score, 4), match_count + substr_hits


def synthesize_grounded_answer(
    query: str,
    results: list[dict[str, Any]],
    normalization: dict[str, Any] | None = None,
    max_chunks: int = 5,
    max_citations: int = 3,
) -> dict[str, Any]:
    """Build a citation-grounded extractive summary directly from retrieved Gazette chunks."""
    clean_query = (query or "").strip()
    if normalization is None and clean_query:
        normalization = HinglishNormalizer().normalize(clean_query).to_dict()
    normalization = normalization or {}

    if not clean_query or not results:
        return {
            "query": clean_query,
            "intent": "general",
            "confidence": "low",
            "confidence_score": 0.0,
            "direct_answer": "No matching Gazette clauses were retrieved for this query. Try broadening your terms or clearing filters.",
            "summary_points": [],
            "key_facts": {"categories": [], "ministries": [], "notifications": [], "figures": []},
            "citations": [],
        }

    # Gather query concepts from tokens, corrections, and bilingual/reverse expansions
    query_terms: set[str] = set()
    for field in ("tokens", "corrected_tokens", "bm25_tokens"):
        for tok in normalization.get(field, []):
            s = str(tok).strip().lower()
            if len(s) >= 2 and not s.startswith("ph_"):
                query_terms.add(s)
    if not query_terms:
        query_terms = set(_tokenize_words(clean_query))

    devanagari_terms = {t for t in query_terms if any("\u0900" <= ch <= "\u097f" for ch in t)}
    intent = detect_query_intent(list(query_terms))

    scored_candidates: list[dict[str, Any]] = []
    for chunk_idx, item in enumerate(results[:max_chunks], start=1):
        chunk_rank = int(item.get("rank") or chunk_idx)
        for sent in _split_candidate_sentences(item.get("text", "")):
            sent_score, hit_count = _score_sentence(
                sentence=sent,
                query_terms=query_terms,
                devanagari_terms=devanagari_terms,
                chunk_rank=chunk_rank,
                intent=intent,
            )
            scored_candidates.append(
                {
                    "sentence": sent,
                    "sentence_tokens": set(_tokenize_words(sent)),
                    "score": sent_score,
                    "hit_count": hit_count,
                    "chunk_rank": chunk_rank,
                    "doc_id": item.get("doc_id", ""),
                    "chunk_id": item.get("chunk_id", ""),
                    "page_start": item.get("page_start", 1),
                    "page_end": item.get("page_end", item.get("page_start", 1)),
                    "category": item.get("category", ""),
                    "ministry": item.get("ministry", ""),
                    "heading": item.get("heading", ""),
                    "notification_no": item.get("notification_no", ""),
                    "gazette_date": item.get("gazette_date", ""),
                }
            )

    scored_candidates.sort(key=lambda c: (c["score"], c["hit_count"], -c["chunk_rank"]), reverse=True)

    # Select top diverse non-redundant sentences, preferring breadth across chunks when tied
    selected: list[dict[str, Any]] = []
    used_chunks: set[str] = set()
    for pass_num in (1, 2):
        for cand in scored_candidates:
            if len(selected) >= max_citations:
                break
            if pass_num == 1 and cand["chunk_id"] in used_chunks:
                continue
            if any(_token_jaccard(cand["sentence_tokens"], s["sentence_tokens"]) >= 0.70 for s in selected):
                continue
            if cand in selected:
                continue
            selected.append(cand)
            used_chunks.add(cand["chunk_id"])
        if len(selected) >= max_citations:
            break

    citations: list[dict[str, Any]] = []
    summary_points: list[str] = []
    categories: list[str] = []
    ministries: list[str] = []
    notifications: list[str] = []
    evidence_texts: list[str] = []

    for cid, cand in enumerate(selected, start=1):
        citations.append(
            {
                "citation_id": cid,
                "doc_id": cand["doc_id"],
                "chunk_id": cand["chunk_id"],
                "page_start": cand["page_start"],
                "page_end": cand["page_end"],
                "category": cand["category"],
                "ministry": cand["ministry"],
                "heading": cand["heading"],
                "notification_no": cand["notification_no"],
                "gazette_date": cand["gazette_date"],
                "evidence_text": cand["sentence"],
                "score": cand["score"],
            }
        )
        summary_points.append(
            f"[{cid}] {cand['sentence']} ({cand['doc_id']}, p.{cand['page_start']})"
        )
        evidence_texts.append(cand["sentence"])
        if cand["category"] and cand["category"] not in categories:
            categories.append(cand["category"])
        if cand["ministry"] and cand["ministry"] not in ministries:
            ministries.append(cand["ministry"])
        if cand["notification_no"] and cand["notification_no"] not in notifications:
            notifications.append(cand["notification_no"])

    figures = _extract_figures(evidence_texts + [r.get("text", "") for r in results[:2]])
    top_score = selected[0]["score"] if selected else 0.0
    max_hits = max((c["hit_count"] for c in selected), default=0)

    # Normalized confidence bounded in [0, 1]
    conf_score = round(min(1.0, (top_score / 1.45) * 0.7 + min(max_hits / 3.0, 1.0) * 0.3), 3)
    if conf_score >= 0.62 and max_hits >= 2:
        confidence = "high"
    elif conf_score >= 0.32 and max_hits >= 1:
        confidence = "medium"
    else:
        confidence = "low"

    direct_answer = " ".join(
        f"[{c['citation_id']}] {c['evidence_text']}" for c in citations
    )

    return {
        "query": clean_query,
        "intent": intent,
        "confidence": confidence,
        "confidence_score": conf_score,
        "direct_answer": direct_answer,
        "summary_points": summary_points,
        "key_facts": {
            "categories": categories,
            "ministries": ministries[:3],
            "notifications": notifications[:4],
            "figures": figures,
        },
        "citations": citations,
    }
