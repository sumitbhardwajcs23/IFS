"""Phase 9C: UX helpers for HTML-safe query highlighting, snippet extraction, and PDF page previews."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pymupdf

from src.config import RAW_PDF_DIR


def extract_highlight_terms(normalization: dict[str, Any] | None, max_terms: int = 24) -> list[str]:
    """Collect distinct displayable query & dialect-expansion terms for highlighting."""
    if not normalization:
        return []

    raw_candidates: list[str] = []
    for tok in normalization.get("tokens", []):
        raw_candidates.append(str(tok))
    for tok in normalization.get("corrected_tokens", []):
        raw_candidates.append(str(tok))
    for tok in normalization.get("bm25_tokens", []):
        s = str(tok)
        if not s.startswith("ph_"):
            raw_candidates.append(s)

    seen: set[str] = set()
    terms: list[str] = []
    for cand in raw_candidates:
        cleaned = cand.strip()
        low = cleaned.lower()
        if len(cleaned) < 2 or low in seen:
            continue
        seen.add(low)
        terms.append(cleaned)
        if len(terms) >= max_terms:
            break

    # Sort longest-first so multi-word/longer tokens highlight cleanly without partial nesting
    terms.sort(key=len, reverse=True)
    return terms


def highlight_clause_html(text: str, terms: list[str]) -> str:
    """Escape `text` for HTML and wrap matched query/expansion terms in <mark> tags."""
    escaped = html.escape(text or "")
    if not terms:
        return escaped.replace("\n", "<br/>")

    escaped_terms = [re.escape(html.escape(t)) for t in terms if len(t) >= 2]
    if not escaped_terms:
        return escaped.replace("\n", "<br/>")

    pattern = re.compile(r"(" + "|".join(escaped_terms) + r")", re.IGNORECASE)
    highlighted = pattern.sub(
        r"<mark style='background-color:#fef08a;padding:0 2px;border-radius:2px;'>\1</mark>",
        escaped,
    )
    return highlighted.replace("\n", "<br/>")


def extract_best_snippet(text: str, terms: list[str], max_chars: int = 460) -> str:
    """Return the most term-dense window of `text` up to `max_chars`."""
    content = (text or "").strip()
    if len(content) <= max_chars or not terms:
        return content

    lowered = content.lower()
    first_pos = len(content)
    for term in terms:
        idx = lowered.find(term.lower())
        if 0 <= idx < first_pos:
            first_pos = idx

    if first_pos == len(content):
        return content[:max_chars].rstrip() + "..."

    start = max(0, first_pos - max_chars // 3)
    end = min(len(content), start + max_chars)
    if start > 0:
        # Snap forward to nearest whitespace so we don't slice mid-word
        ws = content.find(" ", start)
        if ws != -1 and ws < start + 30:
            start = ws + 1
    snippet = content[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(content):
        snippet = snippet + "..."
    return snippet


def render_pdf_page_png(
    doc_id: str,
    page_number: int,
    dpi: int = 140,
    raw_dir: Path = RAW_PDF_DIR,
) -> bytes | None:
    """Render a 1-based page from `raw_dir/{doc_id}.pdf` as PNG bytes."""
    safe_doc_id = Path(doc_id).name
    pdf_path = raw_dir / f"{safe_doc_id}.pdf"
    if not pdf_path.is_file():
        return None

    with pymupdf.open(pdf_path) as doc:
        if page_number < 1 or page_number > len(doc):
            return None
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")
