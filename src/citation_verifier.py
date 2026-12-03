"""Verify that every quoted citation in a Q&A Answer exists on the cited PDF page."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from src.pdf_loader import PageContent
from src.qa import NOT_MENTIONED
from src.schemas import Answer


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for reliable quote matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote_on_page(
    quote: str, page_text: str, threshold: float = 0.90
) -> bool:
    """Return True if quote appears verbatim (or >= threshold fuzzy) in page_text."""
    norm_quote = _normalize(quote)
    norm_page = _normalize(page_text)

    if not norm_quote or not norm_page:
        return False

    # Fast path: exact substring match after whitespace normalization
    if norm_quote in norm_page:
        return True

    # Fuzzy fallback for minor PDF line-break or punctuation differences
    q_words = norm_quote.split()
    p_words = norm_page.split()
    window = len(q_words)

    if len(p_words) <= window:
        return SequenceMatcher(None, norm_quote, norm_page).ratio() >= threshold

    for start in range(len(p_words) - window + 1):
        candidate = " ".join(p_words[start : start + window])
        if SequenceMatcher(None, norm_quote, candidate).ratio() >= threshold:
            return True

    return False


def verify_answer_citations(
    answer: Answer,
    pages: list[PageContent],
    threshold: float = 0.90,
) -> Answer:
    """Verify every citation in Answer against source pages; fallback if any fails."""
    if not answer.found:
        return answer

    if not answer.citations:
        return Answer(
            question=answer.question,
            policy_id=answer.policy_id,
            answer=NOT_MENTIONED,
            citations=[],
            found=False,
        )

    page_map = {p.page: p.combined_text for p in pages}

    for citation in answer.citations:
        source_text = page_map.get(citation.page, "")
        citation.verified = verify_quote_on_page(
            citation.quote, source_text, threshold=threshold
        )

    all_verified = all(c.verified for c in answer.citations)
    if not all_verified:
        return Answer(
            question=answer.question,
            policy_id=answer.policy_id,
            answer=NOT_MENTIONED,
            citations=[],
            found=False,
        )

    return answer
