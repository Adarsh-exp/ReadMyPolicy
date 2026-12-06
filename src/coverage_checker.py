"""Verify extracted clauses against source pages and re-run low-coverage pages."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from src.clause_extractor import extract_clauses_from_page
from src.pdf_loader import PageContent, get_page_with_overlap
from src.schemas import Clause


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for reliable text matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_clause_in_page(
    clause: Clause, page_text: str, threshold: float = 0.85
) -> bool:
    """Check whether clause.verbatim_text appears in page_text (exact or fuzzy)."""
    norm_quote = _normalize(clause.verbatim_text)
    norm_page = _normalize(page_text)

    if not norm_quote or not norm_page:
        return False

    # Fast path: exact substring match after whitespace normalization
    if norm_quote in norm_page:
        return True

    # Fuzzy path: slide a word window across the page text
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


def verify_clauses(
    clauses: list[Clause],
    pages: list[PageContent],
    threshold: float = 0.85,
    drop_unverified: bool = False,
) -> list[Clause]:
    """Flag (or optionally drop) clauses whose verbatim_text is not on their cited page."""
    page_map = {p.page: p.combined_text for p in pages}
    result: list[Clause] = []

    for clause in clauses:
        source_text = page_map.get(clause.page, "")
        clause.verified = verify_clause_in_page(clause, source_text, threshold=threshold)
        if drop_unverified and not clause.verified:
            continue
        result.append(clause)

    return result


def compute_page_coverage(
    page_content: PageContent, page_clauses: list[Clause]
) -> float:
    """Return ratio of extracted verbatim_text characters to total page characters."""
    page_len = len(_normalize(page_content.combined_text))
    if page_len == 0:
        return 1.0

    extracted_len = sum(
        len(_normalize(c.verbatim_text)) for c in page_clauses if c.verified
    )
    return min(1.0, extracted_len / page_len)


def check_and_rerun_low_coverage(
    pages: list[PageContent],
    clauses: list[Clause],
    policy_id: str,
    min_coverage: float = 0.85,
    overlap_chars: int = 300,
    drop_unverified: bool = False,
) -> tuple[list[Clause], dict[int, float]]:
    """Verify clauses, flag pages below min_coverage, and re-extract those pages."""
    verified_clauses = verify_clauses(
        clauses, pages, drop_unverified=drop_unverified
    )

    by_page: dict[int, list[Clause]] = {p.page: [] for p in pages}
    for clause in verified_clauses:
        if clause.page in by_page:
            by_page[clause.page].append(clause)

    coverage_report: dict[int, float] = {}
    final_clauses: list[Clause] = []

    for idx, page_content in enumerate(pages):
        page_num = page_content.page
        current_clauses = by_page[page_num]
        coverage = compute_page_coverage(page_content, current_clauses)

        if coverage < min_coverage and page_content.combined_text.strip():
            # Re-run extraction bypassing disk cache so we get a fresh attempt
            page_input = get_page_with_overlap(
                pages, idx, overlap_chars=overlap_chars
            )
            try:
                rerun_raw = extract_clauses_from_page(
                    page_content=page_content,
                    policy_id=policy_id,
                    page_input_text=page_input,
                    use_cache=False,
                )
                rerun_verified = verify_clauses(
                    rerun_raw, [page_content], drop_unverified=drop_unverified
                )
                rerun_coverage = compute_page_coverage(page_content, rerun_verified)

                if rerun_coverage > coverage:
                    current_clauses = rerun_verified
                    coverage = rerun_coverage
            except Exception as exc:
                print(
                    f"[WARN] Re-run failed on page {page_num}, keeping initial clauses: {exc}"
                )

        coverage_report[page_num] = round(coverage, 4)
        final_clauses.extend(current_clauses)

    return final_clauses, coverage_report
