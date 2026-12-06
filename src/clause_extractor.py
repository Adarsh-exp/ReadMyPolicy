"""Extract structured clauses from a health insurance PDF one page at a time."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import invoke_llm_json
from src.pdf_loader import PageContent, get_page_with_overlap
from src.schemas import Clause, PageClauses

EXTRACTION_PROMPT_TEMPLATE = """You are a health insurance policy analyzer.
Extract EVERY distinct clause from PAGE {page_num} below.
Do NOT extract clauses from the "[CONTEXT FROM END OF PAGE ...]" block; use it only to understand sentences split across pages.

Return ONLY valid JSON matching this exact structure:
{{
  "clauses": [
    {{
      "verbatim_text": "exact word-for-word quote from page {page_num}",
      "page": {page_num},
      "section": "section or heading name",
      "category": "coverage | exclusions | waiting_periods | sub_limits | co_pay | conditions | claim_process | other",
      "plain_explanation": "1-2 simple sentences explaining what this means",
      "impact": "PRO | CON | NEUTRAL",
      "severity": "low | medium | high",
      "why_it_matters": "1 sentence on practical impact for the policyholder"
    }}
  ]
}}

Rules:
- Copy verbatim_text word-for-word from the page. Never paraphrase it.
- Label impact as PRO (helps policyholder), CON (restricts/costs policyholder), or NEUTRAL (standard definition/procedure).
- If the page has no policy clauses (e.g. cover page or blank page), return {{"clauses": []}}."""


def extract_clauses_from_page(
    page_content: PageContent,
    policy_id: str,
    page_input_text: str | None = None,
    use_cache: bool = True,
) -> list[Clause]:
    """Extract and validate all clauses from a single PageContent object."""
    text_to_send = (
        page_input_text if page_input_text is not None else page_content.combined_text
    )
    if not text_to_send.strip():
        return []

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(page_num=page_content.page)
    result = invoke_llm_json(
        prompt=prompt,
        text=text_to_send,
        schema=PageClauses,
        temperature=0.0,
        use_cache=use_cache,
    )
    assert isinstance(result, PageClauses)

    clauses: list[Clause] = []
    for idx, clause in enumerate(result.clauses, start=1):
        # Enforce exact page number, policy_id, and deterministic clause_id
        clause.page = page_content.page
        clause.policy_id = policy_id
        clause.clause_id = f"{policy_id}_p{page_content.page}_c{idx}"
        clauses.append(clause)

    return clauses


def extract_all_clauses(
    pages: list[PageContent],
    policy_id: str,
    overlap_chars: int = 300,
    use_cache: bool = True,
) -> list[Clause]:
    """Process every PDF page sequentially with boundary overlap."""
    all_clauses: list[Clause] = []
    errors: list[str] = []

    for idx, page_content in enumerate(pages):
        page_input = get_page_with_overlap(pages, idx, overlap_chars=overlap_chars)
        try:
            page_clauses = extract_clauses_from_page(
                page_content=page_content,
                policy_id=policy_id,
                page_input_text=page_input,
                use_cache=use_cache,
            )
            all_clauses.extend(page_clauses)
        except Exception as exc:
            msg = str(exc)
            # Fail fast on configuration/auth/model errors instead of skipping every page
            if any(code in msg for code in ("401", "403", "404", "model_not_found", "API_KEY")):
                raise
            print(f"[WARN] Skipping page {page_content.page} after error: {exc}")
            errors.append(f"p{page_content.page}: {exc}")

    if not all_clauses and errors:
        raise RuntimeError(
            f"Clause extraction failed on all attempted pages. First error: {errors[0]}"
        )
    return all_clauses


def save_clauses_json(clauses: list[Clause], output_path: str | Path) -> Path:
    """Save extracted clauses to a JSON file on disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [clause.model_dump() for clause in clauses]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
