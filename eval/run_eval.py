"""Evaluate Q&A and citation verification accuracy against hand-labeled questions."""

from __future__ import annotations

import json
from pathlib import Path

from src.citation_verifier import verify_answer_citations
from src.config import POLICIES_DIR
from src.pdf_loader import load_pdf_pages
from src.qa import answer_question

EVAL_FILE = Path(__file__).parent / "labeled_policies.json"


def run_evaluation(eval_path: Path = EVAL_FILE) -> dict[str, float]:
    """Run all labeled Q&A cases and print accuracy metrics."""
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    if not cases:
        print("No evaluation cases found.")
        return {"total": 0, "passed": 0, "accuracy": 0.0}

    passed = 0
    for idx, case in enumerate(cases, start=1):
        policy_id = case["policy_id"]
        pdf_path = POLICIES_DIR / f"{policy_id}.pdf"

        if not pdf_path.exists():
            print(f"[{idx}] SKIP (missing PDF: {pdf_path})")
            continue

        pages = load_pdf_pages(pdf_path)
        raw_ans = answer_question(question=case["question"], policy_id=policy_id)
        verified_ans = verify_answer_citations(raw_ans, pages)

        found_ok = verified_ans.found == case["expected_found"]
        answer_lower = verified_ans.answer.lower()
        keywords_ok = all(
            kw.lower() in answer_lower for kw in case.get("expected_keywords", [])
        )
        expected_page = case.get("expected_page")
        page_ok = (
            True
            if expected_page is None
            else any(
                c.page == expected_page and c.verified
                for c in verified_ans.citations
            )
        )

        case_passed = found_ok and keywords_ok and page_ok
        if case_passed:
            passed += 1

        status = "PASS" if case_passed else "FAIL"
        print(
            f"[{idx}] {status} | Q: {case['question']} | "
            f"found={verified_ans.found} | ans={verified_ans.answer[:80]}"
        )

    total = len(cases)
    accuracy = round((passed / total) * 100, 2) if total else 0.0
    print(f"\nEvaluation Summary: {passed}/{total} passed ({accuracy}%)")
    return {"total": float(total), "passed": float(passed), "accuracy": accuracy}


if __name__ == "__main__":
    run_evaluation()
