"""Offline unit tests for core pipeline modules (no live LLM required)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from api.main import app
from src.citation_verifier import verify_answer_citations
from src.compare import compare_policies
from src.coverage_checker import check_and_rerun_low_coverage, verify_clauses
from src.pdf_loader import PageContent, get_page_with_overlap, load_pdf_pages
from src.schemas import Answer, Citation, Clause, HealthPolicy
from src.scoring import UserProfile, score_policies


def test_clause_normalization() -> None:
    clause = Clause(
        verbatim_text="30 days waiting period.",
        page=1,
        category="Waiting Periods",
        plain_explanation="Wait 30 days.",
        impact="con ",
        severity="HIGH",
        why_it_matters="Delays claims.",
    )
    assert clause.impact == "CON"
    assert clause.severity == "high"
    assert clause.category == "waiting_periods"


def test_pdf_loader_and_overlap(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Page one text about waiting period.")
    p2 = doc.new_page()
    p2.insert_text((50, 50), "Page two text about exclusions.")
    doc.save(pdf_path)
    doc.close()

    pages = load_pdf_pages(pdf_path)
    assert len(pages) == 2
    assert "waiting period" in pages[0].combined_text
    overlapped = get_page_with_overlap(pages, 1, overlap_chars=15)
    assert "FOR CONTINUITY ONLY" in overlapped


def test_coverage_checker_flags_and_reruns(monkeypatch) -> None:
    import src.coverage_checker as cc

    pages = [
        PageContent(
            page=1,
            combined_text="Initial waiting period is 30 days. Co-pay is 10 percent.",
        )
    ]
    c_good = Clause(
        verbatim_text="Initial waiting period is 30 days.",
        page=1,
        plain_explanation="Wait 30 days.",
        impact="CON",
        severity="medium",
        why_it_matters="Delays claims.",
    )
    c_fake = Clause(
        verbatim_text="Free cosmetic surgery included.",
        page=1,
        plain_explanation="Fake.",
        impact="PRO",
        severity="low",
        why_it_matters="None.",
    )
    checked = verify_clauses([c_good, c_fake], pages)
    assert [c.verified for c in checked] == [True, False]

    c_second = Clause(
        verbatim_text="Co-pay is 10 percent.",
        page=1,
        plain_explanation="10% copay.",
        impact="CON",
        severity="medium",
        why_it_matters="Out of pocket.",
    )
    monkeypatch.setattr(cc, "extract_clauses_from_page", lambda **kw: [c_good, c_second])
    final_clauses, report = check_and_rerun_low_coverage(
        pages, [c_good], policy_id="p1", min_coverage=0.85
    )
    assert len(final_clauses) == 2
    assert report[1] >= 0.85


def test_citation_verifier() -> None:
    pages = [PageContent(page=4, combined_text="Initial waiting period is 30 days.")]
    good = Answer(
        question="Waiting?",
        policy_id="p1",
        answer="30 days.",
        citations=[Citation(page=4, quote="Initial waiting period is 30 days.")],
    )
    bad = Answer(
        question="Dental?",
        policy_id="p1",
        answer="Covered.",
        citations=[Citation(page=4, quote="Dental implants are free.")],
    )
    res_good = verify_answer_citations(good, pages)
    res_bad = verify_answer_citations(bad, pages)
    assert res_good.found is True
    assert res_good.citations[0].verified is True
    assert res_bad.found is False
    assert res_bad.answer == "Not mentioned in this policy"


def test_compare_and_deterministic_scoring() -> None:
    pol_a = HealthPolicy(
        policy_id="A",
        policy_name="Family Care",
        sum_insured=500000,
        annual_premium=8000,
        co_pay_percent=10,
        maternity_covered=True,
        pre_existing_waiting_years=4,
    )
    pol_b = HealthPolicy(
        policy_id="B",
        policy_name="Senior Shield",
        sum_insured=500000,
        annual_premium=12000,
        co_pay_percent=0,
        maternity_covered=False,
        pre_existing_waiting_years=1,
    )
    comp = compare_policies(pol_a, pol_b)
    mat_score = score_policies(comp, UserProfile(age=28, needs_maternity=True))
    sen_score = score_policies(
        comp, UserProfile(age=62, has_pre_existing_conditions=True)
    )
    assert mat_score.recommended == "A"
    assert sen_score.recommended == "B"


def test_api_health_and_404() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/policies/nonexistent_policy_xyz/summary").status_code == 404
