"""FastAPI backend exposing ingestion, clause inspection, Q&A, and comparison routes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.citation_verifier import verify_answer_citations
from src.clause_extractor import extract_all_clauses, save_clauses_json
from src.compare import compare_policies
from src.config import POLICIES_DIR
from src.coverage_checker import check_and_rerun_low_coverage
from src.pdf_loader import load_pdf_pages
from src.policy_fields import (
    extract_policy_fields,
    load_policy_json,
    save_policy_json,
)
from src.qa import answer_question
from src.schemas import Answer, Clause, HealthPolicy
from src.scoring import UserProfile, explain_recommendation, score_policies
from src.vector_store import index_clauses, load_clauses_json

app = FastAPI(
    title="Health Insurance Policy Analyzer API",
    version="1.0.0",
    description="Local-first RAG and deterministic policy comparison backend.",
)


class QARequest(BaseModel):
    """Request body for grounded policy Q&A."""

    policy_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=15)


class CompareRequest(BaseModel):
    """Request body for comparing and scoring two policies."""

    policy_a_id: str = Field(..., min_length=1)
    policy_b_id: str = Field(..., min_length=1)
    profile: UserProfile = Field(default_factory=UserProfile)
    explain: bool = True


def _sanitize_policy_id(raw_id: str) -> str:
    """Turn a filename or user label into a safe filesystem policy_id."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id).strip("_").lower()
    return cleaned or "policy"


def _policy_paths(policy_id: str) -> tuple[Path, Path, Path]:
    """Return (pdf_path, clauses_json_path, summary_json_path) for a policy_id."""
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    return (
        POLICIES_DIR / f"{policy_id}.pdf",
        POLICIES_DIR / f"{policy_id}_clauses.json",
        POLICIES_DIR / f"{policy_id}_summary.json",
    )


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple liveness check."""
    return {"status": "ok"}


@app.get("/policies")
def list_policies() -> list[dict[str, Any]]:
    """List all ingested policies stored in POLICIES_DIR."""
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    policies: list[dict[str, Any]] = []
    for summary_file in sorted(POLICIES_DIR.glob("*_summary.json")):
        policy = load_policy_json(summary_file)
        policies.append(
            {
                "policy_id": policy.policy_id,
                "policy_name": policy.policy_name,
                "insurer": policy.insurer,
                "sum_insured": policy.sum_insured,
            }
        )
    return policies


@app.post("/ingest")
async def ingest_policy(
    file: UploadFile = File(...),
    policy_id: str = Form(default=""),
    policy_name: str = Form(default=""),
) -> dict[str, Any]:
    """Run Pipeline A: load PDF, extract clauses, check coverage, index, and summarize."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    raw_name = Path(file.filename).stem
    pid = _sanitize_policy_id(policy_id or raw_name)
    display_name = policy_name.strip() or raw_name

    pdf_path, clauses_path, summary_path = _policy_paths(pid)
    pdf_bytes = await file.read()
    pdf_path.write_bytes(pdf_bytes)

    pages = load_pdf_pages(pdf_path)
    raw_clauses = extract_all_clauses(pages, policy_id=pid)
    final_clauses, coverage_report = check_and_rerun_low_coverage(
        pages=pages, clauses=raw_clauses, policy_id=pid
    )

    save_clauses_json(final_clauses, clauses_path)
    indexed_count = index_clauses(final_clauses, policy_id=pid)

    summary = extract_policy_fields(
        final_clauses, policy_id=pid, policy_name=display_name
    )
    save_policy_json(summary, summary_path)

    return {
        "policy_id": pid,
        "policy_name": summary.policy_name,
        "pages_count": len(pages),
        "clauses_count": len(final_clauses),
        "indexed_count": indexed_count,
        "coverage_report": coverage_report,
        "summary": summary.model_dump(),
    }


@app.get("/policies/{policy_id}/clauses", response_model=list[Clause])
def get_policy_clauses(
    policy_id: str,
    impact: str | None = None,
    category: str | None = None,
) -> list[Clause]:
    """Return extracted clauses for a policy, optionally filtered by impact or category."""
    _, clauses_path, _ = _policy_paths(policy_id)
    if not clauses_path.exists():
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found.")

    clauses = load_clauses_json(clauses_path)
    if impact:
        clauses = [c for c in clauses if c.impact == impact.upper()]
    if category:
        clauses = [c for c in clauses if c.category == category.lower()]
    return clauses


@app.get("/policies/{policy_id}/summary", response_model=HealthPolicy)
def get_policy_summary(policy_id: str) -> HealthPolicy:
    """Return structured HealthPolicy summary fields for a policy."""
    _, _, summary_path = _policy_paths(policy_id)
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found.")
    return load_policy_json(summary_path)


@app.post("/qa", response_model=Answer)
def ask_policy_question(req: QARequest) -> Answer:
    """Run Pipeline B: hybrid retrieval -> grounded Q&A -> citation verification."""
    pdf_path, _, _ = _policy_paths(req.policy_id)
    if not pdf_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Policy '{req.policy_id}' not found."
        )

    pages = load_pdf_pages(pdf_path)
    raw_answer = answer_question(
        question=req.question, policy_id=req.policy_id, top_k=req.top_k
    )
    return verify_answer_citations(raw_answer, pages)


@app.post("/compare")
def compare_two_policies(req: CompareRequest) -> dict[str, Any]:
    """Run Pipeline C: diff two policies, score in Python, and explain with citations."""
    _, _, summary_a_path = _policy_paths(req.policy_a_id)
    _, _, summary_b_path = _policy_paths(req.policy_b_id)

    if not summary_a_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Policy '{req.policy_a_id}' not found."
        )
    if not summary_b_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Policy '{req.policy_b_id}' not found."
        )

    pol_a = load_policy_json(summary_a_path)
    pol_b = load_policy_json(summary_b_path)

    comparison = compare_policies(pol_a, pol_b)
    score_result = score_policies(comparison, req.profile)

    if req.explain:
        score_result.explanation = explain_recommendation(
            comparison=comparison, score_result=score_result, profile=req.profile
        )

    return {
        "comparison": comparison.model_dump(),
        "score": score_result.model_dump(),
    }
