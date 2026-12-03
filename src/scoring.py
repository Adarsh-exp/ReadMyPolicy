"""Weighted policy scoring in plain Python + LLM explanation with citations."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.compare import PolicyComparison
from src.config import invoke_llm_with_retry

EXPLAIN_PROMPT = """You are an insurance advisor explaining a pre-computed policy comparison.
The winner and scores below were already calculated mathematically—do NOT change or question them.

Write a clear, concise 4-6 sentence explanation for the user explaining:
1. Which policy is recommended and why it fits their profile.
2. The top 3 deciding factors with exact values and page citations like [Policy A p.3] or [Policy B p.5].
3. Any notable trade-off or exclusion to watch out for.

Use ONLY the facts provided below."""


class UserProfile(BaseModel):
    """User preferences and risk profile used to weight policy features."""

    age: int = Field(default=30, ge=1, le=120)
    has_pre_existing_conditions: bool = False
    needs_maternity: bool = False
    needs_opd: bool = False
    budget_sensitive: bool = False
    family_size: int = Field(default=1, ge=1)


class ScoreResult(BaseModel):
    """Deterministic weighted score breakdown and optional LLM explanation."""

    policy_a_score: float
    policy_b_score: float
    recommended: Literal["A", "B", "TIE"]
    recommended_name: str
    weights_used: dict[str, float] = Field(default_factory=dict)
    breakdown: list[dict[str, Any]] = Field(default_factory=list)
    explanation: str = ""


def compute_weights(profile: UserProfile) -> dict[str, float]:
    """Build deterministic feature weights tailored to the user's profile."""
    weights: dict[str, float] = {
        "sum_insured": 2.0,
        "annual_premium": 1.5,
        "co_pay_percent": 2.0,
        "initial_waiting_period_days": 1.0,
        "pre_existing_waiting_years": 1.5,
        "specific_disease_waiting_years": 1.0,
        "no_claim_bonus_percent": 1.0,
        "restoration_benefit": 1.2,
        "daycare_covered": 1.0,
        "maternity_covered": 0.5,
        "opd_covered": 0.5,
        "network_hospitals_count": 1.0,
    }

    if profile.age >= 50:
        weights["co_pay_percent"] += 2.0
        weights["pre_existing_waiting_years"] += 1.5
        weights["network_hospitals_count"] += 1.0

    if profile.has_pre_existing_conditions:
        weights["pre_existing_waiting_years"] += 2.5
        weights["specific_disease_waiting_years"] += 1.0

    if profile.needs_maternity:
        weights["maternity_covered"] += 3.0

    if profile.needs_opd:
        weights["opd_covered"] += 2.5

    if profile.budget_sensitive:
        weights["annual_premium"] += 2.0
        weights["co_pay_percent"] += 1.0

    if profile.family_size >= 2:
        weights["sum_insured"] += 1.5
        weights["restoration_benefit"] += 1.5

    return weights


def score_policies(
    comparison: PolicyComparison, profile: UserProfile
) -> ScoreResult:
    """Score two compared policies in pure Python using profile weights."""
    weights = compute_weights(profile)
    score_a = 0.0
    score_b = 0.0
    breakdown: list[dict[str, Any]] = []

    for diff in comparison.diffs:
        weight = weights.get(diff.field, 0.0)
        if weight == 0.0:
            continue

        pts_a, pts_b = 0.0, 0.0
        if diff.better == "A":
            pts_a = weight
        elif diff.better == "B":
            pts_b = weight
        elif diff.better == "TIE":
            pts_a = weight * 0.5
            pts_b = weight * 0.5

        score_a += pts_a
        score_b += pts_b
        breakdown.append(
            {
                "field": diff.field,
                "label": diff.label,
                "better": diff.better,
                "weight": weight,
                "points_a": pts_a,
                "points_b": pts_b,
                "policy_a_value": diff.policy_a_value,
                "policy_b_value": diff.policy_b_value,
                "policy_a_page": diff.policy_a_page,
                "policy_b_page": diff.policy_b_page,
            }
        )

    score_a = round(score_a, 2)
    score_b = round(score_b, 2)

    if score_a > score_b:
        recommended: Literal["A", "B", "TIE"] = "A"
        rec_name = comparison.policy_a_name
    elif score_b > score_a:
        recommended = "B"
        rec_name = comparison.policy_b_name
    else:
        recommended = "TIE"
        rec_name = f"{comparison.policy_a_name} / {comparison.policy_b_name}"

    return ScoreResult(
        policy_a_score=score_a,
        policy_b_score=score_b,
        recommended=recommended,
        recommended_name=rec_name,
        weights_used=weights,
        breakdown=breakdown,
    )


def explain_recommendation(
    comparison: PolicyComparison,
    score_result: ScoreResult,
    profile: UserProfile,
    use_cache: bool = True,
) -> str:
    """Use the LLM ONLY to explain the deterministic score result with citations."""
    payload = {
        "user_profile": profile.model_dump(),
        "policy_a_name": comparison.policy_a_name,
        "policy_b_name": comparison.policy_b_name,
        "policy_a_score": score_result.policy_a_score,
        "policy_b_score": score_result.policy_b_score,
        "recommended": score_result.recommended_name,
        "breakdown": score_result.breakdown,
        "only_in_a_exclusions": comparison.only_in_a_exclusions,
        "only_in_b_exclusions": comparison.only_in_b_exclusions,
    }
    facts_json = json.dumps(payload, indent=2)
    return invoke_llm_with_retry(
        prompt=EXPLAIN_PROMPT,
        text=facts_json,
        temperature=0.0,
        use_cache=use_cache,
    )
