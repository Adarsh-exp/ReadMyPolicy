"""Pydantic data models shared across ingestion, Q&A, and policy comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClauseCategory = Literal[
    "coverage",
    "exclusions",
    "waiting_periods",
    "sub_limits",
    "co_pay",
    "conditions",
    "claim_process",
    "other",
]

ClauseImpact = Literal["PRO", "CON", "NEUTRAL"]
ClauseSeverity = Literal["low", "medium", "high"]


class Clause(BaseModel):
    """A single extracted policy clause with plain-language analysis."""

    clause_id: str = Field(default="", description="Unique ID, e.g. 'p3_c1'")
    policy_id: str = Field(default="", description="ID of the parent policy")
    verbatim_text: str = Field(..., min_length=1, description="Exact quote from the page")
    page: int = Field(..., ge=1, description="1-based PDF page number")
    section: str = Field(default="General", description="Heading or section name")
    category: ClauseCategory = Field(default="other", description="Clause category")
    plain_explanation: str = Field(..., min_length=1, description="Simple explanation")
    impact: ClauseImpact = Field(..., description="PRO, CON, or NEUTRAL for policyholder")
    severity: ClauseSeverity = Field(default="medium", description="low, medium, or high")
    why_it_matters: str = Field(..., min_length=1, description="Practical impact for user")
    verified: bool = Field(default=True, description="Whether verbatim_text matched source page")

    @field_validator("impact", mode="before")
    @classmethod
    def normalize_impact(cls, value: str) -> str:
        """Accept lowercase/whitespace variants like 'pro ' -> 'PRO'."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, value: str) -> str:
        """Accept uppercase/whitespace variants like 'HIGH' -> 'high'."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: str) -> str:
        """Normalize spaces/hyphens to underscores, falling back to 'other'."""
        if isinstance(value, str):
            cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
            allowed = {
                "coverage",
                "exclusions",
                "waiting_periods",
                "sub_limits",
                "co_pay",
                "conditions",
                "claim_process",
                "other",
            }
            return cleaned if cleaned in allowed else "other"
        return value


class PageClauses(BaseModel):
    """Wrapper returned by the LLM when extracting all clauses from one page."""

    clauses: list[Clause] = Field(default_factory=list)


class HealthPolicy(BaseModel):
    """Structured summary fields extracted from a health insurance policy."""

    policy_id: str = Field(..., min_length=1)
    policy_name: str = Field(default="Unknown Policy")
    insurer: str = Field(default="Unknown Insurer")
    sum_insured: float | None = Field(default=None, description="Base coverage amount")
    annual_premium: float | None = Field(default=None, description="Annual premium amount")
    co_pay_percent: float | None = Field(default=None, ge=0, le=100)
    room_rent_limit: str | None = Field(default=None, description="e.g. 'No limit' or '1% of SI'")
    initial_waiting_period_days: int | None = Field(default=None, ge=0)
    pre_existing_waiting_years: float | None = Field(default=None, ge=0)
    specific_disease_waiting_years: float | None = Field(default=None, ge=0)
    no_claim_bonus_percent: float | None = Field(default=None, ge=0)
    restoration_benefit: bool | None = Field(default=None)
    daycare_covered: bool | None = Field(default=None)
    maternity_covered: bool | None = Field(default=None)
    opd_covered: bool | None = Field(default=None)
    network_hospitals_count: int | None = Field(default=None, ge=0)
    key_exclusions: list[str] = Field(default_factory=list)
    citations: dict[str, int] = Field(
        default_factory=dict,
        description="Maps field name to the 1-based page number where it was found",
    )


class Citation(BaseModel):
    """A single verbatim quote and its source page number."""

    page: int = Field(..., ge=1)
    quote: str = Field(..., min_length=1)
    clause_id: str = Field(default="")
    verified: bool = Field(default=False)


class Answer(BaseModel):
    """Structured Q&A response with verified citations."""

    question: str = Field(..., min_length=1)
    policy_id: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    found: bool = Field(default=True, description="False when answer is not in policy")
