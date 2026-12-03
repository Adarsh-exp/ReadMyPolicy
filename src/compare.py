"""Deterministic field-by-field comparison of two HealthPolicy summaries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas import HealthPolicy

Winner = Literal["A", "B", "TIE", "UNKNOWN"]
Direction = Literal["higher", "lower", "neutral"]

# (field_name, human_label, direction_where_better)
COMPARABLE_FIELDS: list[tuple[str, str, Direction]] = [
    ("sum_insured", "Sum Insured", "higher"),
    ("annual_premium", "Annual Premium", "lower"),
    ("co_pay_percent", "Co-pay (%)", "lower"),
    ("room_rent_limit", "Room Rent Limit", "neutral"),
    ("initial_waiting_period_days", "Initial Waiting Period (days)", "lower"),
    ("pre_existing_waiting_years", "Pre-existing Waiting (years)", "lower"),
    ("specific_disease_waiting_years", "Specific Disease Waiting (years)", "lower"),
    ("no_claim_bonus_percent", "No-Claim Bonus (%)", "higher"),
    ("restoration_benefit", "Restoration Benefit", "higher"),
    ("daycare_covered", "Daycare Procedures Covered", "higher"),
    ("maternity_covered", "Maternity Covered", "higher"),
    ("opd_covered", "OPD Covered", "higher"),
    ("network_hospitals_count", "Network Hospitals", "higher"),
]


class FieldDiff(BaseModel):
    """Comparison result for a single policy attribute."""

    field: str
    label: str
    policy_a_value: Any = None
    policy_b_value: Any = None
    policy_a_page: int | None = None
    policy_b_page: int | None = None
    better: Winner = "UNKNOWN"


class PolicyComparison(BaseModel):
    """Full structured diff between two HealthPolicy objects."""

    policy_a_id: str
    policy_b_id: str
    policy_a_name: str
    policy_b_name: str
    diffs: list[FieldDiff] = Field(default_factory=list)
    only_in_a_exclusions: list[str] = Field(default_factory=list)
    only_in_b_exclusions: list[str] = Field(default_factory=list)
    shared_exclusions: list[str] = Field(default_factory=list)


def _determine_winner(val_a: Any, val_b: Any, direction: Direction) -> Winner:
    """Compare two values deterministically based on whether higher or lower is better."""
    if val_a is None or val_b is None or direction == "neutral":
        return "UNKNOWN"

    # Booleans: True (1) > False (0)
    if isinstance(val_a, bool) and isinstance(val_b, bool):
        num_a, num_b = int(val_a), int(val_b)
    elif isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
        num_a, num_b = float(val_a), float(val_b)
    else:
        return "UNKNOWN"

    if num_a == num_b:
        return "TIE"
    if direction == "higher":
        return "A" if num_a > num_b else "B"
    return "A" if num_a < num_b else "B"


def compare_policies(
    policy_a: HealthPolicy, policy_b: HealthPolicy
) -> PolicyComparison:
    """Diff two HealthPolicy objects field by field with page citations."""
    diffs: list[FieldDiff] = []

    for field_name, label, direction in COMPARABLE_FIELDS:
        val_a = getattr(policy_a, field_name)
        val_b = getattr(policy_b, field_name)
        diffs.append(
            FieldDiff(
                field=field_name,
                label=label,
                policy_a_value=val_a,
                policy_b_value=val_b,
                policy_a_page=policy_a.citations.get(field_name),
                policy_b_page=policy_b.citations.get(field_name),
                better=_determine_winner(val_a, val_b, direction),
            )
        )

    excl_a = {e.strip().lower(): e.strip() for e in policy_a.key_exclusions if e.strip()}
    excl_b = {e.strip().lower(): e.strip() for e in policy_b.key_exclusions if e.strip()}

    shared_keys = sorted(set(excl_a) & set(excl_b))
    only_a_keys = sorted(set(excl_a) - set(excl_b))
    only_b_keys = sorted(set(excl_b) - set(excl_a))

    return PolicyComparison(
        policy_a_id=policy_a.policy_id,
        policy_b_id=policy_b.policy_id,
        policy_a_name=policy_a.policy_name,
        policy_b_name=policy_b.policy_name,
        diffs=diffs,
        only_in_a_exclusions=[excl_a[k] for k in only_a_keys],
        only_in_b_exclusions=[excl_b[k] for k in only_b_keys],
        shared_exclusions=[excl_a[k] for k in shared_keys],
    )
