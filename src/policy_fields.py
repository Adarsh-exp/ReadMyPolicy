"""Extract structured HealthPolicy summary fields from extracted clauses."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import invoke_llm_json
from src.schemas import Clause, HealthPolicy

FIELDS_PROMPT_TEMPLATE = """You are a health insurance policy data extractor.
From the policy clauses below, extract any explicitly mentioned summary fields for policy_id "{policy_id}".

Return ONLY valid JSON matching this schema (use null if a field is not mentioned in these clauses):
{{
  "policy_id": "{policy_id}",
  "policy_name": "name of plan if mentioned, else 'Unknown Policy'",
  "insurer": "insurance company name if mentioned, else 'Unknown Insurer'",
  "sum_insured": number or null,
  "annual_premium": number or null,
  "co_pay_percent": number (0-100) or null,
  "room_rent_limit": "text like 'No limit' or '1% of SI'" or null,
  "initial_waiting_period_days": integer or null,
  "pre_existing_waiting_years": number or null,
  "specific_disease_waiting_years": number or null,
  "no_claim_bonus_percent": number or null,
  "restoration_benefit": true/false or null,
  "daycare_covered": true/false or null,
  "maternity_covered": true/false or null,
  "opd_covered": true/false or null,
  "network_hospitals_count": integer or null,
  "key_exclusions": ["short exclusion 1", "short exclusion 2"],
  "citations": {{"field_name": page_number}}
}}

Rules:
- Only fill a field if it is clearly stated in the clauses below; otherwise use null.
- For every non-null field, add its 1-based page number to "citations" (e.g. {{"co_pay_percent": 4}})."""


def _format_clause_batch(clauses: list[Clause]) -> str:
    """Format a small batch of clauses compactly for small-context LLMs."""
    lines = [
        f"[page={c.page} | category={c.category}] {c.verbatim_text}"
        for c in clauses
    ]
    return "\n".join(lines)


def _merge_policies(base: HealthPolicy, update: HealthPolicy) -> HealthPolicy:
    """Merge non-null fields from update into base without overwriting existing values."""
    skip_fields = {"policy_id", "key_exclusions", "citations"}

    for field_name in HealthPolicy.model_fields:
        if field_name in skip_fields:
            continue
        current_val = getattr(base, field_name)
        new_val = getattr(update, field_name)
        is_default_unknown = field_name in {"policy_name", "insurer"} and str(
            current_val
        ).startswith("Unknown")

        if (current_val is None or is_default_unknown) and new_val is not None:
            setattr(base, field_name, new_val)
            if field_name in update.citations:
                base.citations[field_name] = update.citations[field_name]

    # Merge key_exclusions without duplicates
    existing_excl = set(base.key_exclusions)
    for item in update.key_exclusions:
        if item and item not in existing_excl:
            base.key_exclusions.append(item)
            existing_excl.add(item)

    return base


def extract_policy_fields(
    clauses: list[Clause],
    policy_id: str,
    policy_name: str = "Unknown Policy",
    batch_size: int = 15,
    use_cache: bool = True,
) -> HealthPolicy:
    """Extract structured HealthPolicy fields by processing clauses in small batches."""
    merged = HealthPolicy(policy_id=policy_id, policy_name=policy_name)
    if not clauses:
        return merged

    prompt = FIELDS_PROMPT_TEMPLATE.format(policy_id=policy_id)

    for start in range(0, len(clauses), batch_size):
        batch = clauses[start : start + batch_size]
        batch_text = _format_clause_batch(batch)
        partial = invoke_llm_json(
            prompt=prompt,
            text=batch_text,
            schema=HealthPolicy,
            temperature=0.0,
            use_cache=use_cache,
        )
        assert isinstance(partial, HealthPolicy)
        partial.policy_id = policy_id
        merged = _merge_policies(merged, partial)

    if policy_name != "Unknown Policy":
        merged.policy_name = policy_name

    return merged


def save_policy_json(policy: HealthPolicy, output_path: str | Path) -> Path:
    """Persist a HealthPolicy summary to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(policy.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def load_policy_json(json_path: str | Path) -> HealthPolicy:
    """Load a saved HealthPolicy summary from JSON."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy summary JSON not found: {path}")
    return HealthPolicy.model_validate_json(path.read_text(encoding="utf-8"))
