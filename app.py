"""Streamlit UI for the Health Insurance Policy Analyzer & Comparer."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = os.getenv("API_PORT", "8000")
API_BASE = os.getenv("API_BASE_URL", f"http://{API_HOST}:{API_PORT}")

st.set_page_config(
    page_title="Health Insurance Policy Analyzer",
    page_icon="🏥",
    layout="wide",
)

IMPACT_BADGE = {
    "PRO": "🟢 PRO",
    "CON": "🔴 CON",
    "NEUTRAL": "⚪ NEUTRAL",
}


def fetch_policies() -> list[dict[str, Any]]:
    """Fetch all ingested policies from the FastAPI backend."""
    try:
        resp = requests.get(f"{API_BASE}/policies", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return []


def check_backend_health() -> bool:
    """Return True if the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=3)
        return resp.status_code == 200
    except requests.RequestException:
        return False


st.title("🏥 Health Insurance Policy Analyzer")
st.caption("Local-first policy clause extraction, grounded Q&A, and deterministic comparison.")

if not check_backend_health():
    st.warning(
        f"FastAPI backend is not reachable at `{API_BASE}`. "
        "Start it in another terminal with: `uvicorn api.main:app --reload`"
    )

policies = fetch_policies()
policy_options = {f"{p['policy_name']} ({p['policy_id']})": p["policy_id"] for p in policies}

tab_ingest, tab_qa, tab_compare = st.tabs(
    ["1. Upload & Clauses", "2. Policy Q&A", "3. Compare & Score"]
)

# -----------------------------------------------------------------------------
# Tab 1: Upload & Clauses
# -----------------------------------------------------------------------------
with tab_ingest:
    st.subheader("Upload a Health Insurance Policy PDF")
    col1, col2 = st.columns(2)
    with col1:
        uploaded_file = st.file_uploader("Choose a policy PDF", type=["pdf"])
    with col2:
        custom_name = st.text_input("Policy Display Name (optional)", placeholder="e.g. Care Supreme")
        custom_id = st.text_input("Policy ID (optional)", placeholder="e.g. care_supreme")

    if st.button("Analyze Policy", type="primary", disabled=uploaded_file is None):
        if uploaded_file is not None:
            with st.spinner("Extracting clauses page by page and indexing into Chroma..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                data = {"policy_id": custom_id, "policy_name": custom_name}
                try:
                    resp = requests.post(f"{API_BASE}/ingest", files=files, data=data, timeout=600)
                    resp.raise_for_status()
                    result = resp.json()
                    st.success(
                        f"Ingested **{result['policy_name']}** (`{result['policy_id']}`): "
                        f"{result['pages_count']} pages, {result['clauses_count']} clauses."
                    )
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Inspect Extracted Clauses")
    if not policy_options:
        st.info("No policies ingested yet. Upload a PDF above to get started.")
    else:
        selected_label = st.selectbox("Select Policy", list(policy_options.keys()), key="clause_pol")
        selected_id = policy_options[selected_label]

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            impact_filter = st.selectbox("Filter by Impact", ["ALL", "PRO", "CON", "NEUTRAL"])
        with f_col2:
            category_filter = st.selectbox(
                "Filter by Category",
                [
                    "ALL",
                    "coverage",
                    "exclusions",
                    "waiting_periods",
                    "sub_limits",
                    "co_pay",
                    "conditions",
                    "claim_process",
                    "other",
                ],
            )

        params: dict[str, str] = {}
        if impact_filter != "ALL":
            params["impact"] = impact_filter
        if category_filter != "ALL":
            params["category"] = category_filter

        try:
            clauses_resp = requests.get(
                f"{API_BASE}/policies/{selected_id}/clauses", params=params, timeout=15
            )
            clauses_resp.raise_for_status()
            clauses = clauses_resp.json()
            st.write(f"Showing **{len(clauses)}** clauses")

            for c in clauses:
                badge = IMPACT_BADGE.get(c["impact"], c["impact"])
                header = f"{badge} | Page {c['page']} | {c['category']} — {c['section']}"
                with st.expander(header):
                    st.markdown(f"**Plain Explanation:** {c['plain_explanation']}")
                    st.markdown(f"**Why It Matters:** {c['why_it_matters']}")
                    st.markdown(f"**Severity:** `{c['severity']}` | **Verified on Page:** `{c['verified']}`")
                    st.code(c["verbatim_text"], language=None)
        except requests.RequestException as exc:
            st.error(f"Failed to load clauses: {exc}")

# -----------------------------------------------------------------------------
# Tab 2: Policy Q&A
# -----------------------------------------------------------------------------
with tab_qa:
    st.subheader("Ask Questions (Strictly Grounded with Page Citations)")
    if not policy_options:
        st.info("Ingest at least one policy first.")
    else:
        qa_label = st.selectbox("Select Policy", list(policy_options.keys()), key="qa_pol")
        qa_policy_id = policy_options[qa_label]
        question = st.text_input(
            "Your Question",
            placeholder="e.g. What is the waiting period for pre-existing diseases?",
        )

        if st.button("Ask", type="primary", disabled=not question.strip()):
            with st.spinner("Searching policy and verifying citations..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/qa",
                        json={"policy_id": qa_policy_id, "question": question, "top_k": 5},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    ans = resp.json()
                    if ans["found"]:
                        st.success(ans["answer"])
                        st.markdown("**Verified Citations:**")
                        for cit in ans["citations"]:
                            status = "✅ Verified" if cit["verified"] else "❌ Unverified"
                            st.markdown(f"- **Page {cit['page']}** ({status}): *\"{cit['quote']}\"*")
                    else:
                        st.warning(ans["answer"])
                except requests.RequestException as exc:
                    st.error(f"Q&A request failed: {exc}")

# -----------------------------------------------------------------------------
# Tab 3: Compare & Score
# -----------------------------------------------------------------------------
with tab_compare:
    st.subheader("Compare Two Policies for Your Profile")
    if len(policy_options) < 2:
        st.info("Ingest at least two policies to compare them side by side.")
    else:
        labels = list(policy_options.keys())
        c1, c2 = st.columns(2)
        with c1:
            pol_a_label = st.selectbox("Policy A", labels, index=0, key="cmp_a")
        with c2:
            pol_b_label = st.selectbox("Policy B", labels, index=1, key="cmp_b")

        st.markdown("**Your Profile**")
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.number_input("Age", min_value=1, max_value=120, value=32)
            family_size = st.number_input("Family Size", min_value=1, max_value=10, value=2)
        with p2:
            has_ped = st.checkbox("Has pre-existing conditions")
            budget_sensitive = st.checkbox("Budget sensitive")
        with p3:
            needs_maternity = st.checkbox("Needs maternity cover")
            needs_opd = st.checkbox("Needs OPD cover")

        if st.button("Compare & Score", type="primary"):
            pol_a_id = policy_options[pol_a_label]
            pol_b_id = policy_options[pol_b_label]
            if pol_a_id == pol_b_id:
                st.warning("Please select two different policies.")
            else:
                payload = {
                    "policy_a_id": pol_a_id,
                    "policy_b_id": pol_b_id,
                    "profile": {
                        "age": age,
                        "family_size": family_size,
                        "has_pre_existing_conditions": has_ped,
                        "needs_maternity": needs_maternity,
                        "needs_opd": needs_opd,
                        "budget_sensitive": budget_sensitive,
                    },
                    "explain": True,
                }
                with st.spinner("Scoring in Python and generating cited explanation..."):
                    try:
                        resp = requests.post(f"{API_BASE}/compare", json=payload, timeout=120)
                        resp.raise_for_status()
                        data = resp.json()
                        score = data["score"]
                        comp = data["comparison"]

                        m1, m2, m3 = st.columns(3)
                        m1.metric(comp["policy_a_name"], f"{score['policy_a_score']} pts")
                        m2.metric(comp["policy_b_name"], f"{score['policy_b_score']} pts")
                        m3.metric("Recommended", score["recommended_name"])

                        if score.get("explanation"):
                            st.info(score["explanation"])

                        st.markdown("**Field-by-Field Breakdown**")
                        st.dataframe(score["breakdown"], use_container_width=True)
                    except requests.RequestException as exc:
                        st.error(f"Comparison failed: {exc}")
