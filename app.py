"""Aesthetic Streamlit UI for ReadMyPolicy — Health Insurance Policy Analyzer."""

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
    page_title="ReadMyPolicy — Insurance Policy Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom CSS for a clean, modern insurtech look
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
/* Subtle page spacing & typography */
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0f766e 100%);
    color: #f8fafc;
    padding: 2rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
}
.hero-sub {
    font-size: 1.02rem;
    color: #cbd5e1;
    margin: 0 0 1rem 0;
    line-height: 1.5;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}
.pill {
    display: inline-block;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.14);
    color: #f1f5f9;
    border: 1px solid rgba(255, 255, 255, 0.2);
}
.pill-ok {
    background: rgba(34, 197, 94, 0.22);
    border-color: rgba(74, 222, 128, 0.45);
    color: #bbf7d0;
}
.pill-warn {
    background: rgba(245, 158, 11, 0.22);
    border-color: rgba(251, 191, 36, 0.45);
    color: #fde68a;
}

/* Metric / Feature cards */
.stat-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.stat-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 0.2rem;
}
.stat-value {
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f172a;
}

/* Clause cards */
.clause-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left-width: 5px;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.clause-pro { border-left-color: #16a34a; }
.clause-con { border-left-color: #dc2626; }
.clause-neutral { border-left-color: #64748b; }

.clause-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.5rem;
    font-size: 0.8rem;
}
.badge {
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.75rem;
}
.badge-pro { background: #dcfce7; color: #166534; }
.badge-con { background: #fee2e2; color: #991b1b; }
.badge-neutral { background: #f1f5f9; color: #334155; }
.badge-tag { background: #eff6ff; color: #1d4ed8; font-weight: 600; }
.badge-page { background: #f8fafc; color: #475569; border: 1px solid #e2e8f0; }

.clause-title {
    font-weight: 700;
    color: #0f172a;
    font-size: 0.98rem;
    margin-bottom: 0.35rem;
}
.clause-body {
    color: #334155;
    font-size: 0.93rem;
    line-height: 1.5;
    margin-bottom: 0.35rem;
}
.clause-why {
    color: #475569;
    font-size: 0.87rem;
    background: #f8fafc;
    padding: 0.45rem 0.7rem;
    border-radius: 6px;
}

/* Citation quote box */
.quote-box {
    background: #f8fafc;
    border-left: 3px solid #0f766e;
    padding: 0.75rem 1rem;
    border-radius: 0 8px 8px 0;
    margin-bottom: 0.55rem;
    color: #1e293b;
    font-size: 0.92rem;
}

/* Winner banner */
.winner-banner {
    background: linear-gradient(90deg, #ecfdf5 0%, #f0fdfa 100%);
    border: 1px solid #99f6e4;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin: 0.75rem 0 1rem 0;
    color: #0f172a;
}
</style>
""",
    unsafe_allow_html=True,
)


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


backend_ok = check_backend_health()
policies = fetch_policies() if backend_ok else []
policy_options = {
    f"{p['policy_name']} ({p['policy_id']})": p["policy_id"] for p in policies
}

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ ReadMyPolicy")
    st.caption("Local-first health insurance analyzer")
    st.divider()
    st.markdown("**How it works**")
    st.markdown(
        "1. **Upload** a policy PDF to extract every clause.\n"
        "2. **Inspect** PRO / CON / NEUTRAL terms.\n"
        "3. **Ask** questions with verified page quotes.\n"
        "4. **Compare** two plans tailored to your profile."
    )
    st.divider()
    st.markdown(f"**Ingested Policies:** `{len(policies)}`")
    for pol in policies:
        st.markdown(f"- **{pol['policy_name']}** (`{pol['policy_id']}`)")
    if not backend_ok:
        st.error("Backend offline")
        st.code(r".\.venv\Scripts\python.exe -m uvicorn api.main:app --reload", language="powershell")

# -----------------------------------------------------------------------------
# Hero Header + Overview Stats
# -----------------------------------------------------------------------------
status_pill = (
    '<span class="pill pill-ok">● API Connected</span>'
    if backend_ok
    else '<span class="pill pill-warn">● API Offline — Start Uvicorn</span>'
)

st.markdown(
    f"""
<div class="hero-card">
  <div class="hero-title">🛡️ ReadMyPolicy</div>
  <p class="hero-sub">
    Understand every hidden clause in your health insurance PDF — plain-English breakdowns,
    verified page-cited Q&amp;A, and transparent side-by-side scoring.
  </p>
  <div class="pill-row">
    {status_pill}
    <span class="pill">🔒 100% Local Embeddings</span>
    <span class="pill">📄 Page-Verified Quotes</span>
    <span class="pill">⚖️ Deterministic Python Scoring</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">Policies Ready</div>'
        f'<div class="stat-value">{len(policies)}</div></div>',
        unsafe_allow_html=True,
    )
with s2:
    st.markdown(
        '<div class="stat-card"><div class="stat-label">Search Engine</div>'
        '<div class="stat-value">Hybrid (Vector + BM25)</div></div>',
        unsafe_allow_html=True,
    )
with s3:
    st.markdown(
        '<div class="stat-card"><div class="stat-label">Hallucination Guard</div>'
        '<div class="stat-value">Strict Quote Check</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

if not backend_ok:
    st.warning(
        f"FastAPI backend is not reachable at `{API_BASE}`. "
        "Start it in another terminal with: "
        r"`.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload`"
    )

tab_ingest, tab_qa, tab_compare = st.tabs(
    ["📄 Upload & Clauses", "💬 Policy Q&A", "⚖️ Compare & Score"]
)

# -----------------------------------------------------------------------------
# Tab 1: Upload & Clauses
# -----------------------------------------------------------------------------
with tab_ingest:
    with st.container(border=True):
        st.subheader("Upload a Health Insurance Policy PDF")
        col1, col2 = st.columns([1.2, 1])
        with col1:
            uploaded_file = st.file_uploader("Choose a policy PDF", type=["pdf"])
        with col2:
            custom_name = st.text_input(
                "Policy Display Name (optional)", placeholder="e.g. Niva Bupa ReAssure"
            )
            custom_id = st.text_input(
                "Policy ID (optional)", placeholder="e.g. reassure_v2"
            )

        if st.button(
            "Analyze Policy",
            type="primary",
            disabled=uploaded_file is None or not backend_ok,
        ):
            if uploaded_file is not None:
                with st.spinner(
                    "Extracting clauses page by page, checking coverage, and indexing..."
                ):
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    }
                    data = {"policy_id": custom_id, "policy_name": custom_name}
                    try:
                        resp = requests.post(
                            f"{API_BASE}/ingest", files=files, data=data, timeout=3600
                        )
                        resp.raise_for_status()
                        result = resp.json()
                        st.success(
                            f"Ingested **{result['policy_name']}** (`{result['policy_id']}`): "
                            f"{result['pages_count']} pages, {result['clauses_count']} clauses."
                        )
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Ingestion failed: {exc}")

    st.write("")
    st.subheader("Inspect Extracted Clauses")
    if not policy_options:
        st.info("No policies ingested yet. Upload a PDF above to explore its clauses.")
    else:
        sel_col, imp_col, cat_col = st.columns([1.4, 0.8, 1])
        with sel_col:
            selected_label = st.selectbox(
                "Select Policy", list(policy_options.keys()), key="clause_pol"
            )
            selected_id = policy_options[selected_label]
        with imp_col:
            impact_filter = st.selectbox(
                "Impact", ["ALL", "PRO", "CON", "NEUTRAL"]
            )
        with cat_col:
            category_filter = st.selectbox(
                "Category",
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
                f"{API_BASE}/policies/{selected_id}/clauses",
                params=params,
                timeout=15,
            )
            clauses_resp.raise_for_status()
            clauses = clauses_resp.json()

            pro_count = sum(1 for c in clauses if c["impact"] == "PRO")
            con_count = sum(1 for c in clauses if c["impact"] == "CON")
            neu_count = sum(1 for c in clauses if c["impact"] == "NEUTRAL")
            ver_count = sum(1 for c in clauses if c.get("verified"))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Showing", len(clauses))
            m2.metric("🟢 PRO", pro_count)
            m3.metric("🔴 CON", con_count)
            m4.metric("✅ Verified", f"{ver_count}/{len(clauses)}" if clauses else "0")

            for c in clauses:
                impact = c["impact"]
                card_cls = {
                    "PRO": "clause-pro",
                    "CON": "clause-con",
                    "NEUTRAL": "clause-neutral",
                }.get(impact, "clause-neutral")
                badge_cls = {
                    "PRO": "badge-pro",
                    "CON": "badge-con",
                    "NEUTRAL": "badge-neutral",
                }.get(impact, "badge-neutral")
                verified_text = "Verified" if c.get("verified") else "Unverified"

                st.markdown(
                    f"""
<div class="clause-card {card_cls}">
  <div class="clause-meta">
    <span class="badge {badge_cls}">{impact}</span>
    <span class="badge badge-tag">{c['category']}</span>
    <span class="badge badge-page">Page {c['page']}</span>
    <span class="badge badge-page">Severity: {c['severity']}</span>
    <span class="badge badge-page">{verified_text}</span>
  </div>
  <div class="clause-title">{c['section']}</div>
  <div class="clause-body">{c['plain_explanation']}</div>
  <div class="clause-why"><strong>Why it matters:</strong> {c['why_it_matters']}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
                with st.expander("View exact policy wording"):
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
        qa_label = st.selectbox(
            "Select Policy", list(policy_options.keys()), key="qa_pol"
        )
        qa_policy_id = policy_options[qa_label]

        st.caption("Try a quick question:")
        sample_questions = [
            "What is the initial waiting period?",
            "What is the co-pay percentage?",
            "Is there a room rent limit?",
            "What are the key exclusions?",
        ]
        q_cols = st.columns(len(sample_questions))
        for idx, sq in enumerate(sample_questions):
            if q_cols[idx].button(sq, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["qa_input"] = sq

        question = st.text_input(
            "Your Question",
            key="qa_input",
            placeholder="e.g. What is the waiting period for pre-existing diseases?",
        )

        if st.button(
            "Ask Policy",
            type="primary",
            disabled=not question.strip() or not backend_ok,
        ):
            with st.spinner("Searching policy and verifying citations..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/qa",
                        json={
                            "policy_id": qa_policy_id,
                            "question": question,
                            "top_k": 5,
                        },
                        timeout=180,
                    )
                    resp.raise_for_status()
                    ans = resp.json()
                    if ans["found"]:
                        st.success(ans["answer"])
                        st.markdown("**Verified Source Quotes**")
                        for cit in ans["citations"]:
                            status = "✅ Verified" if cit["verified"] else "❌ Unverified"
                            st.markdown(
                                f'<div class="quote-box"><strong>Page {cit["page"]}</strong> '
                                f'({status})<br/><em>"{cit["quote"]}"</em></div>',
                                unsafe_allow_html=True,
                            )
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

        with st.container(border=True):
            st.markdown("**Your Profile**")
            p1, p2, p3 = st.columns(3)
            with p1:
                age = st.number_input("Age", min_value=1, max_value=120, value=32)
                family_size = st.number_input(
                    "Family Size", min_value=1, max_value=10, value=2
                )
            with p2:
                has_ped = st.checkbox("Has pre-existing conditions")
                budget_sensitive = st.checkbox("Budget sensitive")
            with p3:
                needs_maternity = st.checkbox("Needs maternity cover")
                needs_opd = st.checkbox("Needs OPD cover")

        if st.button("Compare & Score", type="primary", disabled=not backend_ok):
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
                        resp = requests.post(
                            f"{API_BASE}/compare", json=payload, timeout=180
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        score = data["score"]
                        comp = data["comparison"]

                        st.markdown(
                            f'<div class="winner-banner">'
                            f'<strong>🏆 Recommended Plan:</strong> {score["recommended_name"]} '
                            f'({score["policy_a_score"]} vs {score["policy_b_score"]} pts)'
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                        m1, m2, m3 = st.columns(3)
                        m1.metric(comp["policy_a_name"], f"{score['policy_a_score']} pts")
                        m2.metric(comp["policy_b_name"], f"{score['policy_b_score']} pts")
                        m3.metric("Winner", score["recommended_name"])

                        if score.get("explanation"):
                            st.info(score["explanation"])

                        st.markdown("**Field-by-Field Score Breakdown**")
                        st.dataframe(score["breakdown"], use_container_width=True)
                    except requests.RequestException as exc:
                        st.error(f"Comparison failed: {exc}")
