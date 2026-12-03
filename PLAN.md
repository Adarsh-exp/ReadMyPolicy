# Health Insurance Policy Analyzer — Project Plan

## Goal
Build a free, local-first Health Insurance Policy PDF Analyzer & Comparer that:
1. Extracts every clause (coverage, exclusions, waiting periods, sub-limits, co-pay, conditions, claim process) with exact page numbers.
2. Labels each clause as `PRO`, `CON`, or `NEUTRAL` for the policyholder with a plain-language explanation.
3. Answers user questions **only** from the policy text with verbatim quotes and verified page citations.
4. Compares two policies using deterministic Python scoring (not LLM guesswork) based on a user profile, and uses the LLM only to explain the results.

## Architecture
`Streamlit UI (app.py)` -> `FastAPI Backend (api/main.py)` -> `Core Services (src/)`

### Pipeline A: Ingestion (runs once per PDF)
1. `pdf_loader.py`: Extracts text and tables per page using PyMuPDF and pdfplumber.
2. `clause_extractor.py`: Sends one page at a time (with overlap) to the LLM to extract structured JSON clauses, using disk caching and retry/backoff.
3. `coverage_checker.py`: Compares extracted text vs. source page text (<85% triggers re-extraction) and verifies `verbatim_text` exists on the page.
4. `vector_store.py`: Saves clauses to JSON and embeds them into local ChromaDB using `BAAI/bge-small-en-v1.5`.

### Pipeline B: Q&A
1. `retriever.py`: Hybrid search (Chroma vector similarity + BM25 keyword search) filtered by `policy_id`.
2. `qa.py`: Prompts the LLM (`temperature=0`) to answer strictly from retrieved clauses with exact quotes.
3. `citation_verifier.py`: Verifies every quoted sentence actually exists on the cited page; falls back to `"Not mentioned in this policy"` if verification fails.

### Pipeline C: Comparison & Scoring
1. `policy_fields.py`: Extracts structured `HealthPolicy` summary fields.
2. `compare.py`: Diffs two `HealthPolicy` objects field by field.
3. `scoring.py`: Computes weighted scores in plain Python from the user's profile; LLM only explains the scored diff.

## Build Order
1. Project skeleton + `PLAN.md` + `requirements.txt` + `.env.example`
2. `src/config.py`
3. `src/schemas.py`
4. `src/pdf_loader.py`
5. `src/clause_extractor.py`
6. `src/coverage_checker.py`
7. `src/vector_store.py`
8. `src/retriever.py`
9. `src/qa.py`
10. `src/citation_verifier.py`
11. `src/policy_fields.py`
12. `src/compare.py`
13. `src/scoring.py`
14. `api/main.py`
15. `app.py`
16. `eval/run_eval.py` + `tests/`
