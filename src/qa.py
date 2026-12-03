"""Grounded policy Q&A using hybrid retrieval and strict context-only prompting."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from src.config import CHROMA_PERSIST_DIR, invoke_llm_json
from src.retriever import hybrid_search
from src.schemas import Answer, Citation

NOT_MENTIONED = "Not mentioned in this policy"

QA_PROMPT_TEMPLATE = """You are a strict health insurance policy assistant.
Answer the user's question using ONLY the policy clauses provided below.

Rules:
1. Answer ONLY from the provided context. NEVER use outside knowledge or guess.
2. Copy exact verbatim quotes from the clauses into "citations".
3. If the answer is not clearly stated in the provided clauses, set "found": false, "answer": "Not mentioned in this policy", and "citations": [].

Return ONLY valid JSON matching this structure:
{{
  "found": true,
  "answer": "clear answer based strictly on the clauses",
  "citations": [
    {{
      "page": 1,
      "quote": "exact verbatim sentence from the clause",
      "clause_id": "clause_id from context"
    }}
  ]
}}

Question: {question}"""


class _QALLMOutput(BaseModel):
    """Internal schema for validating the LLM's Q&A JSON response."""

    found: bool = Field(default=True)
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)


def _format_context(docs: list[Document]) -> str:
    """Format retrieved Chroma/BM25 documents into a compact prompt context."""
    blocks: list[str] = []
    for doc in docs:
        meta = doc.metadata or {}
        clause_id = meta.get("clause_id", "")
        page = meta.get("page", "?")
        section = meta.get("section", "General")
        verbatim = meta.get("verbatim_text") or doc.page_content
        blocks.append(
            f"[clause_id={clause_id} | page={page} | section={section}]\n"
            f"Verbatim: {verbatim}"
        )
    return "\n\n".join(blocks)


def answer_question(
    question: str,
    policy_id: str,
    top_k: int = 5,
    persist_directory: Path = CHROMA_PERSIST_DIR,
    use_cache: bool = True,
) -> Answer:
    """Retrieve relevant clauses and generate a grounded Answer with citations."""
    docs = hybrid_search(
        query=question,
        policy_id=policy_id,
        top_k=top_k,
        persist_directory=persist_directory,
    )

    if not docs:
        return Answer(
            question=question,
            policy_id=policy_id,
            answer=NOT_MENTIONED,
            citations=[],
            found=False,
        )

    context = _format_context(docs)
    prompt = QA_PROMPT_TEMPLATE.format(question=question)

    llm_out = invoke_llm_json(
        prompt=prompt,
        text=context,
        schema=_QALLMOutput,
        temperature=0.0,
        use_cache=use_cache,
    )
    assert isinstance(llm_out, _QALLMOutput)

    if not llm_out.found or NOT_MENTIONED.lower() in llm_out.answer.lower():
        return Answer(
            question=question,
            policy_id=policy_id,
            answer=NOT_MENTIONED,
            citations=[],
            found=False,
        )

    return Answer(
        question=question,
        policy_id=policy_id,
        answer=llm_out.answer,
        citations=llm_out.citations,
        found=True,
    )
