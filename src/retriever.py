"""Hybrid search combining Chroma vector similarity and BM25 keyword matching."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import CHROMA_PERSIST_DIR
from src.vector_store import get_vector_store


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_policy_documents(
    policy_id: str,
    persist_directory: Path = CHROMA_PERSIST_DIR,
) -> list[Document]:
    """Fetch all indexed Documents for a specific policy_id from Chroma."""
    store = get_vector_store(persist_directory=persist_directory)
    raw = store.get(
        where={"policy_id": policy_id},
        include=["documents", "metadatas"],
    )
    texts = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
    ]


def _bm25_search(
    query: str, docs: list[Document], top_k: int
) -> list[Document]:
    """Rank documents using BM25 keyword overlap."""
    if not docs:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    corpus_tokens = [_tokenize(d.page_content) for d in docs]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    scored = [
        (score, doc)
        for score, doc in zip(scores, docs)
        if score > 0
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
    top_n: int = 5,
) -> list[Document]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_by_key: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            key = str(doc.metadata.get("clause_id") or doc.page_content[:80])
            doc_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    sorted_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [doc_by_key[k] for k in sorted_keys[:top_n]]


def hybrid_search(
    query: str,
    policy_id: str,
    top_k: int = 5,
    persist_directory: Path = CHROMA_PERSIST_DIR,
) -> list[Document]:
    """Run vector + BM25 search filtered by policy_id and fuse the results."""
    if not query.strip():
        return []

    store = get_vector_store(persist_directory=persist_directory)
    fetch_k = top_k * 2

    vector_docs = store.similarity_search(
        query, k=fetch_k, filter={"policy_id": policy_id}
    )
    policy_docs = _load_policy_documents(
        policy_id=policy_id, persist_directory=persist_directory
    )
    bm25_docs = _bm25_search(query, policy_docs, top_k=fetch_k)

    return reciprocal_rank_fusion([vector_docs, bm25_docs], top_n=top_k)
