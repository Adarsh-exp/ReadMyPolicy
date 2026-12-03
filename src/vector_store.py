"""Local ChromaDB vector store using BAAI/bge-small-en-v1.5 embeddings."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL
from src.schemas import Clause

COLLECTION_NAME = "policy_clauses"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the local sentence-transformers embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store(
    persist_directory: Path = CHROMA_PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """Return a local persistent Chroma vector store."""
    persist_directory.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory),
    )


def clause_to_document(clause: Clause) -> Document:
    """Convert a Clause into a LangChain Document with required metadata."""
    content = (
        f"[{clause.category}] {clause.section}\n"
        f"Clause: {clause.verbatim_text}\n"
        f"Explanation: {clause.plain_explanation}"
    )
    metadata = {
        "policy_id": clause.policy_id,
        "page": clause.page,
        "section": clause.section,
        "category": clause.category,
        "clause_id": clause.clause_id,
        "impact": clause.impact,
        "severity": clause.severity,
        "verbatim_text": clause.verbatim_text,
    }
    return Document(page_content=content, metadata=metadata)


def delete_policy_vectors(
    policy_id: str,
    persist_directory: Path = CHROMA_PERSIST_DIR,
) -> None:
    """Remove all existing vectors for a policy_id before re-indexing."""
    store = get_vector_store(persist_directory=persist_directory)
    store.delete(where={"policy_id": policy_id})


def index_clauses(
    clauses: list[Clause],
    policy_id: str,
    persist_directory: Path = CHROMA_PERSIST_DIR,
) -> int:
    """Embed and store all clauses for a policy in local ChromaDB."""
    if not clauses:
        return 0

    delete_policy_vectors(policy_id=policy_id, persist_directory=persist_directory)
    store = get_vector_store(persist_directory=persist_directory)

    docs = [clause_to_document(c) for c in clauses]
    ids = [c.clause_id or f"{policy_id}_p{c.page}_c{i}" for i, c in enumerate(clauses, 1)]
    store.add_documents(documents=docs, ids=ids)
    return len(docs)


def load_clauses_json(json_path: str | Path) -> list[Clause]:
    """Load a list of Clause objects from a saved JSON file."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Clauses JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Clause.model_validate(item) for item in raw]
