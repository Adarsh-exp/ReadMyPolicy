"""Central configuration, LLM factory, disk cache, and retry helpers."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Literal, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

# Load environment variables from .env in the project root
load_dotenv()

T = TypeVar("T", bound=BaseModel)

# Supported free/local LLM providers
LLMProvider = Literal["ollama", "gemini", "groq"]

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Local Ollama settings
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# Optional free-tier cloud APIs
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Local embeddings and storage paths
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CHROMA_PERSIST_DIR: Path = Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"))
CACHE_DIR: Path = Path(os.getenv("CACHE_DIR", "data/cache"))
POLICIES_DIR: Path = Path(os.getenv("POLICIES_DIR", "data/policies"))

# API settings
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))


def get_active_model_name(provider: str | None = None) -> str:
    """Return the configured model name for the active provider."""
    active = (provider or LLM_PROVIDER).lower()
    if active == "ollama":
        return OLLAMA_MODEL
    if active == "gemini":
        return GEMINI_MODEL
    if active == "groq":
        return GROQ_MODEL
    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{active}'. Choose 'ollama', 'gemini', or 'groq'."
    )


def get_llm(
    temperature: float = 0.0,
    provider: str | None = None,
    json_mode: bool = False,
) -> BaseChatModel:
    """Create and return a LangChain chat model for the configured provider.

    Defaults to temperature=0.0 for deterministic extraction and Q&A.
    """
    active = (provider or LLM_PROVIDER).lower()

    if active == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {
            "model": OLLAMA_MODEL,
            "base_url": OLLAMA_BASE_URL,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["format"] = "json"
        return ChatOllama(**kwargs)

    if active == "gemini":
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=temperature,
        )

    if active == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing in .env.")
        from langchain_groq import ChatGroq

        groq_kwargs: dict[str, Any] = {
            "model": GROQ_MODEL,
            "groq_api_key": GROQ_API_KEY,
            "temperature": temperature,
            "max_tokens": 4000,
        }
        if "gpt-oss" in GROQ_MODEL.lower() or "qwen" in GROQ_MODEL.lower():
            groq_kwargs["reasoning_effort"] = "low"
        return ChatGroq(**groq_kwargs)

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{active}'. Choose 'ollama', 'gemini', or 'groq'."
    )


def make_cache_key(prompt: str, text: str = "", model_name: str | None = None) -> str:
    """Build a deterministic SHA-256 hash from model name, prompt, and page text."""
    model = model_name or get_active_model_name()
    payload = f"{model}::{prompt}::{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_cached_response(cache_key: str, cache_dir: Path = CACHE_DIR) -> str | None:
    """Return a cached LLM response string if it exists on disk, else None."""
    cache_file = cache_dir / f"{cache_key}.json"
    if not cache_file.exists():
        return None
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    return data.get("response")


def save_cached_response(
    cache_key: str, response: str, cache_dir: Path = CACHE_DIR
) -> Path:
    """Save an LLM response string to disk so the same page is never processed twice."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"
    cache_file.write_text(
        json.dumps({"response": response}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cache_file


def _is_rate_limit_error(exc: Exception) -> bool:
    """Check whether an exception looks like an HTTP 429 / rate-limit error."""
    message = str(exc).lower()
    return (
        "429" in message
        or "rate limit" in message
        or "rate_limit_exceeded" in message
        or "resource exhausted" in message
    )


def invoke_llm_with_retry(
    prompt: str,
    text: str = "",
    temperature: float = 0.0,
    max_retries: int = 5,
    use_cache: bool = True,
    json_mode: bool = False,
) -> str:
    """Call the configured LLM with disk caching and exponential backoff on 429 errors."""
    cache_key = make_cache_key(prompt=prompt, text=text)
    if use_cache:
        cached = get_cached_response(cache_key)
        if cached is not None:
            return cached

    full_prompt = f"{prompt}\n\n{text}".strip() if text else prompt
    llm = get_llm(temperature=temperature, json_mode=json_mode)

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = llm.invoke([HumanMessage(content=full_prompt)])
            content = str(response.content).strip()
            if use_cache:
                save_cached_response(cache_key, content)
            return content
        except Exception as exc:
            last_error = exc
            if _is_rate_limit_error(exc) and attempt < max_retries - 1:
                wait_seconds = min(60, 5 * (2 ** attempt))  # 5s, 10s, 20s, 40s
                time.sleep(wait_seconds)
                continue
            raise

    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_error}")


def _strip_markdown_fences(raw: str) -> str:
    """Remove ```json ... ``` fences if a small model wraps its JSON output."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # Drop opening ```json or ``` line and closing ``` line
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def invoke_llm_json(
    prompt: str,
    text: str = "",
    schema: Type[T] | None = None,
    temperature: float = 0.0,
    max_retries: int = 3,
    use_cache: bool = True,
) -> dict[str, Any] | T:
    """Call the LLM, parse JSON, and optionally validate with a Pydantic model.

    If JSON parsing or Pydantic validation fails, re-prompts up to max_retries times.
    """
    cache_key = make_cache_key(prompt=prompt, text=text)
    if use_cache:
        cached = get_cached_response(cache_key)
        if cached is not None:
            parsed = json.loads(_strip_markdown_fences(cached))
            return schema.model_validate(parsed) if schema else parsed

    current_prompt = prompt
    last_error: Exception | None = None

    for attempt in range(max_retries):
        # Bypass cache during retries so we don't repeat a broken response
        raw = invoke_llm_with_retry(
            prompt=current_prompt,
            text=text,
            temperature=temperature,
            max_retries=max_retries,
            use_cache=False,
            json_mode=True,
        )
        cleaned = _strip_markdown_fences(raw)
        try:
            parsed = json.loads(cleaned)
            validated = schema.model_validate(parsed) if schema else parsed
            if use_cache:
                save_cached_response(cache_key, cleaned)
            return validated
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            # Re-prompt with the exact error so the model can fix its JSON
            current_prompt = (
                f"{prompt}\n\n"
                f"Your previous output was invalid JSON or failed schema validation:\n"
                f"{exc}\n"
                f"Return ONLY valid JSON matching the required format."
            )

    raise ValueError(
        f"Failed to get valid JSON after {max_retries} attempts: {last_error}"
    )
