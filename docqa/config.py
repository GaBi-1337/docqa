"""Settings read from the environment (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(os.environ.get("DOCQA_CACHE_DIR") or ".cache")   # an empty value means the default


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str | None  # None: parameter not sent


def _effort(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def llm_settings() -> LLMSettings:
    return LLMSettings(
        base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        api_key=os.environ.get("LLM_API_KEY", "").strip() or "none",
        model=os.environ.get("LLM_MODEL", "").strip(),
        reasoning_effort=_effort(os.environ.get("LLM_REASONING_EFFORT")),
    )


def judge_settings() -> LLMSettings:
    base = llm_settings()
    return LLMSettings(
        base_url=base.base_url,
        api_key=base.api_key,
        model=os.environ.get("JUDGE_MODEL", "").strip() or base.model,
        reasoning_effort=_effort(os.environ.get("JUDGE_REASONING_EFFORT", base.reasoning_effort or "")),
    )


def embed_provider() -> str:
    return (os.environ.get("EMBED_PROVIDER", "").strip() or "local").lower()


def embed_model() -> str:
    default = "text-embedding-3-small" if embed_provider() == "api" else "google/embeddinggemma-2"
    return os.environ.get("EMBED_MODEL", "").strip() or default


def embed_api() -> tuple[str, str]:
    """Base URL and key for EMBED_PROVIDER=api; they default to the LLM endpoint's."""
    base = os.environ.get("EMBED_BASE_URL", "").strip() or os.environ.get("LLM_BASE_URL", "").strip()
    key = os.environ.get("EMBED_API_KEY", "").strip() or os.environ.get("LLM_API_KEY", "").strip() or "none"
    return base, key


def embed_device() -> str:
    return (os.environ.get("EMBED_DEVICE", "").strip() or "auto").lower()
