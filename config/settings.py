"""
Central configuration, loaded once from the project-root .env file.

Every module reads SETTINGS instead of calling os.environ directly, so all
configuration lives in one place (and .env.example documents it).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Load .env once (values already set in the environment win).
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # python-dotenv optional; os.environ still works
    pass


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _clean_key(value: str | None) -> str | None:
    """Treat placeholder/empty values as 'not set'."""
    if not value:
        return None
    value = value.strip()
    if not value or value.startswith("sk-your"):
        return None
    return value


@dataclass(frozen=True)
class Settings:
    llm_provider: str                 # "ollama" | "openai"
    ollama_model: str
    openai_api_key: str | None
    openai_model: str
    openai_base_url: str | None
    paddle_model_size: str            # "mobile" | "server"
    ocr_upscale_threshold: int
    phoenix_endpoint: str


SETTINGS = Settings(
    llm_provider=os.environ.get("LLM_PROVIDER", "ollama").strip().lower(),
    ollama_model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
    openai_api_key=_clean_key(os.environ.get("OPENAI_API_KEY")),
    openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
    paddle_model_size=os.environ.get("PADDLE_MODEL_SIZE", "mobile").strip().lower(),
    ocr_upscale_threshold=_int_env("OCR_UPSCALE_THRESHOLD", 2000),
    phoenix_endpoint=os.environ.get("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces"),
)


def masked_summary() -> str:
    """Human-readable config summary safe to print (API key masked)."""
    key = SETTINGS.openai_api_key
    return (f"provider={SETTINGS.llm_provider} | "
            f"ollama_model={SETTINGS.ollama_model} | "
            f"openai_model={SETTINGS.openai_model} | "
            f"openai_key={'set (' + key[:6] + '...)' if key else 'not set'} | "
            f"paddle={SETTINGS.paddle_model_size}")
