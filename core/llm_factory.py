"""
LLM provider factory: switch between local Ollama and the OpenAI API.

Controlled by LLM_PROVIDER in .env ("ollama" default, or "openai").
Both returned objects are LangChain chat models with the same .invoke()
interface, so extractor / qa / evaluation code is provider-agnostic.
"""

from __future__ import annotations

from config.settings import SETTINGS


def get_llm(json_mode: bool = False):
    """
    Return the configured chat model.

    json_mode: request strict JSON output (used by the extraction and judge
    prompts). Implemented via Ollama's format="json" or OpenAI's
    response_format={"type": "json_object"}.
    """
    provider = SETTINGS.llm_provider

    if provider == "openai":
        if not SETTINGS.openai_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=openai but OPENAI_API_KEY is not set.\n"
                "Fix: open .env in the project root, paste your key from "
                "https://platform.openai.com/api-keys, then retry."
            )
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "langchain-openai is not installed.\n"
                "Fix: pip install langchain-openai"
            ) from exc
        kwargs = {
            "model": SETTINGS.openai_model,
            "temperature": 0,
            "api_key": SETTINGS.openai_api_key,
            "timeout": 120,
            "max_retries": 2,
        }
        if SETTINGS.openai_base_url:
            kwargs["base_url"] = SETTINGS.openai_base_url
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatOpenAI(**kwargs)

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError(
                "langchain-ollama is not installed.\n"
                "Fix: pip install langchain-ollama"
            ) from exc
        kwargs = {"model": SETTINGS.ollama_model, "temperature": 0}
        if json_mode:
            kwargs["format"] = "json"
        return ChatOllama(**kwargs)

    raise RuntimeError(
        f"Unknown LLM_PROVIDER '{provider}' in .env. Use 'ollama' or 'openai'."
    )


def describe_provider() -> str:
    """Short label for logs/UI, e.g. 'ollama:llama3.1:8b' or 'openai:gpt-4o-mini'."""
    if SETTINGS.llm_provider == "openai":
        return f"openai:{SETTINGS.openai_model}"
    return f"ollama:{SETTINGS.ollama_model}"
