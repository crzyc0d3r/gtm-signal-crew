"""LLM selection from environment variables.

Supported routes (first match wins):

1. ``OPENAI_API_KEY``      -> ``GTM_MODEL`` (default ``openai/gpt-4o-mini``), optionally
                             with ``OPENAI_API_BASE`` for any OpenAI-compatible endpoint.
2. ``OPENROUTER_API_KEY``  -> ``GTM_MODEL`` (default ``openrouter/openai/gpt-4o-mini``).
                             CrewAI routes ``openrouter/<vendor>/<model>`` natively.
"""

from __future__ import annotations

import os

from crewai import LLM

DEFAULT_OPENAI_MODEL = "openai/gpt-4o-mini"
DEFAULT_OPENROUTER_MODEL = "openrouter/openai/gpt-4o-mini"


def has_llm_credentials() -> bool:
    """True when at least one supported API key is present."""
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"))


def resolve_model_name() -> str:
    """Model identifier that :func:`build_llm` will use."""
    model = os.getenv("GTM_MODEL", "").strip()
    if model:
        return model
    if os.getenv("OPENAI_API_KEY"):
        return DEFAULT_OPENAI_MODEL
    return DEFAULT_OPENROUTER_MODEL


def build_llm(temperature: float = 0.2) -> LLM:
    """Construct the CrewAI ``LLM`` for all three agents."""
    if not has_llm_credentials():
        raise RuntimeError("Set OPENAI_API_KEY or OPENROUTER_API_KEY (or use --demo / DEMO_MODE=1).")
    model = resolve_model_name()
    kwargs: dict[str, object] = {"model": model, "temperature": temperature}
    if os.getenv("OPENAI_API_KEY"):
        kwargs["api_key"] = os.environ["OPENAI_API_KEY"]
        if os.getenv("OPENAI_API_BASE"):
            kwargs["base_url"] = os.environ["OPENAI_API_BASE"]
    else:
        kwargs["api_key"] = os.environ["OPENROUTER_API_KEY"]
    return LLM(**kwargs)  # type: ignore[arg-type]
