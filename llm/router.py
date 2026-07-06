"""
llm/router.py
-------------
Tiered multi-provider LLM router.
"""

from __future__ import annotations
import os, sys, time
from groq import Groq

_DEFAULT_QUALITY = "groq:llama-3.3-70b-versatile"
_DEFAULT_FAST = "groq:llama-3.1-8b-instant"

_MAX_ROUNDS = 3
_MAX_WAIT_SECONDS = 30.0
_DEFAULT_WAIT_SECONDS = 8.0


class AllModelsFailedError(Exception):
    """Raised when every model in a tier failed."""

class _ProviderUnavailable(Exception):
    pass


def _parse_specs(raw: str) -> list[tuple[str, str]]:
    specs = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        provider, _, model = part.partition(":")
        provider, model = provider.strip().lower(), model.strip()
        if provider and model:
            specs.append((provider, model))
    return specs


_TIERS = {
    "fast":    ("LLM_FAST_MODELS",    _DEFAULT_FAST),
    "quality": ("LLM_QUALITY_MODELS", _DEFAULT_QUALITY),
}


def _tier_specs(tier: str) -> list[tuple[str, str]]:
    env_var, default = _TIERS.get(tier, _TIERS["quality"])
    return _parse_specs(os.environ.get(env_var, default))


def _call_groq(model, messages, temperature, max_tokens, json_mode) -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise _ProviderUnavailable("GROQ_API_KEY not set")
    client = Groq(api_key=key)
    kwargs = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return ((resp.choices[0].message.content if resp.choices else None) or "").strip()


_PROVIDERS = {"groq": _call_groq}
