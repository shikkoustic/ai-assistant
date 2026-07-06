"""
llm/router.py
-------------
Tiered multi-provider LLM router.
"""

from __future__ import annotations
import os, sys, time
from groq import Groq
from google import genai
from google.genai import types

_DEFAULT_QUALITY = "groq:llama-3.3-70b-versatile,gemini:gemini-2.5-flash"
_DEFAULT_FAST = "groq:llama-3.1-8b-instant,gemini:gemini-2.5-flash"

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


def _call_gemini(model, messages, temperature, max_tokens, json_mode) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise _ProviderUnavailable("GEMINI_API_KEY not set")
    client = genai.Client(api_key=key)
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    convo = "\n\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in messages if m.get("role") != "system"
    )
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_mode else None,
    )
    resp = client.models.generate_content(model=model, contents=convo, config=cfg)
    return (resp.text or "").strip()


_PROVIDERS = {"groq": _call_groq, "gemini": _call_gemini}
