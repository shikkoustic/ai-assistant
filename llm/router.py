"""
llm/router.py
-------------
Tiered multi-provider LLM router.

Two tiers:
  - "fast"    — cheap/quick models for extraction & classification
  - "quality" — strongest free models for synthesis

Each tier is an ordered list of provider:model specs. The router tries them
left-right, falls across providers on failure, and returns the first good response.
"""

from __future__ import annotations
import os, re, sys, threading, time
from groq import Groq
from google import genai
from google.genai import types

_DEFAULT_QUALITY = "groq:llama-3.3-70b-versatile,gemini:gemini-2.5-flash"
_DEFAULT_FAST = "groq:llama-3.1-8b-instant,gemini:gemini-2.5-flash"

_MAX_ROUNDS = 3
_MAX_WAIT_SECONDS = 30.0
_DEFAULT_WAIT_SECONDS = 8.0


class AllModelsFailedError(Exception):
    """Raised when every model in a tier failed (after retries/fallback)."""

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

_RETRY_AFTER_RE = re.compile(r"try again in ([\d.]+)\s*s", re.IGNORECASE)
_TOO_LARGE_HINTS = ("reduce your message size", "request too large", "413", "context length")
_DEAD_HINTS = ("decommission", "not found", "does not exist", "no endpoints found", "404", "invalid model")

def _is_rate_limit(err: str) -> bool:
    return "rate limit" in err or "rate_limit" in err or "429" in err or "too many requests" in err

def _is_too_large(err: str) -> bool:
    return any(h in err for h in _TOO_LARGE_HINTS)

def _is_dead(err: str) -> bool:
    return any(h in err for h in _DEAD_HINTS)

def _retry_after(err: str) -> float | None:
    m = _RETRY_AFTER_RE.search(err)
    if m:
        try: return float(m.group(1))
        except ValueError: return None
    return None

_dead_models: set[tuple[str, str]] = set()
_dead_lock = threading.Lock()


def complete(
    messages: list[dict],
    *,
    tier: str = "quality",
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 2048,
) -> str:
    specs = _tier_specs(tier)
    dead_providers: set[str] = set()
    last_error: Exception | None = None

    for round_i in range(_MAX_ROUNDS):
        rate_limit_waits: list[float] = []

        for provider, model in specs:
            if provider in dead_providers:
                continue
            with _dead_lock:
                if (provider, model) in _dead_models:
                    continue
            fn = _PROVIDERS.get(provider)
            if fn is None:
                continue
            try:
                out = fn(model, messages, temperature, max_tokens, json_mode)
                if not out.strip():
                    raise RuntimeError("empty response")
                return out
            except _ProviderUnavailable as e:
                dead_providers.add(provider)
                last_error = e
                continue
            except Exception as e:
                last_error = e
                err = str(e).lower()
                if _is_dead(err):
                    with _dead_lock:
                        _dead_models.add((provider, model))
                    print(f"[router] {provider}:{model} unavailable — pruned.", file=sys.stderr)
                    continue
                if _is_too_large(err):
                    print(f"[router] {provider}:{model} payload too large — skipping.", file=sys.stderr)
                    continue
                if _is_rate_limit(err):
                    rate_limit_waits.append(_retry_after(err) or _DEFAULT_WAIT_SECONDS)
                    print(f"[router] {provider}:{model} rate-limited.", file=sys.stderr)
                    continue
                print(f"[router] {provider}:{model} error: {type(e).__name__}: {e}", file=sys.stderr)
                continue

        if rate_limit_waits and round_i < _MAX_ROUNDS - 1:
            wait = min(min(rate_limit_waits), _MAX_WAIT_SECONDS)
            print(f"[router] tier '{tier}' all busy — waiting {wait:.1f}s (round {round_i + 1}/{_MAX_ROUNDS})…", file=sys.stderr)
            time.sleep(wait)
            continue
        break

    raise AllModelsFailedError(f"All models in tier '{tier}' failed. Last error: {last_error}")


def complete_prompt(system: str, user: str, *, tier: str = "quality", json_mode: bool = False, temperature: float = 0.3, max_tokens: int = 2048) -> str:
    return complete([{"role": "system", "content": system}, {"role": "user", "content": user}], tier=tier, json_mode=json_mode, temperature=temperature, max_tokens=max_tokens)
