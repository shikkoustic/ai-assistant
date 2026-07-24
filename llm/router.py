"""
llm/router.py
-------------
One free, multi-provider, tiered LLM router for the whole project.

Replaces the two divergent Groq-only stacks that used to live here (a per-call
Groq/Gemini wrapper and research_agent/config's own fallback chain) with a
single entrypoint that spreads calls across every configured free provider.

Two tiers
---------
  • "fast"    — cheap/quick models for extraction & classification
                (intent planning, search-angle generation, query refinement).
  • "quality" — the strongest free models for synthesis
                (research writer/analyst, grounded answers). Small models are
                what make output read "generic", so anything user-facing goes
                here.

Each tier is an ordered list of `provider:model` specs. The router tries them
left→right, falls across providers on failure, waits through transient
per-minute rate limits (up to a bounded number of rounds), skips models that
turn out to be decommissioned/too-large, and returns the first good response.

Providers (all free tier): openrouter (OpenAI-compatible), groq, gemini.
Set any subset of OPENROUTER_API_KEY / GROQ_API_KEY / GEMINI_API_KEY — more
keys means more independent free quota and fewer rate-limit stalls. A provider
with no key is simply skipped.

Usage
-----
    from llm.router import complete, complete_prompt

    text = complete_prompt(system, user, tier="quality", json_mode=True)
    text = complete(messages, tier="fast", temperature=0.3)
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time

# Provider SDKs. groq + google-genai are always present (core deps); the OpenAI
# SDK (used for OpenRouter) is optional — if it's missing we degrade gracefully
# to the other providers instead of crashing at import.
from groq import Groq
from google import genai
from google.genai import types

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None


# ── tier configuration (env-overridable, free-tier defaults) ──────────────────
# provider:model, comma-separated. Split on the FIRST colon only, so OpenRouter
# model IDs that themselves contain colons (e.g. "…:free") parse correctly.
# NOTE: OpenRouter renames/retires `:free` model IDs over time. These defaults
# were probed live and confirmed to return clean output; if one starts getting
# pruned as "unavailable", refresh the list from
# https://openrouter.ai/models?max_price=0 and update LLM_QUALITY_MODELS /
# LLM_FAST_MODELS in .env (the router also skips dead IDs automatically and
# falls to the Gemini/Groq entries, so a stale ID degrades rather than breaks).
# ── STUDY tiers — deliberately OFF OpenRouter ─────────────────────────────────
# The study assistant makes one LLM call per action but does so frequently, so we
# keep it on the high-free-limit providers (Groq's ~14k/day workhorse + direct
# Gemini free) and reserve the paid OpenRouter credits for the heavy research runs.
_DEFAULT_QUALITY = (
    "groq:openai/gpt-oss-120b,"          # strong free synthesis, reliable
    "groq:llama-3.3-70b-versatile,"
    "gemini:gemini-2.5-flash"
)
_DEFAULT_FAST = (
    "groq:llama-3.1-8b-instant,"         # fast + reliable json_mode
    "gemini:gemini-2.5-flash"
)

# ── RESEARCH tiers — on OpenRouter, led by Gemini for reasoning ───────────────
# Research is the heavy consumer (30-40 calls/run) and benefits most from strong
# reasoning, so it runs on OpenRouter with google/gemini-2.5-flash first (paid,
# via credits) and free OpenRouter models as fallback.
_DEFAULT_RESEARCH_QUALITY = (
    "openrouter:google/gemini-2.5-flash,"                 # paid — reasoning workhorse
    "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free,"  # free fallback
    "openrouter:google/gemma-4-31b-it:free"
)
_DEFAULT_RESEARCH_FAST = (
    "openrouter:nvidia/nemotron-3-nano-30b-a3b:free,"     # free extraction
    "openrouter:google/gemini-2.5-flash-lite"             # cheap paid fallback
)
# NOTE: direct gemini-2.0-flash / -flash-lite are excluded on the study side —
# Google returns `limit: 0` for them on the free tier. gemini-2.5-flash has a
# real free quota.

_MAX_ROUNDS = 3          # passes through a tier when models are rate-limited
_MAX_WAIT_SECONDS = 30.0  # cap on any single backoff sleep
_DEFAULT_WAIT_SECONDS = 8.0


class AllModelsFailedError(Exception):
    """Raised when every model in a tier failed (after retries/fallback)."""


class _ProviderUnavailable(Exception):
    """Internal: this provider can't be used at all (missing key/SDK), so skip
    every one of its specs for this call rather than retrying it."""


# ── spec parsing ──────────────────────────────────────────────────────────────

def _parse_specs(raw: str) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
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
    "fast":             ("LLM_FAST_MODELS", _DEFAULT_FAST),
    "quality":          ("LLM_QUALITY_MODELS", _DEFAULT_QUALITY),
    "research_fast":    ("LLM_RESEARCH_FAST_MODELS", _DEFAULT_RESEARCH_FAST),
    "research_quality": ("LLM_RESEARCH_QUALITY_MODELS", _DEFAULT_RESEARCH_QUALITY),
}


def _tier_specs(tier: str) -> list[tuple[str, str]]:
    env_var, default = _TIERS.get(tier, _TIERS["quality"])
    return _parse_specs(os.environ.get(env_var, default))


# ── provider adapters (each takes an explicit model id) ───────────────────────

_openrouter_client = None


def _call_openrouter(model, messages, temperature, max_tokens, json_mode) -> str:
    global _openrouter_client
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise _ProviderUnavailable("OPENROUTER_API_KEY not set")
    if OpenAI is None:
        raise _ProviderUnavailable("openai package not installed")
    if _openrouter_client is None:
        _openrouter_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)

    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = _openrouter_client.chat.completions.create(**kwargs)
    return ((resp.choices[0].message.content if resp.choices else None) or "").strip()


def _call_groq(model, messages, temperature, max_tokens, json_mode) -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise _ProviderUnavailable("GROQ_API_KEY not set")
    client = Groq(api_key=key)
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return ((resp.choices[0].message.content if resp.choices else None) or "").strip()


def _call_gemini(model, messages, temperature, max_tokens, json_mode) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise _ProviderUnavailable("GEMINI_API_KEY not set")
    client = genai.Client(api_key=key)

    # Flatten the OpenAI-style message list into Gemini's system + contents shape.
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    convo = "\n\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in messages if m.get("role") != "system"
    )
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_mode else None,
    )
    resp = client.models.generate_content(model=model, contents=convo, config=cfg)
    return (resp.text or "").strip()


_PROVIDERS = {
    "openrouter": _call_openrouter,
    "groq": _call_groq,
    "gemini": _call_gemini,
}


# ── error classification ──────────────────────────────────────────────────────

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
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


# Models found at runtime to be permanently unavailable (decommissioned / not
# found for this key) — pruned so we don't waste a call on them again. Shared
# across threads (the research pipeline runs in background threads), so guarded.
_dead_models: set[tuple[str, str]] = set()
_dead_lock = threading.Lock()


# ── the router ────────────────────────────────────────────────────────────────

def complete(
    messages: list[dict],
    *,
    tier: str = "quality",
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 2048,
) -> str:
    """
    Run a chat completion through the given tier, falling across providers.

    Args:
        messages:    OpenAI-style [{"role": "system"|"user"|"assistant", "content": str}].
        tier:        "quality" (strong models, default) or "fast" (cheap models).
        json_mode:   Request a JSON object response where the provider supports it.
        temperature: Sampling temperature.
        max_tokens:  Max output tokens.

    Returns:
        The model's text response (guaranteed non-empty).

    Raises:
        AllModelsFailedError: if every model in the tier failed.
    """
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
                # No key / SDK for this provider — skip all its specs this call.
                dead_providers.add(provider)
                last_error = e
                continue

            except Exception as e:  # noqa: BLE001 — classify then fall over
                last_error = e
                err = str(e).lower()
                if _is_dead(err):
                    with _dead_lock:
                        _dead_models.add((provider, model))
                    print(f"[router] {provider}:{model} unavailable — pruned.", file=sys.stderr)
                    continue
                if _is_too_large(err):
                    # Won't recover by waiting; skip this model for this call.
                    print(f"[router] {provider}:{model} payload too large — skipping.", file=sys.stderr)
                    continue
                if _is_rate_limit(err):
                    rate_limit_waits.append(_retry_after(err) or _DEFAULT_WAIT_SECONDS)
                    print(f"[router] {provider}:{model} rate-limited.", file=sys.stderr)
                    continue
                # Unknown transient error — log and try the next model.
                print(f"[router] {provider}:{model} error: {type(e).__name__}: {e}", file=sys.stderr)
                continue

        # A full pass finished with no success. If some models were merely
        # rate-limited, wait the shortest suggested retry and try again.
        if rate_limit_waits and round_i < _MAX_ROUNDS - 1:
            wait = min(min(rate_limit_waits), _MAX_WAIT_SECONDS)
            print(f"[router] tier '{tier}' all busy — waiting {wait:.1f}s "
                  f"(round {round_i + 1}/{_MAX_ROUNDS})…", file=sys.stderr)
            time.sleep(wait)
            continue
        break

    raise AllModelsFailedError(
        f"All models in tier '{tier}' failed. Last error: {last_error}"
    )


def complete_prompt(
    system: str,
    user: str,
    *,
    tier: str = "quality",
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 2048,
) -> str:
    """Convenience wrapper for a simple system+user prompt."""
    return complete(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tier=tier,
        json_mode=json_mode,
        temperature=temperature,
        max_tokens=max_tokens,
    )
