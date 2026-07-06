"""
llm/router.py
-------------
Tiered multi-provider LLM router.

Two tiers:
  - "fast"    — cheap/quick models for extraction & classification
  - "quality" — strongest free models for synthesis
"""

from __future__ import annotations
import os, sys, time

_DEFAULT_QUALITY = "groq:llama-3.3-70b-versatile"
_DEFAULT_FAST = "groq:llama-3.1-8b-instant"

_MAX_ROUNDS = 3
_MAX_WAIT_SECONDS = 30.0
_DEFAULT_WAIT_SECONDS = 8.0


class AllModelsFailedError(Exception):
    """Raised when every model in a tier failed."""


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
