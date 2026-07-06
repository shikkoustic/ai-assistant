"""
tests/test_router.py
--------------------
Unit tests for the free multi-provider model router (llm/router.py).

Providers are stubbed via the _PROVIDERS registry, so these run with no API
keys and no network — they exercise tier selection, cross-provider fallback,
rate-limit handling, dead-model pruning, and the all-failed error path.
"""

import pytest

import llm.router as router
from llm.router import complete, AllModelsFailedError, _ProviderUnavailable


@pytest.fixture(autouse=True)
def _clean_router_state(monkeypatch):
    """Reset shared router state and use controlled tier lists for each test."""
    router._dead_models.clear()
    monkeypatch.setenv("LLM_QUALITY_MODELS", "groq:q-model,gemini:g-model")
    monkeypatch.setenv("LLM_FAST_MODELS", "groq:fast-model,gemini:g-fast")
    # Never actually sleep during rate-limit backoff tests.
    monkeypatch.setattr(router.time, "sleep", lambda *_: None)
    yield
    router._dead_models.clear()


def _stub(monkeypatch, provider, fn):
    monkeypatch.setitem(router._PROVIDERS, provider, fn)


def test_returns_first_success_and_skips_rest(monkeypatch):
    calls = []
    _stub(monkeypatch, "groq", lambda *a: calls.append("groq") or "GROQ_OK")
    _stub(monkeypatch, "gemini", lambda *a: calls.append("gemini") or "GEMINI_OK")

    out = complete([{"role": "user", "content": "hi"}], tier="quality")

    assert out == "GROQ_OK"
    assert calls == ["groq"]  # gemini never reached


def test_falls_over_to_next_provider_on_error(monkeypatch):
    def boom(*_):
        raise RuntimeError("boom")
    _stub(monkeypatch, "groq", boom)
    _stub(monkeypatch, "gemini", lambda *a: "GEMINI_OK")

    out = complete([{"role": "user", "content": "hi"}], tier="quality")
    assert out == "GEMINI_OK"


def test_rate_limited_provider_falls_to_next_in_same_pass(monkeypatch):
    def limited(*_):
        raise RuntimeError("Rate limit reached. Please try again in 0.1s")
    _stub(monkeypatch, "groq", limited)
    _stub(monkeypatch, "gemini", lambda *a: "GEMINI_OK")

    out = complete([{"role": "user", "content": "hi"}], tier="quality")
    assert out == "GEMINI_OK"


def test_all_models_failed_raises(monkeypatch):
    def boom(*_):
        raise RuntimeError("nope")
    _stub(monkeypatch, "groq", boom)
    _stub(monkeypatch, "gemini", boom)

    with pytest.raises(AllModelsFailedError):
        complete([{"role": "user", "content": "hi"}], tier="quality")


def test_empty_response_is_treated_as_failure(monkeypatch):
    _stub(monkeypatch, "groq", lambda *a: "   ")   # whitespace only
    _stub(monkeypatch, "gemini", lambda *a: "REAL_ANSWER")

    out = complete([{"role": "user", "content": "hi"}], tier="quality")
    assert out == "REAL_ANSWER"


def test_dead_model_is_pruned_and_skipped(monkeypatch):
    groq_calls = []

    def decommissioned(*_):
        groq_calls.append(1)
        raise RuntimeError("model has been decommissioned")
    _stub(monkeypatch, "groq", decommissioned)
    _stub(monkeypatch, "gemini", lambda *a: "GEMINI_OK")

    assert complete([{"role": "user", "content": "a"}], tier="quality") == "GEMINI_OK"
    assert ("groq", "q-model") in router._dead_models

    # Second call must not retry the pruned groq model.
    assert complete([{"role": "user", "content": "b"}], tier="quality") == "GEMINI_OK"
    assert len(groq_calls) == 1  # not called again


def test_missing_provider_key_skips_provider(monkeypatch):
    def no_key(*_):
        raise _ProviderUnavailable("GROQ_API_KEY not set")
    _stub(monkeypatch, "groq", no_key)
    _stub(monkeypatch, "gemini", lambda *a: "GEMINI_OK")

    out = complete([{"role": "user", "content": "hi"}], tier="quality")
    assert out == "GEMINI_OK"


def test_fast_and_quality_use_different_tiers(monkeypatch):
    seen = {}

    def rec(name):
        def fn(model, *a):
            seen[name] = model
            return "OK"
        return fn
    # quality → groq:q-model ; fast → groq:fast-model (both hit groq first)
    _stub(monkeypatch, "groq", rec("groq"))

    complete([{"role": "user", "content": "x"}], tier="quality")
    assert seen["groq"] == "q-model"

    complete([{"role": "user", "content": "x"}], tier="fast")
    assert seen["groq"] == "fast-model"


def test_json_mode_flag_is_forwarded(monkeypatch):
    captured = {}

    def fn(model, messages, temperature, max_tokens, json_mode):
        captured["json_mode"] = json_mode
        return "{}"
    _stub(monkeypatch, "groq", fn)

    complete([{"role": "user", "content": "x"}], tier="quality", json_mode=True)
    assert captured["json_mode"] is True


# ── error-classification coverage (migrated from the old Groq-only config) ────
# A Groq 413 "payload too large" body carries a misleading 'rate_limit_exceeded'
# code; it must be classified as too-large (skip, no backoff) since waiting can
# never shrink the payload — NOT as a genuine, waitable rate limit.

def test_too_large_beats_rate_limit_and_does_not_back_off(monkeypatch):
    sleeps = []
    monkeypatch.setattr(router.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("LLM_QUALITY_MODELS", "groq:only-model")

    def too_large(*_):
        # Mirrors the real Groq 413 text: contains BOTH "reduce your message
        # size" (too-large) and "rate_limit_exceeded" (looks like a 429).
        raise RuntimeError(
            "Error code: 413 - Request too large ... please reduce your message "
            "size and try again ... 'code': 'rate_limit_exceeded'"
        )
    _stub(monkeypatch, "groq", too_large)

    with pytest.raises(AllModelsFailedError):
        complete([{"role": "user", "content": "hi"}], tier="quality")
    assert sleeps == []   # never backed off — waiting can't fix a too-large payload


def test_genuine_rate_limit_backs_off_across_rounds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(router.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("LLM_QUALITY_MODELS", "groq:only-model")
    calls = {"n": 0}

    def limited(*_):
        calls["n"] += 1
        raise RuntimeError("Error 429 - rate limit reached, please try again in 1s")
    _stub(monkeypatch, "groq", limited)

    with pytest.raises(AllModelsFailedError):
        complete([{"role": "user", "content": "hi"}], tier="quality")
    assert len(sleeps) == router._MAX_ROUNDS - 1   # waited between rounds
    assert calls["n"] == router._MAX_ROUNDS        # retried each round
