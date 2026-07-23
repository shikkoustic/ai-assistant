"""
json_utils.py — robust JSON extraction from LLM responses.

Different Groq models format JSON differently: some wrap it in ```code fences```,
reasoning models (e.g. qwen3) emit <think>...</think> blocks first, and some add
a sentence of prose before the JSON. Strict json.loads() breaks on all of these.
extract_json() tolerates them so the pipeline doesn't crash just because a
fallback model phrased its answer differently.
"""

import json
import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_START_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE_END_RE = re.compile(r"\s*```$")


_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _clean(text: str) -> str:
    s = _THINK_RE.sub("", text).strip()
    s = _FENCE_START_RE.sub("", s)
    s = _FENCE_END_RE.sub("", s)
    return s.strip()


def _repair(s: str) -> str:
    """Best-effort fixes for the small malformations free models occasionally
    emit, so a nearly-valid response still parses instead of failing the run:
      - trailing commas before a closing } or ]  →  removed
      - an accidental doubled object-open like {"{"claim": …  →  {"claim": …

    Deliberately conservative — no blanket {{/}} collapsing, since those occur
    legitimately in nested JSON. Only applied AFTER strict parsing has failed.
    """
    s = _TRAILING_COMMA_RE.sub(r"\1", s)
    s = s.replace('{"{"', '{"')
    return s


def _first_balanced(s: str, open_ch: str, close_ch: str):
    """Return the first balanced {...} or [...] substring, or None."""
    start = s.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def extract_json(text: str):
    """
    Parse JSON from an LLM response that may include <think> blocks, code fences,
    or prose around the JSON. Returns the parsed object/list.

    Raises ValueError if no valid JSON can be found.
    """
    if not text or not text.strip():
        raise ValueError("Empty response — no JSON to parse.")

    s = _clean(text)

    # Fast path: the whole thing is already valid JSON (try a light repair too).
    for attempt in (s, _repair(s)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass

    # Otherwise, extract the first balanced object or array embedded in the text,
    # trying a light repair on the candidate before giving up on it.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        candidate = _first_balanced(s, open_ch, close_ch)
        if not candidate:
            continue
        for attempt in (candidate, _repair(candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

    raise ValueError("No valid JSON found in response.")
