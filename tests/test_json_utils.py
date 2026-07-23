"""
tests/test_json_utils.py
------------------------
Covers extract_json's tolerance of the small malformations free models emit —
code fences, <think> blocks, surrounding prose, trailing commas, and the
doubled object-open ({"{"key") that broke a real research run.
"""

import pytest

from research_agent.json_utils import extract_json


def test_plain_json_object():
    assert extract_json('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}


def test_code_fenced_json():
    assert extract_json('```json\n{"ok": true}\n```') == {"ok": True}


def test_think_block_then_json():
    raw = "<think>let me reason...</think>\n{\"verdict\": \"APPROVED\"}"
    assert extract_json(raw) == {"verdict": "APPROVED"}


def test_prose_around_json():
    raw = 'Here is the result:\n{"claims": []}\nHope that helps!'
    assert extract_json(raw) == {"claims": []}


def test_trailing_comma_is_repaired():
    raw = '{"items": [1, 2, 3,], "done": true,}'
    assert extract_json(raw) == {"items": [1, 2, 3], "done": True}


def test_doubled_object_open_is_repaired():
    # The exact shape that failed a real run: {"{"claim": ...}
    raw = '[{"{"claim": "x", "sources": ["u"]}]'
    result = extract_json(raw)
    assert result == [{"claim": "x", "sources": ["u"]}]


def test_nested_json_not_corrupted_by_repair():
    # Nested closing braces (}}) must survive — the repair must NOT collapse them.
    raw = '{"a": {"b": {"c": 1}}}'
    assert extract_json(raw) == {"a": {"b": {"c": 1}}}


def test_empty_raises():
    with pytest.raises(ValueError):
        extract_json("   ")


def test_no_json_raises():
    with pytest.raises(ValueError):
        extract_json("there is definitely no json here")
