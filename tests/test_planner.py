"""
tests/test_planner.py
----------------------
Covers planner sanitization: the intent-classifier LLM often returns valid
JSON with present-but-null fields (e.g. {"topic": null, "num_items": null})
when the user doesn't specify a count. int(None) previously crashed the whole
agent turn with "int() argument must be ... not 'NoneType'".
"""

import json

import agent.planner as planner_mod
from agent.planner import planner_node

BASE_STATE = {
    "messages": [],
    "user_message": "teach full virtualization in detail",
    "intent": "",
    "topic": "",
    "num_items": 5,
    "tool_result": {},
    "final_response": "",
    "used_fallback": False,
}


def test_planner_handles_null_num_items_and_topic(monkeypatch):
    bad = json.dumps({"intent": "answer_question", "topic": None, "num_items": None})
    monkeypatch.setattr(planner_mod, "complete_prompt", lambda *a, **k: bad)

    result = planner_node(dict(BASE_STATE))

    assert result["num_items"] == 5                                   # not int(None)
    assert result["topic"] == "teach full virtualization in detail"   # not the string "None"
    assert result["intent"] == "answer_question"


def test_planner_handles_nonnumeric_num_items(monkeypatch):
    bad = json.dumps({"intent": "generate_quiz", "topic": "LSTMs", "num_items": "five"})
    monkeypatch.setattr(planner_mod, "complete_prompt", lambda *a, **k: bad)

    result = planner_node(dict(BASE_STATE))

    assert result["num_items"] == 5   # int("five") would raise; falls back to 5
    assert result["topic"] == "LSTMs"


def test_planner_preserves_valid_values(monkeypatch):
    good = json.dumps({"intent": "generate_quiz", "topic": "binary trees", "num_items": 3})
    monkeypatch.setattr(planner_mod, "complete_prompt", lambda *a, **k: good)

    result = planner_node(dict(BASE_STATE))

    assert result["intent"] == "generate_quiz"
    assert result["topic"] == "binary trees"
    assert result["num_items"] == 3
