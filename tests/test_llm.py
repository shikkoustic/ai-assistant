"""Basic tests for the LLM prompt builder."""

from llm.prompt_builder import build_grounded_prompt


def test_build_prompt_with_chunks():
    chunks = [{"text": "hello world", "source": "test.pdf", "page": 1, "score": 0.9}]
    system, user = build_grounded_prompt("What is hello?", chunks)
    assert "study assistant" in system.lower()
    assert "hello world" in user


def test_build_prompt_empty():
    system, user = build_grounded_prompt("What?", [])
    assert "no study material" in user.lower() or "no" in user.lower()
