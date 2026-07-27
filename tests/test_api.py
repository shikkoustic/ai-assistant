"""
tests/test_api.py
-------------------
FastAPI smoke tests via TestClient. mcp_client.start/stop and the agent
graph are stubbed out so these run without live API keys, network access,
or spawning the real MCP server subprocesses.
"""

import pytest
from fastapi.testclient import TestClient

import api.server as server_mod


async def _noop_async(*args, **kwargs):
    return None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server_mod.mcp_client, "start", _noop_async)
    monkeypatch.setattr(server_mod.mcp_client, "stop", _noop_async)
    with TestClient(server_mod.app) as c:
        yield c


class _FakeCollection:
    def get(self):
        return {
            "metadatas": [
                {"source": "sample.pdf"},
                {"source": "web:some query:abc12345"},   # should be filtered out
            ]
        }


def test_root(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "online"


def test_documents_excludes_web_sources(client, monkeypatch):
    monkeypatch.setattr(server_mod, "get_collection", lambda: _FakeCollection())
    res = client.get("/documents")
    assert res.status_code == 200
    assert res.json()["documents"] == ["sample.pdf"]


def test_chat_rejects_empty_message(client):
    res = client.post("/chat", json={"message": "   ", "session_id": "x"})
    assert res.status_code == 400


def test_chat_returns_agent_response(client, monkeypatch):
    async def _fake_ainvoke(initial_state):
        assert initial_state["user_message"] == "hi"
        return {
            "final_response": "mocked response",
            "intent":         "general_chat",
            "used_fallback":  False,
            "tool_result":    {"answer": "mocked response", "provider": "groq"},
        }

    monkeypatch.setattr(server_mod.graph, "ainvoke", _fake_ainvoke)

    res = client.post("/chat", json={"message": "hi", "session_id": "test-session"})
    assert res.status_code == 200
    data = res.json()
    assert data["response"] == "mocked response"
    assert data["intent"] == "general_chat"
    assert data["tool_result"]["answer"] == "mocked response"


def test_chat_uses_client_supplied_history(client, monkeypatch):
    """Client-persisted history must reach the agent as prior turns (so reopened
    chats keep context even after a server restart wipes in-memory sessions)."""
    seen = {}

    async def _fake_ainvoke(initial_state):
        seen["messages"] = initial_state["messages"]
        return {"final_response": "ok", "intent": "answer_question",
                "used_fallback": False, "tool_result": {"answer": "ok"}}

    monkeypatch.setattr(server_mod.graph, "ainvoke", _fake_ainvoke)

    history = [
        {"role": "user", "content": "what is an LSTM?"},
        {"role": "assistant", "content": "A recurrent neural network."},
        {"role": "assistant", "content": "   "},   # blank -> filtered out
    ]
    res = client.post("/chat", json={
        "message": "and a GRU?", "session_id": "sess-1", "history": history,
    })
    assert res.status_code == 200
    assert seen["messages"] == [
        {"role": "user", "content": "what is an LSTM?"},
        {"role": "assistant", "content": "A recurrent neural network."},
    ]
