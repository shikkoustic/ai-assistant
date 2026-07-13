"""
agent/nodes.py
--------------
LangGraph node implementations.
"""

from __future__ import annotations
import json, sys
from agent.state import AgentState
from agent.mcp_client import mcp_client
from retrieval.query import retrieve
from llm.router import complete_prompt, AllModelsFailedError

W = 70

def _wrap(text: str, indent: int = 2) -> str:
    prefix = " " * indent
    words, line, lines = text.split(), [], []
    for word in words:
        if sum(len(w) + 1 for w in line) + len(word) > W - indent:
            lines.append(prefix + " ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(prefix + " ".join(line))
    return "\n".join(lines)

def _header(title: str, tag: str = "") -> str:
    tag_str = f"  {tag}" if tag else ""
    return f"\n{'═' * W}\n  {title}{tag_str}\n{'═' * W}\n"


async def answer_question_node(state: AgentState) -> dict:
    """Retrieve relevant chunks and generate a grounded answer via the notes MCP server."""
    query = state["user_message"]
    topic = state["topic"]

    result = await mcp_client.call_tool("notes", "answer_from_notes", query=query, top_k=4)
    if "error" in result:
        final = _header("ERROR") + f"\n  {result['error']}\n" + "═" * W
        return {**state, "final_response": final, "used_fallback": False}

    provider_tag = f"[via {result['provider'].upper()}]"
    lines = [_header("ANSWER", provider_tag), ""]
    for paragraph in result["answer"].split("\n"):
        lines.append(_wrap(paragraph) if paragraph.strip() else "")
    lines += ["", "─" * W, "  SOURCES", "─" * W]
    for s in result["sources"]:
        lines.append(f"  [{s['rank']}] {s['source']}  p.{s['page']}  score={s['score']:.4f}")
    lines.append("═" * W)

    return {
        **state,
        "final_response": "\n".join(lines),
        "used_fallback": False,
        "tool_result": {"answer": result["answer"], "sources": result["sources"]},
    }


def general_chat_node(state: AgentState) -> dict:
    """Handle greetings, meta-questions, and general conversation."""
    user_message = state["user_message"]
    history = state.get("messages", [])
    recent = history[-6:] if len(history) > 6 else history
    history_text = "\n".join(f"  {m['role'].upper()}: {m['content']}" for m in recent) if recent else "(no prior conversation)"

    system = "You are a friendly AI Study Assistant. Answer helpfully and concisely."
    user_msg = f"CONVERSATION:\n{history_text}\n\nUSER: {user_message}"

    try:
        answer = complete_prompt(system, user_msg, tier="quality")
        provider = "router"
    except AllModelsFailedError:
        answer = "I'm sorry, I couldn't reach any LLM provider right now."
        provider = "none"

    lines = [_header("ASSISTANT", f"[{provider}]"), "", _wrap(answer, 2), "", "═" * W]
    return {**state, "final_response": "\n".join(lines), "tool_result": {"answer": answer, "provider": provider}}
