"""
agent/graph.py
--------------
Assembles and compiles the LangGraph state machine.
"""

from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from agent.state import AgentState
from agent.planner import planner_node
from agent.nodes import answer_question_node, general_chat_node


def _route_by_intent(state: AgentState) -> str:
    routing = {
        "answer_question": "answer_question",
        "general_chat": "general_chat",
    }
    return routing.get(state["intent"], "general_chat")


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("planner", planner_node)
    g.add_node("answer_question", answer_question_node)
    g.add_node("general_chat", general_chat_node)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", _route_by_intent, {
        "answer_question": "answer_question",
        "general_chat": "general_chat",
    })
    for node in ["answer_question", "general_chat"]:
        g.add_edge(node, END)
    return g.compile()


graph = build_graph()
