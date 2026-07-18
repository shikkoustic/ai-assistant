"""
agent/graph.py
--------------
Assembles and compiles the LangGraph state machine.

Graph topology:
                    ┌─────────────────────┐
                    │      START          │
                    └────────┬────────────┘
                             │
                    ┌────────▼────────────┐
                    │      planner        │  ← intent classification
                    └────────┬────────────┘
                             │
            ┌────────────────┼──────────────────────┐
            │         intent routing                 │
    ┌───────▼──────┐  ┌─────▼──────┐  ┌────────────▼──────────┐
    │answer_question│  │    quiz    │  │  flashcard / tutorial  │
    │ (+ fallback)  │  │  generator │  │    / general_chat      │
    └───────┬───────┘  └─────┬──────┘  └────────────┬──────────┘
            └────────────────┴──────────────────────┘
                             │
                          ┌──▼──┐
                          │ END │
                          └─────┘
"""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from agent.state   import AgentState
from agent.planner import planner_node
from agent.nodes   import (
    answer_question_node,
    quiz_node,
    flashcard_node,
    tutorial_node,
    general_chat_node,
)


def _route_by_intent(state: AgentState) -> str:
    """Conditional edge: maps intent string → next node name."""
    routing = {
        "answer_question":    "answer_question",
        "generate_quiz":      "quiz_generator",
        "generate_flashcards":"flashcard_generator",
        "find_tutorial":      "tutorial_finder",
        "general_chat":       "general_chat",
    }
    return routing.get(state["intent"], "general_chat")


def build_graph():
    """Build and compile the LangGraph agent. Returns a runnable graph."""
    g = StateGraph(AgentState)

    # Register nodes
    g.add_node("planner",            planner_node)
    g.add_node("answer_question",    answer_question_node)
    g.add_node("quiz_generator",     quiz_node)
    g.add_node("flashcard_generator",flashcard_node)
    g.add_node("tutorial_finder",    tutorial_node)
    g.add_node("general_chat",       general_chat_node)

    # Entry point
    g.add_edge(START, "planner")

    # Conditional routing from planner → tool nodes
    g.add_conditional_edges(
        "planner",
        _route_by_intent,
        {
            "answer_question":     "answer_question",
            "quiz_generator":      "quiz_generator",
            "flashcard_generator": "flashcard_generator",
            "tutorial_finder":     "tutorial_finder",
            "general_chat":        "general_chat",
        },
    )

    # All tool nodes → END
    for node in ["answer_question", "quiz_generator", "flashcard_generator",
                 "tutorial_finder", "general_chat"]:
        g.add_edge(node, END)

    return g.compile()


# Module-level compiled graph (imported by main.py chat and api/server.py)
graph = build_graph()
