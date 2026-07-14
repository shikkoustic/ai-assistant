"""
agent/nodes.py
--------------
All LangGraph node implementations (except the planner which is in planner.py).

Each node:
  - Receives the full AgentState
  - Does its work (tool call, LLM call, web search, etc.)
  - Returns a dict of state fields to update
  - Sets state["final_response"] to a fully formatted printable string

Node inventory:
  answer_question_node  → RAG answer via the notes MCP server (with web fallback)
  quiz_node              → MCQ generation via the quiz MCP server
  flashcard_node          → Flashcard generation via the quiz MCP server
  tutorial_node           → YouTube search via the youtube MCP server
  general_chat_node       → Direct LLM response (no RAG, no MCP tool involved)

quiz_node, flashcard_node, tutorial_node, and the RAG-answer paths of
answer_question_node call out to the real MCP servers under mcp_servers/
over stdio (see agent/mcp_client.py) rather than importing their tool
functions as plain Python.
"""

from __future__ import annotations

import json
import sys

import anyio

from agent.state        import AgentState
from agent.web_fallback  import should_fallback, run_web_fallback
from agent.mcp_client    import mcp_client
from retrieval.query    import retrieve
from llm.router         import complete_prompt, AllModelsFailedError

W = 70   # terminal width for formatting


# ── Formatting helpers ────────────────────────────────────────────────────────

def _wrap(text: str, indent: int = 2) -> str:
    """Word-wrap text at W chars."""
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


# ── Nodes ─────────────────────────────────────────────────────────────────────

async def answer_question_node(state: AgentState) -> dict:
    """Retrieve relevant chunks → optionally trigger web fallback → generate answer."""
    # A context-free follow-up ("can you teach me from scratch?") has no topical
    # words to retrieve or search on, which used to return junk chunks and a
    # "not found in the provided material" non-answer. Use the planner's
    # history-resolved standalone rewrite for retrieval, search, and answering.
    query   = (state.get("standalone_question") or "").strip() or state["user_message"]
    topic   = state["topic"]
    notice  = ""
    urls    = []

    # This node is async but retrieval, web fallback, and the direct LLM call are
    # all BLOCKING (embeddings, Chroma, network, model calls). Run them off the
    # event loop so one /chat turn doesn't freeze the whole server — e.g. an
    # in-progress research run's status polls.
    # 1. Attempt retrieval from Chroma (local check — decides whether to fall back)
    chunks = await anyio.to_thread.run_sync(retrieve, query, 4)

    # 2. If no useful material, run web fallback
    used_fallback = should_fallback(chunks)
    if used_fallback:
        print("[agent] No relevant material — triggering web fallback…", file=sys.stderr)
        urls, notice = await anyio.to_thread.run_sync(run_web_fallback, topic or query)

        if urls:
            # Web content was ingested — answer via the notes MCP server
            result = await mcp_client.call_tool("notes", "answer_from_notes", query=query, top_k=4)
            if "error" in result:
                final = _header("ERROR") + f"\n  {result['error']}\n" + "═" * W
                return {**state, "final_response": final, "used_fallback": True}

            provider_tag = f"[via {result['provider'].upper()}] [source: web search]"
            lines = [_header("ANSWER", provider_tag), ""]
            for para in result["answer"].split("\n"):
                lines.append(_wrap(para) if para.strip() else "")
            lines += ["", "─" * W, "  SOURCES", "─" * W]
            for s in result["sources"]:
                lines.append(f"  [{s['rank']}] {s['source']}  p.{s['page']}  score={s['score']:.4f}")
            lines += ["", notice, "═" * W]
            return {
                **state,
                "final_response": "\n".join(lines),
                "used_fallback":  True,
                "tool_result":    {"answer": result["answer"], "sources": result["sources"]},
            }
        else:
            # DDG failed → answer directly from LLM general knowledge
            print("[agent] Web search failed — using LLM general knowledge", file=sys.stderr)
            system = (
                "You are a knowledgeable study assistant. "
                "Answer the following question clearly and accurately from general knowledge. "
                "Be concise and educational."
            )
            try:
                answer = await anyio.to_thread.run_sync(
                    lambda: complete_prompt(system, query, tier="quality")
                )
                provider = "router"
            except AllModelsFailedError:
                answer = "I could not reach any LLM provider. Please check your API keys."
                provider = "none"

            provider_tag = f"[via {provider.upper()}] [source: general knowledge]"
            lines = [
                _header("ANSWER", provider_tag), "",
                _wrap(answer), "",
                "─" * W,
                "  ℹ  No uploaded material or web results found for this topic.",
                "  ℹ  Answer is from the LLM's general training knowledge.",
                "═" * W,
            ]
            return {
                **state,
                "final_response": "\n".join(lines),
                "used_fallback":  True,
                "tool_result":    {"answer": answer},
            }

    # 3. Relevant notes found — generate grounded answer via the notes MCP server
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
        "used_fallback":  False,
        "tool_result":    {"answer": result["answer"], "sources": result["sources"]},
    }


async def quiz_node(state: AgentState) -> dict:
    """Generate MCQs and format them as a numbered quiz."""
    topic = state["topic"]
    num   = max(1, min(state.get("num_items", 5), 10))

    data = await mcp_client.call_tool("quiz", "generate_quiz", topic=topic, num_questions=num)

    if "error" in data:
        final = _header("ERROR") + f"\n  {data['error']}\n" + "═" * W
        return {**state, "final_response": final, "tool_result": data}

    questions = data.get("questions", [])
    source    = data.get("source", "unknown")

    lines = [_header("QUIZ", f"[{source}]")]
    lines.append(f"  Topic: {topic}   ({len(questions)} questions)\n")

    for i, q in enumerate(questions, 1):
        lines.append(f"  Q{i}. {q['question']}")
        for opt in q.get("options", []):
            marker = "✓" if opt.startswith(q.get("answer", "")) else " "
            lines.append(f"       {marker} {opt}")
        lines.append(f"      💡 {q.get('explanation', '')}\n")

    lines.append("═" * W)
    return {
        **state,
        "final_response": "\n".join(lines),
        "tool_result":    data,
    }


async def flashcard_node(state: AgentState) -> dict:
    """Generate flashcards and display them in a card-style format."""
    topic = state["topic"]
    num   = max(1, min(state.get("num_items", 8), 20))

    data = await mcp_client.call_tool("quiz", "generate_flashcards", topic=topic, num_cards=num)

    if "error" in data:
        final = _header("ERROR") + f"\n  {data['error']}\n" + "═" * W
        return {**state, "final_response": final, "tool_result": data}

    cards  = data.get("flashcards", [])
    source = data.get("source", "unknown")

    lines = [_header("FLASHCARDS", f"[{source}]")]
    lines.append(f"  Topic: {topic}   ({len(cards)} cards)\n")

    for i, card in enumerate(cards, 1):
        lines.append(f"  ┌─ Card {i} {'─' * (W - 12)}┐")
        lines.append(f"  │  FRONT: {card.get('front', '')}")
        lines.append(f"  │  BACK : {card.get('back', '')}")
        lines.append(f"  └{'─' * (W - 4)}┘\n")

    lines.append("═" * W)
    return {
        **state,
        "final_response": "\n".join(lines),
        "tool_result":    data,
    }


_STRIP_FENCE = lambda s: (s or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

_TUTORIAL_PLAN_SYSTEM = (
    "You plan a YouTube learning path. Classify the topic as 'roadmap' or 'list'.\n\n"
    "DECISION RULE:\n"
    "  'roadmap' — ONLY for a BROAD FIELD, discipline, language, or framework that "
    "takes weeks to learn and genuinely spans many distinct sub-topics.\n"
    "  'list' — for a SPECIFIC technique, feature, single concept, or an "
    "'X in Y' implementation task — one concrete thing to do or understand.\n"
    "Ask: 'Could you seriously learn this from a handful of videos?' If yes -> list. "
    "'Does mastering this take a whole course/series across many sub-topics?' -> roadmap.\n\n"
    "Examples:\n"
    "  Generative AI            -> roadmap\n"
    "  Agentic AI               -> roadmap\n"
    "  Machine Learning         -> roadmap\n"
    "  React                    -> roadmap\n"
    "  Data Structures & Algorithms -> roadmap\n"
    "  jwt authentication in node -> list   (a specific implementation)\n"
    "  css flexbox              -> list\n"
    "  binary search            -> list\n"
    "  useEffect hook           -> list\n"
    "  how to center a div      -> list\n"
    "  python decorators        -> list\n\n"
    "Return ONLY JSON: {\"mode\": \"roadmap\" | \"list\", \"subtopics\": [\"...\"]}\n"
    "For roadmap: 4-6 ordered sub-topics from fundamentals → advanced, each a good "
    "search phrase. For list: 1-3 focused search phrases (the topic itself is fine). "
    "No prose, no code fences."
)

_TUTORIAL_WHY_SYSTEM = (
    "You are a study mentor. For each real YouTube resource listed, write ONE short "
    "'why watch this' line (max ~16 words) — what the learner gains, grounded in the "
    "title/channel. Do not invent facts beyond the title. Return ONLY JSON:\n"
    '{\"annotations\": [\"...\", ...]}\n'
    "in the SAME order as the resources, one string per resource."
)


def _plan_tutorial(topic: str) -> tuple[str, list[str]]:
    """Decide roadmap-vs-list and produce the syllabus sub-topics (one cheap call)."""
    try:
        # Quality tier (Groq gpt-oss-120b, still free) — the breadth judgement is
        # too nuanced for the small fast model, which flip-flops all-roadmap /
        # all-list. Annotation below stays on the cheap fast tier.
        raw = complete_prompt(_TUTORIAL_PLAN_SYSTEM, f"Topic: {topic}", tier="quality", json_mode=True)
        data = json.loads(_STRIP_FENCE(raw))
        subs = [str(s).strip() for s in (data.get("subtopics") or []) if str(s).strip()][:6]
        mode = data.get("mode")
        if mode not in ("roadmap", "list"):
            mode = "roadmap" if len(subs) >= 3 else "list"
        return mode, subs
    except Exception as e:  # noqa: BLE001 — degrade to a plain video list
        print(f"[agent] tutorial planning failed ({e}); using plain list.", file=sys.stderr)
        return "list", [topic]


def _annotate_resources(topic: str, resources: list[dict]) -> None:
    """Add a 'why' note to each resource, in place (best-effort, one cheap call)."""
    if not resources:
        return
    listing = "\n".join(
        f"{i + 1}. {r.get('title', '')} — {r.get('channel', '')} [{r.get('type', 'video')}]"
        for i, r in enumerate(resources)
    )
    try:
        raw = complete_prompt(_TUTORIAL_WHY_SYSTEM, f"Topic: {topic}\nResources:\n{listing}",
                              tier="fast", json_mode=True)
        anns = json.loads(_STRIP_FENCE(raw)).get("annotations") or []
        for r, a in zip(resources, anns):
            r["why"] = str(a).strip()
    except Exception as e:  # noqa: BLE001 — annotations are a bonus, not required
        print(f"[agent] tutorial annotation failed ({e}).", file=sys.stderr)


async def tutorial_node(state: AgentState) -> dict:
    """
    Find learning resources — breadth-aware:
      • BROAD topics → a syllabus ROADMAP: ordered sub-topics, each with a real
        video, plus full-course playlists for the whole topic.
      • NARROW topics → a curated list of real videos.
    Every resource is a real yt-dlp result (no hallucinated links), each annotated
    with a "why watch this" note. The two LLM calls run on the free fast tier.
    """
    topic = state["topic"]
    mode, subtopics = await anyio.to_thread.run_sync(_plan_tutorial, topic)

    if mode == "roadmap":
        batch = await mcp_client.call_tool(
            "youtube", "find_tutorials_batch",
            queries=subtopics or [topic], kind="video", per_query=1,
        )
        pl = await mcp_client.call_tool(
            "youtube", "find_tutorial", topic=topic, max_results=3, kind="playlist",
        )
        steps = []
        for i, res in enumerate(batch.get("results", []), start=1):
            items = res.get("items") or []
            steps.append({"step": i, "title": res.get("query", ""), "resource": items[0] if items else None})
        playlists = pl.get("videos") or []

        flat = [s["resource"] for s in steps if s["resource"]] + playlists
        await anyio.to_thread.run_sync(_annotate_resources, topic, flat)

        tool_result = {"topic": topic, "mode": "roadmap", "steps": steps, "playlists": playlists}

        lines = [_header("LEARNING ROADMAP", f"[{topic}]")]
        for s in steps:
            r = s["resource"]
            lines.append(f"  {s['step']}. {s['title']}")
            if r:
                lines.append(f"       ▶ {r.get('title', '')} — {r.get('channel', '')}  ({r.get('duration', '')})")
                lines.append(f"         {r.get('url', '')}")
                if r.get("why"):
                    lines.append(f"         → {r['why']}")
            lines.append("")
        if playlists:
            lines += ["  ── Full-course playlists ──"]
            for p in playlists:
                lines.append(f"     📚 {p.get('title', '')} — {p.get('channel', '')}  ({p.get('duration', '')})")
                lines.append(f"        {p.get('url', '')}")
        lines.append("═" * W)
    else:
        data = await mcp_client.call_tool("youtube", "find_tutorial", topic=topic, max_results=4, kind="video")
        if "error" in data:
            final = _header("ERROR") + f"\n  {data['error']}\n" + "═" * W
            return {**state, "final_response": final, "tool_result": data}
        videos = data.get("videos") or []
        await anyio.to_thread.run_sync(_annotate_resources, topic, videos)
        tool_result = {"topic": topic, "mode": "list", "videos": videos}

        lines = [_header("YOUTUBE TUTORIALS", f"[{topic}]")]
        for i, v in enumerate(videos, 1):
            lines.append(f"  [{i}] {v.get('title', '')} — {v.get('channel', '')}  ({v.get('duration', '')})")
            lines.append(f"       {v.get('url', '')}")
            if v.get("why"):
                lines.append(f"       → {v['why']}")
        lines.append("═" * W)

    return {**state, "final_response": "\n".join(lines), "tool_result": tool_result}


def general_chat_node(state: AgentState) -> dict:
    """Handle greetings, meta-questions, and general conversation directly."""
    user_message = state["user_message"]
    history      = state.get("messages", [])

    recent = history[-6:] if len(history) > 6 else history
    history_text = "\n".join(
        f"  {m['role'].upper()}: {m['content']}" for m in recent
    ) if recent else "(no prior conversation)"

    system = (
        "You are a friendly AI Study Assistant. Answer helpfully and concisely. "
        "You can: answer questions from uploaded notes, generate quizzes and flashcards, "
        "and find YouTube tutorials. If the user asks what you can do, explain this."
    )
    user_msg = f"CONVERSATION:\n{history_text}\n\nUSER: {user_message}"

    try:
        answer = complete_prompt(system, user_msg, tier="quality")
        provider = "router"
    except AllModelsFailedError:
        answer = "I'm sorry, I couldn't reach any LLM provider right now. Please check your API keys."
        provider = "none"

    lines = [_header("ASSISTANT", f"[{provider}]"), "", _wrap(answer, 2), "", "═" * W]
    return {
        **state,
        "final_response": "\n".join(lines),
        "tool_result":    {"answer": answer, "provider": provider},
    }
