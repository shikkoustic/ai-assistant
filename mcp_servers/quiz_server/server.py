"""
mcp_servers/quiz_server/server.py
----------------------------------
MCP server exposing quiz and flashcard generation tools:

  • generate_quiz(topic, num_questions=5)
      → Retrieves relevant chunks → prompts LLM for MCQs as JSON

  • generate_flashcards(topic, num_cards=8)
      → Retrieves relevant chunks → prompts LLM for front/back pairs as JSON

Both tools work even if no notes are uploaded — the LLM falls back to
general knowledge, clearly labelled in the response.

Run standalone:
    python mcp_servers/quiz_server/server.py
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from mcp.server.fastmcp import FastMCP
from retrieval.query    import retrieve
from llm.router         import complete_prompt, AllModelsFailedError

mcp = FastMCP(
    "quiz-server",
    instructions=(
        "Generates quizzes and flashcards from uploaded study material "
        "using LLM-powered question generation."
    ),
)


# ── shared helpers ────────────────────────────────────────────────────────────

def _build_context(topic: str, top_k: int = 6) -> tuple[str, bool]:
    """
    Retrieve relevant chunks for a topic.
    Returns (context_text, has_material).
    """
    chunks = retrieve(topic, k=top_k)
    if not chunks:
        return "", False

    blocks = []
    for c in chunks:
        blocks.append(
            f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}"
        )
    return "\n\n---\n\n".join(blocks), True


def _call_llm_json(system_prompt: str, user_message: str) -> dict:
    """
    Generate JSON via the model router (quality tier, json_mode) and parse it.

    Some free models still wrap JSON in markdown fences despite json_mode, so we
    strip those before parsing. Raises RuntimeError if all providers are
    exhausted or the response isn't valid JSON, which the tools convert into a
    structured {"error": ...} response.
    """
    try:
        raw = complete_prompt(system_prompt, user_message, tier="quality", json_mode=True)
    except AllModelsFailedError as e:
        raise RuntimeError(f"All LLM providers failed: {e}") from e

    # Strip any markdown code fences a model added despite json_mode.
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"LLM returned invalid JSON: {e}") from e


# ── tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
def generate_quiz(topic: str, num_questions: int = 5) -> str:
    """
    Generate multiple-choice quiz questions about a topic.

    Retrieves relevant chunks from uploaded notes (if available), then uses
    an LLM to generate exactly num_questions MCQs with four options,
    the correct answer, and a brief explanation.

    Returns a JSON object:
    {
      "topic": str,
      "source": "notes" | "general_knowledge",
      "questions": [
        {
          "question": str,
          "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
          "answer": "A" | "B" | "C" | "D",
          "explanation": str
        }
      ]
    }

    Args:
        topic:         Topic or concept to generate questions about.
        num_questions: Number of MCQs to generate (default 5, max 10).
    """
    num_questions = min(max(num_questions, 1), 10)
    print(f"[quiz-server] generate_quiz: '{topic}' ({num_questions} Qs)", file=sys.stderr)

    try:
        context, has_material = _build_context(topic)
    except Exception as e:  # noqa: BLE001 — e.g. Chroma unreachable
        return json.dumps({"error": f"Could not retrieve study material: {e}"})
    source_label = "notes" if has_material else "general_knowledge"

    context_section = (
        f"STUDY MATERIAL:\n\n{context}"
        if has_material
        else "No specific study material found for this topic. Use your general knowledge."
    )

    system_prompt = (
        "You are a quiz generator. Your output must be valid JSON only — "
        "no markdown, no prose, no code fences."
    )

    user_message = f"""{context_section}

---

Generate exactly {num_questions} multiple-choice quiz questions about "{topic}".

Return a single JSON object matching this schema exactly:
{{
  "questions": [
    {{
      "question": "...",
      "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
      "answer": "A",
      "explanation": "One sentence explaining why this is correct."
    }}
  ]
}}

Rules:
- Each question must have exactly 4 options labelled A) through D)
- "answer" must be exactly one of: "A", "B", "C", "D"
- Questions must be directly about "{topic}"
- Return ONLY the JSON object — nothing else"""

    try:
        result = _call_llm_json(system_prompt, user_message)
        return json.dumps({
            "topic":     topic,
            "source":    source_label,
            "questions": result.get("questions", []),
        }, indent=2)
    except Exception as e:  # noqa: BLE001 — always return a structured error
        return json.dumps({"error": str(e)})


@mcp.tool()
def generate_flashcards(topic: str, num_cards: int = 8) -> str:
    """
    Generate study flashcards (front/back pairs) about a topic.

    Retrieves relevant chunks from uploaded notes (if available), then uses
    an LLM to generate concise flashcards suitable for active recall practice.

    Returns a JSON object:
    {
      "topic": str,
      "source": "notes" | "general_knowledge",
      "flashcards": [
        { "front": str, "back": str }
      ]
    }

    Args:
        topic:     Topic or concept to generate flashcards for.
        num_cards: Number of flashcards to generate (default 8, max 20).
    """
    num_cards = min(max(num_cards, 1), 20)
    print(f"[quiz-server] generate_flashcards: '{topic}' ({num_cards} cards)", file=sys.stderr)

    try:
        context, has_material = _build_context(topic)
    except Exception as e:  # noqa: BLE001 — e.g. Chroma unreachable
        return json.dumps({"error": f"Could not retrieve study material: {e}"})
    source_label = "notes" if has_material else "general_knowledge"

    context_section = (
        f"STUDY MATERIAL:\n\n{context}"
        if has_material
        else "No specific study material found for this topic. Use your general knowledge."
    )

    system_prompt = (
        "You are a flashcard generator. Your output must be valid JSON only — "
        "no markdown, no prose, no code fences."
    )

    user_message = f"""{context_section}

---

Generate exactly {num_cards} flashcards about "{topic}" for active recall study.

Return a single JSON object matching this schema exactly:
{{
  "flashcards": [
    {{
      "front": "A concise question or term (≤15 words)",
      "back": "A clear, direct answer or definition (≤40 words)"
    }}
  ]
}}

Rules:
- "front" should be a question or key term that prompts recall
- "back" should be the direct answer, definition, or key fact
- Cards must be directly relevant to "{topic}"
- Return ONLY the JSON object — nothing else"""

    try:
        result = _call_llm_json(system_prompt, user_message)
        return json.dumps({
            "topic":      topic,
            "source":     source_label,
            "flashcards": result.get("flashcards", []),
        }, indent=2)
    except Exception as e:  # noqa: BLE001 — always return a structured error
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    print("[quiz-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
