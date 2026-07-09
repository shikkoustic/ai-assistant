"""
mcp_servers/notes_server/server.py
-----------------------------------
MCP server exposing the RAG pipeline as two tools:

  • get_relevant_chunks(query, top_k=4)
      → Raw chunk retrieval from Chroma (Phase 1 logic)

  • answer_from_notes(query, top_k=4)
      → Full grounded LLM answer with source citations (Phase 2 logic)

Run standalone:
    python mcp_servers/notes_server/server.py

The server communicates over stdio (JSON-RPC), so stdout must stay
clean — all logging goes to stderr.
"""

import sys
import json
from pathlib import Path

# ── make project root importable regardless of cwd ───────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from mcp.server.fastmcp import FastMCP
from retrieval.query    import retrieve
from llm.generator      import generate_answer

# ─────────────────────────────────────────────────────────────────────────────
mcp = FastMCP(
    "notes-server",
    instructions=(
        "Retrieves information from uploaded study material using vector search "
        "and generates grounded answers via RAG."
    ),
)


@mcp.tool()
def get_relevant_chunks(query: str, top_k: int = 4) -> str:
    """
    Retrieve the most semantically similar text chunks from the knowledge base.

    Returns a JSON object of the form {"chunks": [...]}, where each chunk has
    text, source filename, page number, similarity score, and chunk ID. Use
    this when you need raw context rather than a synthesised answer.

    Args:
        query:  The search query or question.
        top_k:  Number of chunks to retrieve (default 4, max 10).
    """
    top_k = min(top_k, 10)
    print(f"[notes-server] get_relevant_chunks: '{query}' (k={top_k})", file=sys.stderr)

    try:
        chunks = retrieve(query, k=top_k)
    except Exception as e:  # noqa: BLE001 — e.g. Chroma unreachable / bad query
        return json.dumps({"error": f"Retrieval failed: {e}"})

    if not chunks:
        return json.dumps({"chunks": [], "message": "No relevant chunks found. The collection may be empty."})

    return json.dumps({"chunks": chunks}, indent=2)


@mcp.tool()
def answer_from_notes(query: str, top_k: int = 4) -> str:
    """
    Answer a question using RAG: retrieve relevant chunks, then generate a
    grounded answer that cites its sources. The LLM is instructed to say
    'not found in the provided material' if the context doesn't cover the question.

    Returns a JSON object with 'answer', 'provider' (groq/gemini), and 'sources'.

    Args:
        query:  The question to answer.
        top_k:  Number of context chunks to use (default 4).
    """
    print(f"[notes-server] answer_from_notes: '{query}'", file=sys.stderr)

    try:
        chunks = retrieve(query, k=top_k)
        result = generate_answer(query, chunks)
        return json.dumps({
            "answer":   result.answer,
            "provider": result.provider,
            "sources":  result.sources,
        }, indent=2)
    except Exception as e:  # noqa: BLE001 — retrieval or generation failure
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    print("[notes-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
