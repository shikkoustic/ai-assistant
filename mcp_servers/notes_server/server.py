"""
mcp_servers/notes_server/server.py
-----------------------------------
MCP server exposing the RAG pipeline as tools.
"""

import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from mcp.server.fastmcp import FastMCP
from retrieval.query import retrieve

mcp = FastMCP("notes-server", instructions="Retrieves information from uploaded study material.")


@mcp.tool()
def get_relevant_chunks(query: str, top_k: int = 4) -> str:
    """Retrieve the most semantically similar text chunks from the knowledge base."""
    top_k = min(top_k, 10)
    print(f"[notes-server] get_relevant_chunks: '{query}' (k={top_k})", file=sys.stderr)
    try:
        chunks = retrieve(query, k=top_k)
    except Exception as e:
        return json.dumps({"error": f"Retrieval failed: {e}"})
    if not chunks:
        return json.dumps({"chunks": [], "message": "No relevant chunks found."})
    return json.dumps({"chunks": chunks}, indent=2)


if __name__ == "__main__":
    print("[notes-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
