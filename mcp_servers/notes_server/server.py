"""
mcp_servers/notes_server/server.py
-----------------------------------
MCP server exposing the RAG pipeline as tools.

Run standalone:
    python mcp_servers/notes_server/server.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "notes-server",
    instructions="Retrieves information from uploaded study material using vector search.",
)


if __name__ == "__main__":
    print("[notes-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
