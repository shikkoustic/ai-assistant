"""
mcp_servers/notes_server/test_client.py
----------------------------------------
Spins up the notes MCP server as a subprocess and calls both tools
via the official MCP client — a real end-to-end MCP protocol test.

Run from the project root:
    python mcp_servers/notes_server/test_client.py
"""

import asyncio
import json
import sys
import os
from pathlib import Path

ROOT       = Path(__file__).resolve().parent.parent.parent
SERVER_PY  = Path(__file__).resolve().parent / "server.py"

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    print("=" * 60)
    print("  Notes MCP Server — Test Client")
    print("=" * 60)

    server_params = StdioServerParameters(
        command=sys.executable,        # same python / venv as this script
        args=[str(SERVER_PY)],
        cwd=str(ROOT),                 # project root so imports resolve
        env={**os.environ},            # pass .env-loaded vars through
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # ── list available tools ──────────────────────────────────────
            tools_response = await session.list_tools()
            print(f"\n✓ Connected. Tools available: "
                  f"{[t.name for t in tools_response.tools]}\n")

            # ── Test 1: get_relevant_chunks ───────────────────────────────
            print("─" * 60)
            print("TEST 1 — get_relevant_chunks('data structures')")
            print("─" * 60)
            result = await session.call_tool(
                "get_relevant_chunks",
                arguments={"query": "data structures", "top_k": 3},
            )
            data = json.loads(result.content[0].text)
            chunks = data.get("chunks", [])
            print(f"  Returned {len(chunks)} chunk(s)")
            for c in chunks:
                print(f"  [{c['rank']}] Score {c['score']:.4f} | "
                      f"{c['source']} p.{c['page']} | "
                      f"{c['text'][:80]}…")

            # ── Test 2: answer_from_notes ─────────────────────────────────
            print("\n" + "─" * 60)
            print("TEST 2 — answer_from_notes('What model gave the best results?')")
            print("─" * 60)
            result = await session.call_tool(
                "answer_from_notes",
                arguments={"query": "What model gave the best results and what was its RMSE?"},
            )
            data = json.loads(result.content[0].text)
            if "error" in data:
                print(f"  ⚠ Error: {data['error']}")
            else:
                print(f"  Provider : {data['provider']}")
                print(f"  Answer   : {data['answer']}")
                print(f"  Sources  : {len(data['sources'])} chunks cited")

    print("\n" + "=" * 60)
    print("  Notes Server test complete ✓")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
