"""
mcp_servers/youtube_server/test_client.py
------------------------------------------
Tests find_tutorial via proper MCP protocol.

Run from the project root:
    python mcp_servers/youtube_server/test_client.py
"""

import asyncio
import json
import sys
import os
from pathlib import Path

ROOT      = Path(__file__).resolve().parent.parent.parent
SERVER_PY = Path(__file__).resolve().parent / "server.py"

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TEST_TOPIC = "LSTM neural network stock prediction"


async def main() -> None:
    print("=" * 60)
    print("  YouTube MCP Server — Test Client")
    print("=" * 60)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PY)],
        cwd=str(ROOT),
        env={**os.environ},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_response = await session.list_tools()
            print(f"\n✓ Connected. Tools: {[t.name for t in tools_response.tools]}\n")

            # ── Test: find_tutorial ───────────────────────────────────────
            print("─" * 60)
            print(f"TEST — find_tutorial('{TEST_TOPIC}', max_results=5)")
            print("─" * 60)
            result = await session.call_tool(
                "find_tutorial",
                arguments={"topic": TEST_TOPIC, "max_results": 5},
            )
            data = json.loads(result.content[0].text)

            if "error" in data:
                print(f"  ⚠ Error: {data['error']}")
            else:
                print(f"  Query used : '{data['query_used']}'")
                print(f"  Found      : {len(data['videos'])} video(s)\n")
                for i, v in enumerate(data["videos"], 1):
                    print(f"  [{i}] {v['title']}")
                    print(f"       Channel  : {v['channel']}")
                    print(f"       Duration : {v['duration']}")
                    print(f"       URL      : {v['url']}")
                    print()

    print("=" * 60)
    print("  YouTube Server test complete ✓")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
