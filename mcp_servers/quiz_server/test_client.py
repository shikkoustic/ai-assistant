"""
mcp_servers/quiz_server/test_client.py
----------------------------------------
Tests generate_quiz and generate_flashcards via proper MCP protocol.

Run from the project root:
    python mcp_servers/quiz_server/test_client.py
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

TEST_TOPIC = "LSTM stock price prediction"


async def main() -> None:
    print("=" * 60)
    print("  Quiz MCP Server — Test Client")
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

            # ── Test 1: generate_quiz ─────────────────────────────────────
            print("─" * 60)
            print(f"TEST 1 — generate_quiz('{TEST_TOPIC}', num_questions=3)")
            print("─" * 60)
            result = await session.call_tool(
                "generate_quiz",
                arguments={"topic": TEST_TOPIC, "num_questions": 3},
            )
            data = json.loads(result.content[0].text)
            if "error" in data:
                print(f"  ⚠ Error: {data['error']}")
            else:
                print(f"  Source   : {data['source']}")
                print(f"  Questions: {len(data['questions'])}")
                for i, q in enumerate(data["questions"], 1):
                    print(f"\n  Q{i}. {q['question']}")
                    for opt in q["options"]:
                        marker = "✓" if opt.startswith(q["answer"]) else " "
                        print(f"       {marker} {opt}")
                    print(f"      Explanation: {q.get('explanation', '')}")

            # ── Test 2: generate_flashcards ───────────────────────────────
            print("\n" + "─" * 60)
            print(f"TEST 2 — generate_flashcards('{TEST_TOPIC}', num_cards=4)")
            print("─" * 60)
            result = await session.call_tool(
                "generate_flashcards",
                arguments={"topic": TEST_TOPIC, "num_cards": 4},
            )
            data = json.loads(result.content[0].text)
            if "error" in data:
                print(f"  ⚠ Error: {data['error']}")
            else:
                print(f"  Source    : {data['source']}")
                print(f"  Flashcards: {len(data['flashcards'])}")
                for i, card in enumerate(data["flashcards"], 1):
                    print(f"\n  Card {i}")
                    print(f"    FRONT: {card['front']}")
                    print(f"    BACK : {card['back']}")

    print("\n" + "=" * 60)
    print("  Quiz Server test complete ✓")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
