"""
agent/mcp_client.py
--------------------
Persistent MCP stdio client manager.

The agent talks to the three MCP servers under mcp_servers/ over the real
Model Context Protocol (JSON-RPC over stdio) instead of importing their
@mcp.tool() functions as plain Python — the same pattern already proven by
mcp_servers/*/test_client.py, just kept alive for the life of the process
instead of reconnecting per call.

Usage:
    from agent.mcp_client import mcp_client

    await mcp_client.start()          # once, at process/app startup
    data = await mcp_client.call_tool("quiz", "generate_quiz", topic="LSTMs")
    await mcp_client.stop()           # once, at shutdown
"""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent

_SERVER_SCRIPTS = {
    "notes":   ROOT / "mcp_servers" / "notes_server"   / "server.py",
    "quiz":    ROOT / "mcp_servers" / "quiz_server"    / "server.py",
    "youtube": ROOT / "mcp_servers" / "youtube_server"  / "server.py",
}


class MCPClientManager:
    """Owns one persistent stdio ClientSession per MCP server."""

    def __init__(self) -> None:
        self._stack: AsyncExitStack | None = None
        self._sessions: dict[str, ClientSession] = {}

    async def start(self) -> None:
        """Spawn all three MCP servers and initialize their sessions."""
        if self._stack is not None:
            return   # already started

        self._stack = AsyncExitStack()
        for name, script in _SERVER_SCRIPTS.items():
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(script)],
                cwd=str(ROOT),
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[name] = session
            print(f"[mcp_client] Connected to '{name}' server", file=sys.stderr)

    async def stop(self) -> None:
        """Tear down all MCP server subprocesses and sessions."""
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._sessions.clear()

    async def call_tool(self, server: str, tool: str, **kwargs) -> dict:
        """
        Call *tool* on *server* with keyword arguments, returning the parsed
        JSON result. All three servers return a single JSON string as their
        tool result, matching the existing test_client.py convention.
        """
        if server not in self._sessions:
            raise RuntimeError(
                f"MCP server '{server}' is not connected. "
                "Call mcp_client.start() before making tool calls."
            )
        session = self._sessions[server]
        result = await session.call_tool(tool, arguments=kwargs)
        text = result.content[0].text
        return json.loads(text)


# Module-level singleton shared by the agent nodes and both entrypoints.
mcp_client = MCPClientManager()
