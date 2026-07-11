"""
mcp_servers/youtube_server/server.py
--------------------------------------
MCP server exposing YouTube tutorial search via yt-dlp.
"""

import sys, json, urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP
import yt_dlp

mcp = FastMCP("youtube-server", instructions="Searches YouTube for tutorial videos.")

_YDL_OPTS = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}

def _fmt_duration(duration_s) -> str:
    if duration_s and isinstance(duration_s, (int, float)):
        duration_s = int(duration_s)
        h, rem = divmod(duration_s, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    return "unknown"

def _search_videos(query: str, max_results: int = 5) -> list[dict]:
    with yt_dlp.YoutubeDL(_YDL_OPTS) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query} tutorial", download=False)
    videos = []
    for entry in (info.get("entries") or []):
        if not entry: continue
        vid = entry.get("id", "")
        videos.append({
            "title": entry.get("title", "No title"),
            "url": f"https://www.youtube.com/watch?v={vid}",
            "channel": entry.get("uploader") or entry.get("channel") or "unknown",
            "duration": _fmt_duration(entry.get("duration")),
            "type": "video",
        })
    return videos


@mcp.tool()
def find_tutorial(topic: str, max_results: int = 5) -> str:
    """Search YouTube for tutorial videos on a topic."""
    max_results = min(max(max_results, 1), 10)
    print(f"[youtube-server] find_tutorial: '{topic}' (max {max_results})", file=sys.stderr)
    try:
        items = _search_videos(topic, max_results)
        return json.dumps({"topic": topic, "videos": items}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "topic": topic, "videos": []})


if __name__ == "__main__":
    print("[youtube-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
