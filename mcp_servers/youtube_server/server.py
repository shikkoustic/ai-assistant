"""
mcp_servers/youtube_server/server.py
--------------------------------------
MCP server exposing YouTube tutorial search:

  • find_tutorial(topic, max_results=5)
      → Searches YouTube via yt-dlp (no API key needed) and returns
        video metadata as structured JSON

yt-dlp is used in metadata-only mode (no downloads).
All logging goes to stderr so stdout stays clean for the MCP protocol.

Run standalone:
    python mcp_servers/youtube_server/server.py
"""

import sys
import json
import re
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP
import yt_dlp

# YouTube "search results" filter parameter (sp=) that restricts results to
# PLAYLISTS only. This is how we surface full-course playlists for broad topics
# ("Generative AI") instead of single videos.
_PLAYLIST_FILTER = "EgIQAw%3D%3D"

mcp = FastMCP(
    "youtube-server",
    instructions=(
        "Searches YouTube for relevant educational tutorial videos "
        "and returns structured metadata without downloading any content."
    ),
)


_YDL_OPTS = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}


def _fmt_duration(duration_s) -> str:
    if duration_s and isinstance(duration_s, (int, float)):
        duration_s = int(duration_s)
        h, rem = divmod(duration_s, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    return "unknown"


def _search_videos(query: str, max_results: int = 5) -> list[dict]:
    """Search YouTube for VIDEOS (yt-dlp ytsearch, metadata only)."""
    with yt_dlp.YoutubeDL(_YDL_OPTS) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query} tutorial", download=False)

    videos = []
    for entry in (info.get("entries") or []):
        if not entry:
            continue
        vid = entry.get("id", "")
        videos.append({
            "title":    entry.get("title", "No title"),
            "url":      f"https://www.youtube.com/watch?v={vid}",
            "channel":  entry.get("uploader") or entry.get("channel") or "unknown",
            "duration": _fmt_duration(entry.get("duration")),
            "type":     "video",
        })
    return videos


def _search_playlists(query: str, max_results: int = 4) -> list[dict]:
    """Search YouTube for PLAYLISTS (full courses) via the playlist filter URL."""
    url = (
        "https://www.youtube.com/results?search_query="
        + urllib.parse.quote_plus(query)
        + "&sp=" + _PLAYLIST_FILTER
    )
    with yt_dlp.YoutubeDL({**_YDL_OPTS, "playlistend": max_results}) as ydl:
        info = ydl.extract_info(url, download=False)

    playlists = []
    for entry in (info.get("entries") or []):
        if not entry:
            continue
        purl = entry.get("url") or ""
        if "list=" not in purl:
            continue
        count = entry.get("playlist_count") or entry.get("video_count")
        playlists.append({
            "title":    entry.get("title", "No title"),
            "url":      purl if purl.startswith("http") else f"https://www.youtube.com/{purl}",
            "channel":  entry.get("uploader") or entry.get("channel") or "unknown",
            "duration": f"{count} videos" if count else "playlist",
            "type":     "playlist",
        })
        if len(playlists) >= max_results:
            break
    return playlists


def _search(query: str, max_results: int, kind: str) -> list[dict]:
    return _search_playlists(query, max_results) if kind == "playlist" else _search_videos(query, max_results)


@mcp.tool()
def find_tutorial(topic: str, max_results: int = 5, kind: str = "video") -> str:
    """
    Search YouTube for educational tutorial videos (or playlists) on a topic.

    kind="video" (default) returns individual videos; kind="playlist" returns
    full-course playlists — used for broad topics that no single video covers.

    Uses yt-dlp in metadata-only mode — no downloads, no API key required.
    Appends 'tutorial' to your query to bias results toward instructional content.

    Returns a JSON object:
    {
      "topic": str,
      "query_used": str,
      "videos": [
        {
          "title":    str,
          "url":      str,
          "channel":  str,
          "duration": str,   // "mm:ss" or "hh:mm:ss"
          "video_id": str
        }
      ]
    }

    Args:
        topic:       Topic or concept to search for (e.g. "LSTM neural networks").
        max_results: Max number of videos to return (default 5, max 10).
    """
    max_results = min(max(max_results, 1), 10)
    print(f"[youtube-server] find_tutorial: '{topic}' kind={kind} (max {max_results})", file=sys.stderr)

    try:
        items = _search(topic, max_results, kind)
        print(f"[youtube-server] Found {len(items)} {kind}(s)", file=sys.stderr)
        return json.dumps({"topic": topic, "kind": kind, "videos": items}, indent=2)
    except Exception as e:
        print(f"[youtube-server] Error: {e}", file=sys.stderr)
        return json.dumps({"error": str(e), "topic": topic, "videos": []})


@mcp.tool()
def find_tutorials_batch(queries: list[str], kind: str = "video", per_query: int = 1) -> str:
    """
    Run several YouTube searches in ONE call — used to fetch a real resource for
    each step of a learning roadmap without many round-trips.

    Args:
        queries:   List of search queries (e.g. the roadmap's sub-topics).
        kind:      "video" or "playlist".
        per_query: How many results to return per query (default 1).

    Returns JSON: {"results": [{"query": str, "items": [ {title,url,channel,duration,type} ]}]}
    """
    per_query = min(max(per_query, 1), 5)
    out = []
    for q in (queries or [])[:8]:
        try:
            items = _search(q, per_query, kind)
        except Exception as e:  # noqa: BLE001 — one failed query shouldn't kill the batch
            print(f"[youtube-server] batch query '{q}' failed: {e}", file=sys.stderr)
            items = []
        out.append({"query": q, "items": items})
    print(f"[youtube-server] batch: {len(out)} quer(y/ies), kind={kind}", file=sys.stderr)
    return json.dumps({"results": out}, indent=2)


if __name__ == "__main__":
    print("[youtube-server] Starting on stdio transport…", file=sys.stderr)
    mcp.run(transport="stdio")
