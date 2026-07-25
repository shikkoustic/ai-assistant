"""
ingestion/doc_store.py
----------------------
On-disk store for per-document metadata (the study outline).

The vector store (Chroma) holds the document's *chunks*; this holds the
document-level structure produced by ingestion/outline.py — title, summary, and
the ordered list of study sections. It's plain JSON on disk (one file per
document, keyed by a hash of the source name) written by the API on upload and
read back by the "study this document" view.

Kept separate from Chroma on purpose: an outline is navigational metadata, not
an embedding, and a small JSON file is the right tool. The directory is
gitignored like chroma_db/.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_META_DIR = os.path.join(_ROOT, "doc_meta")
_lock = threading.Lock()


def _path_for(source: str) -> str:
    # Hash the source so any filename / youtube id maps to a safe path; the real
    # source is stored inside the JSON.
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]
    return os.path.join(_META_DIR, f"{digest}.json")


def save_document_meta(source: str, outline: dict) -> None:
    """Persist a document's outline. Best-effort — never raises."""
    record = {"source": source, **outline}
    try:
        with _lock:
            os.makedirs(_META_DIR, exist_ok=True)
            tmp = _path_for(source) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            os.replace(tmp, _path_for(source))   # atomic swap
    except Exception as e:  # noqa: BLE001
        print(f"[doc_store] could not save meta for '{source}': {e}", file=sys.stderr)


def load_document_meta(source: str) -> dict | None:
    """Return a document's stored outline record, or None if absent."""
    path = _path_for(source)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"[doc_store] could not read meta for '{source}': {e}", file=sys.stderr)
        return None


def list_documents_meta() -> dict[str, dict]:
    """Return {source: record} for every stored document outline."""
    out: dict[str, dict] = {}
    if not os.path.isdir(_META_DIR):
        return out
    for name in os.listdir(_META_DIR):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(_META_DIR, name), "r", encoding="utf-8") as f:
                rec = json.load(f)
            if isinstance(rec, dict) and rec.get("source"):
                out[rec["source"]] = rec
        except Exception:  # noqa: BLE001 — skip a corrupt file, don't fail the list
            continue
    return out


def delete_document_meta(source: str) -> bool:
    """Remove a document's stored outline. Returns True if it existed."""
    path = _path_for(source)
    with _lock:
        if os.path.exists(path):
            try:
                os.remove(path)
                return True
            except Exception as e:  # noqa: BLE001
                print(f"[doc_store] could not delete meta for '{source}': {e}", file=sys.stderr)
    return False
