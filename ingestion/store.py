"""
ingestion/store.py
------------------
Manages the Chroma vector store.

Responsibilities:
- Connect to a shared ChromaDB server and open the collection.
- Upsert embedded chunks (idempotent: re-ingesting the same PDF
  won't create duplicate chunks because IDs are deterministic).
- Expose a raw collection handle for the retrieval layer.

Why a server (not an on-disk PersistentClient)?
    The app runs across multiple processes — the FastAPI server writes
    (PDF upload + web fallback), while the notes/quiz MCP servers read.
    ChromaDB's PersistentClient is single-process only: a long-running
    reader never sees another process's writes through its in-memory
    vector index. Routing every process through one shared server
    (chromadb.HttpClient) keeps all of them consistent.

Start the server with:
    chroma run --path ./chroma_db --host 127.0.0.1 --port 8001

Host/port are read from CHROMA_HOST / CHROMA_PORT (defaults below).
"""

from __future__ import annotations

import os
import sys
import chromadb

# ── connection & collection name ──────────────────────────────────────────────
CHROMA_HOST     = os.environ.get("CHROMA_HOST", "127.0.0.1")
CHROMA_PORT     = int(os.environ.get("CHROMA_PORT", "8001"))
COLLECTION_NAME = "study_materials"
# ─────────────────────────────────────────────────────────────────────────────

_client = None
_collection = None


def _get_collection():
    """Return (and lazily open) the Chroma collection on the shared server."""
    global _client, _collection
    if _collection is None:
        try:
            _client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
            _client.heartbeat()   # fail fast (and clearly) if the server is down
        except Exception as e:
            raise RuntimeError(
                f"Cannot reach the ChromaDB server at {CHROMA_HOST}:{CHROMA_PORT}. "
                f"Start it first, e.g.:\n"
                f"    chroma run --path ./chroma_db --host {CHROMA_HOST} --port {CHROMA_PORT}\n"
                f"(underlying error: {e})"
            ) from e
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        print(f"[store] Connected to Chroma server at {CHROMA_HOST}:{CHROMA_PORT} "
              f"(collection '{COLLECTION_NAME}')", file=sys.stderr)
    return _collection


def upsert_chunks(chunks: list[dict]) -> None:
    """
    Insert or update chunks in Chroma.

    Each chunk gets a deterministic ID based on its source filename and
    chunk_index. Before writing, every existing chunk for the sources present
    in *chunks* is deleted, so re-ingesting an *edited* document (which may now
    produce fewer chunks) can't leave stale, orphaned higher-index chunks
    behind — plain upsert only overwrites matching IDs, it never removes ones
    that vanished. This makes re-ingestion truly idempotent.

    Args:
        chunks: Embedded chunk dicts — must contain 'embedding' key.
    """
    if not chunks:
        print("[store] No chunks to upsert — skipping.", file=sys.stderr)
        return

    collection = _get_collection()

    # Clear any prior chunks for these sources first (see docstring).
    sources = sorted({chunk["source"] for chunk in chunks})
    for src in sources:
        try:
            collection.delete(where={"source": src})
        except Exception as e:  # noqa: BLE001 — best-effort cleanup, never fatal
            print(f"[store] Warning: could not clear old chunks for '{src}': {e}",
                  file=sys.stderr)

    ids        = []
    embeddings = []
    documents  = []
    metadatas  = []

    for chunk in chunks:
        chunk_id = f"{chunk['source']}__chunk_{chunk['chunk_index']}"
        ids.append(chunk_id)
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        metadatas.append({
            "source":      chunk["source"],
            "page":        chunk["page"],
            "chunk_index": chunk["chunk_index"],
        })

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    print(f"[store] Upserted {len(ids)} chunks into '{COLLECTION_NAME}'", file=sys.stderr)


def get_collection():
    """Public accessor for the retrieval layer."""
    return _get_collection()


def collection_stats() -> dict:
    """Return basic stats about the collection (useful for debugging)."""
    col = _get_collection()
    count = col.count()
    return {"collection": COLLECTION_NAME, "total_chunks": count}
