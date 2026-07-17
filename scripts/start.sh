#!/usr/bin/env bash
#
# scripts/start.sh
# ----------------
# Brings up the full backend in one command:
#   1. the shared ChromaDB server (so all processes see the same vector store)
#   2. the FastAPI app (which in turn spawns the notes/quiz/youtube MCP servers)
#
# The Chroma server is reused if it's already running. If this script started
# it, it's stopped again on exit.
#
# Usage:  ./scripts/start.sh
#
set -euo pipefail

# Run from the project root regardless of where the script is invoked
cd "$(dirname "$0")/.."

# Activate the venv if present
[ -f .venv/bin/activate ] && source .venv/bin/activate

CHROMA_HOST="${CHROMA_HOST:-127.0.0.1}"
CHROMA_PORT="${CHROMA_PORT:-8001}"

heartbeat() {
  python - <<PY 2>/dev/null
import chromadb
chromadb.HttpClient(host="${CHROMA_HOST}", port=${CHROMA_PORT}).heartbeat()
PY
}

CHROMA_PID=""
cleanup() {
  # Only stop Chroma if THIS script started it
  [ -n "${CHROMA_PID}" ] && kill "${CHROMA_PID}" 2>/dev/null || true
}
trap cleanup EXIT

if heartbeat; then
  echo "[start] ChromaDB already running on ${CHROMA_HOST}:${CHROMA_PORT} — reusing it."
else
  echo "[start] launching ChromaDB server on ${CHROMA_HOST}:${CHROMA_PORT} ..."
  chroma run --path ./chroma_db --host "${CHROMA_HOST}" --port "${CHROMA_PORT}" \
    > /tmp/chroma_server.log 2>&1 &
  CHROMA_PID=$!
  for _ in $(seq 1 40); do
    heartbeat && break
    sleep 0.5
  done
  if ! heartbeat; then
    echo "[start] ERROR: ChromaDB did not come up. See /tmp/chroma_server.log" >&2
    exit 1
  fi
  echo "[start] ChromaDB ready (pid ${CHROMA_PID})."
fi

echo "[start] launching FastAPI on :8000 (Ctrl+C to stop) ..."
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
