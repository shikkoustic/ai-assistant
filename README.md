# AI Study Assistant

A RAG-powered study tool: ingest PDFs (or YouTube transcripts), ask
questions grounded in that material, generate quizzes and flashcards, and
find tutorial videos — via a LangGraph agent that talks to real MCP
servers over stdio.

## Architecture

```
                     ┌────────────┐        ┌───────────────────┐
   PDF / YouTube ───▶│ ingestion/ │──────▶ │  chroma_db/        │
                     └────────────┘        │  (Chroma vector DB) │
                                            └───────────┬────────┘
                                                         │
   ┌──────────────┐        ┌──────────────┐             │
   │ main.py chat │        │ api/server.py │◀────────────┘
   │   (CLI)      │        │  (FastAPI)    │◀── frontend/ (React)
   └──────┬───────┘        └──────┬───────┘
          │                       │
          └──────────┬────────────┘
                      ▼
              agent/graph.py (LangGraph)
                      │
        planner → intent routing → tool nodes
                      │
                      ▼
            agent/mcp_client.py
     (persistent MCP stdio sessions)
                      │
     ┌────────────────┼────────────────────┐
     ▼                ▼                    ▼
mcp_servers/     mcp_servers/        mcp_servers/
notes_server/    quiz_server/        youtube_server/
```

- **`ingestion/`** — PDF text extraction (`pdfplumber`), chunking
  (LangChain's `RecursiveCharacterTextSplitter`), embedding
  (`all-MiniLM-L6-v2`, local, no API key), and upserts into a shared
  ChromaDB collection (`study_materials`, cosine similarity). Every process
  talks to one **Chroma server** over HTTP (`chromadb.HttpClient`), not an
  on-disk `PersistentClient` — see "Why a Chroma server?" below.
- **`retrieval/`** — embeds a query and fetches the top-k most similar
  chunks.
- **`llm/`** — Groq (primary) / Gemini (fallback) chat clients, prompt
  construction, and RAG answer generation.
- **`mcp_servers/`** — three real MCP servers (stdio/JSON-RPC transport),
  each independently runnable (`python mcp_servers/<name>/server.py`) and
  independently testable (`python mcp_servers/<name>/test_client.py`):
  - **`notes_server`** — `get_relevant_chunks`, `answer_from_notes` (RAG).
  - **`quiz_server`** — `generate_quiz`, `generate_flashcards`.
  - **`youtube_server`** — `find_tutorial` (yt-dlp search, no API key).
- **`agent/`** — a LangGraph state machine. `planner.py` classifies intent
  (Groq → Gemini → keyword heuristic fallback); `nodes.py` routes to the
  right MCP tool call (or, for general chat, a direct LLM call);
  `mcp_client.py` owns the three persistent MCP stdio sessions used by
  every tool node.
- **`api/server.py`** — the canonical orchestration layer: a FastAPI app
  exposing `/upload`, `/chat`, `/documents`. Starts/stops the MCP sessions
  once per process (`lifespan`) rather than per request.
- **`frontend/`** — a Vite + React chat UI that talks to the API. Conversations
  persist in the browser's `localStorage` (survive refresh), with a clickable
  sidebar history, New Chat, and per-chat delete; each turn sends its recent
  history to the API so context is kept even across a server restart. The
  topbar's model pill is a dropdown that switches between **StudyAI** and
  **Research Agent** mode.
- **`main.py`** — a thin CLI over the same modules the API uses (no
  duplicated orchestration logic).
- **`research_agent/`** — a second, independent multi-agent pipeline: Planner
  → multi-angle web Search (Tavily) → Researcher → Critic (retry loop) →
  Analyst → Writer, producing a cited Markdown report for any topic. Fully
  synchronous/blocking by design; **`research/service.py`** runs it in a
  background thread per session (in-memory, not persisted across a backend
  restart — see "Research Agent mode" below) and the frontend polls
  `GET /research/{id}` for live progress and the final report.

## Setup

```bash
cd "AI Assistant"
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # fill in GROQ_API_KEY, GEMINI_API_KEY, TAVILY_API_KEY
```

> First run downloads the `all-MiniLM-L6-v2` model (~90 MB, cached after that).
> `TAVILY_API_KEY` (free tier at https://tavily.com/) is only needed for
> Research Agent mode — the core study assistant works without it.

### Start the Chroma server (required)

Everything — the CLI, the API, and the MCP servers — reads and writes the
vector store through a shared Chroma server, so start it first:

```bash
chroma run --path ./chroma_db --host 127.0.0.1 --port 8001
```

Leave it running in its own terminal. Host/port can be overridden with
`CHROMA_HOST` / `CHROMA_PORT` (see `.env.example`).

## Usage

### API + frontend (one command)

```bash
./scripts/start.sh          # starts Chroma (if needed) + the FastAPI app
cd frontend && npm install && npm run dev
```

`scripts/start.sh` brings up the Chroma server (reusing it if already running)
and then the API, which spawns the notes/quiz/youtube MCP servers.

### CLI

```bash
# (Chroma server must be running — see above.)

# Ingest a PDF
python main.py ingest path/to/notes.pdf

# Raw retrieval + grounded answer (bypasses the agent/MCP layer — good for
# debugging the ingestion/retrieval pipeline in isolation)
python main.py query

# Ingest, then immediately query
python main.py ingest path/to/notes.pdf --query

# Full agent chat — quizzes, flashcards, tutorials, web fallback, all via
# the real MCP servers
python main.py chat

# Collection stats
python main.py stats
```

### Running the backend manually (instead of `scripts/start.sh`)

```bash
# Terminal 1 — Chroma server
chroma run --path ./chroma_db --host 127.0.0.1 --port 8001

# Terminal 2 — FastAPI (spawns the MCP servers via its lifespan)
python api/server.py            # http://127.0.0.1:8000  (docs at /docs)

# Terminal 3 — frontend
cd frontend && npm install && npm run dev
```

### MCP servers standalone

Each server can be run and tested independently of the agent (the Chroma
server must be running for the notes/quiz servers to reach the vector store):

```bash
python mcp_servers/quiz_server/server.py       # runs on stdio, waits for a client
python mcp_servers/quiz_server/test_client.py  # connects, calls its tools, prints results
```

## Why a Chroma server?

The app runs across several processes: the FastAPI server **writes** the vector
store (PDF uploads + web fallback), while the notes/quiz **MCP servers read**
it in their own processes. ChromaDB's on-disk `PersistentClient` is
single-process — a long-running reader never sees another process's writes
through its in-memory vector index, so freshly uploaded PDFs or web-fallback
content would silently be invisible to retrieval. Routing every process through
one shared `chroma run` server (via `chromadb.HttpClient`) keeps them all
consistent.

## Research Agent mode

Switch modes from the topbar dropdown (StudyAI ↔ Research Agent). Give it a
topic and it runs a full multi-agent research pipeline:

```
Planner → [multi-angle Search → Researcher → Critic (retry loop, max 2)] × N sub-questions → Analyst → Writer
```

Each sub-question is fact-checked by the Critic and retried with a refined
query if it's judged insufficient; the Analyst then synthesises cross-cutting
insights/tensions/implications/open-questions across all of them before the
Writer produces the final cited report. This is genuinely slow — 20-30
sequential Groq calls plus several Tavily searches, usually **2-5 minutes**
per topic. The UI shows a live log (the pipeline's real progress messages,
not a simulated timer) while it runs, and keeps polling if you reload the
page mid-run.

Sessions live in the backend's memory only (`research/service.py`) — they do
**not** survive a backend restart. The frontend caches completed reports in
`localStorage` so they're not lost on refresh, but a session still
`in_progress` when the backend restarts will be marked failed on the next
poll (its 404 is handled gracefully, not silently retried forever).

## Tests

```bash
pytest -q
```

Covers PDF→chunk ingestion, the empty-collection retrieval guard, web-fallback
chunk-ID uniqueness, and a FastAPI smoke test (agent graph and MCP sessions
are stubbed so it runs without live API keys). The LLM-calling paths
themselves are verified manually via `mcp_servers/*/test_client.py`, since
they need real API keys and network access.

## Design notes

- **Idempotent ingestion** — re-running `ingest` on the same PDF updates
  existing chunks rather than duplicating them (deterministic IDs:
  `filename__chunk_N`).
- **Cosine similarity** — Chroma stores the collection with
  `hnsw:space=cosine`. Distances are converted to similarity scores (0–1)
  before display.
- **Local embeddings** — no API key needed for embeddings; only the LLM
  calls (grounded answers, quiz/flashcard generation, intent
  classification, general chat) hit Groq/Gemini.
- **Real MCP, not direct import** — the agent never imports the MCP
  servers' tool functions as plain Python. It spawns each server as a
  subprocess and talks JSON-RPC over stdio via the official `mcp` SDK
  (`agent/mcp_client.py`), the same way `mcp_servers/*/test_client.py`
  does. All logging inside the servers (and anything they transitively
  import) goes to stderr — stdout is reserved for the protocol.
