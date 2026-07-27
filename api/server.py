"""
api/server.py
-------------
FastAPI backend for the AI Study Assistant.

The canonical orchestration layer — the CLI (main.py chat) and this API
both drive the same agent.graph / agent.mcp_client, so there is no
duplicated agent logic between them.
"""

import sys
import os
import shutil
import tempfile
import threading
import urllib.parse as urlparse
from contextlib import asynccontextmanager

import anyio
from typing import Optional, Dict, List
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker import chunk_pages
from ingestion.embedder import embed_chunks
from ingestion.store import upsert_chunks, get_collection
from ingestion.outline import build_outline
from ingestion import doc_store
from retrieval.query import retrieve
from llm.router import complete, complete_prompt, AllModelsFailedError
from agent.graph import graph
from agent.mcp_client import mcp_client
from research import service as research_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    await mcp_client.start()
    try:
        yield
    finally:
        await mcp_client.stop()


app = FastAPI(title="AI Study Assistant API", lifespan=lifespan)

# Enable CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store for conversation memory. Used as a fallback when the
# client doesn't send its own history (e.g. older clients). The React frontend
# persists conversations in localStorage and sends `history` each turn, so it
# survives server restarts.
sessions: Dict[str, List[dict]] = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str
    history: Optional[List[dict]] = None   # client-supplied prior turns [{role, content}]

class ResearchRequest(BaseModel):
    topic: str

class TeachRequest(BaseModel):
    source: str                       # which uploaded document
    section_title: str                # the section to teach
    section_summary: Optional[str] = ""
    key_concepts: Optional[List[str]] = None

class StudyChatRequest(BaseModel):
    source: str                       # the document being studied
    section_title: str                # the section context the student is in
    message: str                      # the student's follow-up question
    history: Optional[List[dict]] = None   # prior turns [{role, content}]

def _spawn_outline_generation(source_name: str, pages: list) -> None:
    """Build + persist a document's study outline in a background daemon thread,
    so /upload can return before the (potentially slow, rate-limited) LLM call
    finishes. Best-effort: failures are logged, never surfaced to the upload."""
    def _run():
        try:
            outline = build_outline(source_name, pages)
            doc_store.save_document_meta(source_name, outline)
            print(f"[api] background outline ready for '{source_name}'.", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"[api] background outline failed for '{source_name}': {e}", file=sys.stderr)
    threading.Thread(target=_run, daemon=True).start()


def _get_youtube_video_id(url: str) -> Optional[str]:
    parsed = urlparse.urlparse(url)
    if parsed.hostname in ('youtu.be', 'www.youtu.be'):
        return parsed.path[1:]
    if parsed.hostname in ('youtube.com', 'www.youtube.com'):
        if parsed.path == '/watch':
            qs = urlparse.parse_qs(parsed.query)
            if 'v' in qs:
                return qs['v'][0]
    return None

@app.get("/")
async def root():
    return {
        "message": "Welcome to the AI Study Assistant API!",
        "docs_url": "/docs",
        "status": "online"
    }

@app.post("/upload")
async def upload_material(
    request: Request,
    file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None)
):
    """
    Ingest a PDF file or a YouTube URL.
    Also supports accepting {"youtube_url": "..."} as a JSON body.
    """
    # Check if the request is JSON
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            data = await request.json()
            youtube_url = data.get("youtube_url")
        except:
            pass

    if not file and not youtube_url:
        raise HTTPException(status_code=400, detail="Must provide either a PDF file or a youtube_url.")

    chunks = []
    source_name = ""

    try:
        if file:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported.")
            
            source_name = file.filename
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_path = tmp.name

            try:
                pages = extract_text_from_pdf(tmp_path, source_name=source_name)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            finally:
                os.remove(tmp_path)

            chunks = chunk_pages(pages)

        elif youtube_url:
            video_id = _get_youtube_video_id(youtube_url)
            if not video_id:
                raise HTTPException(status_code=400, detail="Invalid YouTube URL.")
            
            source_name = f"youtube:{video_id}"
            try:
                api = YouTubeTranscriptApi()
                t_list = api.list(video_id)
                try:
                    transcript = t_list.find_transcript(['en', 'en-US', 'en-GB'])
                except NoTranscriptFound:
                    transcript = list(t_list)[0]
                
                transcript_data = transcript.fetch()
                text = " ".join([d.text if hasattr(d, "text") else d.get("text", "") for d in transcript_data])
            except (TranscriptsDisabled, NoTranscriptFound):
                raise HTTPException(status_code=400, detail="No transcript available for this video.")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error fetching transcript: {str(e)}")

            if not text.strip():
                raise HTTPException(status_code=400, detail="Transcript is empty.")

            pages = [{"page": 1, "text": text, "source": source_name}]
            chunks = chunk_pages(pages)

        if not chunks:
            raise HTTPException(status_code=400, detail="No content could be extracted.")

        # Embedding + Chroma upsert are blocking/CPU-bound. Run them OFF the async
        # event loop so a single upload can't freeze the whole server — otherwise
        # an in-progress research run's status polls (and every other request)
        # stall for the duration of the embedding.
        def _embed_and_store(cs):
            cs = embed_chunks(cs)
            upsert_chunks(cs)
            return len(cs)
        chunks_stored = await anyio.to_thread.run_sync(_embed_and_store, chunks)

        # The structure-aware outline needs an LLM call, which under free-tier rate
        # limits can take a while. Generate it in the BACKGROUND so the upload
        # returns immediately; the outline appears (has_outline flips true) on a
        # later /documents fetch. Best-effort — a failure never affects the upload.
        _spawn_outline_generation(source_name, pages)

        return {
            "status": "success",
            "source": source_name,
            "chunks_stored": chunks_stored,
            "outline_status": "generating",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Process a chat message via the LangGraph agent.
    Maintains per-session conversation memory.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = req.session_id

    # Conversation memory: prefer the client-supplied history (durable in the
    # browser, survives server restarts and reopened chats); otherwise fall back
    # to this process's in-memory store.
    if req.history is not None:
        prior = [
            {"role": m.get("role"), "content": (m.get("content") or "")}
            for m in req.history
            if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
        ][-20:]
    else:
        prior = list(sessions.get(session_id, []))

    initial_state = {
        "messages":            prior,
        "user_message":        req.message,
        "intent":              "",
        "topic":               "",
        "num_items":           5,
        "standalone_question": "",
        "tool_result":         {},
        "final_response":      "",
        "used_fallback":       False,
    }

    try:
        result_state = await graph.ainvoke(initial_state)
    except Exception as e:
        # Some failures (e.g. a dropped MCP stdio session) raise exceptions with
        # an empty str(); fall back to the exception type so the error is never blank.
        detail = str(e).strip() or f"{type(e).__name__} (no message — the MCP servers may not be running)"
        print(f"[api] /chat agent error: {type(e).__name__}: {e!r}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=f"Agent error: {detail}")

    final_response = result_state.get("final_response", "No response generated.")
    tool_result = result_state.get("tool_result", {})

    # Keep the in-memory store updated for parity (bounded)
    assistant_content = tool_result.get("answer", "") or str(tool_result)[:300]
    sessions[session_id] = (prior + [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": assistant_content},
    ])[-20:]

    return {
        "response": final_response,
        "intent": result_state.get("intent"),
        "used_fallback": result_state.get("used_fallback"),
        "tool_result": tool_result
    }

@app.get("/documents")
async def get_documents():
    """
    List uploaded documents with their study metadata.

    Returns rich objects (source, title, summary, section_count, has_outline) so
    the Library can show real titles and open a "study this document" view —
    while keeping a plain `documents` string list for backward compatibility.
    """
    try:
        col = get_collection()
        all_data = col.get()
        metadatas = all_data.get("metadatas", [])

        sources = set()
        for m in metadatas or []:
            src = m.get("source", "")
            # Exclude web-fallback chunks — those aren't user-uploaded documents.
            if src and not src.startswith("web:"):
                sources.add(src)

        meta_by_source = doc_store.list_documents_meta()

        items = []
        for src in sorted(sources):
            meta = meta_by_source.get(src) or {}
            sections = meta.get("sections") or []
            items.append({
                "source": src,
                "title": meta.get("title") or src,
                "summary": meta.get("summary") or "",
                "section_count": len(sections),
                "has_outline": bool(sections) and not meta.get("degraded"),
            })

        return {
            "documents": [it["source"] for it in items],   # legacy string list
            "items": items,                                  # rich objects
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading documents: {str(e)}")


@app.delete("/documents")
async def delete_document(source: str):
    """Remove a document entirely: its chunks from Chroma AND its stored outline."""
    if not source.strip():
        raise HTTPException(status_code=400, detail="source is required.")
    try:
        col = get_collection()
        col.delete(where={"source": source})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not delete chunks: {e}")
    removed_outline = doc_store.delete_document_meta(source)
    return {"status": "deleted", "source": source, "removed_outline": removed_outline}


@app.get("/document-outline")
async def get_document_outline(source: str):
    """Return the stored study outline for one document."""
    meta = doc_store.load_document_meta(source)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"No outline found for '{source}'.")
    return meta


_TEACH_SYSTEM_PROMPT = """You are an expert tutor helping a student learn one \
section of a document they uploaded. You are given the section's title, a short \
summary, its key concepts, and the most relevant excerpts retrieved from THAT \
document.

Teach this section so the student genuinely understands it:
- GROUND your explanation in the provided excerpts, and weave in the key concepts.
- Where the excerpts assume prerequisite knowledge or skip a step, fill the gap \
  from your own knowledge so the student isn't left confused — but keep the \
  document's material central, and mark a clear aside when you go beyond it \
  (e.g. a short "_Beyond the document:_" note).
- Structure it as a real mini-lesson: what this section is about, the core ideas \
  built up step by step with concrete examples, and a one-line "what to take away".
- Use Markdown: `##`/`###` headings, bullet/numbered lists, **bold** for key \
  terms, and fenced code blocks with a language tag for any code or formulas.
- NEVER fabricate a citation, figure, or quote that isn't in the excerpts. If the \
  excerpts are thin, teach the topic from general knowledge and say so.
- Finish what you start; don't cut off mid-example."""


@app.post("/study/teach")
async def study_teach(req: TeachRequest):
    """Teach one section of an uploaded document: retrieve the relevant chunks
    from THAT document, then produce a grounded, augmented mini-lesson."""
    if not req.section_title.strip():
        raise HTTPException(status_code=400, detail="section_title is required.")

    concepts = [c for c in (req.key_concepts or []) if c and c.strip()]
    # Retrieve from THIS document only, using the section title + concepts as the
    # query so we pull the passages that section is actually about.
    retrieval_query = f"{req.section_title}. {' '.join(concepts)}".strip()
    try:
        chunks = retrieve(retrieval_query, k=6, source=req.source)
    except Exception as e:  # noqa: BLE001
        print(f"[api] /study/teach retrieval error: {e}", file=sys.stderr)
        chunks = []

    context = "\n\n---\n\n".join(
        f"[p.{c.get('page')}] {c.get('text', '')}" for c in chunks
    ) or "(No excerpts were retrieved for this section — teach it from general knowledge.)"

    user_message = (
        f"Document: {req.source}\n"
        f"Section: {req.section_title}\n"
        f"Section summary: {req.section_summary or '(none)'}\n"
        f"Key concepts: {', '.join(concepts) if concepts else '(none)'}\n\n"
        f"=== Excerpts retrieved from this document ===\n{context}"
    )

    try:
        lesson = complete_prompt(
            _TEACH_SYSTEM_PROMPT, user_message, tier="quality", max_tokens=4000,
        )
    except AllModelsFailedError as e:
        raise HTTPException(status_code=503, detail=f"All LLM providers are busy: {e}")

    sources = [
        {"page": c.get("page"), "score": c.get("score"), "source": c.get("source")}
        for c in chunks
    ]
    return {"section_title": req.section_title, "lesson": lesson, "sources": sources}


_STUDY_CHAT_SYSTEM = """You are a friendly, expert tutor helping a student study a \
document they uploaded. They are currently on the section "{section}". Continue the \
conversation naturally.

- Answer their question clearly and pedagogically.
- GROUND your answer in the provided excerpts from THEIR document when relevant, and \
  weave in the specifics.
- Augment with your own knowledge to fill gaps, give examples, or explain \
  prerequisites — but mark a clear aside (e.g. a short "_Beyond the document:_" note) \
  when you go beyond the material.
- The student may ask about THIS section, other parts of the document, or related \
  concepts — help with all of it. If they ask about something the document doesn't \
  cover, still help, and note it's outside the uploaded material.
- Use Markdown: headings where useful, bullet/numbered lists, **bold** for key terms, \
  and fenced code blocks with a language tag for code or formulas.
- Match the length to the question — a quick question gets a tight answer. Never \
  fabricate a citation, quote, or figure that isn't in the excerpts."""


@app.post("/study/chat")
async def study_chat(req: StudyChatRequest):
    """Follow-up Q&A within a document's study session: retrieve from THAT document
    for the student's question and answer it conversationally, grounded + augmented,
    with the prior turns as context."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message is required.")

    # Retrieve from THIS document, using the question as the query. Off the event
    # loop so it never blocks other requests (e.g. a concurrent research run).
    def _retrieve():
        try:
            return retrieve(req.message, k=6, source=req.source)
        except Exception as e:  # noqa: BLE001
            print(f"[api] /study/chat retrieval error: {e}", file=sys.stderr)
            return []
    chunks = await anyio.to_thread.run_sync(_retrieve)

    context = "\n\n---\n\n".join(
        f"[p.{c.get('page')}] {c.get('text', '')}" for c in chunks
    ) or "(No excerpts matched — answer from general knowledge, noting it's beyond the document.)"

    messages = [{"role": "system", "content": _STUDY_CHAT_SYSTEM.format(section=req.section_title)}]
    for m in (req.history or [])[-8:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:4000]})
    messages.append({
        "role": "user",
        "content": (
            f"Relevant excerpts from the document:\n{context}\n\n"
            f"---\n\nMy question: {req.message}"
        ),
    })

    try:
        answer = await anyio.to_thread.run_sync(
            lambda: complete(messages, tier="quality", max_tokens=2500)
        )
    except AllModelsFailedError as e:
        raise HTTPException(status_code=503, detail=f"All LLM providers are busy: {e}")

    sources = [{"page": c.get("page"), "score": c.get("score")} for c in chunks]
    return {"answer": answer, "sources": sources}


@app.post("/research")
async def start_research(req: ResearchRequest):
    """
    Start a Research Agent run for a topic. The pipeline (Planner -> multi-angle
    Search -> Researcher -> Critic retry loop -> Analyst -> Writer) runs in a
    background thread and typically takes a few minutes; poll
    GET /research/{session_id} for progress and the final report.
    """
    try:
        session_id = research_service.start_research(req.topic)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": session_id}


@app.get("/research/{session_id}")
async def get_research(session_id: str):
    """Poll target: status, live log, and (once completed) the full report."""
    session = research_service.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Research session not found.")
    return session


@app.delete("/research/{session_id}")
async def delete_research(session_id: str):
    """Remove a research session from memory."""
    if not research_service.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Research session not found.")
    return {"status": "deleted"}


if __name__ == "__main__":
    import uvicorn
    print("[api] Starting FastAPI server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
