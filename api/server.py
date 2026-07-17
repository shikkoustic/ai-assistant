"""
api/server.py
-------------
FastAPI backend for the AI Study Assistant.
"""

import sys, os, shutil, tempfile, threading
from contextlib import asynccontextmanager
from typing import Optional, Dict, List
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker import chunk_pages
from ingestion.embedder import embed_chunks
from ingestion.store import upsert_chunks, get_collection
from retrieval.query import retrieve
from llm.router import complete, complete_prompt, AllModelsFailedError
from agent.graph import graph
from agent.mcp_client import mcp_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    await mcp_client.start()
    try:
        yield
    finally:
        await mcp_client.stop()


app = FastAPI(title="AI Study Assistant API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

sessions: Dict[str, List[dict]] = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str
    history: Optional[List[dict]] = None


@app.get("/")
async def root():
    return {"message": "Welcome to the AI Study Assistant API!", "docs_url": "/docs", "status": "online"}


@app.post("/upload")
async def upload_material(request: Request, file: Optional[UploadFile] = File(None)):
    if not file:
        raise HTTPException(status_code=400, detail="Must provide a PDF file.")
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
    if not chunks:
        raise HTTPException(status_code=400, detail="No content could be extracted.")

    chunks = embed_chunks(chunks)
    upsert_chunks(chunks)

    return {"status": "success", "source": source_name, "chunks_stored": len(chunks)}


@app.post("/chat")
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = req.session_id
    if req.history is not None:
        prior = [{"role": m.get("role"), "content": (m.get("content") or "")} for m in req.history if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()][-20:]
    else:
        prior = list(sessions.get(session_id, []))

    initial_state = {
        "messages": prior, "user_message": req.message,
        "intent": "", "topic": "", "num_items": 5,
        "standalone_question": "", "tool_result": {},
        "final_response": "", "used_fallback": False,
    }

    try:
        result_state = await graph.ainvoke(initial_state)
    except Exception as e:
        detail = str(e).strip() or f"{type(e).__name__}"
        raise HTTPException(status_code=500, detail=f"Agent error: {detail}")

    final_response = result_state.get("final_response", "No response generated.")
    tool_result = result_state.get("tool_result", {})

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


if __name__ == "__main__":
    import uvicorn
    print("[api] Starting FastAPI server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
