"""
main.py
-------
CLI entrypoint for the AI Study Assistant: ingest material, query it
directly, or talk to the full agent (quizzes, flashcards, tutorials, web
fallback — all via real MCP servers, see agent/mcp_client.py).

Usage
-----
  # Ingest a PDF:
  python main.py ingest path/to/your/notes.pdf

  # Query (grounded LLM answer + source citations, bypasses the agent/MCP layer):
  python main.py query

  # Ingest and immediately drop into query mode:
  python main.py ingest path/to/your/notes.pdf --query

  # Full agent chat (quizzes, flashcards, tutorials, general Q&A):
  python main.py chat

  # Show collection stats:
  python main.py stats

Setup
-----
  Copy .env.example → .env and fill in at least one API key:
    GROQ_API_KEY=...      (primary — free at console.groq.com)
    GEMINI_API_KEY=...    (fallback — free at aistudio.google.com)

  The Chroma server must be running for every command except a pure
  `chat` with no ingested material:
    chroma run --path ./chroma_db --host 127.0.0.1 --port 8001
"""

import argparse
import asyncio
import sys

from dotenv import load_dotenv

# Load .env before any LLM client tries to read env vars
load_dotenv()

from ingestion.pdf_loader import extract_text_from_pdf
from ingestion.chunker    import chunk_pages
from ingestion.embedder   import embed_chunks
from ingestion.store      import upsert_chunks, collection_stats
from retrieval.query      import retrieve
from llm.generator        import generate_answer


# ── sub-commands ──────────────────────────────────────────────────────────────

def cmd_ingest(pdf_path: str) -> None:
    """Full ingestion pipeline: PDF → chunks → embeddings → Chroma."""
    print(f"\n[main] Starting ingestion: {pdf_path}\n")
    pages  = extract_text_from_pdf(pdf_path)
    chunks = chunk_pages(pages)
    chunks = embed_chunks(chunks)
    upsert_chunks(chunks)
    print(f"\n[main] ✓ Ingestion complete — {len(chunks)} chunks stored.\n")


def cmd_query() -> None:
    """
    Interactive retrieval + grounded-answer loop.

    Bypasses the agent/MCP layer entirely — good for debugging the
    ingestion → retrieval → generation pipeline in isolation.
    """
    print("\n[main] Query mode — ask a question about your ingested material.")
    print("       Type 'exit' or 'quit' (or Ctrl-D) to leave.\n")

    while True:
        try:
            question = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[main] Bye.\n")
            return

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("\n[main] Bye.\n")
            return

        chunks = retrieve(question, k=4)
        result = generate_answer(question, chunks)

        print(f"\nassistant › {result.answer}\n")
        if result.sources:
            print(f"  sources ({result.provider}):")
            for s in result.sources:
                print(f"    #{s['rank']}  {s['source']} p.{s['page']}  "
                      f"(score {s['score']:.2f})")
        print()


async def _chat_loop() -> None:
    """Async agent chat loop backed by the real MCP servers."""
    # Imported here (not at module top) so that `ingest`/`query`/`stats` don't
    # pay the cost of importing LangGraph + the MCP client stack.
    from agent.graph      import graph
    from agent.mcp_client import mcp_client

    print("\n[main] Booting agent + MCP servers (notes / quiz / youtube)…")
    await mcp_client.start()
    print("[main] Ready. Ask anything — quizzes, flashcards, tutorials, or Q&A.")
    print("       Type 'exit' or 'quit' (or Ctrl-D) to leave.\n")

    history: list[dict] = []
    try:
        while True:
            try:
                user_message = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[main] Shutting down…")
                break

            if not user_message:
                continue
            if user_message.lower() in {"exit", "quit"}:
                print("\n[main] Shutting down…")
                break

            initial_state = {
                "messages":            history[-20:],
                "user_message":        user_message,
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
            except Exception as e:  # noqa: BLE001 — surface any agent error cleanly
                print(f"\n[main] Agent error: {type(e).__name__}: {e}\n", file=sys.stderr)
                continue

            response = result_state.get("final_response", "No response generated.")
            print(f"\n{response}\n")

            answer = (result_state.get("tool_result") or {}).get("answer") or response
            history.append({"role": "user",      "content": user_message})
            history.append({"role": "assistant", "content": answer})
    finally:
        await mcp_client.stop()
        print("[main] MCP servers stopped. Bye.\n")


def cmd_chat() -> None:
    """Full LangGraph agent chat over the real MCP servers."""
    asyncio.run(_chat_loop())


def cmd_stats() -> None:
    """Print basic stats about the Chroma collection."""
    stats = collection_stats()
    print(f"\n[main] Collection '{stats['collection']}': "
          f"{stats['total_chunks']} chunks stored.\n")


# ── argument parsing / dispatch ───────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="AI Study Assistant — RAG over your PDFs/YouTube notes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a PDF into the vector store.")
    p_ingest.add_argument("pdf_path", help="Path to the PDF file to ingest.")
    p_ingest.add_argument(
        "--query", action="store_true",
        help="Drop into interactive query mode after ingesting.",
    )

    sub.add_parser("query", help="Interactive grounded-answer query loop.")
    sub.add_parser("chat",  help="Full agent chat (quizzes, flashcards, tutorials).")
    sub.add_parser("stats", help="Show vector-store collection stats.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.command == "ingest":
            cmd_ingest(args.pdf_path)
            if args.query:
                cmd_query()
        elif args.command == "query":
            cmd_query()
        elif args.command == "chat":
            cmd_chat()
        elif args.command == "stats":
            cmd_stats()
    except RuntimeError as e:
        # Clean, user-facing message for expected failures (e.g. Chroma down,
        # both LLM keys missing) instead of a raw traceback.
        print(f"\n[main] Error: {e}\n", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"\n[main] File not found: {e}\n", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
