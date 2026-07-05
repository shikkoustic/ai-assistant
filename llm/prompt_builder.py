"""
llm/prompt_builder.py
---------------------
Build prompts for grounded LLM answers from retrieved context chunks.
"""


def build_grounded_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    """
    Build a system + user prompt for a grounded answer.

    Returns (system_prompt, user_prompt).
    """
    system = (
        "You are a helpful study assistant. Answer the user's question using "
        "ONLY the provided context. If the context doesn't contain relevant "
        "information, say \"I could not find relevant information in the provided "
        "material.\" Always cite which source and page your answer comes from."
    )

    if not chunks:
        user = (
            f"Question: {question}\n\n"
            "Context: No study material has been provided. "
            "Please let the user know they need to upload material first."
        )
        return system, user

    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page", "?")
        text = chunk.get("text", "")
        context_parts.append(f"[{i}] Source: {source}, Page {page}:\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    user = f"Question: {question}\n\nContext:\n{context}"

    return system, user
