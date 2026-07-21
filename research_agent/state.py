import threading


class ResearchState:
    """
    In-memory state manager for the multi-agent research pipeline.
    Tracks the research topic and all sub-questions with their statuses.

    Sub-questions are researched concurrently (one worker thread each), so all
    mutation goes through a lock. Each thread only touches its own sub-question
    dict, but the lock keeps the list traversal + update atomic regardless.
    """

    def __init__(self, topic: str):
        self.topic: str = topic
        self.subquestions: list[dict] = []
        # Cross-cutting analysis produced by the Analyst agent (topic-level).
        self.analysis: dict = {}
        self._lock = threading.Lock()

    def add_subquestion(self, subquestion: dict) -> None:
        """
        Add a sub-question to the state.
        Expected shape:
            {"id": int, "question": str}
        Initialises all tracking fields with default values.
        """
        entry = {
            "id": subquestion["id"],
            "question": subquestion["question"],
            "search_results": None,
            "research_summary": None,
            "claims": [],          # list of {"claim": str, "sources": [str], "confidence": str}
            "key_data_points": [],  # list of str — concrete numbers/stats/dates
            "nuances": [],          # list of str — caveats / contradictions
            "sources": None,
            "verified": False,
            "retry_count": 0,
            "critic_feedback": None,
        }
        with self._lock:
            self.subquestions.append(entry)

    def update_subquestion(self, subquestion_id: int, updates: dict) -> None:
        """
        Update fields of a sub-question by its id (thread-safe).
        Raises ValueError if the id is not found.
        """
        with self._lock:
            for sq in self.subquestions:
                if sq["id"] == subquestion_id:
                    sq.update(updates)
                    return
        raise ValueError(f"Sub-question with id={subquestion_id} not found in state.")

    def get_summary(self) -> str:
        """
        Returns a human-readable console summary of the full current state.
        Useful for debugging and end-of-run output.
        """
        lines = []
        lines.append("=" * 70)
        lines.append(f"RESEARCH TOPIC: {self.topic}")
        lines.append(f"TOTAL SUB-QUESTIONS: {len(self.subquestions)}")
        lines.append("=" * 70)

        for sq in self.subquestions:
            lines.append(f"\n[Sub-question {sq['id']}]")
            lines.append(f"  Question : {sq['question']}")

            # Verdict label
            if sq["verified"]:
                verdict_label = "✅ APPROVED"
            elif sq["retry_count"] >= 2:
                verdict_label = "⚠️  MAX RETRIES REACHED (best available research)"
            else:
                verdict_label = "❌ NOT VERIFIED"
            lines.append(f"  Verdict  : {verdict_label}")
            lines.append(f"  Retries  : {sq['retry_count']}")

            if sq["research_summary"]:
                lines.append(f"  Summary  :\n    {sq['research_summary']}")
            else:
                lines.append("  Summary  : (not yet researched)")

            if sq["sources"]:
                lines.append("  Sources  :")
                for url in sq["sources"]:
                    lines.append(f"    - {url}")
            else:
                lines.append("  Sources  : (none)")

            if sq["critic_feedback"]:
                lines.append(f"  Last Critic Feedback:\n    {sq['critic_feedback']}")

            lines.append("-" * 70)

        return "\n".join(lines)
