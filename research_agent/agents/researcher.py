import json
import re
import sys
from research_agent.config import groq_chat_with_fallback, current_date_context
from research_agent.json_utils import extract_json

_SYSTEM_PROMPT = """\
You are a rigorous research analyst who builds UNDERSTANDING, not a list of \
disconnected facts. You will be given a sub-question and web search results \
(each with the page's full extracted text). Mine the sources hard and produce \
analysis that explains HOW and WHY — the kind a plain chatbot could not, because \
it is grounded in these specific sources.

The difference between average and good research:
  AVERAGE: "Food prices could rise 9%. There is a 63% chance of a strong event."
  GOOD:    "A strong El Niño suppresses monsoon rainfall across South and \
            Southeast Asia, cutting rice and wheat yields; models put a 63% \
            chance of this event exceeding +2°C, which is why analysts project \
            up to a 9% rise in food-commodity prices."
Always prefer the second style: connect cause to effect, give mechanisms, and \
explain what a number means — don't just state it.

What to extract:
- SUMMARY: an analytical synthesis of 5 to 8 sentences that EXPLAINS the topic —
  the mechanisms, causes, and relationships behind the facts, how the sources \
  fit together, and where they agree or diverge. Not a list; a paragraph that \
  builds understanding.
- CLAIMS: specific, verifiable claims, each attributed to its source URL(s). \
  Where possible, make claims EXPLANATORY (cause→effect, comparisons, \
  magnitudes with context) rather than bare facts. Prefer "X rose 34% in 2023 \
  because Y" over "X rose". Extract as many well-supported claims as the sources \
  support — typically 5-9.
- KEY DATA POINTS: concrete numbers/statistics/dates/magnitudes, each with a \
  one-line context that says what it means. Empty only if the sources truly \
  contain none.
- NUANCES: caveats, contradictions between sources, limitations, or context a \
  careful reader needs. Note disagreements and weak/single-source claims \
  explicitly — intellectual honesty matters more than a tidy story.

Rules:
- STAY ON THE EXACT QUESTION. Answer precisely what the sub-question asks, \
  including any specific year, place, or scope in it. Do NOT pad with generic \
  background or off-scope facts (e.g. if asked about 2026, do not cite 2050 or \
  end-of-century projections unless directly relevant). Off-topic filler is what \
  makes a report feel generic — omit it.
- Ground every claim and data point in the provided sources — never invent or \
  extrapolate beyond them.
- Weigh authoritative sources (government, scientific, major institutions) more \
  heavily than blogs or opinion pieces; if a striking claim rests only on a weak \
  source, mark its confidence "low" and flag it in nuances.
- DISTINGUISH SOURCE TYPE. Classify what KIND of source backs each claim — one of: \
  "primary/official" (government, court, company filing, the entity itself), \
  "academic" (peer-reviewed/preprint), "reputable_news" (wire services, major \
  outlets), "secondary" (analysis/summary sites), or "opinion" (blogs, op-eds). \
  This lets the writer attribute claims honestly by credibility.
- Separate EPISTEMIC STATUS: whether a claim is an established fact, an \
  interpretation, or a forward-looking projection/prediction — note projections \
  as such in the claim wording (e.g. "projected to…") so they aren't reported as \
  settled fact.
- For each claim, list the supporting URL(s), a "confidence" of "high" \
  (multiple/authoritative sources), "medium", or "low" (single weak/indirect), and \
  a "source_type" from the list above.
- Respond ONLY with valid JSON. No markdown, no code fences, no extra text.

Required format:
{
  "summary": "An analytical synthesis that explains the mechanisms and meaning...",
  "claims": [
    {"claim": "X rose 34% in 2023, driven by Y.", "sources": ["https://a.com", "https://b.com"], "confidence": "high", "source_type": "primary/official"},
    {"claim": "Z is projected to double by 2027.", "sources": ["https://c.com"], "confidence": "medium", "source_type": "secondary"}
  ],
  "key_data_points": [
    "34% YoY growth in 2023 — fastest since 2015 (per https://a.com)",
    "Market valued at $12B in 2024, up from $9B in 2022 (per https://b.com)"
  ],
  "nuances": [
    "Source A and Source C disagree on the timeline of the 2022 policy change.",
    "The 63% figure comes from a single forecaster and is not peer-reviewed."
  ]
}
"""


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _format_search_results(search_results: list[dict]) -> str:
    """Convert search result dicts into a numbered text block for the prompt.

    Includes the fuller page text (raw_text) when available so the analyst has
    real material to mine, falling back to the short snippet otherwise.
    """
    lines = []
    for i, result in enumerate(search_results, start=1):
        # Prefer the fuller extracted page text; fall back to the snippet.
        body = result.get("raw_text") or result.get("content", "N/A")
        lines.append(f"[Result {i}]")
        lines.append(f"Title   : {result.get('title', 'N/A')}")
        lines.append(f"URL     : {result.get('url', 'N/A')}")
        lines.append(f"Content : {body}")
        lines.append("")
    return "\n".join(lines)


def research_subquestion(
    subquestion: str,
    search_results: list[dict],
    critic_feedback: str | None = None,
) -> dict:
    """
    Given a sub-question and its raw search results, call the Groq LLM to
    extract factual claims with source attribution.

    Args:
        subquestion:     The sub-question being researched.
        search_results:  Raw results from web_search().
        critic_feedback: Optional targeted feedback from the Critic Agent
                         (passed on retry runs so the researcher knows exactly
                         what gaps to address with the new search results).

    Returns:
        A dict shaped like:
        {
            "summary": str,
            "claims": [{"claim": str, "sources": [str, ...]}, ...]
        }

    Raises:
        ValueError: if the LLM response cannot be parsed as valid JSON.
    """
    if not search_results:
        print(f"[researcher.py] WARNING: No search results provided for: '{subquestion}'", file=sys.stderr)
        return {"summary": "No search results were available for this sub-question.", "claims": []}

    formatted_results = _format_search_results(search_results)

    # Build user message — include critic feedback block when present
    feedback_block = ""
    if critic_feedback:
        feedback_block = (
            f"\n\nCRITIC FEEDBACK (from previous research pass):\n"
            f"{critic_feedback}\n"
            f"Please prioritise addressing the above gaps in your analysis of the "
            f"new search results below."
        )

    user_message = (
        f"{current_date_context()}"
        f"Sub-question: {subquestion}"
        f"{feedback_block}\n\n"
        f"Search Results:\n{formatted_results}"
    )

    try:
        raw = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            # The researcher emits a sizeable JSON object (summary + 5-9 claims
            # with URLs + data points + nuances). At the 4096 default it was
            # getting cut off mid-object, which surfaced as "invalid JSON" and
            # threw away a whole sub-question's research.
            max_tokens=6000,
            quality_first=True,
        )
    except Exception as e:
        print(f"[researcher.py] ERROR calling Groq API for sub-question '{subquestion}': {e}", file=sys.stderr)
        raise

    try:
        result = extract_json(raw)
    except ValueError as e:
        print(
            f"[researcher.py] Failed to parse LLM response as JSON.\nRaw response:\n{raw}",
            file=sys.stderr,
        )
        raise ValueError(f"Researcher returned invalid JSON: {e}") from e

    # Models sometimes wrap the object in a JSON array (e.g. [{...}]); unwrap it
    # rather than discarding a whole sub-question's research.
    if isinstance(result, list):
        obj = next((x for x in result if isinstance(x, dict) and "summary" in x), None)
        if obj is None:
            obj = next((x for x in result if isinstance(x, dict)), None)
        if obj is not None:
            result = obj

    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object from researcher, got: {type(result)}")

    return result


_REFINE_SYSTEM_PROMPT = """\
You are an expert search query generator. Your task is to write a new, highly specific web search query based on an original research question and feedback from a critic.

Rules:
- The goal is to find new information that addresses the critic's feedback (e.g., finding a second source, filling a missing gap).
- The query must be concise and optimized for a search engine.
- Respond ONLY with the raw search query string. Do not include quotes, markdown, or any explanation.
"""

def refine_search_query(original_question: str, critic_feedback: str) -> str:
    """
    Generate a new search query based on critic feedback to find new information.
    Falls back to the original question if the LLM call fails.
    """
    user_message = (
        f"{current_date_context()}"
        f"Original Question: {original_question}\n"
        f"Critic Feedback: {critic_feedback}\n\n"
        f"Generate a new search query to address this feedback."
    )
    try:
        query = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _REFINE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
        )
        # Strip any quotes the LLM might have incorrectly included, and keep the
        # query well under Tavily's 400-char limit (models sometimes return a
        # sprawling multi-clause query).
        query = re.sub(r'^["\']|["\']$', '', query).strip()
        if len(query) > 380:
            query = query[:380].rsplit(" ", 1)[0]
        return query or original_question
    except Exception as e:
        print(f"[researcher.py] ERROR generating refined search query: {e}", file=sys.stderr)
        return original_question


_RECENCY_SYSTEM_PROMPT = """\
You decide how time-sensitive a research topic is, so the web search can be \
restricted to recent material when that matters.

Reply with EXACTLY ONE word: week, month, year, or none.

  week   — breaking or ongoing news, live events, protests, prices, "right now"
  month  — a recent development, or the current status of an evolving situation
  year   — "current state of X", latest technology / policy / market / industry
  none   — genuinely timeless topics whose best sources may be years old: how \
something works, science fundamentals, definitions, mathematics, history, biography

DECISION RULE: if the topic concerns real-world EVENTS, PEOPLE, ORGANISATIONS, \
POLICY, MARKETS, or anything whose facts change over time, pick a window \
(week/month/year). Pick "none" ONLY for timeless explanatory topics.

Examples:
  "student protest at jantar mantar over exam paper leak"  -> month
  "current state of solid-state battery technology"        -> year
  "who won the match yesterday"                            -> week
  "latest US tariffs on semiconductors"                    -> month
  "how does a bloom filter work"                           -> none
  "explain the krebs cycle"                                -> none
  "history of the roman empire"                            -> none
"""


def detect_recency(topic: str) -> str | None:
    """Classify how recent the sources for *topic* need to be.

    Returns a Tavily time_range ("week"/"month"/"year") or None for evergreen
    topics. One cheap fast-tier call per run. Falls back to None on any failure,
    so a hiccup can never over-restrict the search.
    """
    try:
        raw = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _RECENCY_SYSTEM_PROMPT},
                {"role": "user", "content": f"{current_date_context()}Topic: {topic}"},
            ],
            temperature=0.0,
            max_tokens=8,
        )
        answer = (raw or "").strip().lower().strip(".\"' ")
        return answer if answer in {"week", "month", "year"} else None
    except Exception as e:  # noqa: BLE001 — recency is an optimisation, not required
        print(f"[researcher.py] recency detection failed ({e}); searching unrestricted.",
              file=sys.stderr)
        return None


_ANGLES_SYSTEM_PROMPT = """\
You generate complementary web-search queries. Given one research sub-question, \
produce 2 ADDITIONAL search queries that approach it from DIFFERENT angles than a \
literal restatement — e.g. one targeting hard data/statistics/reports, one \
targeting mechanisms/causes/expert analysis. Each must stay strictly on the \
sub-question's specific topic and scope (same year/place/subject).

Respond ONLY with a valid JSON array of exactly 2 short query strings. No prose, \
no code fences. Example: ["query one", "query two"]
"""


def generate_search_angles(question: str) -> list[str]:
    """Produce 2 complementary search queries for a sub-question, so multi-angle
    search gathers broader, deeper material. Falls back to [] on any failure."""
    try:
        raw = groq_chat_with_fallback(
            messages=[
                {"role": "system", "content": _ANGLES_SYSTEM_PROMPT},
                {"role": "user", "content": f"{current_date_context()}Sub-question: {question}"},
            ],
            temperature=0.4,
        )
        angles = extract_json(raw)
        if isinstance(angles, list):
            return [str(a).strip() for a in angles if str(a).strip()][:2]
    except Exception as e:
        print(f"[researcher.py] ERROR generating search angles: {e}", file=sys.stderr)
    return []
