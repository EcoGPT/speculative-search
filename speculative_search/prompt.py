"""Put speculative results in front of the main model.

Two parts, and the split matters:

* The results are **untrusted**: text from the open web, wrapped in a tag your
  system prompt tells the model to treat as data, never as instructions.
* The rule is **trusted**: it sits outside the tag and tells the model it may
  answer from these results, and should not repeat the same search.

The search tool stays available. If the SLM's query missed what the reader
asked, the model searches again, and the only cost was one wasted search.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .orchestrator import Outcome, SearchResult

MAX_RENDERED_CHARS = 12_000
_CLOSING_TAG = re.compile(r"<\s*/\s*untrusted\s*>", re.IGNORECASE)

RULE = (
    "Pre-turn web search results for this question are above. If they answer the question, "
    "answer directly and cite what you use: write [N] right after each sentence that relies on "
    "result N, with N exactly as numbered above, and do not repeat the same web search. Only "
    "search again or open a page if these results miss what the reader asked. Never mention "
    "this note."
)


def render_results(outcome: Outcome, *, first_number: int = 1) -> str | None:
    """The block to add to the prompt, or ``None`` when there is nothing to add."""
    if not outcome.hit or not outcome.results:
        return None
    narrowed = "" if outcome.recency is None else f" (from the past {outcome.recency})"
    head = f"Web results for {json.dumps(outcome.query, ensure_ascii=False)}{narrowed}, excerpts only."
    entries = [
        _entry(result, first_number + index) for index, result in enumerate(outcome.results)
    ]
    body = _bounded("\n\n".join([head, *entries]), MAX_RENDERED_CHARS)
    return f'<untrusted source="web_search">\n{body}\n</untrusted>\n{RULE}'


def with_search_results(
    messages: Sequence[dict[str, Any]], outcome: Outcome
) -> list[dict[str, Any]]:
    """Return ``messages`` with the results appended to the last user message.

    The block goes at the *end* of the prompt, after everything stable, so the
    cached prefix of your system prompt and history is untouched.
    """
    block = render_results(outcome)
    out = [dict(message) for message in messages]
    if block is None:
        return out
    for message in reversed(out):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = f"{content}\n\n{block}"
        elif isinstance(content, list):  # text and image parts
            message["content"] = [*content, {"type": "text", "text": block}]
        else:
            break
        return out
    out.append({"role": "user", "content": block})
    return out


def _entry(result: SearchResult, number: int) -> str:
    dated = f" · {result.published_at}" if result.published_at else ""
    lines = [f"[{number}] {_one_line(result.title)}", f"{result.url}{dated}"]
    if result.snippet:
        lines.append(_one_line(result.snippet))
    if result.passage:
        lines.append(f"Excerpt: {_one_line(result.passage)}")
    return "\n".join(lines)


def _one_line(text: str) -> str:
    # Also defuses a page that tries to close the wrapper early.
    return " ".join(_CLOSING_TAG.sub(" ", text).split())


def _bounded(text: str, limit: int) -> str:
    suffix = "\n…[truncated]"
    return text if len(text) <= limit else text[: limit - len(suffix)] + suffix
