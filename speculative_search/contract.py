"""The SLM's wire contract: what it reads, what it writes, and how confident it was.

The model reads one turn and answers with one compact JSON object:

    {"op":"none"}                                          no web search needed
    {"op":"search","sq":"Bosch dishwasher E24 error fix"}  facts that do not change
    {"op":"fresh","sq":"Nvidia earnings 2026","s_rec":"month"}   anything recent or changing

``sq`` is a rewritten, standalone search query: pronouns resolved from the
conversation, the year filled in from ``[STATE]``. ``s_rec`` optionally narrows
results to the past day, week, month or year. ``ref: "prev"`` marks a follow-up
whose query was completed from history.

Three things keep this fast:

* The answer is prefilled with ``{"op":"`` so the first generated token *is* the
  decision, and its log-probability is the confidence.
* The no-search answer is three tokens long.
* Input is bounded: at most the last four messages, clipped, whatever the
  length of the conversation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Sequence

Op = Literal["none", "search", "fresh"]
Recency = Literal["day", "week", "month", "year"]

OPS: tuple[Op, ...] = ("none", "search", "fresh")
RECENCIES: tuple[Recency, ...] = ("day", "week", "month", "year")

#: The system prompt a fine-tuned checkpoint is trained and served with.
SYSTEM = (
    "Decide whether the user turn needs a web search and answer with one compact JSON object. "
    'Omit default fields. If no search is needed answer {"op":"none"}.'
)

#: A longer prompt for trying a base model with no fine-tune. Slower (more input
#: tokens) and less accurate than a tuned checkpoint; see docs/training.md.
SYSTEM_ZERO_SHOT = (
    "You route chat turns. Decide whether the user turn needs a web search before it can be "
    "answered well, and answer with one compact JSON object and nothing else.\n"
    'No search (writing, coding, reasoning, advice, textbook knowledge, chat about the '
    'conversation itself): {"op":"none"}\n'
    'Search for long-tail facts that do not change (error codes, specs, rules): '
    '{"op":"search","sq":"<query>"}\n'
    "Search for anything recent or changing (news, prices, releases, scores, status): "
    '{"op":"fresh","sq":"<query>","s_rec":"day|week|month|year"} (s_rec is optional)\n'
    "sq is a short standalone search-engine query in English keywords or the user's language. "
    "Resolve pronouns from [HISTORY] into sq and add \"ref\":\"prev\" when you do. Use the year "
    "from [STATE] when the question is about now.\n"
    "Examples:\n"
    'write a haiku about waves -> {"op":"none"}\n'
    'explain the difference between 401 and 403 -> {"op":"none"}\n'
    'bosch dishwasher e24 error -> {"op":"search","sq":"Bosch dishwasher E24 error fix"}\n'
    'how did nvidia do on earnings? -> {"op":"fresh","sq":"Nvidia latest quarterly earnings 2026","s_rec":"month"}'
)

#: The assistant turn is prefilled with this, so generation starts at the op.
PREFILL = '{"op":"'

MAX_QUERY_CHARS = 160
MAX_USER_CHARS = 1500
MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_ENTRY_CHARS = 240

#: Output key order. One canonical serialization keeps training targets stable.
_KEY_ORDER = ("op", "ref", "sq", "s_rec")


@dataclass(frozen=True)
class Interpretation:
    """One parsed SLM answer."""

    op: Op
    sq: str | None = None
    s_rec: Recency | None = None
    ref: Literal["prev"] | None = None

    def to_json(self) -> str:
        """The canonical sparse form: fixed key order, no spaces, defaults omitted."""
        fields = {"op": self.op, "ref": self.ref, "sq": self.sq, "s_rec": self.s_rec}
        kept = {key: fields[key] for key in _KEY_ORDER if fields[key] is not None}
        return json.dumps(kept, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class SearchSpec:
    """A search the SLM asked for."""

    query: str
    recency: Recency | None = None


@dataclass(frozen=True)
class TokenLogprob:
    """One generated token with the alternatives the server reported for its position."""

    token: str
    top: Mapping[str, float]  # token text -> log-probability


def format_input(
    user_message: str,
    *,
    history: Sequence[tuple[str, str]] = (),
    state: Mapping[str, Any] | None = None,
) -> str:
    """Build the user message the SLM reads.

    ``history`` is ``(role, content)`` pairs, oldest first, ``role`` being ``"user"`` or
    ``"assistant"``. Only the last four are kept, each clipped to 240 characters, so the
    cost of a turn does not grow with the conversation.

    ``state`` is small facts about the reader, for example
    ``{"date": "2026-12-08", "dow": "Tue", "country": "US", "locale": "en"}``.
    The date matters: it is how the model writes "2026" into a query about "the latest".

    A first turn with no state and no history is passed through verbatim.
    """
    message = _clip_middle(user_message.strip(), MAX_USER_CHARS)
    entries = [(k, v) for k, v in (state or {}).items() if v is not None]
    kept_history = list(history)[-MAX_HISTORY_MESSAGES:]
    if not entries and not kept_history:
        return message

    parts: list[str] = []
    if entries:
        line = " ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in entries)
        parts.append(f"[STATE]\n{line}")
    if kept_history:
        lines = []
        for role, content in kept_history:
            tag = "U" if role == "user" else "A"
            flat = " ".join(content.split())[:MAX_HISTORY_ENTRY_CHARS].rstrip()
            lines.append(f"{tag}: {flat}")
        parts.append("[HISTORY]\n" + "\n".join(lines))
    parts.append(f"[USER]\n{message}")
    return "\n".join(parts)


def parse_output(text: str, *, prefilled: bool = True) -> Interpretation | None:
    """Parse the SLM's answer. Returns ``None`` for anything malformed: callers fail closed.

    With ``prefilled=True`` the text is the continuation after :data:`PREFILL`.
    """
    raw = (PREFILL + text) if prefilled else text
    start = raw.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    op = data.get("op")
    if op not in OPS:
        return None
    sq = data.get("sq")
    s_rec = data.get("s_rec")
    ref = data.get("ref")

    if sq is not None:
        if not isinstance(sq, str):
            return None
        sq = " ".join(sq.split())
        if not sq or len(sq) > MAX_QUERY_CHARS:
            return None
    if s_rec is not None and s_rec not in RECENCIES:
        return None
    if ref is not None and ref != "prev":
        return None

    # The same rules the training corpus is audited against.
    if op == "none" and (sq is not None or s_rec is not None):
        return None
    if op in ("search", "fresh") and sq is None:
        return None
    if op == "search" and s_rec is not None:
        return None  # evergreen facts are never narrowed by date
    return Interpretation(op=op, sq=sq, s_rec=s_rec, ref=ref)


def search_probability(
    tokens: Sequence[TokenLogprob] | None, *, prefilled: bool = True
) -> float | None:
    """The model's own probability that this turn wants a search.

    Reads the alternatives at the op position and sums the mass on ``search`` and
    ``fresh``. Summing both means a turn that is clearly a search, but borderline
    between evergreen and fresh, is not scored as unsure.

    Returns ``None`` when the server sent no log-probabilities.
    """
    if not tokens:
        return None
    index = _op_index(tokens, prefilled)
    if index is None:
        return None
    mass = 0.0
    for candidate, logprob in tokens[index].top.items():
        piece = candidate.strip().strip('"')
        if piece and any(_same_start(piece, op) for op in ("search", "fresh")):
            mass += math.exp(logprob)
    return max(0.0, min(1.0, mass))


def select_search(
    interpretation: Interpretation | None,
    p_search: float | None,
    *,
    search_bar: float = 0.7,
) -> SearchSpec | None:
    """Decide whether to start a search before the main model runs.

    All three must hold: the model wrote a query, it chose a search op, and its
    probability clears the calibrated bar. A missing probability fails closed, so a
    server that stops sending log-probabilities turns the feature off instead of
    turning the bar off.
    """
    if interpretation is None or interpretation.sq is None:
        return None
    if interpretation.op not in ("search", "fresh"):
        return None
    if not math.isfinite(search_bar) or search_bar > 1:
        return None
    if p_search is None or p_search < search_bar:
        return None
    return SearchSpec(query=interpretation.sq, recency=interpretation.s_rec)


def tokens_from_openai(logprobs: Mapping[str, Any] | None) -> list[TokenLogprob]:
    """Convert an OpenAI-style ``choice.logprobs`` object."""
    content = (logprobs or {}).get("content") or []
    out: list[TokenLogprob] = []
    for entry in content:
        top = {alt["token"]: float(alt["logprob"]) for alt in entry.get("top_logprobs") or []}
        top.setdefault(entry["token"], float(entry.get("logprob", 0.0)))
        out.append(TokenLogprob(token=entry["token"], top=top))
    return out


def _op_index(tokens: Sequence[TokenLogprob], prefilled: bool) -> int | None:
    if prefilled:
        for index, entry in enumerate(tokens):
            if entry.token.strip():
                return index
        return None
    seen = ""
    for index, entry in enumerate(tokens):
        if '"op":"' in seen.replace(" ", ""):
            return index
        seen += entry.token
    return None


def _same_start(piece: str, word: str) -> bool:
    """True when a token is the word, the start of it, or the word plus what follows."""
    return word.startswith(piece) or piece.startswith(word)


def _clip_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = max(32, limit * 11 // 15)
    tail = max(16, limit - head - 20)
    return f"{text[:head].rstrip()}\n...\n{text[-tail:].lstrip()}"


def iter_ops() -> Iterable[Op]:
    return iter(OPS)
