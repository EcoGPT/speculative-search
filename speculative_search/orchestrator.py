"""Speculative search: start the web search before the main model asks for it.

    handle = speculative.start(user_message, history=history, state=state)   # returns at once
    context = await load_everything_else_the_turn_needs()                     # your normal setup
    outcome = await handle.settle()                                           # usually done already
    messages = with_search_results(messages, outcome)                         # no-op on a miss

The rules, each one learned the hard way:

* **Fail open.** A slow SLM, a slow search, an error or an empty result set all
  end as a miss, and the turn runs exactly as it would have without this code.
  The main model still has its search tool.
* **Never block a turn that will not search.** ``settle()`` resolves the moment
  the SLM says no, or its deadline passes.
* **Bounded wait on a turn that will.** The search has its own tight deadline.
* **Cancel on disconnect.** ``handle.cancel()`` stops both calls.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Mapping, Protocol, Sequence

from .contract import Recency, SearchSpec, select_search
from .slm import SLMResult

Status = Literal[
    "ran",  # results are ready to put in the prompt
    "skipped",  # the SLM said no search (the common case)
    "slm_miss",  # the SLM missed its deadline, failed, or wrote something unparseable
    "empty",  # the search ran and found nothing
    "late",  # the search missed its deadline
    "failed",  # the search raised
    "cancelled",
]


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None
    #: A longer excerpt of the page, when the provider returns one.
    passage: str | None = None


class SearchFn(Protocol):
    def __call__(
        self, query: str, *, recency: Recency | None, max_results: int
    ) -> Awaitable[Sequence[SearchResult]]: ...


class Interpreter(Protocol):
    def interpret(
        self,
        user_message: str,
        *,
        history: Sequence[tuple[str, str]] = (),
        state: Mapping[str, Any] | None = None,
    ) -> Awaitable[SLMResult]: ...


@dataclass(frozen=True)
class Outcome:
    status: Status
    query: str | None = None
    recency: Recency | None = None
    results: tuple[SearchResult, ...] = ()
    p_search: float | None = None
    slm_ms: float | None = None
    search_ms: float | None = None
    #: Wall time from ``start()`` to the outcome.
    total_ms: float = 0.0

    @property
    def hit(self) -> bool:
        return self.status == "ran"


@dataclass
class Handle:
    """A speculative search in flight."""

    _task: "asyncio.Task[Outcome]"
    _started: float = field(default_factory=time.perf_counter)
    _explicitly_cancelled: bool = False

    async def settle(self) -> Outcome:
        """Wait for the outcome. Never raises; bounded by the two deadlines."""
        try:
            return await self._task
        except asyncio.CancelledError:
            if self._explicitly_cancelled and self._task.cancelled():
                return Outcome(status="cancelled", total_ms=_ms_since(self._started))
            if not self._task.done():
                self._task.cancel()
            raise

    def cancel(self) -> None:
        """Stop the SLM call and the search, for example when the reader disconnects."""
        self._explicitly_cancelled = True
        self._task.cancel()

    async def __aenter__(self) -> Handle:
        return self

    async def __aexit__(self, *_: object) -> None:
        if not self._task.done():
            self.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    @property
    def done(self) -> bool:
        return self._task.done()


class SpeculativeSearch:
    def __init__(
        self,
        slm: Interpreter,
        search: SearchFn,
        *,
        search_bar: float = 0.7,
        slm_deadline_s: float = 0.4,
        search_deadline_s: float = 1.2,
        max_results: int = 8,
        on_outcome: Callable[[Outcome], None] | None = None,
    ) -> None:
        """
        ``search_bar`` is the calibrated probability bar (``eval/gate.py --calibrate``).
        ``slm_deadline_s`` bounds what a turn that will not search can ever wait.
        ``search_deadline_s`` bounds what a turn that will search can wait.
        ``on_outcome`` is for telemetry. Log the status and timings, never the query.
        """
        self.slm = slm
        self.search = search
        self.search_bar = search_bar
        self.slm_deadline_s = slm_deadline_s
        self.search_deadline_s = search_deadline_s
        self.max_results = max_results
        self.on_outcome = on_outcome

    def start(
        self,
        user_message: str,
        *,
        history: Sequence[tuple[str, str]] = (),
        state: Mapping[str, Any] | None = None,
    ) -> Handle:
        """Begin at the earliest point the user's message is known. Returns immediately."""
        started = time.perf_counter()
        task = asyncio.ensure_future(self._run(user_message, history, state, started))
        return Handle(task, started)

    async def _run(
        self,
        user_message: str,
        history: Sequence[tuple[str, str]],
        state: Mapping[str, Any] | None,
        started: float,
    ) -> Outcome:
        try:
            outcome = await self._decide_and_search(user_message, history, state, started)
        except asyncio.CancelledError:
            self._emit(Outcome(status="cancelled", total_ms=_ms_since(started)))
            raise
        self._emit(outcome)
        return outcome

    def _emit(self, outcome: Outcome) -> None:
        if self.on_outcome is not None:
            try:
                self.on_outcome(outcome)
            except Exception:  # telemetry must never fail a turn
                pass

    async def _decide_and_search(
        self,
        user_message: str,
        history: Sequence[tuple[str, str]],
        state: Mapping[str, Any] | None,
        started: float,
    ) -> Outcome:
        try:
            slm = await asyncio.wait_for(
                self.slm.interpret(user_message, history=history, state=state),
                timeout=self.slm_deadline_s,
            )
        except Exception:  # timeout or a client that raised: both are a miss
            return Outcome(status="slm_miss", total_ms=_ms_since(started))

        spec: SearchSpec | None = select_search(
            slm.interpretation, slm.p_search, search_bar=self.search_bar
        )
        if spec is None:
            status: Status = "slm_miss" if slm.interpretation is None else "skipped"
            return Outcome(
                status=status, p_search=slm.p_search, slm_ms=slm.ms, total_ms=_ms_since(started)
            )

        search_started = time.perf_counter()
        limit = max(0, self.max_results)
        base = dict(query=spec.query, recency=spec.recency, p_search=slm.p_search, slm_ms=slm.ms)
        try:
            results = await asyncio.wait_for(
                self.search(spec.query, recency=spec.recency, max_results=limit),
                timeout=self.search_deadline_s,
            )
        except asyncio.TimeoutError:
            return Outcome(
                status="late",
                search_ms=_ms_since(search_started),
                total_ms=_ms_since(started),
                **base,
            )
        except Exception:
            return Outcome(
                status="failed",
                search_ms=_ms_since(search_started),
                total_ms=_ms_since(started),
                **base,
            )
        trimmed = tuple(results)[:limit]
        return Outcome(
            status="ran" if trimmed else "empty",
            results=trimmed,
            search_ms=_ms_since(search_started),
            total_ms=_ms_since(started),
            **base,
        )


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000
