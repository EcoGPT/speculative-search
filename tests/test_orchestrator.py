import asyncio
import time

import pytest

from speculative_search import Interpretation, SLMResult, SearchResult, SpeculativeSearch


class FakeSLM:
    def __init__(self, interpretation, p_search=0.99, delay=0.01, error=None):
        self.interpretation, self.p_search, self.delay, self.error = interpretation, p_search, delay, error
        self.calls = 0

    async def interpret(self, user_message, *, history=(), state=None):
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return SLMResult(self.interpretation, self.p_search, self.delay * 1000, "")


def search_returning(results, delay=0.01, error=None):
    calls = []

    async def search(query, *, recency, max_results):
        calls.append((query, recency, max_results))
        await asyncio.sleep(delay)
        if error:
            raise error
        return results

    search.calls = calls
    return search


HIT = [SearchResult(title="t", url="https://example.com", snippet="s")]
WANTS_SEARCH = Interpretation("fresh", "nvidia earnings 2026", "month")


async def test_hit_carries_query_and_results():
    search = search_returning(HIT)
    outcome = await SpeculativeSearch(FakeSLM(WANTS_SEARCH), search).start("q").settle()
    assert outcome.status == "ran" and outcome.hit
    assert outcome.query == "nvidia earnings 2026" and outcome.recency == "month"
    assert outcome.results == tuple(HIT)
    assert search.calls == [("nvidia earnings 2026", "month", 8)]


async def test_no_search_turn_never_calls_search_and_settles_fast():
    search = search_returning(HIT, delay=1)
    started = time.perf_counter()
    outcome = await SpeculativeSearch(FakeSLM(Interpretation("none"), 0.01), search).start("write a poem").settle()
    assert outcome.status == "skipped" and not outcome.hit
    assert search.calls == []
    assert time.perf_counter() - started < 0.2


async def test_below_bar_or_missing_probability_skips():
    for p in (0.5, None):
        search = search_returning(HIT)
        outcome = await SpeculativeSearch(FakeSLM(WANTS_SEARCH, p), search).start("q").settle()
        assert outcome.status == "skipped" and search.calls == []


async def test_slow_slm_misses_its_deadline_without_blocking_the_turn():
    search = search_returning(HIT)
    spec = SpeculativeSearch(FakeSLM(WANTS_SEARCH, delay=1), search, slm_deadline_s=0.05)
    started = time.perf_counter()
    outcome = await spec.start("q").settle()
    assert outcome.status == "slm_miss" and search.calls == []
    assert time.perf_counter() - started < 0.3


async def test_slm_error_and_unparseable_answer_are_misses():
    for slm in (FakeSLM(WANTS_SEARCH, error=RuntimeError("boom")), FakeSLM(None)):
        outcome = await SpeculativeSearch(slm, search_returning(HIT)).start("q").settle()
        assert outcome.status == "slm_miss"


async def test_search_outcomes_fail_open():
    cases = [
        (search_returning([], delay=0.01), "empty"),
        (search_returning(HIT, delay=1), "late"),
        (search_returning(HIT, error=RuntimeError("503")), "failed"),
    ]
    for search, expected in cases:
        spec = SpeculativeSearch(FakeSLM(WANTS_SEARCH), search, search_deadline_s=0.05)
        outcome = await spec.start("q").settle()
        assert outcome.status == expected and not outcome.hit and outcome.results == ()
        assert outcome.query == "nvidia earnings 2026"


async def test_start_returns_immediately_and_overlaps_setup():
    spec = SpeculativeSearch(FakeSLM(WANTS_SEARCH, delay=0.05), search_returning(HIT, delay=0.1))
    started = time.perf_counter()
    handle = spec.start("q")
    assert time.perf_counter() - started < 0.02 and not handle.done
    await asyncio.sleep(0.2)  # the turn's own setup
    assert handle.done
    outcome = await handle.settle()
    assert outcome.hit
    assert time.perf_counter() - started < 0.3  # setup and search overlapped, not added


async def test_cancel_stops_work():
    search = search_returning(HIT, delay=1)
    handle = SpeculativeSearch(FakeSLM(WANTS_SEARCH), search).start("q")
    await asyncio.sleep(0.03)
    handle.cancel()
    outcome = await handle.settle()
    assert outcome.status == "cancelled"


async def test_telemetry_hook_sees_every_outcome_and_cannot_break_a_turn():
    seen = []

    def hook(outcome):
        seen.append(outcome.status)
        raise RuntimeError("telemetry down")

    spec = SpeculativeSearch(FakeSLM(WANTS_SEARCH), search_returning(HIT), on_outcome=hook)
    assert (await spec.start("q").settle()).hit
    assert seen == ["ran"]


async def test_max_results_is_enforced():
    many = [SearchResult(title=str(i), url=f"https://example.com/{i}") for i in range(20)]
    outcome = await SpeculativeSearch(FakeSLM(WANTS_SEARCH), search_returning(many), max_results=3).start("q").settle()
    assert len(outcome.results) == 3
