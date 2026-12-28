import asyncio

import pytest

from speculative_search import Interpretation, SearchResult, SLMResult, SpeculativeSearch

HIT = [SearchResult(title="t", url="https://example.com", snippet="s")]
WANTS_SEARCH = Interpretation("fresh", "nvidia earnings 2026", "month")


class SlowSLM:
    def __init__(self, delay: float = 0.02):
        self.delay = delay
        self.finished = 0

    async def interpret(self, user_message, *, history=(), state=None):
        await asyncio.sleep(self.delay)
        self.finished += 1
        return SLMResult(WANTS_SEARCH, 0.99, self.delay * 1000, "")


async def test_external_cancellation_of_settle_stops_background_search():
    slm = SlowSLM(delay=0.02)
    search_calls = 0

    async def search(query, *, recency, max_results):
        nonlocal search_calls
        search_calls += 1
        return HIT

    spec = SpeculativeSearch(slm, search)

    async def request_handler():
        handle = spec.start("how did nvidia do?")
        return await handle.settle()

    req = asyncio.create_task(request_handler())
    await asyncio.sleep(0.005)
    req.cancel()
    with pytest.raises(asyncio.CancelledError):
        await req
    await asyncio.sleep(0.04)
    assert slm.finished == 0
    assert search_calls == 0


async def test_async_context_manager_cancels_on_setup_error():
    slm = SlowSLM(delay=0.02)
    search_calls = 0

    async def search(query, *, recency, max_results):
        nonlocal search_calls
        search_calls += 1
        return HIT

    spec = SpeculativeSearch(slm, search)
    with pytest.raises(RuntimeError, match="setup boom"):
        async with spec.start("how did nvidia do?"):
            await asyncio.sleep(0.005)
            raise RuntimeError("setup boom")

    await asyncio.sleep(0.04)
    assert slm.finished == 0
    assert search_calls == 0


async def test_async_context_manager_returns_outcome_on_normal_path():
    async def search(query, *, recency, max_results):
        return HIT

    spec = SpeculativeSearch(SlowSLM(delay=0.005), search)
    async with spec.start("how did nvidia do?") as handle:
        outcome = await handle.settle()
    assert outcome.hit and outcome.results == tuple(HIT)
