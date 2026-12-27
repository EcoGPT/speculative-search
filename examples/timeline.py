"""Where the time goes, with and without speculative search. A calculator, not a benchmark.

    python examples/timeline.py
    python examples/timeline.py --setup 150 --slm 27 --search 180 --llm-ttft 450 --tool-call 250

Plug in your own measured latencies (milliseconds). It runs the real orchestrator
against fake services that sleep for those durations, and prints time to first
answer token for both designs.

Baseline (tool call):   setup -> model decides to search -> search -> model answers
Speculative:            setup ─┐
                        SLM -> search ─┴-> model answers
"""

from __future__ import annotations

import argparse
import asyncio
import time

from speculative_search import Interpretation, SLMResult, SearchResult, SpeculativeSearch


async def baseline(a: argparse.Namespace) -> float:
    started = time.perf_counter()
    await asyncio.sleep(a.setup / 1000)
    await asyncio.sleep((a.llm_ttft + a.tool_call) / 1000)  # hop 1: decide, write the tool call
    await asyncio.sleep(a.search / 1000)  # the search itself
    await asyncio.sleep(a.llm_ttft / 1000)  # hop 2: first answer token
    return (time.perf_counter() - started) * 1000


async def speculative(a: argparse.Namespace) -> float:
    class FakeSLM:
        async def interpret(self, user_message, *, history=(), state=None):
            await asyncio.sleep(a.slm / 1000)
            return SLMResult(Interpretation(op="fresh", sq="example query"), 0.99, a.slm, "")

    async def fake_search(query, *, recency, max_results):
        await asyncio.sleep(a.search / 1000)
        return [SearchResult(title="Example", url="https://example.com", snippet="...")]

    started = time.perf_counter()
    handle = SpeculativeSearch(FakeSLM(), fake_search).start("example question")
    await asyncio.sleep(a.setup / 1000)  # turn setup overlaps the SLM and the search
    outcome = await handle.settle()
    assert outcome.hit
    await asyncio.sleep(a.llm_ttft / 1000)  # one hop: first answer token
    return (time.perf_counter() - started) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", type=float, default=150, help="turn setup before the model call")
    parser.add_argument("--slm", type=float, default=30, help="SLM round trip")
    parser.add_argument("--search", type=float, default=180, help="search API round trip")
    parser.add_argument("--llm-ttft", type=float, default=450, help="main model time to first token")
    parser.add_argument("--tool-call", type=float, default=250, help="time to generate the tool call")
    args = parser.parse_args()

    base = asyncio.run(baseline(args))
    spec = asyncio.run(speculative(args))
    print(f"tool-call search:    {base:6.0f} ms to first answer token")
    print(f"speculative search:  {spec:6.0f} ms to first answer token")
    print(f"saved:               {base - spec:6.0f} ms ({(base - spec) / base:.0%} less time)")


if __name__ == "__main__":
    main()
