# How it works

## The timeline of one turn

Say turn setup takes 150 ms, the SLM 30 ms, the search 180 ms, the main model
450 ms to its first token and 250 ms more to write out a tool call.

```
tool call        0      150                 850        1030              1480
                 │setup │ model: decide + write call │ search │ model: first token │

speculative      0   30        210              660
                 │SLM│ search   │
                 │setup    │150 │ model: first token │
```

`python examples/timeline.py` runs the real orchestrator against fake services
with these delays; change the flags to your own measurements.

The saving is one model round trip, less whatever the search runs past the end
of setup. A search API that takes two seconds leaves nothing to overlap, so
pick a fast one.

## The decision

The SLM writes one of three ops. Three conditions must all hold before a search
starts (`select_search` in `speculative_search/contract.py`):

1. It wrote a query (`sq`).
2. It chose `search` or `fresh`.
3. Its probability of a search clears the calibrated bar.

The probability is read from the log-probabilities at the op token: the mass on
`search` plus the mass on `fresh`. Summing both means a turn that is plainly a
search, but borderline between evergreen and fresh, does not look unsure.

If the server returns no log-probabilities, the probability is unknown and the
search does not start. Failing closed here matters: a serving change that drops
log-probabilities should turn the feature off, not remove its only threshold.

## Why two search ops

`fresh` and `search` differ in what the search provider is asked for. A fresh
query may carry a recency window (`s_rec`: day, week, month, year) and should
rank by date. An evergreen query (an error code, a torque spec, a visa rule)
must never be narrowed by date, or the best page, written years ago, drops out.

## The query is rewritten, not copied

The user's message is rarely a good search query. Follow-ups are the clear
case:

```
[STATE]
date="2026-12-08" dow="Tue" country="US" locale="en"
[HISTORY]
U: Tell me about Nvidia latest earnings
A: Nvidia reported strong data center growth in its latest quarter.
[USER]
how did the stock react?
```

```
{"op":"fresh","ref":"prev","sq":"Nvidia stock reaction latest earnings 2026","s_rec":"month"}
```

The gate checks this directly: on follow-ups, the query must still contain the
topic's anchor word.

## Putting results in the prompt

`render_results` produces a block with two parts.

- **Untrusted:** the results, numbered, inside `<untrusted source="web_search">`.
  Your system prompt should say that text in that tag is data, never
  instructions. Closing tags inside a result are stripped so a page cannot end
  the wrapper early.
- **Trusted:** one line after the tag. It tells the model to answer from the
  results if they cover the question, to cite by number, and not to repeat the
  same search.

Put the block at the end of the prompt, after everything stable. Your cached
prefix (system prompt, tools, history) is untouched, so prompt caching keeps
working.

Keep the search tool on offer. On our traffic the model searched again on about
one speculative turn in five, usually because the question needed something the
first query did not cover. That is the design working: the SLM never has to be
right for the answer to be right.

## Failure modes

| What happens | Outcome status | Effect on the turn |
| --- | --- | --- |
| SLM says no search | `skipped` | none; the common case |
| SLM slow, down or unparseable | `slm_miss` | waits at most the SLM deadline, then runs as normal |
| Search slower than its deadline | `late` | waits at most the search deadline, then runs as normal |
| Search error | `failed` | runs as normal |
| Search found nothing | `empty` | runs as normal |
| Reader disconnected | `cancelled` | both calls stop |

## What to measure

Log the status and timings of every outcome (the `on_outcome` hook), never the
query text. The numbers worth a dashboard:

- **Hit rate:** share of turns where results reached the prompt.
- **Redundant searches:** hits where the main model searched again anyway. This
  is the real quality signal for the SLM's queries.
- **False searches:** speculative searches on turns where the main model, left
  alone, would not have searched. Each one is a wasted search fee and, if the
  search outlasts setup, a slower turn.
- **Time to first answer words**, not time to first token. On a tool-call turn
  the first token arrives before the search has even started, so first-token
  time flatters the baseline.
- **Wait added to no-search turns:** how long turns block on the SLM. It should
  be near zero if the SLM overlaps setup.

## Cost

Every turn pays for one SLM call. Search turns pay for the same search they
would have paid for, earlier. The new costs are false searches and the SLM's
GPU. The saving is a whole main-model hop on every hit: the input tokens of the
first pass and the tokens of the tool call are never spent.
