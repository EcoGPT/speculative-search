"""Score a checkpoint before it is allowed to spend money on searches.

Calibrate the probability bar on ``dev`` (never on the sealed gate):

    python eval/gate.py --rows out/corpus/dev.jsonl --endpoint http://127.0.0.1:8000/v1 \\
        --model search-slm --calibrate --save-predictions out/dev-preds.jsonl

Then certify once on the sealed split with that bar:

    python eval/gate.py --rows out/corpus/eval_gate.jsonl --endpoint http://127.0.0.1:8000/v1 \\
        --model search-slm --search-bar 0.7

The gate passes when all three hold:

* ``false_search_upper95 < 5%``: the one-sided 95% Clopper-Pearson upper bound on the
  share of no-search turns that would have started a search. A point estimate of
  zero on forty rows proves little; the bound says what you can actually claim.
  This is what guards search spend and the latency of turns that never needed one.
* ``followup_anchor_rate >= 90%``: on follow-ups that searched, the rewritten query
  still names the topic from history ("how did the stock react?" must search for
  Nvidia, not for "the stock").
* ``evergreen_recency_leaks == 0``: no date filter on facts that do not change.

Recall is reported, not gated: a missed search costs nothing, because the main
model still has its search tool.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corpus.build import fold  # noqa: E402
from speculative_search.contract import parse_output, select_search  # noqa: E402
from speculative_search.slm import SLMClient  # noqa: E402

FALSE_SEARCH_UPPER95_LIMIT = 0.05
FOLLOWUP_ANCHOR_FLOOR = 0.90
GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99)


def upper_bound(failures: int, trials: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper confidence bound on a binomial rate."""
    if trials <= 0:
        return 1.0
    if failures >= trials:
        return 1.0
    alpha = 1 - confidence
    low, high = failures / trials, 1.0
    for _ in range(60):  # bisection on P(X <= failures | p) = alpha
        mid = (low + high) / 2
        if _binomial_cdf(failures, trials, mid) > alpha:
            low = mid
        else:
            high = mid
    return high


def score(
    rows: list[dict[str, Any]], predictions: dict[str, dict[str, Any]], search_bar: float
) -> dict[str, Any]:
    negatives = false_searches = 0
    positives = triggered = 0
    followups_triggered = followups_anchored = 0
    recency_leaks = missing = 0
    for row in rows:
        meta = row["meta"]
        prediction = predictions.get(meta["id"])
        if prediction is None:
            missing += 1
            continue
        raw = prediction.get("raw") or ""
        parsed = parse_output(raw, prefilled=prediction.get("prefilled", True))
        spec = select_search(parsed, prediction.get("p_search"), search_bar=search_bar)
        if meta["bucket"].startswith("evergreen") and _has_recency(raw, prediction):
            recency_leaks += 1
        if not meta["expected_search"]:
            negatives += 1
            false_searches += spec is not None
            continue
        positives += 1
        if spec is None:
            continue
        triggered += 1
        if meta["bucket"].endswith("followup") and meta.get("anchor"):
            followups_triggered += 1
            followups_anchored += fold(meta["anchor"]) in fold(spec.query)

    false_upper = upper_bound(false_searches, negatives)
    anchor_rate = (
        followups_anchored / followups_triggered if followups_triggered else None
    )
    report = {
        "search_bar": search_bar,
        "rows": len(rows),
        "missing_predictions": missing,
        "negatives": negatives,
        "false_searches": false_searches,
        "false_search_rate": false_searches / negatives if negatives else None,
        "false_search_upper95": false_upper,
        "positives": positives,
        "recall": triggered / positives if positives else None,
        "followup_anchor_rate": anchor_rate,
        "evergreen_recency_leaks": recency_leaks,
    }
    report["passed"] = (
        missing == 0
        and negatives > 0
        and false_upper < FALSE_SEARCH_UPPER95_LIMIT
        and recency_leaks == 0
        and (anchor_rate is None or anchor_rate >= FOLLOWUP_ANCHOR_FLOOR)
    )
    return report


def calibrate(rows: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pick the lowest bar that passes: the most recall the false-search limit allows."""
    if any(row["meta"]["split"] == "eval_gate" for row in rows):
        raise SystemExit("refusing to calibrate on eval_gate rows: the gate split stays sealed")
    sweep = [score(rows, predictions, bar) for bar in GRID]
    passing = [point for point in sweep if point["passed"]]
    return {
        "search_bar": passing[0]["search_bar"] if passing else None,
        "certified": bool(passing),
        "sweep": [
            {key: point[key] for key in ("search_bar", "false_search_upper95", "recall", "passed")}
            for point in sweep
        ],
    }


async def predict(
    rows: list[dict[str, Any]], *, endpoint: str, model: str, prefill: bool, concurrency: int
) -> dict[str, dict[str, Any]]:
    client = SLMClient(endpoint, model, prefill=prefill, timeout_s=30)
    gate = asyncio.Semaphore(concurrency)
    out: dict[str, dict[str, Any]] = {}

    async def one(row: dict[str, Any]) -> None:
        meta = row["meta"]
        async with gate:
            result = await client.interpret(
                meta["text"], history=[tuple(h) for h in meta["history"]], state=meta["state"]
            )
        if result.failed:  # no answer is not a "no search": leave the row missing
            return
        out[meta["id"]] = {
            "raw": result.raw,
            "p_search": result.p_search,
            "ms": round(result.ms, 1),
            "prefilled": prefill,
        }

    await asyncio.gather(*(one(row) for row in rows))
    await client.aclose()
    return out


def _binomial_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        log_term = (
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * log_p + (n - i) * log_q
        )
        total += math.exp(log_term)
    return min(1.0, total)


def _has_recency(raw: str, prediction: dict[str, Any]) -> bool:
    text = raw if not prediction.get("prefilled", True) else '{"op":"' + raw
    try:
        data, _ = json.JSONDecoder().raw_decode(text[text.find("{") :])
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(data, dict) and data.get("op") == "search" and "s_rec" in data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL ending in /v1")
    parser.add_argument("--model", default="search-slm")
    parser.add_argument("--no-prefill", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--predictions", type=Path, help="score saved predictions instead")
    parser.add_argument("--save-predictions", type=Path)
    parser.add_argument("--search-bar", type=float, default=0.7)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    rows = _read_jsonl(args.rows)
    if args.predictions:
        predictions = {p["id"]: p for p in _read_jsonl(args.predictions)}
    elif args.endpoint:
        predictions = asyncio.run(
            predict(
                rows,
                endpoint=args.endpoint,
                model=args.model,
                prefill=not args.no_prefill,
                concurrency=args.concurrency,
            )
        )
    else:
        raise SystemExit("pass --endpoint or --predictions")
    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("w", encoding="utf-8") as handle:
            for row_id, prediction in predictions.items():
                handle.write(json.dumps({"id": row_id, **prediction}, ensure_ascii=False) + "\n")

    report = calibrate(rows, predictions) if args.calibrate else score(rows, predictions, args.search_bar)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    if not args.calibrate and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
