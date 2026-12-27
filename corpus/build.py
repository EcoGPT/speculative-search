"""Build the training corpus for the search SLM from the topic catalog.

    python corpus/build.py --out out/corpus

Writes ``train.jsonl``, ``dev.jsonl``, ``eval_gate.jsonl`` and ``manifest.json``.
Each row is a chat-format training example plus a ``meta`` object the gate reads.

What the corpus teaches, in five languages (en, es, pt, fr, de):

* fresh questions (news, prices, releases, scores) -> ``{"op":"fresh","sq":...}``
* long-tail evergreen facts (error codes, torque specs, entry rules) -> ``{"op":"search","sq":...}``
* follow-ups whose pronouns must be resolved from history -> ``"ref":"prev"`` and a
  standalone ``sq`` that still names the topic
* hard negatives, at least one for every positive: writing, textbook knowledge,
  advice, coding, reasoning, and chat about the conversation -> ``{"op":"none"}``

Two properties are worth keeping if you extend it:

* **Splits are by topic, not by row.** A topic lands whole in train, dev or the
  sealed gate, so the gate measures new topics and not memorised ones.
* **The build is deterministic** for a given seed and catalog.

The catalog is synthetic or public reference material. No user text.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_search.contract import (  # noqa: E402
    SYSTEM,
    Interpretation,
    format_input,
    parse_output,
)

CATALOG = Path(__file__).resolve().parent / "catalog.json"
SPLITS = ("train", "dev", "eval_gate")
SPLIT_SALT = "speculative-search-v1"
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DATES = ("2026-03-14", "2026-06-22", "2026-09-10", "2026-11-18", "2026-12-08")
PII = (
    ("email", re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)


def build(
    catalog: dict[str, Any], *, per_locale: int = 240, seed: str = "v1"
) -> list[dict[str, Any]]:
    rng = _rng(f"corpus|{seed}")
    split_of = _split_table(catalog)
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    counter = 0

    def row(
        *,
        locale: str,
        bucket: str,
        key: str,
        text: str,
        target: Interpretation,
        state: dict[str, str],
        history: list[tuple[str, str]],
        anchor: str | None = None,
    ) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        expected_search = target.op != "none"
        return {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": format_input(text, history=history, state=state)},
                {"role": "assistant", "content": target.to_json()},
            ],
            "meta": {
                "id": f"ss-{locale}-{bucket}-{counter:05d}",
                "bucket": bucket,
                "locale": locale,
                "split": split_of[key],
                "split_key": key,
                "expected_search": expected_search,
                "anchor": anchor,
                "text": text,
                "history": history,
                "state": state,
            },
        }

    def reader_state(locale: str, country: str | None = None) -> dict[str, str]:
        date = rng.choice(DATES)
        return {
            "date": date,
            "dow": DAYS[datetime.date.fromisoformat(date).weekday()],
            "country": country or rng.choice(catalog["country_by_locale"][locale]),
            "locale": locale,
        }

    for locale in catalog["locales"]:
        for _ in range(per_locale):
            roll = rng.random()
            if roll < 0.60:
                topic = rng.choice(catalog["fresh"])
                state = reader_state(locale, topic.get("country"))
                year = state["date"][:4]
                is_followup = roll >= 0.35
                query = topic["followup_query" if is_followup else "query"].replace("{year}", year)
                history = [tuple(_pair(topic["turn1_history"][locale]))] if is_followup else []
                positives.append(
                    row(
                        locale=locale,
                        bucket="fresh_followup" if is_followup else "fresh_turn1",
                        key=topic["key"],
                        text=rng.choice(
                            topic["followup_prompts" if is_followup else "prompts"][locale]
                        ),
                        target=Interpretation(
                            op="fresh",
                            sq=query,
                            s_rec=topic.get("recency"),
                            ref="prev" if is_followup else None,
                        ),
                        state=state,
                        history=_flatten(history),
                        anchor=topic["anchor"],
                    )
                )
            else:
                topic = rng.choice(catalog["evergreen"])
                is_followup = roll >= 0.85
                history = [tuple(_pair(topic["turn1_history"][locale]))] if is_followup else []
                positives.append(
                    row(
                        locale=locale,
                        bucket="evergreen_followup" if is_followup else "evergreen_turn1",
                        key=topic["key"],
                        text=rng.choice(
                            topic["followup_prompts" if is_followup else "prompts"][locale]
                        ),
                        target=Interpretation(
                            op="search",
                            sq=topic["followup_query" if is_followup else "query"],
                            ref="prev" if is_followup else None,
                        ),
                        state=reader_state(locale),
                        history=_flatten(history),
                        anchor=topic["anchor"],
                    )
                )

        # Oversample negatives so every (locale, split) keeps at least 1:1 after balancing.
        for _ in range(math.ceil(per_locale * 1.25)):
            spec = rng.choice(catalog["negatives"])
            history = [tuple(_pair(spec["history"][locale]))] if "history" in spec else []
            negatives.append(
                row(
                    locale=locale,
                    bucket=spec["bucket"],
                    key=spec["key"],
                    text=rng.choice(spec["prompts"][locale]),
                    target=Interpretation(op="none"),
                    state=reader_state(locale),
                    history=_flatten(history),
                )
            )

    # A model that searches on everything is slow and expensive. Keep negatives >= positives
    # in every (locale, split) by trimming positives.
    balanced: list[dict[str, Any]] = []
    for locale in catalog["locales"]:
        for split in SPLITS:
            neg = [r for r in negatives if _at(r, locale, split)]
            pos = [r for r in positives if _at(r, locale, split)]
            _rng(f"trim|{seed}|{locale}|{split}").shuffle(pos)
            balanced.extend(pos[: len(neg)])
            balanced.extend(neg)
    _rng(f"final|{seed}").shuffle(balanced)
    return balanced


def fold(text: str) -> str:
    """Lowercase letters and digits, accents dropped: the form anchors are compared in."""
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    return re.sub(r"[^\w]+", " ", stripped.lower()).strip()


def row_problems(row: dict[str, Any]) -> list[str]:
    """Audit one row against the contract. An empty list means the row is sound."""
    issues: list[str] = []
    target = row["messages"][2]["content"]
    parsed = parse_output(target, prefilled=False)
    if parsed is None:
        return ["target does not parse"]
    if parsed.to_json() != target:
        issues.append("target is not in canonical form")
    meta = row["meta"]
    if meta["expected_search"] != (parsed.sq is not None):
        issues.append("expected_search disagrees with the target")
    if meta["anchor"] and parsed.sq and fold(meta["anchor"]) not in fold(parsed.sq):
        issues.append(f'sq is missing its anchor "{meta["anchor"]}"')
    for message in row["messages"]:
        for name, pattern in PII:
            if pattern.search(message["content"]):
                issues.append(f"looks like {name}")
    return issues


def _split_table(catalog: dict[str, Any]) -> dict[str, str]:
    """Assign whole topics to splits, stratified by family: about 70 / 15 / 15."""
    table: dict[str, str] = {}

    def assign(keys: list[str]) -> None:
        ordered = sorted(
            keys, key=lambda key: hashlib.sha256(f"{SPLIT_SALT}|{key}".encode()).hexdigest()
        )
        held = max(1, round(len(ordered) * 0.15))
        train_end = max(1, len(ordered) - 2 * held)
        dev_end = min(len(ordered) - 1, train_end + held)
        for index, key in enumerate(ordered):
            table[key] = (
                "train" if index < train_end else "dev" if index < dev_end else "eval_gate"
            )

    assign([topic["key"] for topic in catalog["fresh"]])
    assign([topic["key"] for topic in catalog["evergreen"]])
    by_bucket: dict[str, list[str]] = {}
    for spec in catalog["negatives"]:
        by_bucket.setdefault(spec["bucket"], []).append(spec["key"])
    for keys in by_bucket.values():
        assign(keys)
    return table


def _rng(seed: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big"))


def _pair(value: list[str]) -> tuple[str, str]:
    return value[0], value[1]


def _flatten(history: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for user, assistant in history:
        out.extend([("user", user), ("assistant", assistant)])
    return out


def _at(row: dict[str, Any], locale: str, split: str) -> bool:
    return row["meta"]["locale"] == locale and row["meta"]["split"] == split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("out/corpus"))
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--per-locale", type=int, default=240)
    parser.add_argument("--seed", default="v1")
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    rows = build(catalog, per_locale=args.per_locale, seed=args.seed)
    problems = [(row["meta"]["id"], issue) for row in rows for issue in row_problems(row)]
    if problems:
        for row_id, issue in problems[:20]:
            print(f"{row_id}: {issue}", file=sys.stderr)
        raise SystemExit(f"{len(problems)} problem(s); nothing written")

    args.out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for split in SPLITS:
        kept = [row for row in rows if row["meta"]["split"] == split]
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split][row["meta"]["bucket"]] += 1
    manifest = {
        "seed": args.seed,
        "per_locale": args.per_locale,
        "rows": {split: sum(counts[split].values()) for split in SPLITS},
        "buckets": {split: dict(sorted(counts[split].items())) for split in SPLITS},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["rows"]))


if __name__ == "__main__":
    main()
