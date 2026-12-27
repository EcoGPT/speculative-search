import math

from speculative_search.contract import (
    Interpretation,
    TokenLogprob,
    format_input,
    parse_output,
    search_probability,
    select_search,
    tokens_from_openai,
)


def test_first_turn_without_state_is_verbatim():
    assert format_input("  latest nvidia earnings  ") == "latest nvidia earnings"


def test_state_and_history_are_bounded():
    history = [("user", f"question {i}") for i in range(10)] + [("assistant", "x" * 1000)]
    text = format_input("and now?", history=history, state={"date": "2026-12-08", "skip": None})
    assert text.startswith('[STATE]\ndate="2026-12-08"\n[HISTORY]\n')
    assert "skip" not in text
    body = text.split("[HISTORY]\n")[1].split("\n[USER]\n")[0].splitlines()
    assert len(body) == 4
    assert body[-1] == "A: " + "x" * 240
    assert text.endswith("[USER]\nand now?")


def test_long_message_keeps_head_and_tail():
    text = format_input("a" * 2000 + "TAIL")
    assert len(text) < 1600 and text.endswith("TAIL") and "\n...\n" in text


def test_parse_prefilled_outputs():
    assert parse_output('none"}') == Interpretation(op="none")
    assert parse_output('search","sq":"Bosch E24 error"}') == Interpretation("search", "Bosch E24 error")
    assert parse_output('fresh","ref":"prev","sq":"Nvidia  earnings 2026","s_rec":"month"} trailing') == (
        Interpretation("fresh", "Nvidia earnings 2026", "month", "prev")
    )


def test_parse_rejects_what_the_corpus_forbids():
    assert parse_output('none","sq":"x"}') is None
    assert parse_output('search"}') is None
    assert parse_output('search","sq":"x","s_rec":"week"}') is None
    assert parse_output('fresh","sq":"x","s_rec":"decade"}') is None
    assert parse_output('fresh","sq":"' + "x" * 200 + '"}') is None
    assert parse_output('maybe"}') is None
    assert parse_output('fresh","sq":"unterminated') is None
    assert parse_output("not json", prefilled=False) is None


def test_canonical_json_round_trips():
    value = Interpretation("fresh", "Fed rate decision 2026", "week", "prev")
    text = value.to_json()
    assert text == '{"op":"fresh","ref":"prev","sq":"Fed rate decision 2026","s_rec":"week"}'
    assert parse_output(text, prefilled=False) == value
    assert Interpretation("none").to_json() == '{"op":"none"}'


def _tok(token, **top):
    return TokenLogprob(token=token, top={k: math.log(v) for k, v in top.items()})


def test_search_probability_sums_search_and_fresh():
    tokens = [_tok("fresh", fresh=0.6, search=0.3, none=0.1), _tok('","')]
    assert search_probability(tokens) == 0.9 or abs(search_probability(tokens) - 0.9) < 1e-9


def test_search_probability_handles_split_tokens_and_quotes():
    tokens = [TokenLogprob("se", {"se": math.log(0.5), 'fresh"': math.log(0.2), "none": math.log(0.3)})]
    assert abs(search_probability(tokens) - 0.7) < 1e-9


def test_search_probability_unprefilled_finds_the_op_position():
    tokens = [_tok("{"), _tok('"op'), _tok('":"'), _tok("none", none=0.95, search=0.05), _tok('"}')]
    assert abs(search_probability(tokens, prefilled=False) - 0.05) < 1e-9


def test_missing_logprobs_fail_closed():
    assert search_probability(None) is None
    assert search_probability([]) is None
    value = Interpretation("fresh", "x")
    assert select_search(value, None) is None
    assert select_search(value, 0.69) is None
    assert select_search(value, 0.7).query == "x"
    assert select_search(value, 0.99, search_bar=1.01) is None
    assert select_search(Interpretation("none"), 0.99) is None
    assert select_search(None, 0.99) is None


def test_tokens_from_openai_shape():
    logprobs = {
        "content": [
            {
                "token": "fresh",
                "logprob": -0.1,
                "top_logprobs": [{"token": "fresh", "logprob": -0.1}, {"token": "none", "logprob": -2.4}],
            }
        ]
    }
    tokens = tokens_from_openai(logprobs)
    assert tokens[0].token == "fresh" and set(tokens[0].top) == {"fresh", "none"}
    assert tokens_from_openai(None) == []
