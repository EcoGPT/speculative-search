# Training the SLM

## 1. Build the corpus

```bash
python corpus/build.py --out out/corpus
```

This writes `train.jsonl`, `dev.jsonl`, `eval_gate.jsonl` and `manifest.json`.
Each row is a chat example plus a `meta` object for the gate:

```json
{"messages": [
  {"role": "system", "content": "Decide whether the user turn needs a web search ..."},
  {"role": "user", "content": "[STATE]\ndate=\"2026-06-22\" dow=\"Mon\" country=\"US\" locale=\"en\"\n[USER]\nlatest nvidia earnings report"},
  {"role": "assistant", "content": "{\"op\":\"fresh\",\"sq\":\"Nvidia latest quarterly earnings 2026\",\"s_rec\":\"month\"}"}],
 "meta": {"bucket": "fresh_turn1", "split": "train", "split_key": "fresh_nvidia_earnings", "expected_search": true, "anchor": "nvidia"}}
```

### What is in it

| Bucket | Target | Teaches |
| --- | --- | --- |
| `fresh_turn1` | `{"op":"fresh","sq":…}` | news, earnings, prices, releases, scores; the year comes from `[STATE]` |
| `fresh_followup` | `…"ref":"prev"…` | resolving "they", "it", "the stock" from history |
| `evergreen_turn1` | `{"op":"search","sq":…}` | long-tail facts a model will not know reliably: error codes, specs, rules |
| `evergreen_followup` | `…"ref":"prev"…` | the same, mid-conversation |
| `neg_*` (six kinds) | `{"op":"none"}` | writing, textbook knowledge, advice, coding, reasoning, chat about the conversation |

Negatives are kept at least 1:1 with positives in every language and split. A
router that searches on everything is slow and expensive, and the hard cases
are the negatives that look like questions.

### Splits

Whole topics are assigned to `train`, `dev` or `eval_gate` by a hash of the
topic key. No topic appears in two splits, including between a first turn and
its follow-ups. The gate therefore measures questions the model has not seen,
and the assignment does not change when you change the seed or add rows.

### Extending the catalog

`corpus/catalog.json` is a seed of 20 search topics and 18 negatives in five
languages. Add your own:

- **Fresh topics** need `prompts`, a `query` template (use `{year}`), an
  `anchor` word the query must keep, and a first turn plus follow-ups.
- **Evergreen topics** are the same without `{year}` or `recency`.
- **Negatives** need prompts, and a first turn if they are follow-ups.

Write topics from the patterns in your product's traffic, not from real
messages. `build.py` audits every row (canonical JSON, anchor present, nothing
shaped like an email address or a social security number) and writes nothing if
a row fails.

If your assistant has dedicated tools that answer without the web (weather, a
calculator, unit conversion), add those turns as negatives too.

## 2. Train

```bash
pip install -e ".[train]"
python train/train_lora.py --train out/corpus/train.jsonl --val out/corpus/dev.jsonl --out out/adapter
```

| Setting | Value |
| --- | --- |
| Base | `Qwen/Qwen3.5-4B` (any small chat model with a chat template works) |
| Method | LoRA on attention and MLP projections, bf16 |
| Rank / alpha / dropout | 32 / 64 / 0.05 |
| Epochs, batch, learning rate | 2, 32, 2e-4 with cosine decay |
| Loss | on the assistant's JSON only |

`--max-steps 20` gives a quick smoke run.

The examples are rendered with the tokenizer's own chat template with thinking
off, the same render the server produces at inference. Keep them identical. A
difference between the training render and the serving render is the usual way
a tuned router loses accuracy on the way to production.

## 3. Calibrate, then certify

```bash
ADAPTER=out/adapter ./train/serve_vllm.sh

python eval/gate.py --rows out/corpus/dev.jsonl --endpoint http://127.0.0.1:8000/v1 --calibrate \
  --save-predictions out/dev-preds.jsonl

python eval/gate.py --rows out/corpus/eval_gate.jsonl --endpoint http://127.0.0.1:8000/v1 --search-bar <bar>
```

`--calibrate` sweeps the bar and returns the lowest one that passes on `dev`:
the most recall the false-search limit allows. It refuses to run on gate rows.
Run the sealed split once per checkpoint; if you tune against it, it stops
telling you anything.

| Criterion | Limit | Why |
| --- | --- | --- |
| `false_search_upper95` | under 5% | One-sided 95% Clopper-Pearson bound on no-search turns that would have searched. |
| `followup_anchor_rate` | at least 90% | Rewritten follow-up queries must still name the topic. |
| `evergreen_recency_leaks` | 0 | No date filter on facts that do not change. |

Recall is reported, not gated. Raise it by adding topics, not by lowering the
bar past what `dev` supports.

## 4. After it ships

The offline gate measures the corpus. Production measures your users. Our
first checkpoint passed this gate and then fired on about 1 real turn in 700
([what we learned](models.md#what-we-use-and-why)). Watch
redundant searches and false searches (see
[what to measure](how-it-works.md#what-to-measure)), and turn the patterns you
find into new catalog topics.
