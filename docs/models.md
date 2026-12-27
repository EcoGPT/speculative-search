# Choosing the model

## What the job needs

1. **Decide** whether the turn needs the web. This is classification.
2. **Write the query.** A standalone search query with pronouns resolved and
   the year filled in. This is generation, and it is the part a plain
   classifier cannot do.
3. **Say how sure it is**, as a probability you can calibrate a threshold on.
4. **Be fast enough to hide inside turn setup**: tens of milliseconds, on every
   turn, mostly to say "no".
5. **Stay cheap.** It runs on every message, including the ones that never
   search.

## What we use, and why

We use a small generative language model, fine-tuned to write the JSON contract
in this repo, served by vLLM on our own GPUs.

**Why generative.** Requirement 2. The user's message is rarely a good search
query, and a follow-up like "how did the stock react?" is useless without the
conversation. One model that both decides and writes the query keeps it to a
single call. The same call also does other routing for us, which a classifier
head could not.

**Why this small.** Most answers are `{"op":"none"}`, three tokens after the
prefill. A model that size answers them in about 12 ms on one GPU. Going bigger
buys little for a decision this narrow; going smaller costs recall on questions
phrased in ways the training data did not cover.

**What we have run, in order:**

| Model | Tuning | Serving | No-search answer | Search answer | Recall on unseen search questions |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B | LoRA, rank 32 | FP8 | 25 ms | 65 ms | under 10% (see below) |
| Qwen3-4B | full fine-tune | bf16 | 12 ms | 52 ms | 91 to 93% |
| Qwen3-8B (today) | full fine-tune | FP8, speculative decoding | 12 to 13 ms | 23 to 26 ms | 95 to 96% |

Times are medians for one request at a time on a single data-center GPU,
measured on the box. In production, under load and with network, the median is
about 68 ms on the box and 74 ms as a round trip from our API.

**What we learned on the way:**

- **The first checkpoint passed its gate and then did almost nothing.** The
  LoRA trained on a synthetic catalog scored zero false searches in 497
  negatives and 74% recall on the sealed split. On real traffic it asked for a
  search on about 1 turn in 700, and on a set of natural search questions its
  recall was under 10%. Real questions do not look like catalog prompts. A
  gate built from the same generator as the training data cannot see this.
- **The fix was data, not architecture.** What closed the gap was training
  data shaped like real questions: many more phrasings, typos, half-sentences,
  and a held-out set of natural questions that the generator never touched.
  The most direct source is your own traffic: with consent, sample real turns
  and have a larger model label, after the fact, whether each one needed a
  search.
- **We moved from LoRA to a full fine-tune as the corpus grew.** With a few
  thousand synthetic rows a LoRA is plenty. We did not run a controlled
  comparison of the two on the same data, so take this as what we did, not as
  a result.
- **The larger model was not slower.** The 8B answers "no search" as fast as
  the 4B did, and its search answers are faster, because it is quantized to FP8
  and served with speculative decoding (a small draft head proposes several
  tokens per step and the model verifies them). Search answers are 20 to 30
  tokens, so decoding speed matters there and nowhere else.
- **Re-run the gate on the model you actually serve.** A router's decisions
  sit near a threshold, so quantization can move them. We use
  quantization-aware fine-tuning and certify the quantized model, not the one
  that came out of training.

## Lighter options

You do not need our setup to get most of the benefit. These are ordered from
closest to ours to lightest. We have measured the first; the rest are designs
we would try, not results.

### 1. A smaller generative model, same contract

Swap the base model for a 0.6B to 2B one and keep everything else in this repo.
In our bench a 1.7B model was barely slower than a 0.6B one (4.2 ms against
4.1 ms for a single request) and made about five times fewer false positives as
a gate, so the very smallest size was not worth it. Expect weaker query
rewriting on follow-ups; check the follow-up anchor rate in the gate.

### 2. A two-stage design: a tiny gate, then a rewriter

Run a very small model on every turn that only answers "search or not". Run the
generative model only on the few percent of turns that pass, to write the
query. Most turns then cost a few milliseconds, and the larger model's time is
spent only where a search follows anyway. The gate's threshold can sit low,
since the second stage can still say no.

### 3. An encoder classifier for the gate

A fine-tuned encoder (ModernBERT, DeBERTa-v3-small, MiniLM: tens of millions of
parameters) classifies a message in a few milliseconds and runs on a CPU. It
gives a real probability, and it trains on the same corpus rows with the label
`expected_search`. It cannot write a query, so pair it with one of:

- the user's message as the query, on first turns only, skipping follow-ups;
- a rewriter as in option 2;
- a template: message plus the current year for anything classed as fresh.

### 4. A linear head on an embedding you already compute

If each message is already embedded (for memory or retrieval), a logistic
regression on that vector is close to free: no new model, no GPU, microseconds.
Accuracy depends on the embedding. Use it as the gate in option 2.

### 5. Rules

A pattern list for the obvious cases ("latest", "today", "price of", "score",
"release date", a year) gets a first version running in an afternoon. Precision
can be high; recall will be low, and it does not transfer across languages.
Useful as a baseline to beat and as a cheap pre-filter.

### 6. A hosted small model, no GPUs

Send the same contract to your provider's smallest model. It will be slower
than a local model (often hundreds of milliseconds) and you may get neither
prefill nor log-probabilities, so there is no calibrated threshold. It still
pays if it finishes before your main model would have finished its first pass.
Use `prefill=False`, and gate on a stricter prompt instead of a probability.

### Choosing

| If you | Start with |
| --- | --- |
| have a GPU and want the full benefit | this repo as is, 4B base, then grow the corpus |
| want the lowest cost per turn | option 2 with an encoder gate (option 3) |
| have no GPU | option 6, or option 3 on CPU with the message as the query |
| want something this week | option 5, measured against the gate, then replace it |

Whatever you pick, hold it to the same gate (`eval/gate.py`): false searches
under 5% at 95% confidence, and follow-up queries that keep their topic. Then
test it on real questions, because the gate alone will flatter it.
