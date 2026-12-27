# Serving the SLM

The client speaks the OpenAI chat completions API. The request shape below is
vLLM's.

## Start a server

```bash
pip install vllm
./train/serve_vllm.sh                       # base model, for trying it zero-shot
ADAPTER=out/adapter ./train/serve_vllm.sh   # base model plus your LoRA adapter
```

What the script sets:

| Flag | Why |
| --- | --- |
| `--max-model-len 1024` | The input is bounded by design; a small context keeps memory and scheduling tight. |
| `--enable-prefix-caching` | The system prompt is identical on every request, so its tokens are computed once. |
| `--enable-lora --lora-modules search-slm=<path>` | Serves the adapter under a stable name, so clients do not change when you swap checkpoints. |
| `--gpu-memory-utilization 0.30` | A 4B model does not need the whole GPU. Raise or lower it for your card. |

Pass anything else through `EXTRA_ARGS`, for example a quantization mode your
GPU supports.

## The request

```json
{
  "model": "search-slm",
  "messages": [
    {"role": "system", "content": "Decide whether the user turn needs a web search and answer with one compact JSON object. Omit default fields. If no search is needed answer {\"op\":\"none\"}."},
    {"role": "user", "content": "[STATE]\ndate=\"2026-12-08\" dow=\"Tue\" locale=\"en\"\n[USER]\nhow did nvidia do on earnings?"},
    {"role": "assistant", "content": "{\"op\":\""}
  ],
  "continue_final_message": true,
  "add_generation_prompt": false,
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0,
  "max_tokens": 96,
  "logprobs": true,
  "top_logprobs": 5
}
```

- **`continue_final_message`** makes the server continue the assistant message
  instead of starting a new one. That is the prefill.
- **`enable_thinking: false`** matters on models with a reasoning mode. A
  router that thinks first is a slow router.
- **`temperature: 0`** makes the decision repeatable.
- **`top_logprobs: 5`** returns the alternatives at each position. Only the
  first token's are used.

Check it by hand:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"search-slm","messages":[{"role":"system","content":"Decide whether the user turn needs a web search and answer with one compact JSON object. Omit default fields. If no search is needed answer {\"op\":\"none\"}."},{"role":"user","content":"write a haiku about waves"},{"role":"assistant","content":"{\"op\":\""}],"continue_final_message":true,"add_generation_prompt":false,"temperature":0,"max_tokens":96,"logprobs":true,"top_logprobs":5}'
```

A tuned checkpoint answers `none"}`.

## Servers without prefill

Construct the client with `prefill=False`. The model then writes the whole
object, the parser reads it from the first `{`, and the probability is read at
the token after `"op":"`. It costs a few more output tokens per call. If the
server returns no log-probabilities at all, nothing will ever clear the bar, by
design; see [how it works](how-it-works.md#the-decision).

## Latency checklist

1. Measure on the box first, with one request at a time, split by no-search
   and search answers. A search answer is longer, so it is slower.
2. Then measure from your API. The difference is network and connection setup.
   Keep connections alive and put the model in the same region.
3. Then measure under concurrency. Batching raises throughput and per-request
   latency together; pick the point your deadline allows.
4. Larger wins, in the order we found them: shorter outputs, prefix caching,
   quantization, then speculative decoding for the longer search answers.
5. Set the client deadline from your p99, not your median, and count how often
   it fires. A deadline that fires on 5% of turns is 5% of search turns that
   lose the speed-up.

## Zero-shot

`SYSTEM_ZERO_SHOT` is a longer prompt with rules and examples, so a base model
can play the role with no training. Use it to try the idea end to end. It is
slower (more input tokens, though the prefix is cached) and its probabilities
are not calibrated, so run `eval/gate.py --calibrate` against it before
trusting any bar.
