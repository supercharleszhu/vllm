# [Performance]: `LLM.beam_search` is significantly slower than HuggingFace `model.generate(num_beams=K)` for short generations

> **Draft issue** — review before posting to https://github.com/vllm-project/vllm/issues
>
> Title (planned): `[Performance]: LLM.beam_search significantly slower than HF model.generate(num_beams=K) for short generations`
> Labels: `performance`

## Your current environment

- vLLM commit: `6d0976970` (`v0.19.2rc1.dev106+g6d0976970`)
- transformers: `4.57.1`
- Hardware: H100 80 GB
- Model: 1.7B-parameter Qwen3-class causal-LM, bf16
- CUDA: 13.0
- `max_new_tokens=3`, `num_beams=200`, no constraints, no logits processors

## How would you like to use vllm

Drop-in replacement for HF `model.generate(num_beams=K)` in offline beam-search workloads — eval / candidate generation in autoregressive recommendation, generative retrieval, structured-prediction sketch / preview decoding.

## Measured gap

Same model, same prompt, same hardware, no constraints. Methodology: 3 warmup + 10 measured calls per cell, median reported. vLLM with default config (`gpu_memory_utilization=0.72`, CUDA graphs on, prefix caching on).

| prompt length | HF `model.generate(num_beams=200)` | vLLM `LLM.beam_search(beam_width=200)` | ratio |
|---:|---:|---:|---:|
|  12 tokens | **70 ms** | 2,098 ms | **30×** |
| 193 tokens (production p50) | **283 ms** | 2,481 ms | **8.8×** |

The gap shrinks at longer prompts (HF's per-step forward grows with prompt length while vLLM's per-Request orchestration is roughly constant), but vLLM is 8–30× slower across the realistic prompt-length range.

## Configuration-only mitigations attempted

Tested at production p50 (193 tokens), beam=200:

| config | median wall |
|---|---:|
| default (CUDA graphs on, log_stats on, async sched on) | 2,481 ms |
| `enforce_eager=True` (no CUDA graphs / no torch.compile) | 2,520 ms (+1.6%) |
| `disable_log_stats=True` | 2,483 ms (~0%) |
| `enforce_eager=True` + `disable_log_stats=True` | 2,541 ms (+2.4%) |

**No config-only fix exists.** `enforce_eager=True` slightly hurts because CUDA graphs DO speed up the model forward — they're not the bottleneck.

## Root cause — cProfile of 5 measured `beam_search` calls

Total wallclock: **13.985 s for 5 calls** = 2,797 ms/call (overhead-inflated). Top entries by cumulative time:

| function | cumulative | self | role |
|---|---:|---:|---|
| `mp.Connection.wait` (IPC poll) | 16.4 s | — | caller waiting for engine output |
| `LLM._render_and_run_requests` | 11.1 s | — | 3 round-trips per `beam_search` call |
| **`LogprobsProcessor.update_from_output`** | **10.5 s** | — | per-Request logprob path |
| **`convert_ids_list_to_tokens`** | **9.3 s** | 0.46 s | calls HF `tokenizer.decode` 805,005 times |
| HF `tokenizer.decode` | 8.8 s | 0.88 s | the actual decode kernel |
| `LLM.beam_search` Python loop | 3.8 s | 0.80 s | beam picking / sort_beams_key |

**~67% of `beam_search` wall is `convert_ids_list_to_tokens`** ([detokenizer_utils.py:83](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/detokenizer_utils.py#L83))
calling HF `tokenizer.decode([tok])` once per logprob entry — to populate
`Logprob.decoded_token` strings that `LLM.beam_search` then reads only `(token_id, lp.logprob)` from and discards the strings. (See [`LLM.beam_search` body](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py#L800-L820)
— it iterates `result.outputs[0].logprobs[0].items()` and reads
`logprob_obj.logprob` only.)

Per-call accounting: 3 decode steps × `2*beam_width = 400` logprobs/output × N
RequestOutputs per step = ~160K decode calls per `beam_search` invocation.
At ~10 µs per HF tokenizer round-trip including FFI / numpy / `__setattr__`
overhead, that's ~1.6 s of pure unread-string detok per call.

### Why it shows up at all

`LLM.beam_search` constructs internal `SamplingParams(logprobs=2*beam_width, ...)`
([entrypoints/llm.py:736](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py#L736)).
The `2*beam_width` value follows HF's beam-search convention. But unlike HF —
which gets logprob *floats* directly out of `gather_logprobs` — vLLM's
`LogprobsProcessor.update_from_output` *also* fills `decoded_token: str` for
each entry. The strings aren't optional in the `Logprob` namedtuple, so
they're materialized whether or not the consumer reads them.

### Secondary contributors

- **Per-Request orchestration** (`LLM._render_and_add_requests` → `_add_request`
  → `LLMEngine.add_request` → `InputProcessor.process_inputs` → `OutputProcessor.add_request`
  → `engine_core.add_request`): ~600 µs / call × ~401 calls / `beam_search`
  invocation = ~240 ms / call — the second-largest contributor after detok.
- **IPC round-trip wait** (`mp.Connection.wait` + `zmq.poll`): ~80 ms/round-trip
  × 3 round-trips/`beam_search` ≈ 240 ms / call.
- **Beam-pick Python loop** in `beam_search` itself (sort_beams_key,
  BeamSearchSequence construction): ~160 ms / call.

## Mitigations — ranked by leverage

### 1. Make `Logprob.decoded_token` lazy or skippable (vLLM side)

The biggest single contributor (67% of wall) is producing strings the caller
discards. Options:

- **Lazy-eval `decoded_token`**: store the token_id and resolve to a string
  only when accessed. Requires changing `Logprob` to a class with a
  `@property`; touches the public output struct.
- **Backend-level skip**: extend `LogprobsProcessor.from_new_request` to
  read a `disable_decoded_token` flag from `SamplingParams`. Today the
  closest equivalent is `sampling_params.detokenize=False`, which sets
  `tokenizer=None` and disables ALL detokenization (including streamed
  output text); we want a finer flag.
- **Beam-search-internal skip**: since `LLM.beam_search` provably
  ignores the strings, the internal `SamplingParams` it constructs at
  [llm.py:736](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py#L736)
  could set `detokenize=False`. This is ~1 line and recovers ~67% of the
  wall **without changing any public API**.

Implementation note: we've validated approach (3) in production via a
PYTHONPATH-shadow `sitecustomize.py` patch that short-circuits
`convert_ids_list_to_tokens` ([detokenizer_utils.py:83](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/detokenizer_utils.py#L83)).
Effect: ~2× wall reduction across all beam widths.

### 2. Batched-request semantics for short generation (vLLM side)

`LLM.beam_search` submits N independent Requests per step
([llm.py:786-792](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py#L786-L792)).
For beam_width=200, max_tokens=3, that's 401 Request lifecycles per
`beam_search` call.

A "MultiRowReq" abstraction — one Request occupying N rows in the
InputBatch with shared prompt prefix — would amortize the per-Request
overhead. See [sgl-project/sglang#15645](https://github.com/sgl-project/sglang/pull/15645)
for a related design exploration in sglang. Larger surface than (1);
~1000 LoC.

### 3. User-side workaround (proven, 11× speedup over `LLM.beam_search` at beam=200)

Bypass `LLM.beam_search` entirely. Roll a beam-search loop on top of
`LLM.generate(prompts_batch, sampling_params)` with three localized
optimizations:

| optimization | what it skips | speedup at beam=200 |
|---|---|---:|
| 1. Skip logprob-token detokenization | `convert_ids_list_to_tokens` | 854 → 377 ms (2.27×) |
| 2. Caller-side fast-add | `_render_and_add_requests` chain | 377 → 353 ms (1.07×) |
| 3. Numpy-views per-row state walk | torch CPU-tensor `.item()` overhead | 353 → 224 ms (1.58×) |

Final: **224 ms** at beam=200 on the same hardware — 11× faster than
`LLM.beam_search`'s 2,481 ms. Same model, same prompt, same vLLM build.

This is the workaround we ship in production. Happy to share the patch /
orchestrator code if useful — though most of it would be moot if (1) lands
upstream.

## Reproducer

```python
import time, statistics, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM
from vllm.sampling_params import BeamSearchParams

CKPT = "Qwen/Qwen3-1.7B"  # any 1.7B-class causal LM
PROMPT = (
    "We are looking for a senior software engineer with 10+ years of "
    "experience in building scalable distributed systems. Required skills: "
    "Python, Go, Kubernetes, AWS, GCP. Strong background in machine learning "
    "infrastructure preferred. " * 4  # ~193 tokens, near production p50
)

# --- HF baseline ---
tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
hf = AutoModelForCausalLM.from_pretrained(
    CKPT, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
inputs = tok(PROMPT, return_tensors="pt").to("cuda")

def hf_run():
    with torch.no_grad():
        _ = hf.generate(
            **inputs, num_beams=200, num_return_sequences=10,
            max_new_tokens=3, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()

for _ in range(3): hf_run()
hf_times = []
for _ in range(10):
    t = time.perf_counter(); hf_run(); hf_times.append((time.perf_counter() - t) * 1000)
print(f"HF median: {statistics.median(hf_times):.1f} ms")

del hf; torch.cuda.empty_cache()

# --- vLLM beam_search ---
llm = LLM(model=CKPT, dtype="bfloat16", gpu_memory_utilization=0.72,
          enforce_eager=False, max_model_len=2048)
bs = BeamSearchParams(beam_width=200, max_tokens=3)

def vllm_run():
    _ = llm.beam_search([{"prompt": PROMPT}], bs)

for _ in range(3): vllm_run()
vllm_times = []
for _ in range(10):
    t = time.perf_counter(); vllm_run(); vllm_times.append((time.perf_counter() - t) * 1000)
print(f"vLLM median: {statistics.median(vllm_times):.1f} ms")
```

## Before submitting a new issue...

- [x] Searched existing issues — no duplicate.
  - [#415](https://github.com/vllm-project/vllm/issues/415) (closed) — `prefix_allowed_tokens_fn` HF equivalent (different concern)
  - [#21672](https://github.com/vllm-project/vllm/issues/21672) (closed) — Logits processor with v1 (general extensibility)

A separate issue covers the `LLM.beam_search` ↔ `logits_processors` /
`structured_outputs` plumbing gap (filed as #TBD).
