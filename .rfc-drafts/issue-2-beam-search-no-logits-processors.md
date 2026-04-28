# [Feature]: `LLM.beam_search` does not pass `logits_processors` / `structured_outputs` to the internal `SamplingParams`

> **Draft issue** — review before posting to https://github.com/vllm-project/vllm/issues
>
> Title (planned): `[Feature]: LLM.beam_search drops logits_processors / structured_outputs`
> Labels: `feature request` (or `bug`, depending on triage)

## Your current environment

vLLM `v0.19.2rc1.dev106+g6d0976970` (latest main as of writing).

## 🚀 The feature, motivation and pitch

When using `LLM.beam_search(prompts, BeamSearchParams(...))`:

- Custom `LogitsProcessor` instances registered via `LLM(logits_processors=[MyLP])` **do not run** for beam-search requests, because the per-Request `SamplingParams` constructed inside `beam_search` carries no `extra_args` to trigger them.
- `BeamSearchParams` itself has no `logits_processors`, `structured_outputs`, or `extra_args` field — there is no API to pass them.
- `SamplingParams.structured_outputs` is `None` for the internal requests, so `xgrammar` / `outlines` / `lm-format-enforcer` / `guidance` backends never compile a grammar for these requests either.

Net effect: **constraint decoding and structured outputs are completely incompatible with `LLM.beam_search`.**

This blocks several legitimate use cases:
- **Generative retrieval / autoregressive recommendation** — beam search over a constrained vocabulary of valid SIDs (semantic IDs). Today every team in this space writes their own beam-search loop on top of `LLM.generate`.
- **Code completion with grammar guarantees** — beam search over a JSON / Python AST grammar.
- **Tool-call generation with allowlists** — beam search over a constrained allowlist of valid tool names / argument schemas.

## Code reference

[`LLM.beam_search`](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/llm.py#L691), the relevant lines:

```python
# vllm/entrypoints/llm.py:736
sampling_params = SamplingParams(
    logprobs=2 * beam_width,
    max_tokens=1,
    temperature=temperature,
    skip_clone=True,  # Internal beam search, safe to skip clone
)
```

This is the `SamplingParams` instance passed to `_render_and_run_requests` for every per-step generate call inside the beam loop. It carries:
- ✅ `logprobs` (so beam picking has scores)
- ✅ `max_tokens=1` (one decode step per round)
- ✅ `temperature` (forwarded from `BeamSearchParams`)
- ❌ `logits_processors` — none
- ❌ `structured_outputs` — none
- ❌ `extra_args` — none

[`BeamSearchParams`](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py#L931):

```python
@dataclass
class BeamSearchParams(...):
    beam_width: int
    max_tokens: int
    ignore_eos: bool = False
    temperature: float = 0.0
    length_penalty: float = 1.0
    include_stop_str_in_output: bool = False
```

No field for constraint-decoding plumbing.

## Existing acknowledgement of the gap

This is referenced as a known issue in third-party code as well:

```python
# https://github.com/linkedin-multiproduct/.../evaluation_utils.py
# (paraphrased from an internal eval harness)
#
# According to vLLM source code, the SamplingParams class has a logits_processors field.
# The issue is that the beam_search method in vLLM creates its own SamplingParams without
# passing the logits_processors. So VLLMPrefixIndexLogitsProcessor is not useful here.
# TODO: wait for vLLM to support custom logits processors in beam_search method.
```

Also referenced obliquely in [#415](https://github.com/vllm-project/vllm/issues/415) (closed) — answered with "use a logits processor", but a user trying to do this with beam_search hits exactly this gap.

## Proposed change

Two options, ordered by user-API friendliness:

### Option A — Add `logits_processors` and `structured_outputs` fields to `BeamSearchParams`

```python
@dataclass
class BeamSearchParams(...):
    beam_width: int
    max_tokens: int
    ignore_eos: bool = False
    temperature: float = 0.0
    length_penalty: float = 1.0
    include_stop_str_in_output: bool = False
    structured_outputs: StructuredOutputsParams | None = None    # ← new
    extra_args: dict[str, Any] | None = None                     # ← new
```

`LLM.beam_search` then forwards them when building the internal `SamplingParams`:

```python
sampling_params = SamplingParams(
    logprobs=2 * beam_width,
    max_tokens=1,
    temperature=temperature,
    skip_clone=True,
    structured_outputs=params.structured_outputs,    # ← new
    extra_args=params.extra_args,                    # ← new
)
```

This is ~10 LoC and gets `xgrammar` (et al.) working with beam_search end-to-end. No engine-internal changes needed.

### Option B — Reuse `SamplingParams` directly

Less surface but more design questions: accept a `SamplingParams` argument in `BeamSearchParams` and forward all relevant fields. Risk of confusion with fields that don't make sense in beam search (e.g., `n`, `stop`, etc).

Option A is the minimum viable surface.

## Validity considerations

- `xgrammar` / `outlines` / etc. would advance their FSM via `accept_tokens(new_token_ids)` per-request as they do today. Beam search submits each beam's continuation as a separate request, so the existing per-request grammar tracking works as-is — we just need the `SamplingParams.structured_outputs` field to actually flow in.
- Custom `LogitsProcessor` registered via `LLM(logits_processors=[...])` similarly works once `extra_args` is propagated, so per-request state can be encoded there.

## Workaround we use today

Bypass `LLM.beam_search` entirely. Roll a beam-search loop on top of `LLM.generate(prompts_batch, sampling_params)`, where each beam's continuation is one prompt in the batch and `sampling_params.extra_args` carries the per-beam state needed by our custom `LogitsProcessor`. Cross-beam top-K is done in Python after each step. ~150 LoC. Happy to share if useful.

This works but means every team needing constraint decoding + beam search reinvents the loop. A 10-LoC fix in `LLM.beam_search` would replace all of these.

## Before submitting a new issue...

- [x] Searched existing issues — no exact duplicate. Closely related:
  - [#415](https://github.com/vllm-project/vllm/issues/415) (closed) — `prefix_allowed_tokens_fn` HF equivalent
  - [#21672](https://github.com/vllm-project/vllm/issues/21672) (closed) — Logits processor with v1
  - [#17799](https://github.com/vllm-project/vllm/issues/17799) (closed, **landed**) — RFC: Logits processor extensibility
  - [#25389](https://github.com/vllm-project/vllm/issues/25389) (closed, **landed**) — RFC: Revise Logits Processor Programming Model
  - These all cover the *generic* logits-processor extensibility story. None addresses the specific `LLM.beam_search → SamplingParams` plumbing gap.
