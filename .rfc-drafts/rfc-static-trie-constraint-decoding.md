# [RFC]: STATIC trie-based structured-output backend for very-large-vocabulary constrained decoding

> **Draft RFC** for review before posting to https://github.com/vllm-project/vllm/issues
>
> Title (planned): `[RFC]: STATIC trie-based structured-output backend for very-large-vocabulary constrained decoding`
> Labels: `RFC`

---

## Motivation

vLLM v1 ships four structured-output backends — `xgrammar`, `outlines`,
`lm_format_enforcer`, `guidance` — covering `JSON`, `REGEX`, `GRAMMAR`
(EBNF), and `CHOICE` request types ([backend_types.py:19](https://github.com/vllm-project/vllm/blob/main/vllm/v1/structured_output/backend_types.py#L19)).
Together with first-class custom `LogitsProcessor` extensibility ([RFC #17799](https://github.com/vllm-project/vllm/issues/17799),
[RFC #25389](https://github.com/vllm-project/vllm/issues/25389)) this covers the dominant
constrained-decoding use cases for chat / tool calling / structured JSON.

**The gap:** an emerging class of workloads — **autoregressive
generative-retrieval** (also called "generative recommendation" /
"differentiable search indexes") — wants something different. The model
generates a sequence of *Semantic IDs (SIDs)*, each token drawn from a
finite codebook. Valid output sequences are precisely those in a
pre-computed prefix trie of N already-known items. At our scale: **N ≈
287 M sequences, vocab `V` ≈ 152 K, depth `D = 3`, codebook size 8192,
beam widths 200–12000**.

For these workloads, **none of the existing backends fit gracefully**:

| Backend | Why it doesn't fit |
|---|---|
| `JSON` | Output is not a JSON shape. |
| `REGEX` | Encoding 287M alternatives as a regex is pathological for the underlying NFA→DFA compilation. |
| `CHOICE` | Same problem — `CHOICE` is a list of allowed strings; 287M strings won't compile. |
| `GRAMMAR` | Express the trie as an EBNF and `xgrammar`'s bitmask-FSA compilation builds a state machine with O(N) states, which OOMs the compiler for trie sizes we care about. |

Today the workaround is what we (LinkedIn / Hero candidate sourcing) have
done: implement a custom `LogitsProcessor` that builds and applies a CSR-
packed trie mask on the GPU. This works but **every team in this space
re-implements the same kernel**. Public examples include:
- LinkedIn Hero candidate sourcing (this team — internal)
- Generative recommender systems papers from Meta, Amazon, Google
- The original *Vectorizing the Trie* paper ([arxiv 2602.22647](https://arxiv.org/abs/2602.22647))
  describes the exact CSR-trie + GPU-gather kernel we propose to formalize

Each implementation pays the integration cost (per-row state tracking,
batch-update bookkeeping, `logprobs_mode="processed_logprobs"` gotcha,
sitecustomize-for-spawn workaround for spawned EngineCore subprocesses).

This RFC proposes adding a **5th structured-output backend** for this case,
exposed via a new `StructuredOutputOptions.STATIC` request type plus a
`StaticBackend` concrete subclass.

## Proposed Change

### 1. New `StructuredOutputsParams` field

```python
# vllm/sampling_params.py
@dataclass
class StructuredOutputsParams:
    json: str | dict | None = None
    regex: str | None = None
    choice: list[str] | None = None
    grammar: str | None = None
    json_object: bool | None = None
    static_index_path: str | None = None     # ← new
```

`static_index_path` points to a precomputed CSR-trie `.npz` file (schema
defined below). When set, vLLM dispatches to the new `StaticBackend`.

### 2. New `StructuredOutputOptions.STATIC` enum value

```python
# vllm/v1/structured_output/backend_types.py
class StructuredOutputOptions(enum.Enum):
    JSON = enum.auto()
    REGEX = enum.auto()
    GRAMMAR = enum.auto()
    CHOICE = enum.auto()
    STATIC = enum.auto()      # ← new
```

### 3. `StaticBackend` — new concrete subclass of `StructuredOutputBackend`

```python
# vllm/v1/structured_output/backend_static.py
class StaticBackend(StructuredOutputBackend):
    """
    Constrained decoding for very-large-vocabulary trie-of-sequences
    workloads (generative retrieval, autoregressive recommendation).

    Loads a precomputed CSR-trie ".npz" once per worker; applies a
    per-row gather + scatter mask each decode step. Compute scales as
    O(num_beams × max_branching_factor) per step, not O(num_beams ×
    vocab_size) as REGEX/GRAMMAR/CHOICE would.
    """
    def __init__(self, vllm_config, tokenizer, vocab_size):
        super().__init__(vllm_config, tokenizer, vocab_size)
        self.index = None

    def compile_grammar(self, request_type, grammar_spec):
        # grammar_spec is the .npz path
        if request_type != StructuredOutputOptions.STATIC:
            raise ValueError(...)
        if self.index is None:
            self.index = load_static_index_npz(grammar_spec, self.vocab_size)
        return StaticGrammar(self.index)

    def allocate_token_bitmask(self, max_num_seqs):
        # We don't use a bitmask — we materialize masked logits directly
        # via gather. Return a no-op tensor for protocol compatibility.
        return torch.zeros(max_num_seqs, 0, dtype=torch.bool)
```

`StaticGrammar` implements the per-step apply by:
1. Looking up each row's current trie state (computed from the row's
   prior decoded tokens).
2. For each row: gather the allowed-token list from the trie's CSR row
   for that state.
3. Scatter `-inf` into the row's logits everywhere not in the allowed set.

Reference implementation is the kernel in the
[*Vectorizing the Trie* paper](https://arxiv.org/abs/2602.22647); we
have a working translation that runs in production today.

### 4. Index `.npz` schema

Standardized for portability (any tool that produces this format can
target the `STATIC` backend):

```
indptr        : (num_states + 1,) int64   — CSR row offsets
packed_csr    : (total_edges, 2) int64    — (allowed_token_id, next_state)
dense_states  : (V_cb, V_cb) int64        — optional dense table for
                                            shallow layers (for O(1) lookup)
start_mask    : (V_cb,) bool              — root's allowed tokens
sid_token_offset : int                    — offset of codebook tokens in full vocab
vocab_size       : int                    — codebook size (V_cb)
dense_lookup_layers : int                 — depth at which to switch dense → sparse
```

Builders for this format already exist in the
[STATIC reference implementation](https://github.com/vllm-project/vllm/issues#TBD-link-to-reference-repo).
We can contribute one alongside this backend or document the schema and
let users build their own.

### 5. Server / client API

For OpenAI-compatible server:

```json
{
  "model": "...",
  "messages": [...],
  "max_tokens": 3,
  "n": 200,
  "structured_outputs": {"static_index_path": "/path/to/index.npz"}
}
```

For Python `LLM`:

```python
from vllm import LLM, SamplingParams
llm = LLM(model="...")
out = llm.generate(
    [TokensPrompt(prompt_token_ids=[...])],
    sampling_params=SamplingParams(
        max_tokens=3,
        n=200,
        structured_outputs={"static_index_path": "/path/to/index.npz"},
    ),
)
```

The custom `LogitsProcessor` path stays available (this RFC adds a
*first-class* API, doesn't replace the underlying mechanism).

## Performance evidence

### A. Synthetic mask-only benchmark (matches the paper's claims)

100K SIDs synthetic index, H100 80 GB, no model forward — isolates
constraint-mask kernel cost. Beam-width sweep:

| beam_size | STATIC | HF `PrefixAllowedTokens`-style mask | speedup |
|---:|---:|---:|---:|
| 100   | 0.87 ms    | 15.83 ms    | 18×   |
| 1500  | 1.13 ms    | 225.38 ms   | 200×  |
| 3000  | 1.59 ms    | 460.45 ms   | 289×  |
| 6000  | 2.79 ms    | 916.52 ms   | 328×  |
| 8000  | 3.52 ms    | 1216.02 ms  | **345×** |

STATIC stays near-flat with beam size; full-vocab mask scales linearly.
Matches *Vectorizing the Trie*'s 89–263× claim and exceeds it at 6K+ beams.

### B. End-to-end production eval (50 jobs, 287M-SID index, beam=200)

Qwen3-1.7B SFT-stage-B checkpoint, real eval data, H100 80 GB. Compares:
1. HF `model.generate` + `PrefixIndexLogitsProcessor` (Python prefix-tree walk)
2. HF `model.generate` + STATIC custom logits processor (this RFC's kernel)

| Backend | Mean per-job | p50 | p90 | Total over 50 jobs |
|---|---:|---:|---:|---:|
| HF + PrefixIndexLogitsProcessor | 1.574 s | 1.539 | 1.817 | 78.7 s |
| HF + STATIC custom LP | **0.541 s** | 0.528 | 0.674 | **27.0 s** |

**2.91× end-to-end speedup at beam=200**, **Jaccard@200 = 1.0000** — top-200
member IDs identical to within float tolerance. Extrapolates to ~53 min →
~18 min on the full 2000-job eval.

### C. vLLM custom LP (today's workaround) vs STATIC backend (proposed)

We've also measured the cost of vLLM's existing custom-LP extension point
on this workload, after applying three "skip-work-we-don't-read"
optimizations the team published in
[VLLM_optimization_journey.md](https://github.com/vllm-project/vllm/issues#TBD).
On 10w+10m sweep, beam=200, same hardware:

| beam | unpatched vLLM custom LP | + skip logprob-detok | + caller-side fast-add | + numpy-views LUT |
|---:|---:|---:|---:|---:|
| 200 | 854 ms | 377 ms | 353 ms | **224 ms** |

The point: today's vLLM custom-LP path is 2–4× the kernel-only cost
because of integration overhead (per-logprob `tokenizer.decode()` to fill
unused `decoded_token` strings, per-Request main-process orchestration,
torch CPU tensor `.item()` round-trips). A first-class `StaticBackend`
that runs *inside the structured-output pipeline* — alongside `xgrammar`
et al. — bypasses these overhead paths the same way `XgrammarBackend`
does today, and lets the user write a single CLI/API parameter instead
of a custom LogitsProcessor class.

## Why this fits as a backend, not a logits-processor extension

The current `LogitsProcessor` extension surface lets users do this — but
it has known costs at scale:

1. **No first-class API.** Users must subclass `AdapterLogitsProcessor`,
   manage per-row state via `update_state(batch_update)`, manually parse
   `batch_update.added` for `(idx, params, prompt_ids, output_ids)` tuples,
   and re-derive the constraint state from `output_ids` each step.
2. **`logprobs_mode` gotcha.** Default `"raw_logprobs"` reports logprobs
   computed BEFORE LogitsProcessors run, silently bypassing the mask in
   the readout — a foot-gun documented in the RFC's reference
   implementation. `xgrammar` et al. don't have this issue because they
   integrate at the `apply_grammar_bitmask` layer in the runner.
3. **Spawn-propagation.** Custom LogitsProcessors registered at `LLM(...)`
   construction ARE re-instantiated in the spawned EngineCore subprocess
   via the standard plugin path; but if the user wants to install other
   patches (e.g., to skip per-logprob `tokenizer.decode()`), they need
   a `sitecustomize.py` PYTHONPATH-shadow workaround. A backend-level
   integration sidesteps these issues.
4. **Multiple users reinventing the wheel.** Generative-retrieval is now
   a non-trivial fraction of LLM serving load at companies running
   recommendation systems on top of vLLM. Each implements their own LP.
   First-class support reduces this to one `pip install vllm` away.

## Implementation plan

I'm willing to drive the implementation. Estimated PR breakdown:

1. **`backend_static.py`** + `StructuredOutputOptions.STATIC` + the
   sampling-params field. ~400 LoC.
2. **CSR-trie loader** for the `.npz` schema; reuse the existing
   `outlines`/`xgrammar` lazy-load pattern so the index loads once per
   worker, not once per request. ~150 LoC.
3. **GPU mask kernel.** Two paths (dense for shallow layers, sparse CSR
   gather for deeper). Same algorithm as the published
   [*Vectorizing the Trie* kernel](https://arxiv.org/abs/2602.22647). ~250 LoC.
4. **Tests** matching the existing structured-output test pattern under
   `tests/v1/structured_output/`. ~300 LoC.
5. **Docs** + an example under `examples/online_serving/` showing a
   minimal generative-retrieval-style call. ~100 LoC.

Total est. ~1,200 LoC. Comparable to existing `XgrammarBackend` /
`OutlinesBackend` sizes.

### Out of scope for this RFC

- Index *building* (training-side concern; we'd document the schema and
  ship a reference builder under `examples/`, not under `vllm/`).
- The empirically-needed `logprobs_mode="processed_logprobs"` interaction
  for downstream beam search — we'd document this in the new backend's
  README, but not change the default.
- Per-row trie *advancement*: handled identically to how `xgrammar`
  advances per-row FSA state; reuses the same `StructuredOutputGrammar.is_terminated()`
  / `accept_tokens()` interface.

## Feedback Period

Two weeks would be helpful to gather feedback from:
- Existing structured-output backend maintainers (xgrammar, outlines folks)
- Generative-retrieval users (LinkedIn, Meta, Amazon teams using vLLM for
  this pattern)
- Anyone who has implemented the workaround custom LogitsProcessor

## CC List

(Fill in based on who responded to recent structured-output RFCs.)

## Any Other Things

The reference implementation is in production at LinkedIn today, serving
the `talent-sourcing-gr-serving` MP. Open to upstreaming the kernel under
Apache-2.0 if there's interest. We've also published a writeup of the
optimization journey when integrating with vLLM (custom-LogitsProcessor
caveats, profiling-driven 3.82× speedup at beam=200) which can serve as
a regression-test reference for the new backend.

The original *Vectorizing the Trie* paper readme says "intended for
demonstration purposes only. Not intended for use in a production
environment" — so we'd want to reimplement the kernel cleanly inside vLLM
under Apache-2.0 rather than vendor the reference repo.

## Before submitting a new issue...

- [x] Searched existing issues — no overlapping RFC found
  ([#415](https://github.com/vllm-project/vllm/issues/415) closed,
  [#1357](https://github.com/vllm-project/vllm/issues/1357) closed,
  [#17799](https://github.com/vllm-project/vllm/issues/17799) closed (logits processor extensibility, complementary),
  [#25389](https://github.com/vllm-project/vllm/issues/25389) closed (logits processor programming model, complementary)).
