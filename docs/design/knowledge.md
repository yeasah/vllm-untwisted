# System knowledge: what is true of the stack

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## System knowledge: what is true of the stack

Recorded 2026-12-01, as a layer to build toward rather than now. To recommend or render a
configuration that works, something has to know facts like *in vLLM 0.34, architecture X
supports only fp8 and bf16 KV caches*. Those are not about a model, so they are not the
catalogue's, and not about this box, so they are not run evidence; they are true of a
**stack** -- vLLM version, GPU architecture, attention backend, model architecture, quant
format -- wherever it runs. The three kinds of knowledge then are:

| kind | says | example |
|---|---|---|
| catalogue | what exists for a model, and what someone recommends | its quants, LoRAs, templates, modes |
| system knowledge | what the stack can and cannot do | KV dtypes an architecture supports on a backend |
| box and run evidence | what this machine did | fingerprints, runs, logscan facts |

A renderer combines them -- intent, catalogue, system knowledge and box give candidate
configurations, which the fit tiers measure. Lint is already a small hand-coded instance:
its two rules are system facts written as Python, and become this layer's first consumer
rather than a separate mechanism.

**An entry is a selector, assertions, and provenance.**

- **The selector's vocabulary is the fingerprint's.** A fact applies to the same
  coordinates a measurement is taken on -- vLLM and plugin versions, GPU architecture,
  driver -- so "does this fact hold here" and "is this result stale" are one comparison.
  Beyond the fingerprint it needs the quant format and **model features** (MoE, multimodal
  kind, heterogeneous head dimensions), read from `config.json` and the tensor manifest as
  tier 0's survey tools already do.
- **Some coordinates are derived, not given.** The attention backend is usually vLLM's
  choice from the architecture, the card and the head dimensions -- the Gemma 4 recipe's
  chain is heterogeneous head dimensions, so TRITON_ATTN forced, so KV dtypes limited. So
  entries produce derived facts as well as consume them, and the interpreter evaluates to
  a fixed point: model facts, then backend, then constraints. A small derivation graph,
  deliberately not a general rules engine.
- **Assertions come in a few kinds**, all visible in the recipes already: allowed values
  (KV dtype in {fp8, bf16}), implications (vision enabled, so `max_num_batched_tokens` at
  least 2496), forbidden combinations (`max_model_len: auto` with `max_num_seqs` above
  one), required environment (`expandable_segments` for vision loads), and costs (KV bytes
  per token). A closed set the interpreter understands is what keeps the rest data. **If it
  changes with a vLLM bump, it is data; if it is how to reason about the data, it is
  code.**
- **Selectors start as AND of sets and ranges**, with OR as separate entries, which covers
  every fact in the recipes; an expression language waits for a fact that cannot be said
  that way -- the rule lint already follows, rules added when a trap costs someone
  something.
- **Provenance carries confidence**: *declared* (read from docs or source), *probed*
  (extracted by an auditor), or *observed* (a run on these coordinates showed it), and when.
  Observed outranks declared, and a run that succeeds with a combination a fact forbids
  marks the fact stale rather than being ignored.

**Three uses, ordered by what being wrong costs** (2026-12-02, after the fit tiers made
the consumers concrete). The entries are few so far -- fewer than expected -- which puts the
weight on the selector and provenance machinery rather than the volume.

- **Narrowing the fit** -- *Qwen3.8-Flash-Next takes no quantized KV but fp8*, *no fp8 on
  Ampere*. Prunes or reorders candidates the fitter would otherwise discover failing at the
  cost of a start each. Wrong only one way that matters: a fact that says "fails" after a
  bump has fixed it prunes a candidate for ever. So these carry version ranges, and may
  demote rather than remove. And **the fit fills this category itself**: an attempt that
  fails for a reason other than room (`fit.FAILED`) already is the fact, observed, with the
  run's architecture, GPU and fingerprint as its selector; recorded, the next fit skips it,
  and a software change -- the fingerprint moving -- expires it to be found again.
- **Gating a feature** -- *Gemma vision needs `max_num_batched_tokens` of at least 2496*,
  *Gemma with turboquant needs a particular attention backend*. "When X, set Y": render
  applies them as it builds a candidate. The fit can never discover these -- without them a
  candidate just fails -- so they are declared, with a source. What a fit can do is recognize
  a failure that matches a known gate's signature and say which, and hand an unexplained
  failure to a person as a candidate entry: likely how this list grows.
- **Shaping performance** -- *turboquant's decode degrades more with context than nvfp4's*,
  *with Qwen, turboquant needs a boundary only at layer 1*. Two forms. A cost term: a
  dtype-by-context factor in T0, which `decode_cost.py` now assumes is the same across
  dtypes -- and which fits partly observe, each measured decode giving one dtype's T0 at one
  context, so declared values are a starting point that observations calibrate. And a
  setting: "when X, set Y" as a gate is, for speed rather than correctness -- the same
  mechanism, filed by why it exists.

So the effects an entry can have reduce to three -- *unsupported* (prunes), *sets* (options
or environment a candidate must carry), *cost* (a term the cost model applies) -- with
provenance as above: declared ones ship as data beside the catalogue, observed and probed
ones live in the store (the box's measured bandwidths are already observations).

**The line with the catalogue is the checkpoint, not vLLM.** Two things in the catalogue
could as well be system knowledge by subject -- **parsers**, a match between vLLM's
implementation and how a checkpoint was trained to write tool calls and reasoning, and
**draft models**, part catalogue and part vLLM configuration -- and stay in the catalogue
because they belong to individual checkpoints: an Ornith shares Qwen's architecture but not
its training or weights, so it has its own draft model, and its own parser match. Everything
known for this layer so far applies at the level of an architecture (where models come into
it at all): Gemma's vision batch size, a KV dtype on a backend. So, practically and until
something requires otherwise: **what is specific to a checkpoint stays in the catalogue,
even when it is vLLM-specific**, and system knowledge stays as brief as it can. One hole to
watch: a parser that differed between LoRAs of one checkpoint would make it specific to an
adapter -- not seen yet, and it would undermine the mode concept as well, which assumes a
mode changes behaviour without changing how output is parsed.

**What already exists as code is the first data.** Throughput mode past four sequences and
the plugin hosting an EXL3 token embedding in RAM (`render.py`); the 4-bit KV dtypes'
measured bytes per element (`facts.KV_DTYPE_BYTES`); Qwen3.5-family models running without
compilation under breakable graphs (logscan reports it, nothing uses it yet); the plugin
capping expert hosting only at `--max-model-len auto` (why the fit trims). Each is a fact
with a selector waiting to be stated.

**Much of it can be extracted rather than written.** An auditor in the shape of
`probe.py` -- run in the engine's environment, no GPU -- can import the installed vLLM and
read its argparse choices, its model registry, and its attention backends' own
declarations of supported dtypes and head sizes. What needs hardware falls to tier-2
launches. The most useful output is the **diff between versions**: "this bump changes
these facts" is what is wanted before a vLLM upgrade.

**Risks designed against from the start.**

- **A stale fact refusing a configuration that works** is worse than a missing one, so
  facts begin advisory -- lint warnings that say why -- and become hard constraints once
  observed. A user can override one, with a reason, and the override is recorded.
- **Opacity.** Every refusal or choice a renderer makes traces to the entries that made
  it; "why can I not pick fp8" has an answer.
- **Where it lives** repeats the recipe question: facts specific to EXL3 are arguably the
  plugin's to own, facts about the stack the appliance's. The recipes are downstream here
  too -- their prose is full of these facts -- and so are the natural seed, as the mock was
  for the catalogue. See `TODO: system-knowledge`.

### Observed, toward the layer

Facts found by hand, kept where the layer will want them. Until it exists, the fitter's
own learning covers what it can: a KV type a backend refuses is learned per base model,
software and card architecture (`fit.refusals`), and a refit with other software tries it
again.

**Gemma 4 (2026-12-12, the user, on a 3060 and vLLM 0.35).** Its attention heads are of
mixed width, up to 512 -- past what FlashAttention 2 takes -- so vLLM forces a backend that
can. Through 0.34 that was Triton, which takes neither turboquant KV nor, on sm86, fp8
("native FP8 (fp8e4nv) requires SM89+"); turboquant also cannot cover sliding-window
layers, and the workaround -- turboquant forced, sliding layers excluded, hybrid attention
-- no longer works. In 0.35 vLLM forces FlashInfer here instead, which takes the head
widths and nvfp4; and 0.35 handles by default the two other settings vision needed. So on
0.35 Gemma is served at 4 bits with vision, given that:

- FlashInfer is reachable. Where it is not, the old refusals return -- which the fitter
  now reads as refusals (`FailureKind.KV_UNSUPPORTED`) and learns.
- `max_num_batched_tokens` is left to vLLM, which raises it for vision. Set below a
  multimodal item's tokens, the start fails: "Chunked MM input disabled but
  max_tokens_per_mm_item (2496) is larger than max_num_batched_tokens (2048)". Nothing
  renders it today; anything that comes to must keep it at or above that.
- turboquant stays off the table -- acceptable while nvfp4 works.

Not every fp8 refusal on Ampere is the card's: Qwen4-35B-A3B's backend takes fp8 KV on the
same 3060. Which is why a refusal is learned against the model as well as the card.

## Most of tier 0 already exists

`vllm-exl3-plugin/tools/` holds four tools written to one philosophy -- screen
cheaply before spending something expensive (rental hours, bandwidth, GPU time).
untwisted is the first consumer that ties them to a serving decision rather than a
benchmarking one.

| tool | tier | why it is not replaceable by arithmetic |
|---|---|---|
| `checkpoint_survey.py` | 0 | screens a checkpoint before the bandwidth |
| `tp_preflight.py` | 0 | EXL3's Hadamard transform is block-diagonal in 128s, so a tensor may only be cut on a multiple of 128 per rank -- against *stored* dimensions, which are not the model's, because exllamav3 pads before quantizing. `config.json` cannot answer it |
| `host_survey.py` | 0 | stdlib-only, runs on a bare box before torch exists |
| `memprof.py` | 3 | attributes a snapshot's *peak* to call sites, and ranks sites by largest single allocation -- "which is what a margin has to cover" |

**Share, do not move.** The plugin needs these for benchmark provenance, and its
boundary note says appliance-specific reasoning must not leak upward. A small
extracted package both repos depend on keeps the plugin's docstrings honest about
why the tools exist. See `TODO: preflight-share`.

One precision on reuse: `host_survey`'s output-relevant-vs-throughput-only split is
calibrated for **token reproducibility**. Fit needs a different list -- VRAM, GPU
count, driver, vLLM and plugin version matter; PCIe width and host CPU do not.
Overlapping, not identical. What transfers is the tool's actual innovation: keeping
that list explicit and checkable rather than remembered. The fit list is also the
cache key for tier 2 and 3 results, which is what makes per-candidate engine starts
affordable across sessions.

## The transient characterizer

Transients cannot be characterized once and shipped as a table -- not every
constellation on every system. The tool goes *in* the appliance. Both halves exist
as working code: `tools/memprof.py` reduces a snapshot, and `~/ckpt/profile-completion.py`
gathers one. What they are not yet is a thing that predicts.

What the gathering half already gets right, and must keep:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set **before** the torch import.
- The record window bounded to a single `chat()` call --
  `_record_memory_history(clear_history=True)` immediately before, `_dump_snapshot`
  and disable immediately after.
- A `prompt_prefix` that busts the prefix cache. Without it a repeat run hits cache
  and never allocates the transient being measured.

What has to change:

- **Sweep depth, regress the slope.** It measures one depth per edit-and-run. Peak
  at one depth does not predict mid-session OOM; bytes-per-token does. Run the same
  config at several `target_toks` and fit per call site -- that is what turns "this
  site took 300 MB" into "this site needs 786 MB at your 128K `max_model_len`."
- **Persist the reduction, not the snapshot.** A ~45K-token prompt produces ~700K
  allocation records and a 138K one over 3M; at full detail the standard viewer
  OOMs a browser VM. The appliance keeps the per-site slopes and discards the pickle.
- **Parameters, not commented-out blocks.** The config under test is currently
  chosen by editing the file.

Two constraints to design around rather than discover:

- **It requires a launch topology the appliance cannot serve with.** Profiling
  needs `VLLM_ENABLE_V1_MULTIPROCESSING=0` to keep vLLM in-process, and the
  in-process leak means that mode cannot be the serving mode. So characterization is
  permanently a distinct mode, and **whether a profile taken in-process transfers to
  the multiprocessing path is assumed, not shown.** The gap cannot be closed by
  choosing to serve in-process -- that option does not exist -- so it has to be
  closed by measurement or lived with knowingly.
- **The sweep splits across two axes, and only one of them fits in a process.**
  Depth is in-process: one engine start, several `chat()` calls at increasing
  `target_toks`, a record window around each -- which is the shape
  `profile-completion.py` already has. Configuration is not: each candidate config is
  a new engine construction and therefore a new process. Do not let the config axis
  migrate inside the process to save time.
- **`_record_memory_history` is not free.** This is a deliberate "characterize this
  config" mode, never always-on telemetry.

## Images: each processor's limit, and the other inputs kept off

Recorded 2026-12-20, read from vLLM (the plugin's `deps/vllm`) and transformers; applied in
`inputs.py`. An image costs the vision tower's activations, which vLLM's profiler reserves
for the largest image it expects -- about 1 GiB on Qwen3.5-2B at the processor's default --
and with the plugin's chunked MLP transients, a bounded image costs next to nothing past the
tower's weights. What bounds it is each processor's own setting:

| image processor | models | its limit | default | ~1 MP |
|---|---|---|---|---|
| Qwen2-VL's | Qwen3.5-Qwen4, Ornith-1.5 | `max_pixels` (vLLM treats `size.longest_edge` as the same) | 16.8 MP | 1,048,576 |
| HY-V4's (vLLM's own) | Hy4-flash | `max_pixels`, to `size.longest_edge` | 4.2 MP | 1,048,576 |
| Pixtral's | Mistral-Small-4 | `size: {longest_edge}`, pixels | 1,540 | 1,024 |
| Muse-Glimmer's | Muse-Glimmer-30B | `max_image_tokens`, 28 px square each | 4,096 | 1,337 |
| Gemma 4's | Gemma 4 12B, 26B, 31B | `max_soft_tokens`, one of 70/140/280/560/1,120 | 280 | 280 |
| Inkling-2's (vLLM's own) | Inkling-2 | none: padded to a 40 px grid, never resized | -- | -- |

Two things that do not bound it:

- **`limit_mm_per_prompt`'s image width and height** size only the profiler's dummy image
  (`get_dummy_inputs`); a real image larger is processed whole, past what was profiled.
- **An image limit with video or audio allowed.** The profiler measures only the modality
  with the most tokens an item (`get_modality_with_max_tokens`): Gemma 4's audio (750
  tokens) and clips (32 frames x 70) outsize its images, Qwen's clips run to 25 MP, Muse-
  Glimmer's to 96 frames x 144 tokens, Hy4-flash's to 2,048 frames. And a clip is processed
  at its own defaults. So with images wanted, video and audio are turned off where the model
  takes them (`limit_mm_per_prompt` counts, which vLLM enforces at request time) -- until
  they are features of their own, with limits in their processors' terms.

And vLLM's processor cache, `mm_processor_cache_gb`, 4 GiB by default, is kept in the API
server and the engine core each: 0.5 GiB with images, 1 GiB of host RAM in all. Inkling-2's images
cannot be bounded in vLLM: downscaling before it, in the router, would.

**Measured, 2026-12-20** (`untwisted image-cost`, one kept configuration per processor, GiB
a card): KV and expert-cache VRAM lost to images, against text only.

| image processor | cost | tower stored | beyond the tower | tower in host RAM |
|---|---|---|---|---|
| HY-V4's (Hy4-flash, dual) | 0.10 | 0.39 | -0.29 | 0.10 |
| Pixtral's (Mistral-Small-4) | 0.42 | 0.80 | -0.38 | 0.00 |
| Muse-Glimmer's | 3.17 | 3.58 | -0.41 | 0.05 |
| Qwen2-VL's (Qwen3.5) | 0.91 | 0.86 | 0.05 | 0.00 |
| Gemma 4's | 1.11 | 1.07 | 0.04 | 0.05 |

What an image costs past the tower's weights is at most 0.05 GiB -- the plugin's chunked MLP
transients stay under the next peak -- and negative where the stored tower holds tensors the
loader drops. The tower's weights are the cost, 0.4-3.2 GiB loaded; in host RAM (`part:vision`)
they cost none, and images are on by default with it there.
