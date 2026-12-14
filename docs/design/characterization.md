# Characterization: what the stack costs, measured offline

Recorded 2026-12-14, as a design to build toward. A fit asks whether one configuration holds
on one slot, and how fast, in as few starts as it can. It cannot also ask *where the memory
went and how it scales*: that needs controlled variation, many starts each, and a fit that
spent its starts that way would take hours. So fits learn what they can in passing -- KV
refusals, backend costs (`fit.backend_costs`), a resident time (`fit.Prior`), what a start
held besides weights, KV and experts (`fit.unplaced`) -- and each is a single observation,
taken at whatever configuration the fit happened to start.

Characterization does the variation offline, on a quiet box, and writes what it finds into
system knowledge (`knowledge.md`) for fits to start from.

## Why not the profiler

Lifting more of the plugin's memory into vLLM's profile was considered (the plugin's TODO
to put its workspaces in the profiler's view) and set aside. The appliance sees VRAM either
way, from the cards; the profile summary has no vocabulary for what the appliance needs:
*what an allocation belongs to, and how it scales with a parameter*. A single run cannot
say that however it is reported. Varying one parameter across runs can, without vLLM
naming the bytes at all.

## Beside the transient characterizer

`knowledge.md` records a transient characterizer: allocation-level snapshots of what a
request's prefill takes, swept by depth inside one in-process engine, reduced to slopes per
call site. That answers *mid-session* memory -- what a long prompt needs past startup -- and
needs a launch mode the appliance cannot serve in. This suite is the other axis: one engine
start per configuration, the serving launch path, and startup's accounts as logscan reads
them. The two meet in system knowledge, and neither stands in for the other: a start that
holds says nothing of the transients of a 128K prompt, and a depth sweep says nothing of
what a KV type's backend costs at startup.

## The suite

**Sweeps, not searches.** Fixed configurations over a chosen set of catalogue models, one
parameter varied at a time from a reference point:

- context (max_model_len),
- KV type,
- requests at once (max_num_seqs) and tokens a step (max_num_batched_tokens),
- tensor-parallel degree,
- bit rate (the quant's revisions),
- host allowance, for an expert cache.

A start is 30-60 s. Ten models, three KV types and four contexts is some two hours: a run
overnight, not during a fit. A first suite can be much smaller -- one dense model, one MoE,
one engram model, context and KV type only -- and already settles an open question: whether
what the Qwen hybrids hold besides weights and KV grows with context (Qwen4: 3.56 GiB at
256K, 4.03 at 1M, on dual).

**What each start records.** Nothing new is needed to begin with:

- logscan's facts: memory consumed, peak activation, CUDA graphs, free after warmup, KV
  blocks and tokens;
- the expert cache's placement line, and a timed decode with its hit rate;
- the card's own view of what the process holds.

One plugin hook would add what only the plugin can name: an environment switch, set only by
characterization, that writes a categorized summary of the plugin's own allocations
(staging buffers, workspaces, expert slots) after warmup. Cheap, off by default, and
nothing a fit depends on.

**What is fitted from them.** Small models per model, KV type and attention backend, of the
form the variation supports and no more:

- what a start holds besides weights, KV and experts in VRAM, as `a + b·context +
  c·sequences` -- where fits now use one assumed 2.9 GiB (Qwen4's) or a single start's
  figure;
- KV bytes a token as vLLM allocates them, against the headers' (`facts.kv_bytes`);
- each KV type's backend cost past the profile -- FlashInfer's workspaces for nvfp4;
- for an expert cache: resident time, and what misses really cost against the link's rate
  -- the overlap of reads with compute that makes the additive decode model pessimistic
  when most experts are outside VRAM (`fit.TRUSTED_SLOWDOWN`), and a sweep of the host
  allowance traces directly.

## Where results go

Into system knowledge, scoped as fits' learned facts already are: the software (vLLM,
plugin and its commit) and the card's architecture. Fits start from them as defaults --
the unplaced memory, backend costs, token bytes, resident time and miss scale that today
come from an assumption or a single earlier start -- and refine them from what they measure.
A learned fact that contradicts a characterized one is worth saying, not silently
preferred: one of them is wrong.

Like learned facts, characterized ones are shown and can be forgotten (`/api/learned`).

## As a gate for new software

Run on a new vLLM or plugin, the same suite gives the same fitted values for the new
software. Compared with the last version's, within tolerances, it catches a change in
behaviour before any fit misbehaves on it: a backend's workspace grown by 300 MiB, KV
bytes a token changed, CUDA graphs costing more. Detecting is the first aim;
characterizing the change is the same suite's output read again.

The regression suite (`fitting.md`) compares fit *outcomes* across runs; characterization
compares the *parts* under them. The two share machinery: a configured set, runs recorded
per software version, a comparison, a CLI entry (`untwisted regress` beside an `untwisted
characterize`).

## Not now

Built when the knowledge layer is: its results have to land somewhere fits read, and the
learned facts that exist (refusals, backend costs, priors) are the first to fold in.
