# Fitting

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## Fit is four tiers, because the cheap ones are structurally blind

The static tier cannot be fixed by better arithmetic. Each of these is a startup
or mid-session fact, invisible to any amount of `config.json` reading (measured
2026-09-02, see re-verification note below):

- `gpu_memory_utilization` is a fraction of *total* but must fit within *free*.
  The ceiling is the ratio of two numbers only the startup line prints
  (15.28/15.51 = 0.985, hence 0.98). The gap is driver/context overhead and is not
  recoverable.
- vLLM's memory profiler can fail at a configuration **strictly cheaper** than one
  that works: `max_num_batched_tokens` 128 profiles and serves, 256 over-allocates
  and OOMs, over a true difference of 61 MiB against a 0.78 GiB margin.
  Reproducible, so not allocator noise.
- `enforce_eager` can cost *more* memory than CUDA graphs. Qwen3.8-27B in 15.9 GiB:
  graphs reported 0.04 GiB of capture memory and usable KV went **up**, 46K to 67K
  tokens. The common assumption that graphs are the memory-hungry option and eager
  the safe fallback is not reliable; price it.

And the launch tier is not sufficient either, which is the tier most likely to be
skipped: **a transient that scales with cached context is invisible to the
profiler**, which varies `max_num_batched_tokens` and nothing else. vLLM reports
the same peak activation for a 4K session and a 130K one. Configs of that shape OOM
*mid-session*, and no short test prompt can detect it. `max_num_seqs` has the same
signature from the other direction -- essentially zero static cost, later OOM
because the scheduler admits a batch the config was never sized for.

| tier | cost | answers | instrument |
|---|---|---|---|
| 0 -- headers | kilobytes, no GPU, no download | can this checkpoint be split at the degrees this box has? is it worth the bandwidth? | `tp_preflight --remote`, `checkpoint_survey` |
| 1 -- arithmetic | a `config.json` read | which candidates are worth spending a launch on? | new; Easy-vLLM's formula is the floor, not the answer |
| 2 -- allocation | one **process launch** per candidate | does it start, and how much KV does it *actually* get? | vLLM's own startup reporting |
| 3 -- depth | a load run per survivor | does it survive a full-context session at N concurrent? | guidellm as generator; `memprof` on failure |

Tier 3 is the appliance verdict and the one nobody else produces. It is also
guidellm's real job here -- not throughput numbers, but walking context depth and
concurrency until the mid-session cliff appears.

### A hard exit leaves an engine running, and only we can tell which one is ours

Stopping an engine on the way out covers an orderly exit. A SIGKILL, an OOM kill or a
crash in the manager does not get one, and the engine survives -- deliberately, since it
is spawned into its own session so a stray Ctrl-C cannot kill it mid-serve. Nothing else
will clean it up. The next start then finds the GPU occupied, which reads as a memory
regression in whatever changed since.

**In a container this is trivial and outside one it is not.** A container owns its PID
namespace, so everything in it belongs to the appliance and a restart can reap the lot.
untwisted runs outside a container for the whole of development, where killing every
`vllm` on the box would take out whatever the developer is running from their own shell.
That is a worse failure than the one being fixed, and it is the general form of the
development-versus-deployment asymmetry recorded above.

So engines carry `UNTWISTED_ENGINE_OWNER`, set to the store they belong to, and the rule
has two halves:

> Reap a marked engine only when **its parent is gone.**

A manager that is alive is still its engine's parent, so a second manager -- the CLI's
embedded server, started while one is serving -- cannot reap a supervised engine. An
orphan has been reparented away from a manager that no longer exists, and an orphan is
the only thing this touches. Another installation's marker, and an unmarked `vllm`
somebody else started, are both none of our business.

Reclaimed orphans are reported rather than quietly killed, for the same reason reclaimed
shared memory is: an engine that outlived its manager means the manager died badly, and
that is worth knowing when the next thing goes wrong.

### The mark cannot be seen where it matters; an engine is its session

Checked against real vLLM on 2026-12-01 -- a TP=2 engine (Qwen3.8-27B EXL3 6.00bpw,
both 16 GiB cards) stopped half a second into weight loading -- and the mark above turned
out to be the wrong handle:

- **The processes holding the GPUs do not visibly carry it.** vLLM retitles EngineCore and
  its workers (`VLLM::EngineCore`, `VLLM::Worker_TP0`) with setproctitle, which overwrites
  the memory `/proc/<pid>/environ` is read from. The mark is in their environment; nothing
  outside can see it. Only the API server and a multiprocessing resource tracker show it.
- **Killing the API server does not stop the rest.** With the API server SIGKILLed
  mid-load, EngineCore and both workers carried on loading, reparented to init, for as
  long as they were watched (20 s) -- the experience of watching workers keep printing
  progress after the server has been killed. Their own signal handlers explain why polite
  signals do little then: a worker raises `SystemExit` once, from a handler Python runs only
  between bytecodes, and loading lives in long native calls; EngineCore only sets a flag
  until it has finished constructing.
- The reaper did catch that case -- but only through the resource tracker, a helper vLLM
  is not obliged to start, whose group happened to hold everything.

So an engine is identified by its **session**: spawned as a session leader, everything it
starts stays in that session through retitling, `setpgrp` (which data-parallel servers
call), and the leader's death; only an explicit `setsid` leaves, and vLLM does not call
it. A stop signals the group and every process in the session, and is not finished while
anything live remains in it -- including when the leader is already gone, which used to
end a stop immediately and leave the rest running. Each session is **recorded in the store
when it is spawned** (with the leader's start time and the boot id, so a reused pid is
never mistaken for it) and removed once it is gone, and a manager starting up reaps
recorded sessions whose leader is unsupervised. The mark-based reaper stays, now killing
by session, as a second net.

Against the same real engine afterwards: a supervised stop mid-load cleared all five
processes in 5.6 s (SIGTERM ignored by the loading workers, SIGKILL at half the grace);
with the API server killed first, the stop cleared the survivors in 2.2 s; and with every
visibly marked process killed and the manager abandoned, a new manager reclaimed EngineCore
and both workers from the recorded session -- the state in which the reaper had nothing
left to find. `tests/test_sessions.py` plays each shape with the fake engine.

One consequence worth noting rather than acting on yet: during weight loading the polite
half of a stop is spent waiting for processes that will not listen. Stopping straight to
SIGKILL when the log says loading is in progress would save most of those 5 s.

### Every signal takes the engine with it, and none waits for ever

Reaping orphans is the backstop for a manager that is killed. A manager that is merely
*told* to go must not produce one -- and on 2026-12-01, measured against real processes,
several ways of telling it did:

- **`serve` never exited with a stream attached.** uvicorn waits for open connections to
  finish and only then runs the app's shutdown, which is what stops the engine. A
  streaming completion ends only when its engine does and an event stream never ends by
  itself, so either one deadlocked the shutdown -- with the engine still running.
- **A second signal abandoned the engine.** In `serve`, uvicorn's forced exit skips the
  app's shutdown; in `run`, the default handlers were back in place during the final stop,
  so the second Ctrl-C or SIGTERM killed the process in the middle of it.
- **A hangup orphaned it outright.** A closed terminal or a dropped SSH session sends
  SIGHUP, which nothing handled, and whose default ends the process.

The rule now, for `serve`, `run`, and a client of a running manager alike:

> The first signal stops the engine gracefully. A further signal never abandons it; it
> stops waiting for it, by killing its process group at once.

The order is what makes the first half hold: the engine is stopped and the event streams
ended *before* the server waits for connections, which then close on their own; a
connection-wait backstop of 10 s covers anything unforeseen. The escalation goes through
the API (`POST /api/engine/stop?force=true`), so a client interrupted twice hurries a
remote manager's stop rather than abandoning it. SIGHUP is handled as SIGTERM is.

Each case -- three signals, once and twice, during a start, during a slow engine exit,
with an event stream or a streaming completion attached, local and remote -- is a test in
`tests/test_signals.py` that sends real signals to a process group, as a terminal does,
and checks that the process left in time and took its engine with it. Against the code
before the change, nine of the fourteen fail.

### Warm before measuring, and warm before serving

The practical lesson from the capacity result is not mainly about caches, it is that
**warmup should be applied wherever it can be**, and the measurement protocol should
assume it has not been.

- **Tier 2 trusts the start it measures, and records its compile state.** In 0.28 this
  read: discard a first start, measure the second, have a third agree -- two extra launches
  against storing a number 14% wrong. Since 0.34 (see the re-measurement above) a cold
  start gets at most about 1% less cache than a warm one, and always less, never more. So
  a fit measured on a start that compiled is conservative as it stands, one measured on a
  cache hit is allowed only with that 1% to spare, and one with compilation `off` is
  exact. One start, not three.
- **The appliance warms on provisioning, not on first request.** A fresh container has
  neither vLLM's compile cache nor torch's inductor cache, so the first start of a model
  costs 74-81 s where later ones cost 24 s. That belongs to whoever set the appliance up,
  not to whoever first asks it a question.

**And the two must match, or the measurement lies** -- in 0.28 by 14%, in 0.34 by under 1%,
which is the margin the rule above keeps. Capacity is fixed at engine start,
so a fit certified against a warm start does not hold for a cold one -- the cold engine
gets the smaller cache and the certified context is simply unavailable. Warming only for
measurement would produce exactly the failure the tiers exist to prevent: a stored number
that was true when taken and is not true when used. So warming is a property of how the
appliance starts engines, and the measurement protocol inherits it rather than the other
way round.

### Traps for the config generator

- **vLLM prints two `--kv-cache-memory=` suggestions, and they are not
  interchangeable.** One "to fit into requested memory", one "to fully utilize gpu
  memory". Measured on the 2026-09-07 capture (Qwen3.8-27B EXL3 3.00bpw, turboquant
  KV): **2.82 GiB requested, 3.01 GiB actually in use, 3.84 GiB to fully utilize** --
  the two bracket the running value. An earlier measurement on the same card had both
  below it (4.24 running, 4.03 "fully utilize", 3.95 "requested").

  The direction is *not* fixed, and it is not noise either: it is set by how
  over-reserved `peak_activation` is, which is a property of the **KV/attention backend**
  rather than of the card. This capture is turboquant, whose vLLM attention backend has
  significant prefill transients -- a full-context uncached prompt spikes VRAM that must
  be reserved and then mostly sits empty -- so this configuration cannot reach higher
  utilization at all. The fp8 configurations for the same model target 0.97 and may sit
  above the bracket instead. So the rule "the suggestion is lower than what is running"
  holds for the requested figure and not reliably for the other. What is
  stable is the mechanism: both subtract CUDA graph memory and a deliberate 150 MiB
  redundancy buffer that the profiler did not count, and the running config survives on
  `peak_activation` being over-reserved. Both numbers are self-consistent; neither is a
  bug. **Harvest both, apply neither blindly**, and never treat one as "the"
  suggestion -- which is what a config generator reading the first match would do.
- **Pinning `--kv-cache-memory` suppresses the profile run and all memory
  reporting.** So the shrink above is one-shot -- unless the manager re-measures by
  unpinning and repinning, which turns it into a ratchet.
- **`--max-model-len auto` makes "Maximum concurrency: 1.00x" a tautology**, not an
  observation: `max_model_len` is set *to* the KV capacity. Any `max_num_seqs > 1`
  on such a config is overcommitted by construction.

## Fitting, decomposed

Recorded 2026-12-01, as the plan for the fit tiers and for intents that render their own
configurations -- the half of the product the rest has been built to carry.

**An intent says what it needs, and three numbers say it, not two.**

- **Context**: the longest session it must serve (`max_model_len`).
- **Concurrency**: how many sequences run at once (`max_num_seqs`).
- **KV reserve**: how much cache those sequences need *in total*, as a multiple of the
  context. Context times concurrency is the wrong target as often as not -- one or two long
  sessions with several much shorter ones beside them is an ordinary use -- and the plugin's
  expert cache already asks this exact question: `EXL3_KV_RESERVE`, default 1.0, is how
  much VRAM it leaves for KV when it sizes itself. So the renderer sets it, and the launch
  check compares KV capacity against context times reserve.

Beside those: the quant (a catalogue quant and a revision); options -- tool calling,
reasoning, vision; what may be offloaded and how much host RAM it may take; and for vision,
the largest image -- `mm_processor_kwargs` `max_pixels`, a real trade of image size against
VRAM rather than a ritual inclusion, with vision's minimum `max_num_batched_tokens` beside it.

**Some choices follow from concurrency**, and the renderer makes them rather than leaving
them to luck: `performance_mode: throughput` past a handful of sequences (beyond vLLM's own
behaviour it changes an expert-cache behaviour that otherwise scales poorly past four), and
speculative decoding only for small batches -- a draft model is a poor use of resources under
concurrency compared with nearly anything else, which vLLM's own recipes mark ("for low
latency & small batch size"). These are system-knowledge facts; until that layer exists they
are renderer code pointing at it.

**Extensible KV changes slot sizing.** Since vLLM 0.34 the advice is to leave
`gpu_memory_utilization` at its default and set it only to partition VRAM for something
else. So a slot sets one only when it **shares a card** with another slot; a slot with its
cards to itself leaves the default -- read from the definitions (`placement.utilization_for`).

**The steps.** The first three need no GPU; the fourth is the first to spend engine starts.

1. **Model facts** -- looked up, never catalogued (see "What the catalogue is for"):
   `config.json`, `generation_config.json`, the safetensors header manifest and the quant
   config, read from the hub without weights; from them, weight bytes by family (language,
   vision, experts, embeddings), KV bytes per token for each KV dtype (sliding and hybrid
   layers included), MoE shape, and the tensor-parallel degrees the checkpoint can actually
   be split at. Read through the plugin's screening tools, installed as part of the plugin
   (`TODO: preflight-share`), and cached by repo and commit as a cache.
   *Built 2026-12-01* (`facts.py`, `facts_probe.py`, `untwisted facts REPO REVISION`):
   read through `exl3-checkpoint-survey` and `exl3-tp-preflight`'s library functions, with
   the snapshot resolved by revision here -- the tools' own helper picks the cached snapshot
   with the most weights, which in a repo with a branch per bit rate is often not the one
   asked for. The tensor-parallel verdict is taken twice, with and without what the plugin
   never loads serving text (its own `NEVER_LOADED`), so a checkpoint whose language model
   splits and whose vision tower does not reads as usable with `language_model_only`. The
   KV estimate counts full layers per token at their own width, sliding layers to their
   window, linear layers not at all -- on Qwen3.8-27B with turboquant it comes to ~17.6 KiB
   per token against 18.8 measured, near enough to rank by.
2. **Intent requirements**: the fields above. A hand-linked configuration stays, as an
   override.
   *Built 2026-12-01* (`requirements.py`): checked against the catalogue when stated -- the
   quant one of the base model's, the revision one its pattern fully matches (`main` for a
   quant without one), the reserve between one context and one per sequence, offload and
   image size consistent with what is wanted. An intent needs requirements or a
   configuration or both; one with requirements alone is listed to clients and refused with
   a non-retryable 503 that says to fit it, until it has been (step 5). `untwisted revisions MODEL QUANT` lists what a
   quant can be: the repository's branches as the hub has them now, through its pattern,
   and which are downloaded -- weights present, not merely a ref, which reading one config
   file also leaves.
3. **Render (tier 1)**: intent, catalogue, facts and slot budget to candidate
   configurations, ranked by arithmetic -- resident weights, KV for context times reserve, an
   activation margin, within the budget. The first knobs: context, concurrency and reserve,
   KV dtype, offload within the allowance, the catalogue's parsers, `language_model_only`
   without vision, image size and batched tokens with it, performance mode. Speculative
   decoding, graph capture sizes and the rest stay what a configuration may set. The
   arithmetic ranks; it never decides.
   *Built 2026-12-02* (`render.py`; `untwisted render INTENT [--slot S] [--save NAME
   [--link]]`): every slot's candidates, ranked -- those the estimate fits first, the most
   precise KV first (`auto`, `fp8`, then the two 4-bit caches, `nvfp4` and the plugin's
   `turboquant_4bit_nc` -- peers in preference order rather than a precision order, though
   not the same size (turboquant holds about a third more, measured); nvfp4 first for its
   long-context speed, and it works on pre-Blackwell cards too, numerically differently), then the least offload -- each with its estimate and the reasons for its choices, and a slot that cannot
   take the intent at all said as why (no vision tower; splits only without vision; cannot
   split; more context than the model takes). A saved render is a derived configuration and
   can be linked to the intent to run it by hand before tier 2 exists. Checked on real vLLM
   the same day: LFM3-1.7B on one card (663K tokens of KV against 49K needed) and Qwen3.8-27B
   text-only at TP=2 (290K against 196K, about 73 KiB per token against the estimate's 64)
   both started as rendered. On one card, turboquant came out 0.8 GiB short for 196K tokens;
   the measured capacity there is 172K, so short it is.
4. **Launch check (tier 2)**, run only when asked -- `untwisted fit INTENT [--slot]`, in the
   background, progress on the event stream -- since several engine starts is not something
   a client's request should set off. A candidate is started in its slot; the KV capacity
   logscan already harvests is checked against the need; one start decides, its compile
   state recorded beside it, since in 0.34 a cold start costs a compiled model under 1% of
   its cache ("The profiling run is contaminated", re-measured). The result is a derived
   configuration carrying the intent, the slot budget, the tier and the fingerprint.
   *Built 2026-12-02* (`fit.py`; `untwisted fit INTENT [--slot S] [--link] [--limit N]`,
   `--show` for what earlier fits found). Each slot's candidates are started in the
   estimate's order, one at a time, as the intent's **trial** -- with its adapters and
   templates, which take memory too -- an engine that holds its slot like any other, but that
   no request is routed to and nothing stops to make room or for idling. The first the
   engine says holds `context` times `kv_reserve` is kept, as `INTENT @ SLOT`; vLLM checks
   one context itself (an explicit `max_model_len` it cannot hold is a refusal to start,
   checked again after warmup in 0.34), so a reserve of one is decided by starting at all.
   A refusal or an OOM is a shortfall; any other failure -- a KV dtype the backend will not
   take -- says nothing about room and the next candidate is tried. The losers'
   configurations and runs are not kept; every attempt is, with the fit (a `fits` row per
   intent and slot: requirements, slot budget, software, what was measured). A fit that
   finds nothing is kept as a finding; one interrupted -- the slot in use, the fit cancelled
   -- is not. A refit replaces the configuration the last one found, and intents that ran it
   run the new one. A fit is stale when its intent's requirements or its slot's budget
   change; software is fingerprinted and left to the system-knowledge layer to judge.

   **Most changes of modes leave a fit standing**, which matters because changing them is
   expected to be common. vLLM sizes its LoRA buffers from `max_loras` times
   `max_lora_rank` and loads adapters into them on demand, so which adapters, how many, and
   every template and sampling choice change nothing the engine allocates -- templates and
   sampling are per-request, and host-side at most. What does is a larger rank: a fit
   records the `max_lora_rank` its trial ran with (rounded up to vLLM's buckets, as it is
   given), and goes stale only when the modes now need a larger bucket, or LoRA where it
   had none. (`max_loras` would too, but it is a concurrency knob, the configuration's, not
   a mode's.) The rank is read from the cache ahead of time; an adapter not yet downloaded
   cannot be judged that way, so the start -- which knows the rank -- refuses an outgrown
   fit rather than run something nobody measured.

   First run on real vLLM, Qwen3.8-27B 3.00bpw at 262,144 tokens on one 16 GiB card: three
   refusals, each with vLLM's own account of what it could hold -- 80,704 tokens as `auto`,
   161,600 as `fp8`, 202,752 as `nvfp4` -- and `turboquant_4bit_nc` held 270,422, kept, in
   four starts and about four minutes. The run corrected the estimate twice: the two 4-bit
   caches are not the same size (now 0.8 and 0.6 bytes per element, from those counts), and
   an EXL3 checkpoint's token embedding -- 2.37 GiB of bf16 in this file -- costs next to no
   VRAM, since the plugin re-quantizes it into host RAM (`EXL3_EMBED_HOST`, on by default):
   9.44 GiB of weights by the estimate now, 9.48 by vLLM, against 11.81 before. It also
   found that a failed start had never kept what it measured before failing, which is where
   vLLM says what would have fitted.
5. **Intents run their renders**: one certified configuration per slot budget, and placement
   offers an intent only the slots it has a fit for.
   *Built 2026-12-02* (`Manager.runnables`, `intent_options`, `reserve_intent`). An intent
   runs, in each slot it has a fit for that still holds, the configuration found there --
   and nowhere else, however free another slot is. A configuration linked by hand is an
   override: it runs instead of the fits, wherever it fits. A request for an intent whose
   fitted slots are all in use is the same answer as before -- a retryable 429 saying when
   the holder will have been idle long enough to switch -- and nothing holds its place:
   whoever asks once the slot can switch, gets it. An intent with no fit that holds is a
   non-retryable 503 that says which of three it is: never fitted, fitted and found
   nothing, or fitted and since gone stale (and what changed). `/v1/models` gives a fitted
   intent's context before anything has run. Fitting no longer links anything: a store in
   which an earlier fit linked what it found reads that link as running its fits, and the
   next fit of the intent clears it. Checked on real vLLM with the store from the first fit,
   link and all: a request for the intent started its fitted configuration on its card and
   was answered, 50 s from cold.

The expert cache's startup lines are harvested already (`logscan.EXPERTS`): it is on
whenever experts are offloaded, and its placement line gives each tier's GiB and share of all
routed experts once the KV cache is sized. Two captures of Qwen3.6-35B-A3B EXL3 on one 16 GiB
card at 32K context show what a launch check can read from them:

| checkpoint | `cpu_offload_gb` | VRAM | host RAM | disk | pinned but idle |
|---|---|---|---|---|---|
| 4.00bpw | 10 | 11.07 GiB (74%) | 3.93 GiB (26%) | 0 | 5.04 GiB |
| 6.00bpw | 8 | 10.37 GiB (46%) | 6.50 GiB (29%) | 5.62 GiB (25%) | 0 |

The idle figure is an allowance larger than the placement used: rows the VRAM slots emptied
stay pinned for the life of the engine. So a fit can measure the allowance as well as the
KV -- held plus spare rows is what that configuration needs from host RAM.

*Built 2026-12-02*: **a fit gives back host RAM it pinned and never used.** The plugin's
own cap on hosting applies only at `--max-model-len auto`, and fitted configurations pin
their length, so it falls to the fit. Once a slot's candidate holds, if its placement shows
at least a GiB pinned and idle, the fit starts it once more with `cpu_offload_gb` cut to
what was used -- everything offloaded less what sat idle, rounded up -- and keeps that only
if it measures no worse: it holds, keeps the experts' share in VRAM (within a point), and
puts nothing more on disk. Less allowed leaves more experts out of host rows at load, which
the disk tier reads on use where it can run, but which stay resident in VRAM, at the KV
cache's expense, where it cannot -- hence measured, not assumed. And since the expert cache
keeps in VRAM what fits whatever the host is allowed, a smaller allowance never keeps more
there, only leaves more on disk: so for offloaded EXL3 experts the renderer now offers the
intent's whole allowance (to the experts' size) and lets the fit pare it down, where before
it offered only what the estimate was short. Qwen3.6-35B-A3B 4.00bpw at 32K on one card,
12 GiB allowed: 6.97 GiB pinned and idle; trimmed to 5 GiB, the same 74% / 26% / 0%
placement, 0.12 GiB idle -- 7 GiB of host RAM back, for one more start.

*Built 2026-12-02*: **residency, decided by estimated decode slowdown.** With experts
offloaded the plugin plans the KV cache at its reserve and gives the rest of VRAM to expert
slots (its own residency target, `target_share`, was an artifact of the box it was tuned on
and no longer drives anything), so a KV dtype is a trade of precision against experts in
VRAM. An intent states how much slower than fully resident decode may be
(`max_slowdown`, default 10%) -- a preference, so changing it leaves fits standing.

- **The cost model** (`decode_cost.py`): a token's time is T0 plus the routed expert reads
  VRAM misses, each at the rate of the tier it comes from -- host rows over the link as a
  kernel reads them through UVA, disk at O_DIRECT's rate. The miss rate is the plugin's
  recorded LRU hit curve, scaled by a hit rate measured at one share. T0, the resident time
  no fit can start, is backed out of a measured decode: per-token overhead dominates it and
  varies by box. From the plugin's 3060 series at 45% in VRAM it predicts the 31% and 23%
  points within 2%.
- **The box's rates** (`bandwidth_probe.py`) are measured once a GPU and once a disk, the
  way the plugin moves bytes, and kept as observations: here UVA 23.7 GB/s, pinned DMA
  28.7, O_DIRECT 5.0 from the checkpoint's NVMe -- the plugin's own figures for this host.
- **A trial with an expert cache decodes** 512 greedy tokens, timed over the second half
  once the cache has warmed (the first half kept beside it, as a measure of warm-up), with
  the plugin's hit-rate reports switched on for trials only.
- **The choice**: if what held is estimated over the allowance, the remaining KV dtypes are
  predicted -- what a smaller one frees becomes slots, from that decode's T0 and hit rate --
  and the most precise one predicted within it (or failing that, the fastest, if markedly)
  is started and measured. The allowance is a floor: within it beats outside it unless it
  decodes measurably slower (2%); otherwise only measurably faster wins, since each
  slowdown is relative to its own resident time and a dtype with slower kernels has a
  larger one. Then the allowance trim, on whichever was kept.

Qwen3.6-35B-A3B 4.00bpw at 262,144 tokens on one card, 16 GiB of host RAM allowed: `auto`
held with 45% of experts in VRAM, 91% of routed reads from VRAM, 15.8 ms a token warm
against 17.4 over the first half -- ~12% slower than resident, estimated; `fp8` predicted
5%, measured 56% in VRAM, 95% hit, 15.6 ms, ~7% -- kept; then trimmed to 8 GiB of host RAM
with the same placement. The two decode times differ by less than the model's slowdowns
suggest, and the same placement measured 15.6 and 16.0 ms in two starts: noise is about the
2% margin, which is the first thing to revisit if choices flap.

Kept apart, for after: tier 3's depth walk; the interactive configurator; and the plugin's
**expert cache** as a fit dimension in its own right -- its residency at each of its three
tiers (VRAM, host RAM, disk) moves performance a long way, it reports its exact allocations
at startup, and predicting the effect needs host bus and disk
timings that `host_survey` is the natural place to measure.

## The regression suite

Fitting is the appliance's most expensive and least predictable work, and changes to it were
checked by refitting by hand. The suite (`regress.py`, `untwisted regress`, the Models page's
"regression suite") does it instead: a chosen set of intents and slots, refitted through the
ordinary queue, each new fit judged against the one it replaced.

**The bar** is that a refit with nothing changed downloads nothing (the user's, 2026-12-11)
-- nothing changed including the cache: what the Storage page lists as used was kept. A fit
records what it downloaded, and a download for a refit whose bounds are as they were is a
regression. To make the bar reachable, a fit records the quant it rests on (`evidence_of`):
the one it kept, or where nothing fits, the last it measured -- which no configuration names,
and which a refit has to measure again to find the same. A refit measures it first, and the
Storage page lists it as used, so it is not pruned as litter (Laguna on half: nothing fits,
found at 2.0bpw, which nothing else uses). Also regressions, with the bounds unchanged: another quant or KV type than
before, context lost, nothing fitting where something did, a fit hindered or stale straight
after fitting, a slot not fitted again at all. Worth a look but not regressions: more starts,
a longer fit, the anchor moving, a confirming start measured far from its prediction (each
records what was predicted of it).

**The set is chosen for what each exercises**, not for coverage of the catalogue: a run takes
as long as its fits, and should stay short enough to schedule. As first proposed:

| intent | slots | exercises |
|---|---|---|
| Qwen4-35B-A3B | all | MoE offload, quant by bits, quality first, learned KV refusals, decode priors |
| Qwen3.6-35B-A3B | all | MoE and vision offload: the trim's dense weights; context first |
| gemma-4-26B-A4B-it | single, half | sliding-window KV with MoE offload and vision |
| Qwen3.8-27B | all | dense, quant by evals, seven modes (LoRA sizing); a stable "nothing fits" |
| LFM3-1.7B | all | the plain path: small, resident everywhere, quick |
| Laguna-S-2.1 | dual, single | large MoE at 256K, heavy offload (the slowest; optional) |
| Hy4-flash | -- | MLA, once it is an intent |

Between them: two-card splits (dual) and any-one-of slots (half). A replay tier -- the fitter
run against recorded starts, without GPUs, in the ordinary tests -- is kept for if the suite
proves too slow to schedule.
