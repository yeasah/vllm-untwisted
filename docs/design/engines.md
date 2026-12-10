# Engines: one at a time, swapped, in slots

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## v1 serves one engine

> **Superseded 2026-11-30** by [Engines swap, because an idle model costs
> memory](#engines-swap-because-an-idle-model-costs-memory). The reasoning below is
> kept because the latency it measures is still real and still paid; what changed is
> the weight given to the things on the other side of the scale.

Not a staging decision -- a scope decision, and it is the right one on this
hardware:

- Swap latency is real and is paid by the user in the foreground. Automatic
  swapping only makes sense single-user.
- A swap policy safe enough to enable would have to refuse to stop recently-used
  engines and refuse to launch unless the new engine fits. Under a memory budget
  tight enough to need untwisted at all, those two rules compose to *almost never
  launch*. The complexity buys a case that rarely fires.
- On-demand swapping is inseparable from multi-engine support, which is the
  complexity not worth introducing first.

**The latency does not disappear with the feature.** With one engine, start cost is
paid in full on every model change, and it becomes the appliance's dominant UX
cost -- the number that decides whether "change models" reads as a setting or an
outage.

First measurement, through the supervisor on 2026-09-07 (Qwen3.8-27B EXL3 3.00bpw,
turboquant KV, one 16 GiB card): **74.2 s to healthy**, of which weight load was 2.6 s
and `torch.compile` plus the profiling/warmup run was **50.3 s**. Compilation, not
loading, is the cost -- and vLLM already breaks the phases down in its own startup log,
so `start-latency` is mostly a parsing job rather than an instrumentation one.

**And most of that cost is a development artifact, not an appliance one.** That run
inherited `VLLM_DISABLE_COMPILE_CACHE=1`, which is set on the development box because
plugin work invalidates the compile cache without changing anything the cache keys on --
a stale artifact is worse than a slow start. The shipped image has a frozen plugin set,
so it has no such problem: **the appliance should enable the compile cache.**

Measured on the same configuration, with `VLLM_DISABLE_COMPILE_CACHE` as the only
variable and every other cache left warm, interleaved cold/warm/cold/warm:

| | cold | warm |
|---|---|---|
| start to healthy | 32.1 s | **24.1 s** |
| compilation | 9.4 s | 0.4 s |
| peak activation, KV cache, resolved context | identical | identical |

A genuinely cold box is worse than the cold arm above -- the first start on this
machine took 74-81 s with compilation reported at 22-50 s, because torch's own inductor
cache (`/tmp/torchinductor_ypell`, 227 MB here) was cold too and is not the same cache.
**That is the appliance's first-boot condition**, so both numbers matter: a fresh
container pays the large one once per model, and every model change after pays the
small one.

### The profiling run is contaminated by compilation, and it sizes the KV cache

> **Much reduced in vLLM 0.34, not gone** (re-measured 2026-12-02, fork 0.34.1.dev12).
> The extensible KV cache re-sizes itself from what is free *after* graph capture and
> warmup, so the profile run's figure is no longer final. Four interleaved cold/warm
> starts (every cache fresh for cold), on one 16 GiB card:
>
> | configuration | compile state | warmup peak | KV cache | tokens |
> |---|---|---|---|---|
> | Qwen3.8-27B EXL3 3.00bpw, turboquant | off | 0.34 GiB | 4.75 GiB | 273,181 cold and warm |
> | Qwen3-8B EXL3 4.0bpw, auto KV | populating (cold) | 0.31 GiB | 10.62 GiB | 224,960 |
> | | hit (warm) | 0.19 GiB | 10.72 GiB | 226,880 |
>
> The configuration measured below **no longer compiles at all**: 0.34 turns breakable
> CUDA graphs on for Qwen3.5-family architectures, which sets compilation off, and with
> them forced off vLLM reports the model does not support `torch.compile`. So its cold and
> warm starts are identical for want of anything to contaminate. A model that does compile
> still gives a cold start less cache -- 0.85% here, against 14% in 0.28 -- and the
> difference runs one way: **a fit measured cold stays true warm**, so no warm-up protocol
> is needed before measuring, only the state recorded beside the number (`logscan`'s
> `compile_state`, now with `off`). The 0.28 account follows for the mechanism; the
> figures in it are history.

vLLM profiles peak activation in the same process that has just compiled the model, and
sizes the KV cache from what it measures. When substantial compilation lands in that
process, the profiler counts compilation workspace as model activation, and the engine
gets a smaller cache for the life of the run.

Measured on one configuration and card (Qwen3.8-27B EXL3 3.00bpw, turboquant KV):

| compile-cache state | graph compile | compile + warmup | peak activation | KV cache | `auto` context |
|---|---|---|---|---|---|
| disabled, torch caches also cold | 8.71 s | 50.27 s combined | **0.79 GiB** | 3.01 GiB | 172,032 |
| populating (collects AOT artifacts) | 13.90 s | 22.3 s + **34.04 s** warmup | **0.79 GiB** | 3.01 GiB | 172,032 |
| disabled, torch caches warm | 0.71 s | 9.40 s combined | 0.40 GiB | 3.41 GiB | 196,608 |
| hit | -- | 0.35 s + 1.69 s warmup | 0.40 GiB | 3.41 GiB | 196,608 |

The populating row shows the mechanism most clearly: AOT artifacts are collected during
the warmup run, so that run takes 34 s instead of 1.7 s and the transient it measures is
correspondingly larger.

**`disabled` is not a safe state**, which is the counterintuitive part and the reason
this is written as compilation volume rather than as a cache rule. The first and third
rows are both cache-disabled and differ only in whether *torch's* caches -- separate from
vLLM's, at `/tmp/torchinductor_ypell` here -- were warm. Same vLLM setting, 14% apart.

**So the first start of a configuration on a fresh box gets a worse cache than every
start after it**, silently, and `--max-model-len auto` resolves against the contaminated
figure. Pinning `--kv-cache-memory` from that start freezes it permanently, since pinning
also suppresses the profile run that would later have found the larger number.

`logscan` reports `compile_state` (`off` / `hit` / `populating` / `disabled` / `unknown`) plus
the compile and warmup timings, so a measurement can be labelled with the state it was
taken in. It identifies the case it can name and does not pretend to detect the rest:
nothing in vLLM's log says whether torch's own caches were warm.

The two caches are complementary rather than redundant, which is worth knowing before
reaching for either: torch's caches kernel codegen, vLLM's caches the traced and
AOT-compiled callable. A cache-disabled start with torch's caches warm compiles the graph
in 0.71 s but still spends 5.2 s in Dynamo; the cache-hit start has no Dynamo line at all.

This looks like a vLLM defect rather than an untwisted problem -- a memory profiler should
not be measuring the compiler -- and is worth reporting upstream. It is also, realistically,
**a defect upstream has little reason to prioritize**, which is the next section.

### Deliberately deferred, and the shape each should take

- **Multi-engine.** Deferred, not foreclosed. The cost of foreclosing it is one
  mistake: letting "the engine" become a global singleton. An engine record with an
  id, and a router with a table that happens to hold one row, cost nothing now.
  *(No longer deferred -- see [Engines swap](#engines-swap-because-an-idle-model-costs-memory).
  The id and the one-row table are what it lands on.)*
- **A small always-resident embedding model.** The one co-residency case with
  demonstrated use. It is *not* multi-engine and must not be built as it: it is a
  **budget line item** -- subtracted off the top before the generative model is
  sized -- never evicted, never scheduled, never arbitrated. Designing to that
  asymmetry avoids growing a scheduler.
- **Autotuning.** vllm-tuner's loop over a supervisor that already exists. For an
  audience at low utilization, fitting at all dominates throughput tuning.
- **Multi-node.** Out of scope. The `EngineRuntime` seam is what keeps it possible.

## Engines swap, because an idle model costs memory

Recorded 2026-11-30, reversing the one-engine decision above. The latency argument
was not wrong; it was weighed against the wrong things.

**The common use pattern is sequential, not concurrent.** Use model A for a while,
stop, come back later and want model B. Under one engine that switch is a manual
stop-and-start, and it is the friction people actually hit, every time. Reducing it is
worth more than the foreground start cost it pays, which the user would pay anyway
doing the switch by hand.

**Idle memory is the more important cost, and it is host RAM as much as VRAM.** The
plugin's expert cache now lets a large MoE run on a small box by holding experts in
host RAM -- 16 GiB of it is an ordinary figure. That trade is fine while the model is
in use, and a standing tax on everything else on the box while it is not. An engine
nobody is using should give that memory back without someone remembering to stop it.
So idle release is not a convenience layered on swapping; it is half the reason for it.

Both are **optional**, because there are uses where an extra minute before the first
token is a real failure rather than an annoyance -- an agent loop with a timeout, a
service behind someone else's client. Those set the policy off and get the v1
behaviour.

### Slots are fixed budgets, so fitting has a target

An engine slot declares a budget -- VRAM ceiling, GPU count, optionally which intents
may run in it -- and an intent is started in the smallest slot it fits. This is what
keeps multi-engine from growing into the scheduler the deferred list warned about:
the slot size, not the momentary free memory, is what a configuration is fitted
against. Derived configurations are therefore keyed by (intent, slot budget), which
is a stable key the fit tiers can cache under.

What a slot does *not* remove:

- **Slots overlap, so something still says which can coexist.** A two-card "primary"
  slot excludes two one-card "secondary" slots. Keep that a static exclusion table
  computed from the slot definitions, never a policy that weighs requests against
  each other -- the moment it weighs, it is a scheduler.
- **A slot budget has to say what it includes.** Each engine process pays its own CUDA
  context, and `gpu_memory_utilization` is a fraction of *total* that must fit within
  *free* -- so a second engine on a card sees the first one's footprint as missing
  free memory, not as someone else's share. Define the budget as what the engine
  process holds, context included, and derive the utilization from it.
- **Idle policy belongs to the intent as well as the box.** A box-wide
  sleep-after/unload-after is the default. An intent that leans on the expert cache
  wants to release aggressively; a 1.7B model in an auxiliary slot may never need to.
  Let the intent override.

### Slots, revisited (2026-12-04)

From the user, with the slot page in view. What changes, and what the code does now:

- **A slot is a template, not a seat.** Today a slot holds one engine at a time: placement
  counts each occupied slot once and never places a slot beside itself, so a "quarter of
  GPU 1" that should host four engines has to be defined four times. A slot becomes a shape of
  resource use -- these cards, this share of each -- and placement may instantiate it as many
  times as the cards hold. The arithmetic is already per card (`placement.coexist` sums
  budgets on each); what goes is the one-per-slot rule. Fits stay keyed by (intent, slot):
  every instance has the same budget.
- **A share of a set of like cards.** 50% of one card and 25% of each of two are different
  things -- TP=1 at 0.5 against TP=2 at 0.25 -- so a slot is its cards and a fraction of
  each, not a GiB total. Cards in one slot must be alike (within a small tolerance of total
  VRAM); the general case would reach into the engine.
- **Bound to devices, not indices.** Indices move -- a card added, a card in another slot of
  the PCIe tree, CUDA's ordering against nvidia-smi's. A slot names cards by UUID, resolved to
  today's indices at launch (CUDA_VISIBLE_DEVICES takes UUIDs); a slot naming a card that is
  not present is unusable, with the reason, until it is.
- **Two half-card engines do not fit in one card unaided.** vLLM sizes an engine as a
  fraction of the card's *total* and refuses to start unless that much is *free* when it
  starts -- after its own CUDA context exists. A second engine at 0.5 sees the first's half
  gone and its own context too, and is short. So a shared card needs headroom per engine:
  its context and the driver's reservation, which every run already reports ("Free memory on
  device (15.28/15.51 GiB) on startup"). Measured per card from runs, and taken off each
  shared slot's utilization, not left to whoever defines the slot.
- **The cards are watched.** A background sampler of each card's used and free memory, and of
  what of it is ours -- our engines' processes, where the driver says; on WSL, where WDDM does
  not list processes, our engines' budgets -- keeping each card's minimum and maximum free
  since the last reset the person asked for. On a dedicated card the system can make a slot
  safe; on a shared one it cannot, and the person choosing a share needs exactly this to
  choose one that is safe enough.
- **What overcommitting does depends on the box.** Not on WSL: out of memory, at start or
  later -- plain, and dangerous. On WSL: WDDM pages VRAM to host RAM by itself, so nothing
  fails but everything slows, possibly badly -- insidious. The page says which, and the
  plugin's log line for an engine being paged becomes a warning light on the engine page.
- The rest is mechanical: naming, renaming, editing and deleting slots.

*Built 2026-12-04*, after the user's decisions: headroom is decided at an engine's start, from
what is free then; a slot stays a share throughout -- of each card's **space**, which the person
sets per card against what the watch has seen (its total unless they say), so moving a card's
space moves its slots' budgets and stales their fits; NVML is the interface, polled always.
Each engine on a partial card is its share less the start overhead measured on that card (from
vLLM's startup line against the card's free memory just before), over the card's total **as
vLLM reads it** -- 15.52 GiB on a 5060 Ti, NVML's 15.93 less the driver's reservation, and what
vLLM multiplies its utilization by. Both are learned at the first start on a card, so that one
start is sized a little differently from the rest. Measured, two MiniCPM5-2B engines in one
quarter-card slot: 0.242 each once learned, 6.9 GiB of the card between them against the two
quarters' 7.96. The engines page shows when, under WSL, the plugin says Windows is paging an
engine's VRAM.

Each card is drawn on one scale: observed safe from the left, and from the right what something
else has always held (unusable), held most of the time (caution, to the 95th percentile of a
0.1 GiB histogram) and held at its worst (danger), each only where it is at least 0.1 GiB; the
appliance's space is a pointer above it, dragged or nudged with the arrow keys, and "use observed
safe" sets it to the safe band. No easier way into caution or danger is offered: past observed
safe is the person's own call. **Open**: whether the caution band belongs only on WSL, where
getting it wrong slows rather than fails -- the user will look at a shared non-WSL box first.

### Fits, managed (2026-12-05)

Recorded from the user: fits are expensive, so they are managed rather than redone by hand.

- **Queued.** A fit asked for while another runs waits its turn rather than being refused;
  asked for again while it waits, it is widened to the new slots, not queued twice. A
  survey is still refused while a fit runs: it is asked for to be watched. The queue is in
  memory -- a restart forgets it, and "fit all" finds the work again.
- **Fit all.** An intent never fitted wants every slot; one whose fits went stale wants
  those slots -- less the intent being fitted now and what is queued. The Models page tags
  each, and queues them all with one button. A slot added since an intent was fitted is not
  counted as missing: "never fitted" is the intent's, not the slot's.
- **Gone with their slot.** A fit for a deleted slot can never run again; it goes with the
  slot, and its configuration with it unless linked by hand. A sweep at startup removes
  those an older store left.
- **A bigger budget** is a chance to improve, not staleness: what was kept still starts --
  its share is the card's at launch -- and a refit may find more. A smaller one is stale,
  unless within the intent's **degraded band** (`degraded`, a share of the budget, 0 by
  default): then the fit still runs, and says so -- an offloaded MoE as kept, with fewer
  experts resident; anything else with `max_model_len: auto`, at the context vLLM finds
  room for.
- **Accepted short.** While a slot is being fitted, "accept the best so far" stops there and
  keeps the start that came closest -- the longest context any start held, its KV cache or
  what vLLM said it could have held, then the least slowdown -- at that context, as a
  degraded fit saying what it misses. The fit goes on to its next slot. Its shortfall is
  not staleness; a change to what it is (quant, features, cards) still is.

### The budget is a hard cap (2026-12-09)

The fork's v0.35 makes `gpu_memory_utilization` below 1.0 a hard cap on all an engine
holds -- its CUDA context, its startup, torch's reserve -- where before it bounded only how
large the KV cache was sized, and an engine could borrow past it (the plugin's
docs/memory-accounting.md, "The budget is a hard cap"). untwisted reads it as a capability
of the engines' software (`capability.hard_budget`, learned at startup and at every start):

- **A share is its share.** What a start cost a card outside its budget -- learned per card
  and taken off every share so that each engine of a shared card was the same size -- is
  inside the budget now, and taken off nothing. The quarter of a 5060 Ti gave 3.77 GiB; it
  gives 3.97.
- **A fit measured before the cap, at a utilization below 1, is stale under it**: it may
  have fitted by borrowing (a gemma-4-26B that started at 32K so fits about 8K honestly).
  That includes whole-card starts trimmed below 1 for what the desktop held. One measured
  under the cap, or at 1.0, stands.

### Engines never ask the hub (2026-12-08)

Recorded from the user, after a broken IPv6 route left the hub unreachable and vLLM hung
early in every start, saying nothing: every engine starts with `HF_HUB_OFFLINE=1`, reading
only the cache. What it would read -- the model's weights at its revision, a tokenizer or
draft model named apart (`manager.needs`) -- is downloaded before it starts, through the
same download as anyone's, the engine said to be downloading meanwhile. Templates are read
from the cache first, and adapters already were. So starts are faster, a gap in what is
fetched fails loud rather than reaching the network quietly, and *when* the cache is
freshened against the hub becomes one decision of the appliance's -- asked for, or on a
schedule, to come -- rather than every start's, even seconds apart. A configuration that
sets the variable itself, or that is launched other than as untwisted launches vLLM, is
left to its own way of having things.

### Which slot a model starts in (2026-12-05)

Recorded from the user: of a model's free slots, it had started in the smallest that held
it -- fewest cards, least VRAM -- leaving room for others. But smaller slots made for smaller
models are where a fit may also find a big one at less context: a fallback, and the common
expectation is the most capable model when it can be had. So `placement`, box-wide: **best**
(the default) ranks the free slots' fits by the model's priorities, then the longest
context, then the fastest decode -- the fitter's own tie-break would pick the smallest
context -- and **smallest** keeps the old way, for running several models at once. Either
way, what would have to stop to make room counts first.

### The default model (2026-12-05)

Recorded from the user: one model kept hot. The `default_intent` setting names an intent the
manager starts whenever a slot that holds it is free (`keep_default`, every 15 s and when the
setting changes) -- not while a fit or survey runs, nor while a card settles, which is the
gap between the router stopping one engine and starting another where it was. Its engine is
on **standby** until a request names it: a request for another model, a fit or survey, or a
start by hand takes its slot at once, as if nothing were running -- no switch grace. The
first request ends standby, and the usual rules apply; idle past its release time it goes
back on standby rather than stopping, so it stays hot without holding a slot against
anything. A start that fails is not tried again for five minutes. Deleting the model clears
the setting.

### Accounts and keys (2026-12-05)

Recorded from the user: the appliance asks who is calling. Loopback is not taken as trust --
under WSL and in containers it is forwarded more often than it looks.

- **The management API and UI** want a login: accounts with scrypt-hashed passwords
  (`auth.py`), the first made with `untwisted user add NAME`; a session is an HttpOnly,
  SameSite=Strict cookie holding a random token the store keeps only the SHA-256 of, good
  for 14 days past its last use, ended by logging out or a new password. A changing
  request on the cookie from another origin is refused; failed logins for a name from an
  address are told to wait after five in five minutes. The UI's files load without one, to
  show the login; nothing else does, the event stream included (`api/access.py`).
- **The CLI** run on the store starts a manager of its own for the command and is let in by
  a token that manager made, never written down; with `--url` it sends a *managing key*
  (`--key`, `UNTWISTED_KEY`), made for an account and acting as it.
- **The router** wants an API key -- a bearer token, or `x-api-key` as Anthropic's clients
  send it -- unless `router_requires_key` is off, which the interface flags. A key is
  `utw_` and 256 random bits, kept as its SHA-256 and its first characters, shown once when
  made or reset; it has a name, can be disabled, and may be limited to some models
  (intents, by id): a key sees only those in `/v1/models`, and any other reads as not
  existing. A model deleted leaves such a key with fewer, never with all. Keys go no
  further than the router. `/health` answers without one. A key's extras are endpoints
  beyond the OpenAI ones: `metrics`, reserved for the router's Prometheus endpoint, which
  comes with the engine-metrics work.
- **Settings** has a page: when engines run (on demand, the switch grace, idle release),
  whether the router wants keys, keys, accounts, and where evals come from. Sleeping an
  idle engine is a knob for when sleep is built.

One role for now: every account may do everything.

**A slot's budget is what vLLM sees of its cards** (2026-12-05). vLLM multiplies
`gpu_memory_utilization` by CUDA's total, not NVML's -- 15.52 GiB against 15.93 on a 5060 Ti,
the driver's own reservation between them -- and rendering budgeted a whole-card slot at
NVML's: Gemma 4 26B at 4.10bpw estimated 0.26 GiB under it, kept every expert in VRAM, and was
refused for KV twice. Rendering now sizes against `Manager.as_vllm_sees`, which a start's
report kept; and since that waits for a first start, the manager reads it at startup for any
card it does not know (`card_probe.py`: a CUDA context and `torch.cuda.mem_get_info`, 1.5 s
for both cards). The overhead an engine adds beyond that is still learned from starts --
consistent run to run on one platform, but not readable without one.

**Sliding-window layers do not grow with context** (2026-12-04, from a survey of Gemma 4 26B
that predicted 42 GiB of KV at 128K). A survey measures at 8K, where a sliding layer holds the
whole sequence -- its window, and the tokens in flight with it -- and scaling that start as if
every layer grew counted 25 of Gemma's 30 layers 16 times over. A base now knows how its model
grows (`choose.Sliding`, from `facts.sliding_shape`): what it measured a sequence at, plus the
full-attention layers' tokens past it, plus the sliding layers' only up to their reach. Both at
vLLM's page, which pads every layer to the largest and the layers to uniform groups. Each kind at its
own page: vLLM evens out page sizes with larger blocks for the smaller kind, not padding. The
reach is the window and twice the tokens a step schedules -- vLLM reserves two steps with async
scheduling, and says neither whether it has it on nor (in any capture here) the step size, so
its default for the card is taken (2048 on a 16 GB card). The estimate counts the same reach
(`facts.SLIDING_IN_FLIGHT`): the window alone let every Gemma expert stay in VRAM that then had
no room for its KV. Checked on the 5060 Ti, 4.10bpw with its experts cached: one 8K sequence
needs 1.15 GiB (vLLM's refusal and the plugin's plan agree; the estimate now says 1.16), and
the survey's 3.49 GiB at 128K was what the plugin planned when started there, with the 59% of
experts in VRAM it predicted. Without an expert cache, vLLM's
token count is sequences at the measured context times it, and a prediction at another context
says it the same way, so every comparison with context times the reserve still holds.

**Any one of its cards** (recorded 2026-12-04, from the user). A slot over several cards is
all of them by default -- one engine across them, tensor parallel. Marked `any_of`, an engine
takes any one: placement offers the slot on each card (`placement.instances`), each keeping the
slot's id, so one fit serves every card and an engine on either counts as the slot's; the next
engine goes to the card with less of the slot's on it. Rendering sizes one card. Its cards must
be the same card -- name as well as size -- since what was measured on one is run on another; a
card of it missing leaves the rest usable, and a card more or less does not stale its fits.
Without it, two like cards were two slots, each fitted on its own to the same result. Checked
on the 5060 Ti pair: half of either card, fitted once, ran MiniCPM5-2B on both at once.

### Sleep is an optimization over shutdown, not a premise

vLLM's sleep mode is the obvious way to make a switch cheaper: release the memory,
keep the process, skip the compile and profile on wake. None of the argument above
depends on it -- swapping is justified by the use pattern and the release of memory,
and a swap that is a full shutdown and start is still the feature. Sleep is worth
having if and only if three things hold, none of them yet measured:

- **It releases enough.** A sleeping process keeps its CUDA context and possibly graph
  pools. On a 16 GiB card that residue is exactly the kind of number that matters only
  here -- and it means a fit certified on an empty card does not hold beside a sleeper.
- **It releases host RAM too.** The level that parks weights in host RAM trades away
  the thing idle release exists to recover, and nobody this is aimed at has the RAM to
  spare. Whether the expert cache's host allocation is freed on sleep is the specific
  question.
- **It actually saves the start.** Warm start is 24.1 s, most of it not weight load.
  If wake does not skip what dominates, sleep is complexity bought for little.

Also unmeasured and a precondition for all three: whether sleep mode works with the
EXL3 plugin's allocations at all. See `TODO: sleep-mode`.

### Built, and what it does

Built 2026-12-01, with idle meaning *stop* until sleep has earned a place.

- **Slots name their cards and a VRAM budget per card**; which can be occupied together
  is arithmetic on the definitions -- the budgets on each card must fit the card. Nothing
  above the slot names a card, and where an engine goes is one pure function
  (`placement.py`) returning options -- free slots first, smallest first, then those that
  would displace something -- so a runtime scheduler can replace it without touching the
  rest. A store with no slots runs as one slot spanning every GPU.
- **An engine is pinned and sized by its slot**: `CUDA_VISIBLE_DEVICES` with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` (CUDA's default order is fastest-first, not
  nvidia-smi's), and the slot's share of the card's total as `gpu_memory_utilization`
  when the configuration does not set its own. A configuration asking for more than a
  slot allows does not fit it, and card counts must match exactly.
- **A request starts its intent's engine** in a free slot, or in one whose holders have
  each served nothing for `switch_idle_minutes` -- otherwise it is refused at once,
  naming who is in the way and when to retry. A request for an engine that is starting
  is held until it is ready, watching the client. A start through the API never displaces
  anything: stopping someone else's engine is not a start request's decision to make.
- **Idle engines are released** after the intent's limit or the box's (0 never), and
  never one with a request in flight.

Through `untwisted serve` on real vLLM the same day (Llama-3.2-1B and LFM3-1.7B, EXL3,
both 16 GiB cards): the first request for an intent started it on demand and was
answered in 22.7 s, the next in 0.03 s; a request for the other was refused as busy until
switching was allowed, then switched in 27.8 s; with a slot per card the two ran side by
side, each on its own bus, at its slot's 15.5 GiB; streamed chunks named the model as the
client had; and an interrupt left no vLLM process behind.
