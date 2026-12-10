# The manager is the commodity; the sizing is the product

untwisted serves models on one box and makes it easy to point a client at. That
much exists five times over. What does not exist anywhere is the thing that
decides *what the engine's command line should be* -- and on the hardware this is
aimed at, that decision is the whole difference between a model that runs and one
that does not.

This note records the initial design and the reasoning behind the calls, so the
ones made for a reason survive contact with the first refactor.

## The bugs worth fixing here are the ones that scale inversely with VRAM

0.4 GiB of misattributed activation is a rounding error on a datacenter card and 14% of
context on a 16 GiB one. The same defect, the same patch, and a completely different
case for spending a week on it.

That asymmetry is not a complaint about upstream -- it is a correct prioritization given
who upstream serves, and it will keep being correct. It is the reason this project finds
things worth fixing that are not worth fixing to anyone else, and the reason carrying a
fork is a standing cost rather than a temporary one.

Two working rules follow, and they pull in opposite directions:

- **Still check upstream first.** This stack has repeatedly paid for maintaining what
  upstream was already maintaining, and staleness has cost more than churn.
- **But do not wait on a fix whose magnitude only matters here.** When a defect's
  significance scales inversely with the reporter's VRAM budget, "reported upstream" is
  not a plan. Report it, then carry the workaround, and expect to carry it.

The corollary for measurement: the appliance has to be able to detect these itself,
because nobody else's CI will. That is most of the argument for the fit tiers being
instruments rather than estimators.

## Scope, and the boundary below it

untwisted is downstream of `vllm-exl3-plugin` and its siblings. It does not pull
stock vLLM: the engine environment is the patched fork plus the plugins, which is
why "pull an image, pass a model id" -- vLLMManager's model -- does not transfer.
The container *is* the engine environment.

The corollary is that model selection cannot be "any HuggingFace model." It has to
route quant format to backend, and know which formats the shipped plugins serve.
That routing table is appliance knowledge; nothing upstream has it.

## What the neighbours do, and the seam between them

| project | what it does | what to take |
|---|---|---|
| [Easy-vLLM](https://github.com/inboxpraveen/Easy-vLLM) | static page: parses `config.json`, estimates fit, emits a `vllm serve` line | the *framing* -- the output is a verdict ("77 concurrent at 5,120 tokens"), not a flag form |
| [vLLMManager](https://github.com/ddunford/vLLMManager) | React/Express/SQLite, one Docker container per instance | port-range allocation; config persisted so state survives a manager restart |
| [vllm-playground](https://github.com/micytao/vllm-playground) | FastAPI UI, omni/multimodal in a minimal env | the engine runtime abstracted three ways: subprocess \| container \| remote |
| [guidellm](https://github.com/vllm-project/guidellm) | load generator; TTFT/ITL distributions, sweep mode | take as a dependency. It measures and explicitly does not recommend |
| [vllm-tuner](https://github.com/kryvokhyzha/vllm-tuner) | Optuna over `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens` | the trial lifecycle, not the optimizer -- it is the supervisor's state machine |
| [llama.cpp fit-params](https://github.com/ggml-org/llama.cpp/tree/master/tools/fit-params) | proposes params, allocates, refines; prints fitted args to stdout | fitting belongs in a *library*; the CLI is a thin printer |

The seam: llama-swap answers "which process should be running," Easy-vLLM answers
"will it fit" (statically, in a browser), and **nothing joins them.** llama-swap's
config is a hand-written `cmd:` line per model -- the user still writes the
`vllm serve` invocation themselves, which is the two-hundred-flag problem Easy-vLLM
named and did not solve for anyone actually serving. untwisted computes the command
llama-swap makes you type.

`llama_params_fit()` is the closest prior art, and the difference is what makes
this hard: llama.cpp can iterate cheaply because ggml graph allocation is
computable for a given `-ngl`/`-c` without running the model. vLLM has no such
path. Its profiler runs a real forward pass, so **every candidate costs a whole
process launch** (see the leak below -- an engine start cannot be amortized by
reusing a process), and the profiler is least reliable exactly at the margin being
fitted against. That makes pre-launch shortlisting and result caching load-bearing
rather than nice.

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

## One container, engines as child processes, one endpoint

**Single container.** Separate per-engine containers are not merely out of scope,
they are wrong here: the value proposition is a shared, correct memory budget on
one box, and once each engine is its own container, each believes it owns the GPU
and nothing arbitrates. The ledger has to be built either way -- containers only
remove the ability to see into the processes. Sharing the HF cache is also free
in-container.

**Engines as supervised child processes, not in-process.** In-process couples an
engine segfault to the manager, and the manager is what has to notice and report
it. Put a thin `EngineRuntime` interface at that boundary with a subprocess
implementation only.

**This is forced, not merely preferred: vLLM leaks in-process across engine
starts**, badly enough that serving in-process is not available even if the
supervision argument went the other way. The rule that follows is short and will be
violated by the first person who tries to make the fit loop faster:

> **One engine start per process, always.** No process is reused across engine
> constructions -- not in the supervisor, not in the fit loop, not in the
> characterizer.

That forecloses the obvious optimization on `fit-shortlist`'s successor: keeping a
warm process and re-constructing the engine with new parameters to skip interpreter
start, imports and CUDA context creation. It is not available. Budget a full process
launch per candidate configuration and design the loop around that cost rather than
around removing it.

**Open question, and it is an appliance question:** does the leak have a
per-*request* component, or is it only per-engine-construction? An appliance is
supposed to run unattended for weeks. If a long-lived engine process drifts, the
supervisor needs uptime and RSS monitoring with a restart policy, and that is a v1
feature rather than a later one.

The prior is that it does not -- a per-request leak would hit ordinary vLLM operators
hard enough to have been found. That prior is good but weaker for us than for them:
**we do not run their code.** A fork plus several plugins with custom kernels and
cache dtypes is exactly where a leak survives that mainstream serving would have
flushed out. Which also cuts the other way -- if it is ours, it is both more
tractable and more our job.

**Fixing rather than routing around it is on the table**, since a fork is already
being carried for EXL3. What prices that work is `TODO: start-latency`: the leak's
cost is process launch minus engine construction, paid per engine start. If weight
load dominates, fixing buys little; if interpreter start, imports and CUDA context
dominate, it buys the fit loop and every model change. Measure before committing.

**One OpenAI-compatible endpoint, not a port per instance.** vLLMManager's
port-per-instance leaks manager state into every client config. A stable address
that survives engine restarts means openwebui and agent configs are not rewritten
on every model change, and gives somewhere to answer a coherent 503 when nothing
is loaded rather than connection-refused. It is also the seam multi-engine lands
on later, which is the second reason to have it on day one.

Two ways to get the router wrong, both of which look fine in a smoke test:

- **Buffering SSE.** Pass streamed chunks through unbuffered or every token
  arrives in a clump.
- **Swallowing client disconnects.** vLLM aborts generation when the client goes
  away. A proxy that does not propagate the disconnect leaves orphaned requests
  generating on a box with no spare GPU to burn.

Built 2026-12-01 (`vllm_untwisted/router.py`), and two things about doing it are not
visible from the outside:

- **Starlette's streaming response cannot be the relay.** Under ASGI 2.4 it notices a
  departed client only when it next writes, and the silences that matter -- a long
  prefill, a non-streamed request that sends no headers until generation ends -- write
  nothing. So the relay watches the client connection itself for the whole request, and
  closes the engine connection the moment the client goes. Each of the two failures above
  has a test that a relay without that watch fails.
- **One server, two sockets.** The router and the management API are separate addresses
  -- clients and administration should not share one, and API keys will apply to only one
  of them -- but they are one uvicorn server, with each connection handed to the app for
  the socket it arrived on. Two servers in one process both capture SIGINT and SIGTERM
  while serving, and only one of them hears a shutdown.

Engines are started bound to loopback, on the command line where no stored configuration
can override it, so the router is the only way to reach one.

## The router applies modes, and is the only gate on templates

Recorded 2026-11-30. vLLM presents each loaded LoRA as a distinct model on its OpenAI
surface, which is the right idea stopped short: a LoRA, like a base model, frequently
comes with recommendations of its own -- a chat template, a reasoning level, sampling
parameters. All of those are settable per request, and nothing coordinates them. A
client that wants "this LoRA, used as its author intended" has to know and send five
things, and will not.

A **mode** is that coordination: a named bundle of LoRA, chat template, sampling
configuration and default reasoning level, presented to clients as a model. **Every LoRA, template and sampling configuration is also usable on its own**, as an
implicit mode of its name, so the simple case -- this adapter, nothing else -- needs no
bundle written for it; an explicit mode of the same name wins, and two items of different
kinds sharing a name are reported rather than guessed between. An item that is only correct
as part of a mode -- harness-hub's adapters, each trained with the template it ships --
says `standalone: false`, and is then offered only inside the modes that complete it. The router
resolves the requested model name to an engine and a mode and rewrites the request
accordingly -- `model` to the base or LoRA name the engine knows, sampling and
reasoning fields filled in, template applied. A bare LoRA with no other
recommendations is a mode with only that field set.

Two rules settle what the rewrite means:

- **Mode values are defaults; the template is enforced.** A client that sends its own
  temperature or reasoning effort gets it. A client that sends its own chat template
  does not -- see below.
- **Modes are inputs to fitting, not only router metadata.** Serving LoRAs reserves
  memory (`max_loras`, `max_lora_rank`), so the set of modes an intent exposes changes
  the configuration it renders to.

Built 2026-12-01, all but the template. An intent names a catalogue base model and the
modes it exposes, each with the text clients send after the colon, stored in the intent.
Sampling fields apply only on endpoints that take them, and reasoning only where the client
said nothing about reasoning -- `reasoning_effort` on chat completions, which vLLM also
turns into the template's `enable_thinking`, so a client's own `enable_thinking` counts;
`reasoning.effort` on the Responses API. What a mode filled in is named in an
`x-untwisted-applied` header. An intent's engine starts with every adapter its modes use,
named by catalogue id, which is what the router sends. An adapter not in the cache is
downloaded -- its own files, not the rest of its repo -- since it must be local to serve
anyway, and is given to vLLM by local path (the only way to load one from a repo
subfolder). Its rank, which vLLM fixes at start (16 by default), is read from its
`adapter_config.json`, never stated in the catalogue; a download that fails refuses the
start with the reason before anything is spawned. `max_loras` is left alone: it is how many adapters one batch may mix, with
buffers that scale with it times the rank, so it is the configuration's to choose and
vLLM's default of one otherwise -- every adapter is still served. A configuration's own
`max_lora_rank` is raised to what the adapters need, never lowered. On real vLLM with the EXL3 plugin the same day, `qwen:pi-adapted` (Qwen3.8-27B
EXL3 3.00bpw with harness-hub's rank-32 adapter) answered without thinking under the
mode's Instruct sampling, and plain `qwen` thought, as the base model does.

### Templates are the security boundary, and the router is the only gate

To apply a named template per request, the engine has to accept templates in requests,
which vLLM deliberately gates (`--trust-request-chat-template`) because a Jinja
template from a client is code run in the server. Once the engine trusts them, **the
router is the only thing standing between a client and that trust.** So:

- The router strips any client-supplied `chat_template` before applying the mode's own,
  which comes from the catalogue's named suite and never from the request.
- The router passes inference through and nothing else (below).
- The engine's port is reachable by the router and nothing else. The single-container,
  single-endpoint shape already pointed this way; this makes it a requirement rather
  than a tidiness.

All three hold from 2026-12-01, ahead of modes, because the security properties are
cheapest to establish before anything depends on their absence.

### What a client may reach

vLLM's server is not a client API with some extras; it is an administration surface with
a client API inside it. This fork serves around eighty routes. Beside inference there is
LoRA loading by path, sleep and wake, cache resets, request abortion, weight updates,
profiling, RPC into the workers, fault-tolerance controls -- much of it switched on by
`VLLM_SERVER_DEV_MODE`, which is exactly what driving sleep mode from outside requires --
and each release adds more. So the router holds an **allowlist**: a route not named is
refused with an OpenAI-shaped 403, without the engine seeing it, and a route vLLM adds
next month is refused until someone decides otherwise.

Grouped by what reaching them means, which is the shape API-key permissions will take:

| category | routes | through the router |
|---|---|---|
| inference | `GET /v1/models`; `POST /v1/` `chat/completions`, `completions`, `responses`, `messages`, `messages/count_tokens`, `embeddings` | allowed |
| other inference | audio transcription and translation, realtime, score, rerank, pooling, classify, `v2/*`, batch | refused for now; each is a surface of its own |
| stored state | `GET /v1/responses/{id}`, `.../cancel` | refused until keys can say whose a response is |
| inspection | tokenize, detokenize, render and derender, `server_info`, `tokenizer_info`, `version`, `metrics`, `load` | refused: model, configuration and traffic detail for administrators |
| administration | LoRA load/unload, sleep/wake/pause/resume, cache resets, abort, profiling, weight updates, `collective_rpc`, elastic EP, fault tolerance | refused; the manager's to drive, over loopback |

**Request bodies are scrubbed, and re-serialized.** A field that reaches past the
request into the server -- code it would run, data it would deserialize, hosts it would
contact, memory it would commit -- is the appliance's to set, never a client's:
`chat_template`, and `chat_template`/`tokenize` inside `chat_template_kwargs` (HF's
renderer accepts a template as an argument there too); `prompt_embeds` (torch
deserialization, the route to more than one remote-code CVE); `kv_transfer_params` (it
can name other hosts); `mm_processor_kwargs` and `media_io_kwargs` (a configuration is
fitted with these set, and a client raising `max_pixels` turns a fitted engine into a
mid-session OOM). Removed fields are named in an `x-untwisted-scrubbed` response header
rather than silently. The engine is sent the router's own serialization of what it
checked, never the bytes as received, so a duplicated key or a parser disagreement
cannot carry a field past the check; a body that is not a JSON object is refused.

**Open: media URLs.** A chat request can name an image by `http(s)` URL, and vLLM fetches
it from the server -- a client can make the appliance request any address it can reach,
its own network included. vLLM's `allowed_media_domains` and the router are both places
to close it. See `TODO: media-fetch`.

Built 2026-12-01. A mode's template is read in the engine's environment (which has
`huggingface_hub` and vLLM's own files; the manager's has neither), from the hub's cache, at
a **pinned** revision: the store keeps the revision, the path and a hash -- the judgement
that this mode means this template as of this commit -- never the text, which stays the
hub's. An engine reads it at its pin when it starts, fetching that exact commit again if the
cache was pruned, and holds the text for its life; a cached file that differs from the hash
at the same commit is refused, since a commit's files never change. A template is the
repo's `chat_template.jinja` -- Hugging Face's default name -- unless the entry names a path,
which it must when it is not: the default name stays put however a repo grows, where "the
only template there" stops being true the day one is added. An engine trusts request templates
only if one of its modes has a template; the router sets the mode's on a document the
client's has already been scrubbed from, and never serves the mode without it. **Only
`/v1/chat/completions` can carry a request template in this vLLM** -- the Responses API
renders with the engine's default, and the Messages API has no field for one -- so a
templated mode on those endpoints is refused before anything starts rather than served
under the wrong template. Since a harness can usually be pointed at chat completions instead, the limit
is said up front, not only on refusal: `/v1/models` gives a templated mode an `endpoints`
field, and `untwisted intent` and `untwisted catalogue` mark it. On real vLLM the same day, one engine served `qwen:sharp`
(Velocity adapter, the Sharp template fetched by convention and pinned, `xhigh`
reasoning) and `qwen:pi` (pi-adapted, Instruct, no reasoning) side by side.

`/v1/models` gives each intent the context length a harness would read from vLLM's own:
its engine's figure while one runs (`auto` resolved, read from the engine at ready and
recorded with the run), otherwise what the configuration pins or the last start resolved
-- since a harness may well ask while nothing is up. Modes are listed with `parent` set to
their handle, as vLLM lists a LoRA under its base model. A refusal that knows when a retry
could work says so in words as well as in `Retry-After`, which few harnesses read -- and is
a **429**, not a 503, though nothing is being rate-limited: what a client needs to know is
whether to try again, and harnesses agree on that for 429 (the OpenAI SDKs and most tools on
them retry it with backoff) where 503 is fatal to enough of them to matter. 503 is kept for
refusals a retry cannot get past without someone acting. A request for an engine that is
*starting* is not refused at all; it is held until the engine is ready or has failed.

### Who may call what

API keys carry scopes: admin, or a set of intents. A scope on an intent covers its
modes. A key is a stored object like any other -- an id, a name for people, and a secret
kept only as a hash, shown once when the key is made. `/v1/models` lists what the key may use, including modes of intents whose
engine is asleep or unloaded -- availability is a property of the appliance, not of
what happens to be resident.

### Progress the API cannot carry

The OpenAI-compatible APIs have no way to say "working on it, 40%." Time to first token
can be long by human standards -- an engine start after a swap, or just prefill of a
long prompt with a busted cache -- and the universal UX for that gap is nothing at all.
The client contract is what it is, but the appliance knows more than it can say there:

- **Engine start is the longest wait, and its phases are already parsed.** `logscan`
  sees loading, compilation, profiling and warmup as they happen.
- **Prefill progress is known inside the engine and exposed nowhere.** The scheduler
  tracks computed tokens per request and processes a long prompt in chunks. Surfacing
  that is a small change to a fork that is already carried -- the kind the opening of
  this note says to make rather than wait for.

Both belong on the existing event stream as a per-request event, filtered by API key,
and behind it a status page showing a key's outstanding requests. The user has to go
and look, which is the limitation; a link in the 503 or queue response is the cheap way
to make it findable.

**Considered and rejected: progress as fake reasoning.** Emitting status as
`reasoning_content` deltas would show up live in most clients, and it pollutes what the
client stores and what some send back on the next turn. It fakes a channel the model
owns.

## The API is the only surface

Manager and frontend talk over one contract, and the CLI is a client of it rather than
a parallel implementation. The discipline that makes that hold is worth stating as a
rule, because it is cheap from the start and near-impossible to retrofit:

> **The manager has no internal path that bypasses its own API.** Every action the UI
> can take is an action the API exposes, taken the same way.

Without it the UI quietly grows privileged access, the CLI can never catch up, and
maintaining both surfaces becomes the tax it was supposed to avoid.

### Two transports, split by traffic shape

- **State changes and queries** -- list configurations, create one, start or stop an
  engine, fetch a fit result -- over plain HTTP. Curl-able, scriptable, testable with
  no client library, and a CLI over it is nearly free.
- **Events** -- engine state, log lines, fit-loop and depth-probe progress, telemetry
  -- over a single multiplexed SSE stream with typed events.

SSE rather than WebSockets because nothing in the management surface is actually
bidirectional: every event is server-to-client and every command is fine as a POST. SSE
rides the same HTTP stack, reconnects on its own, and is consumable with `curl`, which
matters given the CLI is a first-class client here. WebSockets is the more flexible
tool and stays the escape hatch for the case that would earn it -- an interactive
console into a running engine is the plausible one.

Two constraints that are easy to miss:

- **One stream, not one per subject.** Browsers cap concurrent connections per origin
  on HTTP/1.1, and a UI watching four things would spend the budget on plumbing.
- **The stream is also what keeps request rate low.** POST has real overhead past some
  rate of independent commands. The way that rate stays low is that clients never poll
  for state -- so polling appearing anywhere is a signal that something belongs on the
  stream instead.

### What a container-shaped CLI would need, and what that says about now

The CLI has come out looking like `docker`, which makes the missing verbs obvious:
detached start, `ps`, `logs`, `stop`. Most are thin -- `ps` and `stop` are one request
each -- and they only mean anything against a manager that outlives the client. Two of
them point at design decisions worth settling before something is built on the wrong one.

**An id has to reach the boundary or it is not really there.** `EngineRecord` carried an
`id` from the first commit specifically so multi-engine would not be foreclosed, and it
was exposed in no response and no event. A frontend written against that API would have
keyed on nothing, and adding the key later is the breaking change the id existed to
avoid. Responses and events carry it now. The URL space is still singular
(`/api/engine`), and that is fine: adding `/api/engines` alongside it later is additive.
What is *not* additive is a client that never learned engines have identity.

**Log history is not the live stream with a buffer bolted on.** Following works today;
attaching to something already running does not, because the bus has no replay and the
supervisor's ring is 400 lines and unexposed. The obvious fix has a race in it: fetch the
buffer and then subscribe and the lines in between are lost; subscribe and then fetch and
they arrive twice. Neither is visible in testing and both are wrong. The shape that works
is a **sequence number per line**, so history and follow come from one ordered source and
a client can say where it got to -- which is also what makes SSE's own reconnect
(`Last-Event-ID`) exact rather than approximate.

The ring should not become the archive, either. 400 lines does not cover one startup of a
loaded engine, and the answer to that is not a bigger ring, which just moves the outage.
**Engine output belongs on disk, one file per run**, keyed by the run id the store
already records. That makes `logs` work for a run that failed last week, which is what
the `log_tail` currently stapled to a failure record is a poor substitute for, and it
leaves the in-memory ring doing the one job it is good at.

**Detaching is the first thing the embedded server cannot do.** With no `--url` the
manager is part of the command and its shutdown stops the engine, so `--detach` is
refused there rather than silently producing an engine that dies on exit. Worth noting
precisely: running the API in-process is still one code path, but it is not the same
capability set, and anything that outlives a command belongs to a manager that does too.

### The CLI is a generic client, not a mirrored command surface

Parity is the trap: mirroring every UI feature into a command means maintaining two
surfaces forever. Instead, one verb that speaks the API generically -- the shape
`gh api` has -- plus a little sugar for what gets done constantly: run a named
configuration, import and export the store. A new feature then costs no CLI work by
default, and a shortcut is added only once a workflow proves hot.

This is consistent with the day-one import/export requirement above rather than in
tension with it: that is a data path and a hot workflow, not a mirror of the UI.

### The API's first consumer is the CLI, and that is lucky

The frontend will not exist for a while, so the contract gets exercised by the client
that is cheapest to write, and the UI arrives against an API that has already been used
in anger. It is also why the endpoint schema should not be designed up front: pick the
transports now, because those are expensive to change, and let the endpoints accrete.

### What "frontend foundation" means beyond the framework

The built bundle is served by the same uvicorn process -- one port, one process, no
separate node server in the container -- and the dev loop is HMR against a running
manager. Neither is a large decision, but both are the difference between UI work being
pleasant and being miserable, and the first one shapes the container.

*Built 2026-12-02* (`frontend/`; `api/app.py`, `ui_routes`): React + TypeScript + Vite,
built into the package (`vllm_untwisted/ui/`, ignored by git, declared a wheel artifact) and
served by the manager: files as they are, hashed assets cached for good, `index.html` for
the UI's own routes -- registered last, and never for `/api` or `/v1`, which stay JSON 404s
(the latter naming the router's port, for a client that has the wrong one). Unbuilt, `/`
says how to build it. The UI's types are generated from the manager's OpenAPI schema
(`scripts/openapi.py`, `npm run api`), so it is held to the CLI's contract -- which at once
found two places the contract said less than it did (an engine's id optional, its trial
flag missing). Views fetch once and keep up from one shared event-stream connection that
reconnects with backoff. `npm run dev` is Vite with hot reload, `/api` and the stream passed
through to a running manager; `npm test` renders views under jsdom with fetch and the
stream stubbed. First views: engines, live; intents with their bounds, and each fit's
grid, staleness and compromises. Node.js is a build-time dependency only.

**The image** (`docker/`, 2026-12-02) puts the manager, router and UI on the plugin's serve
image, the manager in its own venv beside the engine's. Run with podman, it showed a cost no
development run could: **every cache an engine fills has to be on the cache volume, and
three are not by default** -- Triton's (`~/.triton`), torch inductor's
(`/tmp/torchinductor_*`), and the CUDA driver's JIT cache (`~/.nv/ComputeCache`), which turns
kernels shipped only as PTX into this card's code at load. Without the last, FlashInfer's
autotuning and the FULL CUDA graph capture took a minute on every container start of a 1B
model, where the host -- whose driver cache had filled its 1 GiB default over months --
took a second. Moved: 143 s cold, 17 s warm. The plugin's own serve image has the same gap.
And setting those locations meant saying which of an environment's variables it intends
engines to have, since untwisted drops ambient tuning variables (`engine/runtime.py`) --
which had also been dropping the plugin image's `VLLM_WSL2_ENABLE_PIN_MEMORY`.
`UNTWISTED_ENGINE_ENV` names them: declared, not ambient.

But pinning under WSL2 is not a setting anyone chooses: without `VLLM_WSL2_ENABLE_PIN_MEMORY=1`
vLLM pins no host RAM there, and every configuration that offloads fails under untwisted
while working from the same shell by hand -- the image declared it, a manager run from a
shell did not (found by the user, 2026-12-04). So untwisted sets what the platform needs
itself (`runtime.WSL_ENV`, under WSL only), and the command kept with each start, to run it
by hand, now leads with the environment it was given -- its cards included -- rather than
leaving that to comments in the file vLLM ignores.

## The container is not the boundary, and in development it is not there at all

The manager will not be containerized during development -- doing so for every edit is
burdensome enough that it would simply not happen. So in development the manager shares a
filesystem, and potentially other host resources, with everything else on the box, and in
deployment it does not.

**Anything that works because the manager can see the host filesystem is a development
accident.** The first instance was the shell importer's checkpoint resolution, which
tested `is_dir()` against a path only the caller can see; it worked perfectly and would
have failed in the image. There will be more, because nothing in a development run
exercises the constraint.

This is the same shape as the compile-cache result earlier in this note: development
conditions differ from deployment conditions, the difference changes behaviour, and
nothing announces it. The mitigation is the same too -- **make the constraint active in
development rather than relying on the container to impose it**. The manager declares the
roots it may touch (checkpoints, store, caches) and refuses anything outside them
identically in both environments, so a development run fails the way the image would
instead of succeeding by accident. The container then becomes defence in depth rather
than the only defence. See `TODO: resource-boundary`.

## A model reference is an identifier, not a path

A stored configuration cannot name a checkpoint by host path. In deployment that path is
inside a container: naming it exposes internal layout that would have to be made
discoverable, and that would then be a compatibility surface which changes when the image
does. The importer's current path-resolution is a development affordance, not a design.

Supporting checkpoints outside the HuggingFace cache *properly* is a real feature and not
a tweak: it needs an adjacent cache, an indexing, enumeration and management scheme of our
own, presentation alongside the HF cache, and import of checkpoints through the API. That
is worth doing when something requires it.

**Nothing does yet, because of an escape hatch.** The reason local checkpoint variants
exist here at all is the EXL3 plugin's block-quantized embeddings -- `tools/quantize_embedding.py`
writes `bq_*` tensors into a copy of the checkpoint, which is what the `-bq` suffixes in
`~/ckpt` are. The plugin can also do that quantization at load time, which means the same
configuration can be served from the stock checkpoint in the HF cache, and the model
reference becomes a repo id and revision.

Two consequences worth holding together:

- **It moves cost onto the number that matters most.** Load-time quantization costs "a big
  handful of seconds", and the appliance's dominant UX cost is exactly this: a warm start
  of the measured configuration is 24.1 s. Several seconds is a 20-40% regression on the
  most-felt number in the product, paid on every model change. So **caching the quantized
  embeddings for later launches is not an optimization of a side feature** -- it is what
  makes the escape hatch compatible with the latency budget, and it should be sequenced
  with that in mind.
- **It makes tier 0 work as designed.** `tp_preflight --remote` and `checkpoint_survey`
  answer their questions from repository metadata before a download; a local path is
  precisely the case they cannot help with. Identifiers make the cheapest fit tier
  applicable to every stored configuration rather than only to the ones not yet fetched.

## Three layers: catalogue, intent, configuration

Recorded 2026-11-30. Until now "configuration" was the only noun, and it meant a
rendered invocation. Modes, swapping and slot budgets need two more, and the word
stays where it was: **a configuration is a rendered invocation**, because that is the
thing that will always be needed and is what the store, the supervisor and every run
record already mean by it.

| layer | what it holds | who writes it |
|---|---|---|
| **catalogue** | what is known about a base model: parsers, quants and where they live, draft models and their recommended settings, chat templates, LoRAs, sampling configurations, modes | shipped pre-populated; extended by advanced users |
| **intent** | what someone wants: a base model and quant, which modes to expose, options (tools, reasoning, vision), what may be offloaded and how much host RAM it may take, minimum context and concurrency, idle policy | the user, or a configurator walking them through it |
| **configuration** | a `vllm serve` invocation and its environment, fitted to one slot budget, with its runs | hand-written, or rendered from an intent by the fit tiers |

The pre-defined part of the catalogue comes from a source shipped with the manager and
partly maintained by hand, so its format is YAML with references by name -- what a
person editing it can keep straight -- and opaque ids are assigned when it is loaded,
the same split as a hand-written example against the stored form below. A seed with
real data is at `vllm_untwisted/catalogue/models.yaml`.

An intent renders to one configuration per slot budget it can fit; the existing
provenance fields say which intent and which tier produced it. The configurator is the
piece that takes requirements, the box and the catalogue and produces an intent -- it
is guidance over the top layer, as fitting is over the bottom one.

**An intent states concurrency as well as context.** `max_model_len: auto` with more
than one sequence is overcommitted by construction (see the generator traps below), and
the plugin's own example configurations have that shape. An intent that says only
"256K context" leaves the renderer to choose concurrency silently.

### What the catalogue is for, and what it must not hold

Recorded 2026-12-01. The catalogue serves three purposes, all of them judgement or
published information no machine can parse:

- **curation** -- the hub holds far more than is worth running, and choosing is the work;
- **grouping** -- this repo's revisions fall into three quant families by these patterns;
  this adapter, sampling configuration and template go together;
- **collection** of what is published but not machine-readable -- the sampling parameters
  on a model card, the parser a recipe names.

**Anything that can be looked up mechanically is not in it.** Holding it would make the
catalogue a second source for something stored authoritatively elsewhere, and a second
source drifts. It is fetched when it is needed, by whatever needs it, and what is kept of
it is a cache -- most of it in the hub's own, since what is fetched lands there anyway. So:
an adapter's rank is read from its `adapter_config.json` by the render that loads it; a
template is the repo's default `chat_template.jinja` unless the entry says otherwise; the
revisions of a quant repo would be listed by whatever offers them to someone choosing;
`config.json` and the tensor manifest are read where fitting needs them. A template's *pin*
is kept, because "this mode means this commit" is a judgement; its text is not.

**Redundancy is mechanical too.** A sampling configuration recorded from a model card may
just restate the model's defaults, and offered on its own it would be a mode that differs
from no mode. Whether it does is answered authoritatively by the model's
`generation_config.json`, so the system should prune such modes from what it offers, rather
than the catalogue hiding them by hand (`standalone: false` is for items that are wrong
alone, not for ones that are merely redundant). See `TODO: redundant-modes`.

### Recipes are a rendering, which raises where they live

The plugin's recipes look like catalogue entries and are not. Each is one or two
configurations with explanatory text and a benchmark table -- that is, a pre-defined
intent rendered onto a page, plus measurements from another part of the system, all
currently gathered and formatted by hand. The catalogue is upstream of them.

That reverses the obvious answer to where they belong. The appliance always uses the
plugin and the plugin is not always used with the appliance, which argues for the
plugin. But if recipes are generated, the plugin has to carry the catalogue and an
intent renderer, which is appliance business by any measure. **Open**; see
`TODO: recipe-render`.

How every one of these objects is identified and referred to is the next section.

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

## Identity: ids for the machine, names for people, handles for clients

Recorded 2026-12-01, before anything beyond configurations and runs is stored, because
a reference scheme is the one thing in a store that cannot be changed cheaply later.
Three kinds of identifier, each with one job, and the failures to avoid are all cases
of one doing another's.

### Ids are opaque, permanent, and what every reference holds

Every stored object has an id: configurations, runs, catalogue entries of every kind,
intents, slots, API keys. It is minted once, never reused, never shown as the primary
way to refer to anything, and it is what every cross-reference holds. Nothing about it
means anything -- the store's existing rule, extended everywhere.

**Ids carry a kind prefix**: `cfg_`, `run_`, `int_`, `cat_`, `slot_`, `key_`, then the
random part. Three reasons, all cheap: an id in a log line or an error says what it
is; a reference that points at the wrong kind of thing is detectable without a lookup;
and no human-chosen name can be mistaken for one, which today's id-then-name lookup
otherwise has to win by ordering. Free to adopt now, because no store exists to
migrate.

That last reason holds only if no name has an id's shape, so **a name or handle that is
exactly id-shaped -- lowercase letters, `_`, twelve hex digits -- is refused.** The shape
rather than a reserved separator character: names are free text, and taking a character
away from every name to protect a shape nobody types is the worse trade. The rule is
generic over the prefix, so a new kind of object needs no change to it.

**An engine's id is its run's id.** Every engine start is a run, and the store already
keys runs; a separate engine id (today `EngineRecord.id`) is a second name for the same
event, and the per-run log files `engine-logs` calls for want that key anyway.

### Names are for people, unique within a scope, and free to change

Every object also has a name: unique within its scope, changeable at will, never held
by a reference. Renaming is therefore always safe, which is what lets names be
descriptive -- "Qwen3.8-27B in 16GiB for coding" is a good intent name precisely
because nothing depends on it.

| object | name unique within |
|---|---|
| configuration, intent, slot, API key | the store |
| catalogue base model | the store; it is the repository id (`Qwen/Qwen3.8-27B`) |
| quant, LoRA, chat template, sampling configuration, mode | its base model and its kind |

**A document a person writes refers by name; a document the machine writes carries
ids.** The shipped catalogue, a recipe pasted in, a hand-written intent: names,
resolved to ids at import, failing loudly on anything that does not resolve. An export
meant to be restored: ids as well as names, so a round trip keeps every reference. The
names-only form is never the stored form.

### Shipped catalogue entries keep their id across upgrades

The pre-defined catalogue is reloaded whenever the image changes, and user intents
point into it by id, so a reload must find each entry's existing id rather than mint a
new one. The loader matches on the entry's natural key -- base model, kind, name -- and
updates in place. Two rare cases the shipped YAML handles explicitly:

- **A rename** lists the entry's earlier names in `renamed_from:` -- a list, since an
  entry can be renamed more than once and a store may be several upgrades behind -- so
  the loader moves the existing row instead of withdrawing one entry and adding another.
- **A removal** withdraws the entry rather than deleting it. An intent pointing at it
  keeps working and is flagged; a withdrawn entry cannot be newly chosen.

**Shipped entries are read-only.** Changing one means copying it into a user entry,
which records what it was copied from. That is what makes an upgrade a replacement and
never a merge: nothing a user did lives in a row an upgrade rewrites.

### Client handles are the contract, and live in the intent

The model name a client sends is the exception to all of the above: a name that other
people's configurations hold, so renaming it breaks them. So it is not the intent's
name and not the catalogue mode's name -- it is a separate **handle**, owned by the
intent, and nothing else in the system is client-visible.

- An intent has a **handle**, which the user supplies when creating it -- not derived
  from the name, because the person who will type it into clients is the one who knows
  what will be recognizable there. It is independent of the intent's name: renaming the
  intent, or editing what it does, never touches it. Characters `[A-Za-z0-9._-]`, at
  most 64, unique across the appliance with case ignored (matching is exact; two
  handles differing only in case are refused as a trap for people). An intent imported
  from elsewhere arrives with its handles and may be given others; a collision on import
  is refused and asks for one.
- Each mode an intent exposes is served as **`handle:mode`** -- the `name:tag` shape
  clients already know from ollama, read as "this model, this variant." The bare
  handle is the intent with no mode. The mode part is stored *in the intent* when the
  mode is enabled, rather than read from the catalogue each time, so a catalogue rename
  never changes what a client sends. Mode parts are unique within their intent, which
  is the namespacing rule: two intents can both offer `pi-adapted` because their
  handles differ.
- **A handle can be changed at any time**, because an intent can change in ways that
  change what it is, and a handle that no longer describes it is worse than a broken
  client. What happens to the old handle is chosen at the change:
  - **retired** (the default): it stops resolving, and a request naming it is refused
    with `model_not_found` and a message naming its replacement -- visible, and it tells
    whoever reads the error exactly what to change. The replacement is named only to a
    key that may use it.
  - **kept as an alias**: it resolves as before, for when clients cannot all be updated
    at once. Not listed in `/v1/models`, removable later.

  Retiring is the default because a working alias is invisible -- an old handle that was
  wrong, or has become so, keeps being used without anyone being told -- and a refusal
  that names the fix costs one edit. Either way the old handle is free to be reused,
  which replaces the retirement or alias.
- The router resolves the `model` field against handles and aliases only -- never ids,
  never names -- and answers an unknown one with OpenAI's `model_not_found`.

### Everything named can also be described

Every object with a name also has an optional **description**: free text, as long as it
needs to be, for what the thing is, why it exists, or what to watch for. A name has to
be short enough to scan in a list; the reason behind it usually is not. Configurations'
existing `note` is this field and takes the common name, and the catalogue's `descr`
becomes `description` too. An intent's and a mode's descriptions are what a client
listing models would most want, and can ride on `/v1/models` as an extra field, which
OpenAI clients ignore and a UI may show.

### Where a thing came from is recorded, because importing again has to decide

A name collision on import is ambiguous. It may be a genuine clash between two
different things, or it may be someone importing a newer version of something they
imported before and wanting it updated in place. The importer's policy can wait; what it
will need cannot, because it has to have been recorded at the first import.

Every stored object records its **origin** -- `authored`, `imported`, `shipped`, or
`derived` -- and an imported one also records:

- **its source**: what it came from -- a file, another appliance's export, a URL;
- **the source's own id for it**, when the source had one, which an export always does;
- **a hash of its content as imported.**

Those three separate the cases a flag alone cannot. The same source id means a newer
version of the same thing, not a clash. Content still matching its import hash means
nobody has edited it here, so replacing it loses nothing; content that has drifted means
local edits a re-import would overwrite, which is a question for the user. The same name
from a different source, or with no source id, is a genuine collision. Configurations
already carry `origin`, set by both importers since 2026-12-01 (it had defaulted to
`authored` for everything) and preserved through export and restore; the source, source
id and hash arrive with the intent and catalogue tables.

**Internal names never reach a client, in either direction.** The router rewrites the
request's `model` to whatever the engine knows -- a served-model name or LoRA name that
untwisted chooses, and should choose from ids, so it can never collide -- and rewrites
the `model` field of every response back to the handle the client sent, streamed chunks
included. Without the second half, a client that echoes or logs the response's model
sees an internal name, and sooner or later sends it back.

As built: an intent's engine is started with `served_model_name` set to its engine id,
and every `model` naming that id, at any depth (the Responses and Messages APIs nest
theirs), is put back to exactly what the client sent -- so an alias is answered as the
alias. An SSE stream is re-framed one event at a time, compactly as vLLM writes it, so it
is still a stream; a JSON body is rewritten whole, since it arrives whole.

### What each reference holds

| from | holds |
|---|---|
| run | configuration id |
| derived configuration | intent id, slot id, the configuration it was derived from |
| intent | base model id, quant id, the mode ids it exposes (each with its handle part) |
| mode | LoRA, chat template and sampling configuration ids, all within its base model |
| slot | the intent ids it is restricted to, if any |
| API key | the intent ids it may use, or admin; a scope on an intent covers its modes |

## Configurations are named and stored, however they were arrived at

Two needs converge here, and they are the same store. **Today:** name and keep a
configuration -- a `vllm serve` invocation plus its environment -- so one model can be
run in several shapes and a test matrix can be selected by name rather than by editing
a file. **Later:** somewhere the fit tiers deposit their answers, because tier 2 and 3
results cost engine starts and load runs and must not be re-derived while the ground
under them is unchanged. Entries differ only in provenance, so a derived config and a
hand-written one are the same object.

### The shell scripts already specify the format

`~/ckpt/run-*.sh` is the mechanism today: one live invocation per file, three or four
commented-out alternates. The names are already there -- `# 3.00bpw w/turboquant, long
context`, `# 4.00bpw, real tight`, `# draft model, no turboquant` -- trapped in
comments where nothing can select them. Read as a spec, the pile says:

- **Args are not a key/value map.** `--cudagraph-capture-sizes 1 2 4` and
  `--kv-cache-dtype-skip-layers sliding_window boundary:0` take several values.
- **Some values are JSON with embedded quotes** (`--kv-transfer-config`,
  `--speculative-config`). Storing the invocation as one string and re-splitting it
  later mangles exactly these.
- **Flag syntax is inconsistent within a single file** -- `--kv-cache-memory=1323302912`
  next to `--gpu-memory-utilization 0.97`. Editing a stored line by text surgery is
  therefore not a way to change a field, and the fit layer's whole job is changing
  those fields.
- **Environment is per-invocation and matters** -- `PYTORCH_CUDA_ALLOC_CONF=...`
  before the torch import, `EXL3_RECONSTRUCT_THRESHOLD=0` -- so it is part of a
  configuration, not ambient. A structured `env` map also removes a failure mode the
  scripts have: in `sh`, a bare `VAR=value` on its own line sets a shell variable and
  does *not* export it, so a knob can silently stop reaching the engine when a script is
  reformatted. That exact slip was live in `run-qwen3.8-27b.sh`, and it is invisible
  precisely because `expandable_segments` is a fragmentation knob -- it bites only after
  days of uptime, which is how it was found in the first place (a multi-day SWE-bench run
  that OOMed with elevated unavailable memory). (The `unset` in one script is a dev-environment artifact,
  not a requirement: the image controls the base set exactly, and most such variables
  take `=0` anyway.)

So: **present the literal command line, store it structured.** The presentation is a
real requirement, not a convenience -- a config you can paste into a shell is what
makes this a credible replacement for the scripts, and what stops untwisted from being a
place configurations get trapped the way the comments trap them now. Storage is args
as a list and environment as a map, because the fit layer must rewrite one flag without
parsing shell.

**Superseded 2026-11-30: store the yaml config, not the argv list.** vLLM's `--config`
yaml has since become the form configurations are actually used and shared in,
including the plugin's recipes. A yaml map answers every point above better than a list
does -- multi-valued flags are lists, structured values need no embedded quoting, and
there is one syntax -- and it is the pasteable presentation in its current form. The
argument against a key/value map was an argument against flattening the scripts, not
against a map whose values may be structured. It is also simply closer to the thing
being configured: the yaml mirrors vLLM's own configuration, where the command line is a
translation of it. Environment still needs its own map.

Done 2026-12-01, with one consequence worth keeping: **the engine is handed the map as a
file (`--config`), never flags rendered from it.** vLLM's loader turns `false` into
`--no-<key>` only when its parser defines that option, which nothing outside the parser
can know, so a second translation here would be subtly wrong exactly where it is hardest
to see. Checked the same day against vLLM's own parser: all 29 invocations in
`~/ckpt/run-*.sh`, converted and rendered, parse identically to their original flags, and
all 20 recipe blocks re-rendered parse identically to the originals. That check also found
an importer bug the argv form had hidden -- a flag switched off mid-line with `#`, which sh
ignores and the importer had kept live.

### An entry that has never launched is a draft, not a configuration

The pile rots because a commented-out block carries no evidence: nothing says whether
it ever worked, on what, or when. That distinction is most of the cure and is nearly
free. Every entry carries provenance -- hand-written or derived by which tier, when,
against which box fingerprint and which fork and plugin versions -- and its last known
outcome. Which is also what makes "unless something substantive changes underneath"
mechanical rather than remembered: an entry knows what it depended on, so it can be
marked stale instead of silently launching a configuration sized for different
hardware.

That failure is the quiet kind. A stale config still starts; it just serves a budget
computed for a box you no longer have.

### Linting is the cheapest version of the knowledge layer

Before any fit tier exists, several documented traps are checkable statically against a
stored entry -- no GPU, no engine start, no download:

- `--max-model-len auto` together with `--max-num-seqs > 1`, which is overcommitted by
  construction. One of the commented alternates in `run-qwen3.8-27b.sh` is already this
  shape.
- `--gpu-memory-utilization` above the box's free/total ratio.
- A `--kv-cache-memory` pin taken from vLLM's own suggestion, which is biased low.

This is worth building early precisely because it is the guidance layer in its
cheapest form, and it proves the store is holding enough structure to reason about.

### A database, with an exported view

Configuration has to be **accessible** -- readable and editable by a human and by
external tools. That is a property of an interface, though, not of the storage: in a
container the files are not conveniently reachable anyway, and hand-editing them under
a running manager creates a reconcile problem where either the file or the process has
to lose. So accessibility is served by import/export and by generated reports, and the
storage question is decided separately, on volume and complexity.

On that question: **start on SQLite.** Not because the initial data warrants it -- it
does not -- but because it likely will, and the migration cost is asymmetric. Starting
there is nearly free; moving later is not. Three things sharpen it:

- **Schema churn is answerable without giving up flexibility.** Store entries as JSON
  documents with a handful of indexed columns for what is actually queried. Migrations
  then bite only when a field is promoted to a column, which keeps legacy structure
  scoped to the code that generates reports rather than spread through the store.
- **Volume is asymmetric between the two halves.** Named configurations stay small and
  few. The *evidence* attached to them does not: fit trials, certification runs,
  transient slopes per call site per depth, start-latency phase breakdowns, each
  multiplied by model, box and version. Configurations and their evidence are one
  object conceptually and two tables practically.
- **Atomic writes matter more here than diffability.** The supervisor writes runtime
  state while other things read it, and an appliance is meant to run unattended. A
  crash partway through rewriting a text file corrupts it; the database case is free.

**The requirement this creates:** import and export from the CLI on day one. The
immediate need is replacing a pile of shell scripts, and that predates any frontend --
without a text round-trip the store is unusable before the UI exists. Export doubles as
the report surface, and as the thing an owner can back up and commit.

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

## Bounds and priorities: intents that cannot ask the impossible

Recorded 2026-12-02, as the plan after the fit tiers; not built.

Requirements as targets invite the intent that says nothing -- all the context, no slowdown,
every sequence at once -- and a fit that can only report it impossible. Helping a user from
there to something a slot can do means knowing what it can do, which for an expert-cached
MoE is the measuring and modelling the fit already does; a guidance layer reproducing that
would be a second copy of the hardest part. So the intent changes shape instead: **floors
and ceilings that must hold, and an order of priorities for everything above them**, and
the fit finds the best the slot can do within the bounds. "No less than 64K of KV, no more
than 50% slower than resident, prefer performance, then KV precision, then more context" is
much harder to make impossible, and much easier for a guider to help someone reach.

```yaml
requirements:
  quant: EXL3-yeasah@4.00bpw          # or a scored list -- below
  at_least: {context: 65536, sequences: 4, kv_reserve: 2, loras: 1}
  at_most:  {slowdown: 0.50}
  exclude:  {kv_cache_dtype: [nvfp4]}
  prefer:   [performance, kv_precision, context]
```

**Priorities are lexicographic with tolerances.** Without tolerance the first priority
decides everything -- performance first would take the smallest KV for a 1% gain -- so each
dimension has a band within which candidates count as tied and the next priority decides:
performance ~3% (about the run-to-run noise measured), KV precision exact (its steps are
discrete), context ~10%. Fixed, not per intent. The behaviour this gives falls out without
special cases: a dense model's decode barely depends on context, so with performance first
the context still grows to what the cache holds; an expert-cached MoE pays for context in
residency, so it stays near its floor unless it is preferred.

**The dimensions**, to start: performance (estimated slowdown against resident,
`decode_cost.py`), KV precision (the dtype order), context. Bounds only, with static mappings
where one follows from another: three concurrencies, which a user may care about separately
-- sequences at once (`max_num_seqs`; throughput mode past four), KV in total (`kv_reserve`,
as now), adapters in a batch (`max_loras`, which moves it from the configuration's knob to
the intent's, and LoRA staleness from rank to rank x `max_loras`, what vLLM allocates).

**Exclusions** filter candidates before anything is searched: a KV dtype, a quant, an
offload family. An advanced option, but a system that cannot be told "not nvfp4" is being
too clever.

**Quant as a dimension, scored from outside.** What decides between quants is quality on
something the user cares about -- KLD on an agentic mix, fact recall -- which the fitter can
never measure. So the intent supplies it: a list of acceptable quants, each with its score
on an axis, and "quality" placed in the priority order with a tolerance in that axis's own
units; failing published scores, bpw. (A piece beside the catalogue that runs the pipeline's
eval suite and publishes the same data as the model cards is in proposal, and would be where
scores come from.) It does not blow up the measuring: performance across quants of a family
is taken to follow from the size of their weights, which the facts already read from
headers -- a survey of a dozen quants is kilobytes. One representative is started and
measured; the others are predicted from it, scaling the expert bytes, the resident weights
and the slots they leave; the winner is started to confirm, as KV dtypes are now. T0 does
not separate fixed overhead from bandwidth, so predicting another quant's resident time
takes one more assumption: that only the byte terms move, and the confirming start corrects
the rest.

**The search** gains axes -- quant, KV dtype, context -- and stays affordable because one
measured decode predicts the grid: from its T0 and hit rate, each point's placement and
slowdown are arithmetic. Predict everything, take the best under the priorities, start it to
confirm; if the measurement lands outside the band, take the next. The prediction also
yields each slot's trade curve -- context against slowdown, per dtype and quant -- nearly
free, which a "survey" fit with loose bounds could return after a start or two: what a guider
shows a user as the practical zone, rather than computing it again.

**Two kinds of change to an intent.** A bound, a restriction that excludes what was kept,
or the slot: the fit no longer holds -- stale. A preference, or a quant added to the list:
it still holds, but a refit might do better -- *improvable*, reported rather than blocking,
and a natural prompt for a guider to offer one.

**When nothing meets the bounds**, the report is for the guider: for each bound, by how much
the best candidate misses it, and the cheapest single compromise -- "64K of context would
need 48K; or 50% slower would need 62%; or allowing nvfp4" -- which the predictions make
nearly free, and which is the list of options a user is offered.

*Step 1 built 2026-12-02* (`requirements.py`, `fit.assess`). Requirements are stored and
stated in this shape -- `at_least` (context, sequences, KV reserve), `at_most` (slowdown),
`exclude` (KV dtypes, so far), `prefer`, with features and offload beside them -- while the
fields keep the names the renderer reads; a document in the flat shape of before reads as
the same bounds, and the API refuses that shape rather than dropping its fields to
defaults. Render never offers an excluded value. `prefer` is stored and checked, defaulting
to `[kv_precision]` -- what fitting did before -- and acted on from step 2. A fit now records
what its configuration provides -- context, sequences, KV dtype, allowance, the KV measured
and the slowdown estimated -- and is judged against that: stale when a bound now asks more
than it provides, when what it kept is excluded, or when the quant or features that shape
the configuration change; improvable when a bound loosened, an exclusion lifted or the
priorities changed. A fit from before it recorded what it kept is judged as strictly as
before.

*Step 2 built 2026-12-02* (`choose.py`; `fit_slot`; `untwisted fit --survey`). A fit finds a
base as before -- the first candidate that holds at the context floor -- then predicts every
point from it: each allowed KV dtype, and with context preferred, each context in ~25% steps
up to the model's own limit. Without an expert cache the base's KV token count is the slot's
capacity, scaled by dtype size; with one, a point's KV against the base's is VRAM moved to or
from slots, so its placement and slowdown follow. The priorities choose with their bands
(performance within 3% a token, KV precision exact with the 4-bit caches as peers, context
within 10%); that point is started to confirm it, its measurement replaces the prediction,
and if the ranking moved, the new best is confirmed too, up to two starts. What is kept is the
best of the points measured, never one only predicted -- so a dtype whose kernels are slower
than the base's resident time implies is measured so and not kept. The slowdown ceiling is now
a bound: nothing past it is kept, however close. A dtype that failed at the floor is off the
grid. A survey stops after the predictions and keeps nothing: the points are what it is for.

Real vLLM, Qwen3.6-35B-A3B 4.00bpw on one card, at least 128K, at most 15% slower, prefer KV
precision then context: the base, `auto` at 128K, measured 61% of experts in VRAM and ~5%
slower; the grid put `auto` at 256K -- the model's limit -- at ~12%, and the priorities chose
it; started, it measured ~11% (45% in VRAM), and was kept, then trimmed from 16 GiB of host
RAM to 10. An earlier fit had measured `auto` at that context directly at ~12%. The survey
alone is one start:

    auto                 128K ~5%*  160K ~7%  200K ~9%  250K ~11%  256K ~12%
    fp8                  128K ~4%  160K ~4%  200K ~5%  250K ~5%  256K ~5%
    nvfp4                128K ~3%  160K ~4%  200K ~4%  250K ~5%  256K ~5%
    turboquant_4bit_nc   128K ~3%  160K ~3%  200K ~4%  250K ~4%  256K ~4%

*Step 3 built 2026-12-02* (`choose.compromises`). When nothing meets the bounds, each bound
says the least it would have to give for some allowed point to, the others held: the
slowdown ceiling the least predicted at the floor, the context floor the longest below it
that fits (by bisection over the same prediction), the KV reserve the largest that fits, and
each excluded dtype that would. With nothing started at all there is no grid, and vLLM's own
"could hold N" from the refused starts gives the context and the reserve. Kept with the fit,
on the `fit.slot` event, and printed. Real vLLM, the same MoE asked for at least 256K at most
3% slower and never nvfp4 -- one start:

    card0: nothing fits -- #1 auto: slow
        would fit with at most 5% slower, with turboquant_4bit_nc KV
        would fit with at least 114,688 context, with turboquant_4bit_nc KV

and nvfp4 is not offered, since it would miss 3% too. Sequences are not yet a compromise:
nothing predicts what they cost (`TODO: fit-priorities`, the concurrency floors).

### The guider, begun

*Built 2026-12-02* (`POST /api/surveys`, `/api/surveys/{id}/evaluate`; the UI's Guide view).
The guider is a client of the fit, not a second copy of it. **A survey** is one measured
start of a model in a slot before any intent exists -- run as a stand-in intent that is never
stored -- whose base the manager keeps. **Evaluating** a survey against bounds and priorities
is arithmetic on that base (`choose.evaluate`): every point from a quarter of the floor to the
model's limit, each feasible or why not (below the floor, excluded, failed at the base, too
slow), the one the priorities choose, and the compromises if none. The KV reserve moves too:
the base is re-planned for it. So the controls -- context floor, sequences, reserve, slowdown
ceiling, exclusions, the order of priorities -- re-answer as they move, with no start per
change, and when nothing is feasible each compromise is a button that makes it. Then the
bounds become an intent, and a real fit confirms what the survey predicted.

The view is four steps -- what (model, quant, revision, features, with the checkpoint's facts
shown), where (a slot, and the survey, its progress live), explore, keep. Driven end to end
in headless Chromium against real vLLM with Qwen3.6-35B-A3B on one card: one start at 32K put
`auto` within 10% up to 172K; a 256K floor at 3% left nothing, and offered "at most 5% slower,
with turboquant_4bit_nc KV" or "at least 100,352 context, with turboquant_4bit_nc KV".

Surveys live as long as the manager. Not yet: modes (their LoRAs take memory) in a survey,
editing an existing intent through the guider, and survey results kept beyond a restart.

**After a first look** (same day), from the user's use of it:

- **Revisions show their size** downloaded or not -- read from header metadata, a couple at a
  time -- and one not downloaded is **downloaded with its progress shown** before the survey
  (`POST /api/downloads`, `download.*` events), rather than left to an engine's start to fetch
  in silence. Progress is the cache's blob directory growing, never backwards: a real
  download showed a file renamed from `.incomplete` between listing and measuring, missed by
  that sample.
- **Only what the model can do is offered**: tools and reasoning when the catalogue names a
  parser, vision when the checkpoint has a tower. Host RAM is for offloaded weights, the
  vision tower first -- the plugin offloads it before experts, from the same budget.
- **A cell of the grid can be chosen directly**, and becomes bounds that choose it: its
  context as the floor, every other KV type ruled out, the bounds before kept to unpin to. So
  an intent stays bounds and priorities, while saying exactly what someone picked.
- **The guide keeps its draft** -- views stay mounted, and the draft survives a reload -- so a
  survey started there is still the guide's after a look at the engines.
- **The grid shows at most about ten contexts**, log-spaced across the range, where fixed
  steps had made a wide one dozens of near-identical columns.
- KV types are named for people (16-bit, 8-bit fp8, 4-bit nvfp4, 4-bit turboquant), "KV
  reserve" is asked as "of those sequences, at full context together", numbers can be
  cleared while typed, the handle comes first and the name is optional, and a stop is shown at
  once (an `engine.state` of `stopping`, published as it is asked).

**A second look** brought the checkpoint's description closer to what people know: **total
and active parameters**, counted from the catalogue's base model -- a quant's tensors are
packed, a base model's are true -- with the vision tower and an **engram table** apart. The
table (Qwen3.8-Flash-Next's 51B parameters, `ngram_embedding.safetensors`, outside the shard
index) is read from disk a step at a time, so the facts now count it separately and the
estimate never counts it against VRAM: the 2.05bpw quant is 33.9 GiB of weights and 24.4 GiB
of table, where it had read as 58.3 GiB of weights. The guide asks what a model can do only
once a revision says; a dense model offloads only its vision tower, so it asks whether, not
how much; an MoE's host RAM is capped at the box's (or the container's) total, with what is
free shown. **What the guide knows of the box is shown** -- the cards, the measured link and
disk, host RAM -- since a person can only trust a decision whose inputs they can see, and a
savvy one may notice an input that reads wrong. Host RAM itself stays unbudgeted: `TODO:
host-resources`. Gemma's recommendations are known to need its system knowledge (`TODO:
system-knowledge`) and mostly will not run without it.

## Choosing a quant by quality

Recorded 2026-12-03. The guide's "what" starts with a base model, always; past that, a quant
can be chosen three ways, and the last two make the quant a **rule** the fit resolves rather
than a fixed choice:

- **exactly**: a quant and a revision, as now;
- **by bit rate**: a quant and a floor -- "4bpw or better" is a meaningful enough intent when
  nothing better is known;
- **by evals**: a use case, limits on the metrics that matter -- an absolute threshold, picked
  off a chart of what exists, or "no worse than" a reference (FP8, Q4_K_M) -- and which metric
  is "quality" in the priority order.

**Within one family.** Candidates of one rule share a family -- EXL3, FP8, ... -- not because
comparing families is wrong but because they serve too differently to fit together: one has
an expert cache and a disk tier, the other neither, and one measured start cannot predict the
other.

**The metrics**, as the model cards compute them: **scored KLD** -- KLD in excess of each
slice's noise floor, weighted across slices -- **fact retention** and the **confident error
rate**. The cards weight KLD one way per model, by whether its publisher positions it for agent
work; here the person says what they use it for, **chat** (real user prompts 0.8, agent
sessions 0.2: qbench's defaults) or **agentic** (0.3, 0.7). Bands for ties, to start: KLD
within 10% relative, retention and confident errors within their 95% interval. The numbers do
not always rise with bits -- turboderp's 3.50bpw Qwen3.8-27B keeps fewer facts than its
3.00bpw (0.852 against 0.899) -- which is the case for a rule by evals beside one by bits.

**Eval sets**, kept apart from the catalogue and published apart from the application, so they
can be kept current without a release: one per base model, qbench's own output (`qb_<slice>.json`),
every checkpoint scored and labelled for where it came from, `ref:<repo>@<revision>` -- no
model-card ladder of bare rungs, which only a card cares about -- and a manifest of the commit
each was scored at, so an eval of a revision since replaced reads as stale. Reference arms are
scored as untwisted serves them (with the plugin's serving-time embedding quantization).

*Step 1 built 2026-12-03* (`evals.py`; `GET /api/evals?model=`; settings `evals_repo`,
`evals_dir`). Eval sets are published as `yeasah/exl3-evals` (the plugin's docs/evalset.md): a
directory per base model, `<org>/<model>/`, with `eval.json` (the set's structure version --
one this does not know is refused, not misread -- and its base commit), `members.json` (each
member's repo, revision, commit, the last commit touching its weights, engine, sizes) and
qbench's rows; an `index.json` at the root. A set carries no slice weights: combining them for
a use is the reader's decision. The manager fetches a model's JSON files, never its traces,
and uses them for ten minutes; a local tree laid out the same stands in for one being
developed. Each member is tied to the catalogue quant it is -- its repo, ignoring case as the
hub does, and a revision its pattern matches, since several quants share a repo -- with that
quant's family from its own config, or to none, a reference the catalogue does not carry
(GGUF). **Stale means the weights moved**: a revision whose commit has moved is checked for the
last commit touching its weights (a GGUF quant's own files on main), so a branch that only
gained a README is not. Size is the cards' axis, the language model without embedding, encoder
or MTP head -- for yeasah's 4.00bpw Qwen3.8-27B, 12.28 GiB, as the facts make it from headers.
First read, Qwen3.8-27B: 35 members (43 less 8 uncalibrated baselines), every one tied, none
stale, in about two seconds. Next: the rule in requirements and the fit across a family's
candidates; then the guide's modes and charts.

*Step 2 built 2026-12-03* (`selection.py`; `select` in requirements; `choose.Variant`). The
rule, beside `quant`:

    select: {by: bits, min_bits: 4.0}                  # the intent's quant, at 4 bits or more
    select: {by: evals, family: exl3, use: agentic, rank_by: kld,
             limits: [{metric: retention, at_least: 0.95},
                      {metric: kld, no_worse_than: "ref:unsloth/Qwen3.8-27B-GGUF@UD-Q4_K_M"}]}

**Resolved when fitting**, never stored resolved: by bits, the hub's branches of the quant
that its pattern allows, the rate read from the branch name; by evals, every member of the
family within every limit, a reference found among every member of any family. A limit holds
within its band -- a KLD up to 10% over, a recall figure whose interval reaches it -- since
the figures are measurements. **A stale eval is kept**, its old scores flagged: quants are
rarely republished worse, and leaving one out most likely leaves out the winner.

**A slot out of reach is not started in** (2026-12-04, from use: a 27B rule fitted to a
half-card slot spent a series of starts finding nothing). Before any start, a slot whose
weights-on-the-GPU alone -- at the least of the quants allowed, with as much offloaded as the
intent permits -- exceed its budget is unrenderable, with the figure (`render.out_of_reach`).
Only that obvious case: the KV cache and overhead are estimates, and settling them is the fit's.

**What a start held corrects what was predicted** (2026-12-04, from use). Without an expert
cache, a KV type's capacity is predicted from the base's by bytes an element; nvfp4 on
Qwen3.8-27B held 7% less (61,952 tokens, predicted 66,382). Refused at 64K, the fit marked that
one point and tried the next step, 63K -- refused again, its confirming starts spent, the base
kept. Now every start's measurement -- its cache, or the context vLLM says it could hold when it
refuses -- rescales every prediction of its KV type, every quant's, and the longest context it
holds (60K, which the steps never offered) is offered where context is preferred.
The refusal's figure is a floor, not the capacity: it is vLLM's estimate of the longest single
request, rounded to its blocks -- 3,072 tokens on this hybrid model -- and the same memory, at
60K, then served a 63,421-token cache. So the correction is conservative by up to a block or
two (here 1K of context, 61,440 against 62,464); not worth a further start.

**A quant is downloaded before it is started** (2026-12-04, from use: a 9B fit on a 16 GiB
card chose 6.00bpw, not on the box, and its confirming start sat in the slot downloading until
it timed out at 600 s). A start whose weights are not all there -- every file the weight index
names -- fetches them first, through the same download a guide asks for, with its progress on
the stream, outside the slot and the start's timeout; a failed download fails that attempt
without an engine, once per fit; cancelling the fit leaves the download to finish.

**One start predicts them all.** The fit measures one quant -- the best that fits by the
estimate -- and predicts the others from it by their weights on the GPU, read from headers:
without an expert cache, KV tokens gained or lost at a token's cost; with one, VRAM taken from or given to expert
slots, and every expert scaled by the size of its experts. A token's resident time is taken
as the measured one's; the confirming start corrects it. A KV dtype short at the floor is
short for the quant measured, not for a smaller one; one a backend refuses is refused for all.
**"quality" is a priority** like the others, banded by its metric; what no priority settles
goes to the better quant. What is kept records the quant chosen and its scores, so a limit
raised past them stales the fit without the eval set; another change of the rule -- and a new
quant or eval, which needs the hub -- only makes a refit worth asking for. Surveys take the
rule too, and evaluate the whole grid of quant, dtype and context.

**A token's cost is bounded, not known.** First real run (Qwen3.8-27B, one 5060 Ti, 32K
context, retention at least 0.90): sixteen EXL3 quants across yeasah's and turboderp's
lines, resolved in two seconds; 4.00bpw measured (nvfp4 the only KV that held), the 5 and
6 bit quants left no room, the rest predicted. vLLM's KV memory moved by the weights almost
exactly -- 2.59 GiB to 4.18 for 1.56 GiB less of them -- but the tokens did not move at the
bytes a token the start averaged (2.59 GiB over its tokens: 81 KB in nvfp4), since that
counts the linear-attention layers' fixed state, nor at the headers' 32 KB fp8, which counts
none of vLLM's paging: a fp8 token cost 42 KB. Predicted 44K tokens for 3.50bpw with fp8,
started 60K. So each direction takes the pessimistic bound -- a larger quant loses tokens at
the headers' cost, a smaller one gains them at the average -- and a misprediction costs an
option, never a start that fails. Two measured quants would pin the real cost; a fit that
confirms another quant has them, and does not use them yet.

*Step 3 built 2026-12-03* (the guide's `QuantRule`, `QualityChart`; `POST /api/quants/select`;
`select` and `quants` in a survey's evaluation). The guide chooses a quant exactly, by a bit
rate floor within one quant, or by evals within a family: the eval set drawn as the cards draw
it -- size as served across, a metric up, KLD on a log scale -- the family in colour, filled
where the rule allows a quant and hollow where its limits leave it out, everything else grey to
compare with; **a click on a point makes it a limit** -- one of the family, "this value or
better"; any other, "no worse than" it -- and a limit is a dashed line. The manager resolves
the rule as it changes, so the chart and the count it allows are its answer, not the browser's.
**A survey resolves the broadest rule** -- the family without limits, or the lowest bit rate --
and each evaluation applies the rule as it stands, re-scoring the quants for its use and metric:
only a change of family, or of mode, needs another start. A survey measures a downloaded quant
where the rule allows one, since any predicts the rest. The grid gains a table of quants, best
first, each with the best it can do in the slot or why nothing; a row shows its grid, and a cell
chosen by hand makes the intent name that quant exactly. Seen on the first real survey: a quant
unscored for the use slipped past quality and won on KV precision -- unscored now ranks behind
every scored quant.

*Revised the same day, from the user's first use.* **Nobody knows what an SC is**: a rule is
upfront and across the whole family -- by evals where there is an eval set, else by bit rate,
which no longer needs a quant line chosen ("4bpw or better" of every EXL3 quant; `GET
/api/quants` lists each line's revisions, rates, downloads and family). Narrowing either rule
to some quant lines (`select.quants`), and one quant exactly, are under "advanced". The KLD
chart joins each line's points into a trace -- KLD falls smoothly with size -- and the recall
views stay points, too noisy for lines; a dragged box zooms. **A survey measures at a modest
context** (8K, or the floor if less), whatever the floor: a floor left at 128K from an earlier
draft had a survey find nothing to measure, when any start that holds predicts the rest and the
floor is a bound each evaluation applies. **A start short of memory rules out every later one
needing as much** -- a KV dtype as wide or wider, offloading no more -- where one that failed
otherwise rules out nothing: the fit had tried 4-bit KV, short, then 8 and 16-bit. **One fit at
a time, really**: two survey requests at once (a double click) both passed the check, since
reading the checkpoint lies between it and the task; the check and the start now hold a lock,
the button disables before anything awaits, and a trial whose name is taken gets its own. The
quant table says which quants are downloaded -- a download is part of what one costs -- and a
fit's or survey's first start prefers a downloaded quant.

## The guider as panes

Recorded 2026-12-03, from the user: the guide's one page becomes **tabbed panes**, each on one
topic with its defaults and an explanation, navigated in order (next / previous) or directly.
What each pane is, and what it needs underneath:

- **Model.** A list on the left -- eventually searchable and filterable -- with modality icons
  and a **practical minimum VRAM**; the selected model's details on the right: parameters
  (total, active), modalities, that minimum, and its model card. *Needs*: the practical minimum
  as catalogue data -- a judgement of what the model is usable at, not arithmetic on its
  smallest quant, which is what curation is for; and the card shown as its README rendered
  here, since the hub's pages refuse to be framed -- with a link out.
  *The minimum exists (2026-12-03)*: `min_vram` on a catalogue model, the plugin's recipe-index
  judgement in common card sizes (4, 8, 12, 16, 24, 32 GB), omitted for a model that fits
  wherever the appliance runs -- nothing is listed below 4. The guide shows it, and warns when
  a slot is smaller (allowing for nominal sizes: a "16 GB" card reports 15.9 GiB).
- **Use.** What a person knows first: agentic or conversational (the KLD mix, and perhaps
  other weightings later), the modalities and features they need from those the model has
  (reasoning, tools, vision), the context they need at least. Defaults: everything the model
  supports, 32K, and agentic if the model's publisher positions it so. *Needs*: that
  positioning in the catalogue -- a fact about the model, published but not parseable, and true
  whether or not it has evals; the eval set stays data, with no weightings.
  *The positioning exists (2026-12-03)*: `use: 'agentic'` on a catalogue model, from its card;
  omitted means conversation. Most of the catalogue is agentic -- only Gemma and MiniCPM5 are
  not -- but conversation stays the default, as it is for models generally. Choosing a model
  starts the guide's use there.
- **Modes**, if the model has any: a checkable list with descriptions; a LoRA mode shows its
  rank, and if any are chosen, a summary of the largest rank and what it costs. *Needs*: ranks
  read ahead (adapter configs, a small fetch), and an estimate of LoRA memory -- max LoRAs times
  rank times the targeted projections -- to show before a fit measures it.
  *Both exist (2026-12-03)*: `GET /api/loras` reads each adapter's `adapter_config.json` alone
  (a config read ahead is not an adapter downloaded: `adapters.cached` wants weights), and
  estimates the buffers from the model's config (`adapters.buffer_elements`). Not "the
  targeted projections": vLLM 0.34 wraps **every** layer LoRA can apply to, whatever an adapter
  targets -- gated attention's doubled q, linear attention's packed slices, the embedding and
  head always, and an MoE's every expert. Qwen3.8-27B with Velocity (rank 32): 0.49 GiB
  estimated, 0.52 measured in vLLM's model load; a second adapter in a batch cost as much
  again, enough that 8K of context no longer fit on a 5060 Ti. An EXL3 MoE takes no LoRA at all
  -- the plugin refuses it, since vLLM would wrap the experts -- so the guide offers none there.
  Surveys now measure with the chosen modes' adapters, as fits always did.
  *Revised the same day*: plugin 8ae811c serves LoRA on EXL3 MoE models everywhere but the
  routed experts, which it declines -- they cost no buffers -- refusing only an adapter that
  adapts them. Which plugin an engine runs is probed from its source, so an older image still
  refuses all. The pane is laid out as Model is: the list says what each mode is made of (a
  LoRA and its rank, a chat template, sampling, a reasoning default), and the one in focus shows
  each part -- a LoRA's card, a template's card or name, the sampling values -- with each
  part's description under the part, never as the whole mode's.
- **Quality.** What is known, simply put -- "the available quants keep 81-97% of facts" with
  evals, "1.5 to 6.0 bpw" without -- with a way into the full picture: explorable charts and the
  technical account, as the model cards present them. Then the preference: which metric matters
  most (KLD, retention, confident errors, or bits), what choosing it means, and a threshold --
  "about as good as or better than" a non-EXL3 reference (FP8, a GGUF), or "around this value or
  better" from a bucketed list. Defaults: no threshold; KLD to rank by if there are evals, bits
  if not. *Needs*: the quant rule (`TODO: fit-priorities`, step 5) and the fit across a family's
  candidates.
- **Concurrency.** Two or three items, each with what it is, what it costs, and what happens
  past it (requests wait, the first token comes later, throughput falls): requests at once
  (default 4), the KV reserve (default 1), and -- only when a LoRA mode is chosen, naming those
  modes -- LoRAs in one batch (default 1). *Needs*: `max_loras` as the intent's floor (step 4),
  with LoRA staleness at rank x `max_loras`.
  *Exists (2026-12-03)*: `at_least.loras`, LoRAs in one batch (1 to the sequences), raised
  into the engine's `max_loras` at launch so a fit's trial measures with it; a fit goes stale
  when more are asked for than it was measured with.
- **Performance.** With an MoE: host RAM for the expert cache, and how much slower than resident
  decode may be. Perhaps prefill chunking, and draft models where the catalogue names one --
  neither rendered yet.
- **Advanced.** KV types ruled out, what may or must not be offloaded (the vision tower, the
  token embedding), and the like.
- **Explore.** The survey, and the priorities as a short reorderable list -- quality,
  performance, context, KV precision, concurrency -- each saying what it means as set: quality
  names its metric, a dimension with a threshold says it ("more than 32K"). The survey runs
  here, so priorities can be changed with results in hand; a fit's suggestion takes the person to
  the pane holding the bound it would change, or makes the change itself. *Needs*: concurrency
  as a priority means predicting what more sequences cost, which nothing does yet.

*Built 2026-12-03.* Eight panes -- Modes only for a model that has any -- with tabs and
previous / next; every pane stays mounted and only the one on show is visible, so a survey's
progress or a chart's zoom survives moving between them. The Model pane lists the catalogue
with what each model's own checkpoint says (parameters, active ones, a vision tower) beside
its catalogue facts (parsers, positioning, practical minimum), and shows the chosen one's card:
its README fetched through the hub (`GET /api/readme`, front matter dropped), rendered as
markdown and sanitized -- it is someone else's HTML -- with relative links and images pointed
at the hub. What a model can do is now known from the model, not from a quant. Explore holds
the slot, the survey, the priorities, the grid and keeping it; a compromise there also offers
the pane that holds its bound.

A draft is kept for the browser tab, so it can outlive what it named: a slot removed, another
store's, another model's eval members and quant lines. **What it names is checked against what
exists when that is read** -- a slot not offered falls to the first, a limit no worse than a
member the set lacks is dropped, lines and a bit-rate floor the model has not are cleared --
and choosing another model starts its quality choices afresh. A rule by bit rate starts at any
rate: the lowest rung would mean the same, and look alarming.

Recorded 2026-12-04, from the user: the guide is how an intent is made, so it is not a place in
the navigation: the Intents page offers **Add new intent** (`#/new`; `#/guide` still lands
there), and "guide" is no longer a word the interface uses. A pane that needs what the model's
own checkpoint says -- Use, for its longest context -- **waits for it** rather than offering a
guess that changes under the pointer. Keeping it never waits on a survey: going straight to a
fit needs only a handle. And **a survey or fit exists from the moment it is asked for**:
planning one -- a rule's every quant, each one's facts read, a few at a time -- can take minutes
when the facts are read afresh (38 quants for a family rule on a 27B), so it is the task's own
first step, said as it goes (`survey.planning`, `fit.planning`, then `fit.planned` with the
slots), and cancelled like the rest. Before, the request planned and only then answered: a
button spinning for minutes, nothing on any page, nothing for cancel to stop.

Recorded 2026-12-04, from the user: **the interface uses its own words**, the code and API keep
theirs. The navigation, in the order a box is set up after the page saying how it goes:
**Dashboard** (the engines page: cards, host RAM, engines, stopping them), **GPUs** (the slots
page: cards first, slots made of them), **Models** (intents: what a client sees in `/v1/models`
-- the catalogue editor, when it comes, is the Catalog), **Storage**. The former routes still
land (`#/engines`, `#/slots`, `#/intents`, `#/guide`). The CLI, the API and these documents say
intent and slot, as before.

The draft the guide keeps is already the whole intent, so panes change how it is edited, not what
is kept. Built in the order the backend allows: the quant rule and fit across candidates first
(the Quality pane binds to them), then the panes over what exists, then each pane's new needs.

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

## Platform

Python backend (uvicorn/FastAPI) and a React frontend, held as weak preferences.
The one argument that is not a preference: a Python manager can import
`huggingface_hub` and `transformers` directly and reuse vLLM's own accounting,
where Easy-vLLM had to reimplement config parsing in JavaScript. Sizing is where
silent wrongness lives, and reimplementation is where it enters. Keep the manager
in its own venv from the engine's, in the same container.

## The shippable is the product's real entry point

This is a complicated system to bootstrap by hand -- a forked vLLM, a forked
exllamav3, several plugins, and a CUDA/torch stack that has to agree with all of
them. If a user has to assemble that, none of the rest matters. **The container is
not packaging applied at the end; it is the thing being shipped**, and the manager is
what runs inside it.

Contents: the vLLM fork, the exllamav3 fork, the plugins we choose to ship (EXL3
today, `kv-pager` and others if they land), the manager and frontend, on the CUDA and
torch versions the forks were built against. Models are **not** in the image -- the
HF cache is a volume, so the image is pullable and cacheable without them.

### The engine half is already built and published

*Rewritten 2026-12-01.* This section used to plan a wheel builder and a runtime image
from `~/podman/vast-vllm` and the fork's own Dockerfile. Neither is needed now. The
plugin publishes `yeasah/vllm-exl3-serve`
([`vllm-exl3-plugin/docker/serve`](../../vllm-exl3-plugin/docker/serve/Dockerfile)), a
two-stage build whose second stage is the serving image: the vLLM fork, exllamav3 with
its extension prebuilt for a broad `TORCH_CUDA_ARCH_LIST`, the plugin, and the torch
fix it needs, in a venv on a CUDA devel base (Ubuntu 24.04). The fork's series is
Python-only on top of a released vLLM wheel's binaries, so nothing in vLLM is compiled
at all -- which is what made the planned wheel builder unnecessary.

**untwisted's image is `FROM` that one**, adding the manager's own venv (see below) and
replacing the entrypoint with the manager. The plugin keeps its image for running
without the appliance, which is the same split as everything else between the two
repos. Two things the base does that untwisted has to keep doing correctly:

- **The entrypoint sweeps stale build locks, and it is only safe once.** torch's JIT
  extension builds lock by file existence, and a process killed mid-build leaves the
  lock behind and hangs every later build. The base entrypoint removes them on the
  basis that at container start nothing holds a lock yet -- and says outright that this
  is wrong when another live process shares the cache. Under untwisted, several engines
  in one container share it. So the sweep runs **once, at manager start, before any
  engine** -- never per engine start, where it would delete a live engine's lock in the
  middle of its build.
- **Pin the base by digest or exact tag, never `latest`.** The base image is part of
  what a measurement was taken on; a floating tag changes the engine environment under
  every stored result without anything recording it.

### Two venvs, one container

The manager keeps its own venv, separate from the engine's, in the same image. The
container makes this nearly free, and it stops FastAPI/uvicorn/frontend dependencies
from perturbing an engine environment whose resolution is already delicate and gets
re-litigated on every vLLM bump.

**Development does not split them yet** -- untwisted runs from its checkout under the
engine's own venv -- which is the same development-versus-deployment gap as the
filesystem one below, and it already produced one accident: the run fingerprint read
package versions in the manager's process, which would have seen no vLLM at all in the
image. The fingerprint now asks the engine's interpreter (resolved from the launcher)
through a stdlib-only probe, so nothing depends on the two sharing an environment, and
splitting them in development is one more venv rather than a code change.

### Podman is the native path here, not an alternative

The development box is CentOS Stream 10 with podman and `nvidia-ctk` installed and
**no docker at all**. The image is OCI and will run either place, but the commands
around it are not interchangeable: builds are `podman build`, and GPU access is CDI
(`nvidia-ctk cdi generate`, then `--device nvidia.com/gpu=all`) rather than docker's
`--gpus all`. Whatever run scripts and docs untwisted ships have to lead with the podman
form, because it is the only one we can actually test.

### The bootstrap floor, stated honestly

One host prerequisite cannot be containerized away: an NVIDIA driver and a working
container GPU path (toolkit or CDI). The image removes assembly complexity down to
that floor and no further. Say so in the README rather than letting a user discover
it after a multi-gigabyte pull.

### The image has to describe itself

The fit cache is keyed partly on vLLM and plugin versions, so the image must be able
to report exactly what it contains -- both fork commits, every shipped plugin's
version, torch and CUDA. This is also the only honest way to attach a measurement to
a build. Pin by submodule commit at build time and record it in the image.

**The published base did not record this** until 2026-12-01. It clones the plugin's
branch head and its submodules, and kept no record of which commits it got; vLLM's
version string carries the fork's hash, but exllamav3's and the plugin's were not
recoverable from the image. The plugin's build now writes
`/usr/local/share/vllm-exl3-serve/manifest.json` and prints a one-line summary at
startup, and the run fingerprint reads it. Not OCI labels: a label is fixed from build
arguments before any step runs, and the commits are only known after the clone.

## What is fresh, and what might not be

The whole project is early, and obviously so on contact; nothing here is offered at
higher confidence than that. The operating stance is **trust nothing** -- every
measurement quoted is dated, was taken against a moving vLLM, and may have been
overtaken by it.

The dates are not a disclaimer, they are the useful part. They are what lets us tell
a fact that was checked last week from one carried forward for a month, which is the
only distinction that matters while the tree underneath moves this fast. Keep dating
anything measured; re-verification happens when a decision leans hard on a number,
not on a schedule.
