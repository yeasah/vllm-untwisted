# Open tasks

What is outstanding, our current understanding of it, and the approach we think is
the best candidate today. Nothing else.

<!--
POLICY -- read before adding to this file.

The test: **if it would still be true and worth reading after the item is closed,
it does not belong here.** Measurements, ruled-out hypotheses, post-mortems and
chronology all fail that test. They go to the matching note in docs/ when written --
not here first for migration later, because that migration never happens.

Each item carries four things and stops:
  1. the outcome wanted;
  2. one or two sentences on what it unblocks;
  3. the current best-candidate approach, and the one-line reason it is the
     candidate;
  4. a pointer to the note holding the evidence.

Headings carry a **stable slug**, and cross-references from code and docs use the
slug, never the position. Prefer pointing at the docs/ note wherever the sentence
works either way -- a reader almost always needs the subject, not the queue
position.
-->

## `engine-supervisor` -- Start, stop and observe one engine

One engine, launched as a supervised child process, with a lifecycle that reports
honestly: starting, healthy, failed-and-why. Everything else in the project is
downstream of this, including every fit tier above 1, which pays an engine start
per candidate.

**Candidate approach:** vllm-tuner's trial lifecycle, which is the same state
machine -- start, health check with timeout, run, **parse logs for OOM**, clean up.
It is the candidate because that log-parsing step is not incidental: vLLM's
interesting failures are reported rather than raised, and a supervisor that only
watches the exit code learns nothing from them.

Put the process boundary behind a thin `EngineRuntime` interface with one
implementation. The supervisor stays a one-engine object; the manager holds one per
running engine, and an engine's id is its run's.
**One engine start per process, always** -- vLLM's in-process leak makes process
reuse unavailable, and this is the layer that has to enforce it.

**Scope may be larger than it looks:** if that leak turns out to have a per-request
component and not only a per-construction one, an unattended appliance needs uptime
and RSS monitoring with a restart policy here, in v1 rather than later. Establishing
which it is comes before deciding. See [docs/design.md](docs/design.md).

## `config-store` -- Named configurations, and the place derived answers land

Name and store a configuration -- vLLM's config map plus its environment --
so one model can be run in several shapes and a test matrix can be selected by name.
Unblocks `engine-supervisor` (which needs something to launch) and every fit tier
(which needs somewhere to put an answer that cost an engine start to produce).

**Wanted now, independent of the guidance work.** The mechanism today is
`~/ckpt/run-*.sh`: one live invocation per file and three or four commented-out
alternates whose intent survives only as a comment. It is unpleasant to use and rots
silently, because a commented block records no evidence that it ever worked.

**Candidate approach:** store the map `vllm serve --config` takes, and present it as
that file. The map is the candidate because it is the form configurations are written and
shared in, and because it answers what defeated text surgery on a stored command line --
multi-valued flags, JSON values with embedded quotes, two syntaxes for one value -- with
structure rather than parsing. The engine is handed the file, so vLLM's loader is the only
translation to flags.

Two properties worth having from the first version, both cheap and both expensive to
retrofit: **every entry carries provenance** (hand-written or derived by which tier,
when, against which box fingerprint and fork/plugin versions) so staleness is
mechanical rather than remembered; and **an entry that has never launched is a
draft**, which is most of the cure for the rot.

`config-lint` exists, with two rules rather than a catalogue -- enough to show the
mechanism carries both a rule reading the invocation alone and one reading it against
what previous runs reported. Rules get added when a trap costs someone something.
On the 21 configurations imported from `~/ckpt`, it flags 13, and none of the three the
user had marked verified. See [docs/design.md](docs/design.md).

## `manager-api` -- One contract, and no way around it

The interface the frontend and the CLI both speak. Unblocks both of them, and makes
untwisted scriptable into existing workflows rather than a place work has to be done by
hand.

**A first cut exists**: config CRUD, shell import, lint, engine start/stop/status and
a multiplexed SSE stream, with the CLI rewritten as a client of it. What remains is the
OpenAI passthrough (see `router`), and endpoints accreting as the fit tiers need them.

**Candidate approach:** plain HTTP for state changes and queries, one multiplexed SSE
stream with typed events for everything pushed. It is the candidate because nothing in
the management surface is bidirectional -- commands are POSTs, events are
server-to-client -- and SSE keeps the CLI a `curl` away while reusing the SSE
discipline the router already needs. WebSockets stays the escape hatch if something
genuinely bidirectional appears, an interactive engine console being the plausible case.

**The rule that has to hold from the first endpoint:** the manager has no internal path
that bypasses its own API. Retrofitting it means unpicking every shortcut the UI took.

Do not design the schema up front. Pick the transports, which are expensive to change,
and let endpoints accrete against the CLI -- which is the first consumer, since the UI
will not exist for a while. Watch for polling: it means something belongs on the event
stream. See [docs/design.md](docs/design.md).

## `engine-logs` -- History, not just a tail

`logs` for a running engine and for one that finished last week. Unblocks diagnosing a
failure after the fact, which the log tail stapled to a failure record only approximates,
and it is the last of the container-shaped verbs that is not a single request.

**Candidate approach:** a sequence number per line, with history and follow served from
one ordered source. It is the candidate because the naive split has a race either way --
snapshot then subscribe loses the lines in between, subscribe then snapshot duplicates
them -- and neither shows up in testing. Sequence numbers also make SSE's own
`Last-Event-ID` reconnection exact.

**Engine output to disk, one file per run**, keyed by the run id already in the store.
The 400-line ring does not cover a single startup under load, and a bigger ring only
moves the failure; the ring is for live tailing and the file is the record.

**Fit trials too** (2026-12-04): a trial's configuration is deleted once the fit is done, and
its run row cascades with it, so a refused start leaves only the fit's attempt summary. Its
log file has to outlive both -- what made vLLM refuse 64K and then serve 63K on the same
memory was a question only its log could fully answer. Wanted eventually by the engine
status page, with a live log beside it.

See [docs/design.md](docs/design.md).

## `frontend-foundation` -- The UI shell, before it is needed

Build pipeline, the bundle served by the manager process itself, event-stream client
plumbing, and a dev loop. Unblocks every feature not worth expressing as a command --
which is most of what comes after the fit tiers start producing things to look at.

**Candidate approach:** React (a weak preference, not a finding), bundled and served by
the same uvicorn process -- one port, one process, no separate node server in the
container -- with HMR against a running manager for development. Single-process serving
is the candidate because it is what the container wants; the dev loop is called out
because it is the difference between UI work being pleasant and being miserable.

Slot it early. A CLI can carry the load for a while, but the point at which it stops
being worth expressing that way arrives sooner than the frontend can be stood up from
nothing. See [docs/design.md](docs/design.md).

Exists (2026-12-02): React + TS + Vite in `frontend/`, served by the manager, types from
the OpenAPI schema, a shared event-stream client, the dev loop, jsdom render tests, and
engine and intent views. The image builds the UI in a Node stage (`docker/`). The
guider's first version exists (Guide view, surveys); see `fit-priorities` and
docs/design/intents.md, "The guider, begun", for what it does not do yet.

## `auto-context` -- make concurrency an input to sizing, not an afterthought

`--max-model-len auto:N` -- the largest context that leaves room for `N` concurrent
requests. Unblocks the trap `config-lint` can only detect: `auto` alone sets
`max_model_len` *to* the KV capacity, so "Maximum concurrency: 1.00x" is a tautology
and any `--max-num-seqs > 1` on such a config is overcommitted by construction. Lint
flags it; this removes it.

**Candidate approach:** parse the suffix and call vLLM's own
`estimate_max_model_len(vllm_config, kv_cache_spec, available_memory)` in
`vllm/v1/core/kv_cache_utils.py` with `available_memory // N`. It already binary
searches for exactly this quantity and restores the config it borrowed; today it is
called only to make a "doesn't fit" error friendlier. That is the candidate because the
arithmetic exists and is upstream's own, and because the call needs a profiled engine --
so it belongs inside engine init rather than reimplemented in the manager.

**It belongs upstream**, and is worth more there than here. Carry it in the fork
meanwhile, as a patch shaped for submission rather than an untwisted feature -- this project
has paid repeatedly for maintaining what upstream would have taken.

Migrated from `vllm-virtualkv-plugin`'s TODO, where it was recorded so as not to be lost
but was explicitly not that plugin's business. Removing it there is still outstanding.
See [docs/design.md](docs/design.md).

## `model-refs` -- A checkpoint is named by identifier, not by host path

Stored configurations name checkpoints the manager can resolve, rather than paths only
the developer's machine has. Unblocks running a stored configuration inside the image at
all, and makes tier 0 (`tp_preflight --remote`, `checkpoint_survey`) applicable to every
entry instead of only to checkpoints not yet fetched.

**Candidate approach:** repo id plus revision, resolved through the HF cache. It is the
candidate because the reason local variants exist here -- block-quantized embeddings
written into a copy of the checkpoint -- has an escape hatch: the plugin can do that
quantization at load time, so the stock checkpoint serves the same configuration.

**Sequenced with a cost, not after it.** Load-time quantization adds several seconds to
every start, against a measured warm start of 24.1 s. Caching the quantized embeddings
between launches is therefore part of this item rather than a later optimization of it.

**Explicitly deferred:** first-class support for checkpoints outside the HF cache. Done
properly it needs an adjacent cache with its own indexing, enumeration and management,
presented alongside the HF cache, plus checkpoint import through the API. Worth building
when something needs it; the escape hatch means nothing does yet. See
[docs/design.md](docs/design.md).

## `resource-boundary` -- Fail in development the way the image would

The manager declares the roots it may touch and refuses anything outside them, in every
environment. Unblocks trusting a development run: today the manager shares a filesystem
with the whole box and will not in deployment, so anything that works by reaching outside
its own space works by accident and fails only in the image.

**Candidate approach:** an explicit set of allowed roots -- checkpoints, store, caches --
checked in code rather than imposed by the container. It is the candidate because the
container cannot be the only enforcement: development never exercises it, which is how the
shell importer's `is_dir()` check got written and passed its tests.

Same failure shape as the compile-cache finding in [docs/design.md](docs/design.md):
development conditions differ from deployment, the difference changes behaviour, and
nothing announces it.

## `mode-endpoints` -- Templated modes beyond chat completions

A mode whose template is its point is refused on the Responses and Messages APIs, because
in this vLLM only chat completions can carry a request template. Most harnesses can be
pointed at chat completions instead, which is why the limit is now stated up front
(`/v1/models` `endpoints`, and the CLI listings); this item is for the ones that cannot.

**Candidate approach:** where every templated mode an engine serves uses the same
template, start the engine with it as its default (`chat_template`), which every endpoint
renders with -- and refuse only the case that genuinely conflicts, two templates on one
engine. The candidate because it needs nothing from vLLM and is exact where it applies; the
alternative, carrying a request template on those APIs, is a vLLM change worth proposing
upstream separately. See [docs/design.md](docs/design.md) ("Templates are the security
boundary"). Since 2026-12-22 an engine's default is the base model's template
(`docs/design/catalogue.md`, "The base model's template, not the quant's"), so the candidate
now conflicts with the plain handle on the same engine too, which would render with the mode's.

## `media-fetch` -- A client cannot make the appliance fetch arbitrary URLs

A chat request can name an image by `http(s)` URL, and vLLM fetches it server-side, so
any client can make the appliance request any address it can reach -- its own network
included. Unblocks exposing the router beyond loopback with a clear conscience, alongside
API keys.

**Candidate approach:** render `allowed_media_domains` (empty unless the user names
domains) into every configuration, and have the router refuse `http(s)` media in requests
when nothing is allowed, so the refusal is an answer rather than an engine error. Both,
because the engine-side setting is the one that cannot be routed around and the
router-side one is the one a client can understand. See [docs/design.md](docs/design.md)
("What a client may reach").

## `sleep-mode` -- Find out whether sleeping beats shutting down

Swapping does not depend on it; it is an optimization over a full stop and start.
Unblocks choosing what "idle" does by default.

**Candidate approach:** measure, on one 16 GiB card with an EXL3 model and with an
expert-cached MoE: VRAM still held while asleep, host RAM still held while asleep, and
wake-to-ready against the 24.1 s warm start. Measuring first is the candidate because
each of the three can independently make sleep not worth having, and whether it works
with the plugin's allocations at all is unknown. Default away from the level that parks
weights in host RAM. See [docs/design.md](docs/design.md).

## `intents` -- A layer for what someone wants, above what gets launched

A catalogue of base-model knowledge (parsers, quants, draft models, templates, LoRAs,
sampling configurations, modes) and intents that reference it, rendering to
configurations per slot budget. Unblocks modes, the configurator, and fitting against
a stated requirement rather than a hand-edited command line.

**Exists in minimal form:** an intent has its name, handle (with the identity rules:
retire or alias on change, reuse of former handles), description, the one configuration
it runs, and an idle-release override. What remains is the catalogue it should refer to
instead of a hand-picked configuration, and rendering.

**Candidate approach:** the catalogue as JSON documents in the existing store with
opaque `cat_` ids, intents gaining base-model, quant and mode references, and derived
configurations recording the intent and slot budget they were rendered for. The store is
the candidate because the provenance fields this needs already exist there. The
pre-defined catalogue is loaded from hand-managed YAML with references by name, ids
assigned on load; a seed with real data is at `vllm_untwisted/catalogue/models.yaml`.
Shipped entries are matched by natural key (`renamed_from` a list) and read-only. Every
imported object records its source, the source's id for it and a hash of the content as
imported, so a later re-import can tell an update from a collision. Intents state
concurrency alongside context, and an intent's modes feed LoRA sizing into the render.
See [docs/design.md](docs/design.md).

## `redundant-modes` -- Offer only modes that change something

A sampling configuration that restates the model's own defaults is, offered on its own, a
mode that differs from no mode. The catalogue records what a model card publishes,
defaults included; what is offered should leave out what changes nothing. Unblocks
recording a model card's parameter sets whole, without hiding the default-equal ones by
hand -- which `standalone: false` was being used for, though it means "wrong on its own".

**Candidate approach:** compare each implicit sampling mode, and any explicit mode that is
sampling alone, against the base model's `generation_config.json` -- fetched as needed,
cached by the hub -- and leave out the ones that match, where modes are offered: the intent
tool, `untwisted catalogue`, and the check when an intent is given modes. Reasoning is not
part of the comparison until whether a model reasons by default is itself looked up rather
than assumed. The candidate because the defaults are authoritative there and nowhere else.
See [docs/design.md](docs/design.md) ("What the catalogue is for").

## `revision-coverage` -- Notice when a quant pattern stops fitting its repository

Quants of one repository partition its branches by pattern, and the patterns are heuristics
-- turboderp's Qwen3.8-Flash-Next repo tells plain from SC quants only on its model card, so
the catalogue keys them off the first decimal of the bit rate, valid until it is not.
Unblocks keeping patterns, which include new quants without anyone acting, without their
failure being silent.

**Candidate approach:** `untwisted revisions` already lists a repository's branches live;
have it also report, for that repository, branches **no quant claims** (a new naming scheme:
those quants would otherwise just never be offered) and branches **two quants claim** (the
misbucketing case). And let a quant carry explicit `include:` / `exclude:` revisions, so one
known misbucket can be corrected from the model card without giving the pattern up -- a
judgement the card makes, which is what the catalogue records. Not keying buckets on
checkpoint metadata instead: in that repo plain and SC differ only by the exllamav3 version
and `out_scales` they were made with, which is no less incidental than the name. See
[docs/design.md](docs/design.md) ("What the catalogue is for").

## `system-knowledge` -- What the stack can and cannot do, as data

Facts true of vLLM version x GPU architecture x attention backend x model architecture
x quant format, as entries of selector, assertions and provenance. Unblocks rendering
configurations that work rather than ones that merely parse, and explaining a refusal.

**Candidate approach:** start where it already exists -- re-express lint's two rules as
entries, with the interpreter evaluating selectors (AND of sets and ranges over the
fingerprint's vocabulary plus model features) and a closed set of assertion kinds, facts
advisory until observed. Seed from the recipes' prose; add an auditor that runs in the
engine's environment like `probe.py` and extracts what vLLM declares about itself, with a
version diff as its main output. Lint first is the candidate because it proves the format
against facts already paid for, with a consumer that exists. Then the three uses
(2026-12-02): narrowing the fit, filled by the fit's own non-capacity failures as observed
entries that a fingerprint change expires; gates render applies, declared, with the fit
naming a failure that matches one; cost terms `decode_cost` applies, calibrated from fits'
measured T0 per dtype. The facts now written as code in render, facts and the fit are the
first entries. See [docs/design.md](docs/design.md) ("System knowledge").

**Known serving gaps** (from the user, 2026-12-03) -- catalogue entries that parse but do not
serve, the first "cannot" entries the format has to hold:

- **LoRA on an EXL3 MoE model's routed experts** is refused by the plugin. Until plugin
  8ae811c (2026-12-03) it refused LoRA on every EXL3 MoE model, since vLLM wraps the experts
  whatever an adapter targets; since, it declines the experts -- no buffers for them -- and
  refuses only an adapter with routed-expert weights, which none in the catalogue has. The
  plugin's version is a constant, so the probe reads which it is from its source
  (`probe.CAPABILITIES`, `capability.lora_exl3_moe`) -- the first capability entry, and the
  shape the rest want. Written as code for now (`adapters.routed_experts`, `/api/loras`); a
  fit or start is not refused by untwisted itself, only by the plugin at startup.
- **External draft models** (`spec_models` with a `model`) fail on the target's quantized
  embeddings -- long-standing, and drafts have not been a priority. Harmless today: nothing
  renders `spec_models`. Whoever first does must consult this gap rather than offer them.
- **Built-in MTP heads** (`method: 'mtp'`) do serve -- the one kind of draft worth offering
  first -- with one condition a renderer must meet: the `speculative_config` names the quant's
  revision itself. vLLM does not pass the target's revision through, so without it the draft
  head is looked for on `main`, which for an EXL3 repo is not the quant being served.

Both are a selector over quant format and model features with a "refused" assertion, and an
expiry: the plugin version that closes it.

**nvfp4 KV can hold less than fp8** (from use, 2026-12-04: Qwen3.8-27B 6.00bpw across two
5060 Tis at 256K -- fp8 could hold 195,200 tokens, nvfp4 152,064, 16-bit 124,800). nvfp4 is
predicted at 0.8 bytes an element against fp8's 1.0, so a fit banking on it chose a quant it
could not hold. Not nvfp4's alone: a later fit of the same quant on one card had fp8 hold
less than 16-bit (86,400 against 97,344 at 128K) -- what each start was given is in its kept
config and log, to reproduce by hand. For the plugin to explain; until then, a measurement corrects the prediction
(`choose.recalibrated`), and a rule's fit tries a smaller quant when one holds nothing.

**KV dtype is a decode-speed lever at depth** (from the user's benchmarks, 2026-12-04; RTX
5060 Ti, Qwen3.8-27B 3.50bpw-H5, one request): decode at a 65K prompt, against the short-prompt
rate, is 92% with nvfp4 KV and 50% with turboquant_4bit_nc -- 28 and 27 t/s short. Turboquant
holds more (177K against 123K in the same VRAM) at a cost that grows with context. Being looked
at in the plugin; if it stands, it is a cost term, not a gate: `choose` takes decode speed as
independent of KV dtype without an expert cache, and with this it is not -- a factor by dtype
and depth, applied where performance is a priority, weighed against context. Its pair, owed by
the plugin: nvfp4's long-context quality (RULER and the suite run earlier for turboquant). The
expected shape: nvfp4 much faster at long prompts, turboquant somewhat better context quality
in a little less memory -- both mattering more the longer the prompts.

## `engine-metrics` -- Live inference statistics on an engine's page

The engine page (`#/engine/<id>`) shows what an engine is, holds and writes; what it does --
tokens a second in prefill and decode, requests waiting, KV cache in use, prefix cache hits
-- is vLLM's own Prometheus endpoint (`/metrics`) to poll. **Candidate approach:** the manager
polls each ready engine's `/metrics` every few seconds, keeps a short window, and adds the
rates to `devices.sample`'s per-engine figures, so the page gets them on the stream it
already follows.

## `cache-freshness` -- When the cache is checked against the hub, decided in one place

Engines start offline and read only the cache ([docs/design/engines.md](docs/design/engines.md),
"Engines never ask the hub"), so nothing notices a revision that moved upstream, or a cache that has
gone bad, unless the appliance looks. The outcome wanted:

- **Scheduled polling** for updates, each found either flagged or applied, by a setting --
  doubling as a cache health check (lost files, dangling links, unreferenced shared
  payloads, downloads stopped part way).
- **A clearable indicator on the Storage tab** when something a fit exists for has an update,
  when the cache has a health issue, or while a download runs.
- **Check for updates now**, with the check's progress said while it runs.
- **Update all that have fits** -- a moved revision refetched, and the fits on it marked
  for refit, since new weights may not measure as the old did.
- **Full verification**, explicit and scoped to what is asked: every file's hash read
  against the hub's -- expensive, as it reads all the weights, so never scheduled.

**Done, by hand (2026-12-20):** check what is in use -- each revision a configuration that
runs reads, the LoRA index, the eval sets -- file by file against the hub, and update it:
what moved downloaded again, the fits on it marked for refit (`/api/updates`, the Storage
page). **Done (2026-12-22):** every branch in use held to a commit, and each update reviewed --
commits, changed files read, text diffs -- and approved on its own, per component of what a
fit reads: weights, n-gram tables, drafts, tokenizers, the base model's template, mode
templates, LoRAs (`docs/design/catalogue.md`, "Every update is approved"). Left: scheduled
polling and the indicator, the health check, full verification, and the old snapshot an
update leaves (Storage removes it).

Unblocks keeping a box current without starts reaching the network, and catching a bad
download before an engine does. **Candidate approach:** a hub op per repo listing each
branch's commit and the commits of its weight files (`branches`, `weights_commit` already
do most of it), compared against the snapshots the cache holds; the stale-eval check in
`_eval_members` is the same comparison, and should share it. The health check is
`storage.broken` and the shared store's `unreferenced` count, already computed for the
Storage page.

## `cache-standing` -- What the appliance's own cache holds for nothing, and room kept

Fitting is hungry for weights: confirming a predicted best and stepping down to a smaller
quant each start one, and a few slots' fits leave most of a model's bitrates in the cache
(on the user's, 2026-12-11: 65 catalogue-quant revisions, 997 GiB, that no configuration
names, against 318 GiB that one does). Downloaded-first within every priority's band
(`choose.best`) slows the growth; this bounds what is left. The outcome wanted: each
revision's standing -- in use (a kept configuration names it, or it runs), a fit's leftover
(fetched or tried by a fit, then not kept), or not the appliance's -- shown on the Storage
page; leftovers removable at a button; and, opted into, a budget (a size, or disk kept
free) that evicts leftovers least recently used first, after a grace period long enough
not to churn a refit campaign.

**Only for a cache the appliance has to itself.** On a cache shared with the host, a file
the appliance fetched may since be used by something it cannot see, and calling it a
leftover invites a bad decision; there the standing is not shown, and nothing is evicted.
**Candidate approach:** a setting saying the cache is the appliance's alone -- the
container's own volume -- off by default; the fit records which revisions each download
was for, which the store already half knows from attempts.

## `two-caches` -- Weights where they are best kept: shared with the host, or local

Under WSL a bind-mounted cache is slow enough to make the expert cache's disk tier
ruinous, while a volume inside the container is fast but not the host's. The outcome
wanted: two caches, each revision in one -- dense models, and those whose weights stay in
VRAM, on the shared bind mount where the host's own tools see them; MoEs that read
experts from disk, on a local volume. Unblocks a container that is fast for disk-offloaded
MoEs without duplicating every model the host already has. **Candidate approach:** the
download decides by the configuration that wants it (disk tier in play or not), and an
engine's `HF_HUB_CACHE` is the cache its revision lives in; Storage lists both, and moves
a revision between them.

## `request-progress` -- Say what a long wait is waiting on

A per-request progress event on the manager's stream -- engine start phase, prefill
tokens done -- filtered by API key, and a status page over it. Unblocks the empty wait
before the first token, which the OpenAI API has no way to fill.

**Candidate approach:** engine-start phases from `logscan`, which already parses them;
prefill progress from a small fork change exposing the scheduler's computed-token count.
The event stream is the candidate because it already exists and the status page is just
another client of it. Not fake reasoning deltas -- rejected, see
[docs/design.md](docs/design.md).

## `engine-seed` -- No sampling replayed across restarts nobody sees

vLLM seeds every engine with 0, so each fresh start replays the same random stream: the Nth
sampled reply after a restart comes out the same, temperature or not. The appliance starts
and stops engines out of sight, so a rare sample becomes one that "reproduces at every engine
restart" -- which points at the appliance, and once sent an investigation after a
hallucination that looked like an injected tool result (opencode on Qwen3.8-27B with a DFlash
drafter, 2026-12-26: the drafter's extra draws only moved which sample a fixed seed landed
on). Unblocks telling a model's rare output from a fault in the stack.

**Candidate approach:** a random seed for each start, in `Manager.prepare`, unless the
configuration sets one -- recorded with the run, so a reproduction can be asked for by
starting with that seed. The candidate because the seed is the whole of the replay, and
recording it keeps reproduction possible by choice.

## `request-tap` -- A key's raw requests and responses, live, if it is ever worth it

Not wanted yet: recorded so the design is not lost if the balance tips. Seeing exactly what a
harness sent and what came back, through the key's status page. Unblocks diagnosing what a
client and the router each did to a request, without guessing.

**Candidate approach:** on `request-progress`'s status page, opened with the key's secret,
forwarding only requests that carry a header the harness opts in with, nothing stored,
time-boxed, rendered as text only. The candidate because each part closes a way it could be
used to read someone's conversations. See [docs/design/router.md](docs/design/router.md)
("Seeing what a key's requests carry").

## `speculator-fitting` -- The fit chooses whether to speculate, and how far

A speculator chosen by hand is fitted (2026-12-23 to 26):

- Rendered from the catalogue, its drafted length what its drafter declares where the
  catalogue gives none; never on FA2 (Triton, held to 7 verified; FlashInfer where Triton
  refuses), its own drafter off FlashInfer where Triton takes it; never with turboquant KV.
- Its weights and KV counted, a drafter's sliding layers in the sliding shape.
- Each start probed, warmed, without thinking, at no context and at depth (1,024 tokens on a
  novel; `speculation.probe`); a collapse flagged.
- Its length by batch planned (4a, `speculation.plan`): plain decode timed at 1 to 32
  streams, E(k) from the probe, the verify calibrated to the probe's step -- a block drafter
  drafting its whole block and verifying the schedule's length of it, its drafting told
  from its verify by a second step where the first prediction misses. Rendered as
  `num_speculative_tokens_per_batch_size`; a short restart takes the free context it holds.
- Predicted against measured in `untwisted calibration`.

What remains is absorbed by [docs/design/priorities.md](docs/design/priorities.md):
performance there is decode at one stream against the model fully resident without a
speculator, so the holistic slowdown (4b) and the choice of speculator (4c) are one
attribute's to optimize (its step 5):

- **5a, done (2026-12-28):** a hand-chosen speculator's speedup at one stream is part of
  performance (`choose.performance`): the base start's probe against its plain decode as
  predicted, else what earlier fits of the model with it kept (the slot's own first), else
  none. Kept with the fit (`kept.speedup`), measured where the scheduled start was probed.
- **5b, done (2026-12-28):** with `choose_speculator` (a new intent's default, by list
  only; stored intents keep what they had), each quant is an option again with each
  speculator usable without a download -- the model's own MTP head where the checkpoint
  keeps one, a drafter already cached -- its drafter's weights, KV a token and KV shape
  its own, and its speedup what earlier fits kept, else provisioned (`PROVISIONAL_SPEEDUP`)
  for the first never measured in the order of trial (`speculation.trial_order`). The base
  start is plain, its decode timed; a confirm start of a speculator's option measures its
  speedup by its probe, every point of it takes that, and one that lost provisions the
  next. Declining is the plain option winning: no drafter kept. Open: the order's `depth`
  is not yet worked out before a start (`decode_cost.useful_depth` has no placement then);
  learned drafting ms are not yet kept apart from speedups; a schedule that comes to none
  at every batch still keeps the drafter loaded. **Which first**, where
  there are several, from what is known before a start (the user, 2026-12-28): VRAM tight,
  the cheap built-in quantized MTP head where there is one; VRAM plentiful, the finest
  speculator it can buy -- the drafter's weights and KV against the room the list's earlier
  items leave, not the fanciest first and down. More precisely, with an expert cache: there a
  drafter's VRAM is expert slots given up, the cost that most offsets its gain. Ornith-1.5-
  35B-A3B on single (2026-12-28): its own MTP head 1.31x measured alone (1.24x predicted,
  drafting 32 ms a step), where DFlash2's drafter came to 0.66x before scheduling (51.7 ms a
  step) and was scheduled off at every batch.
- **The depth a slot can verify**, before a start (the user, 2026-12-28): on a cached MoE each
  token verified routes to experts of its own, so a step's cost climbs with its tokens, and
  past a couple a draft seldom pays -- a block drafter's whole value lost, whatever VRAM it
  fits in. The timed curve prices this once measured (`speculation.verify_ms`); before one,
  `decode_cost` extended to a step of n tokens -- distinct experts a layer, about
  E(1 - (1 - k/E)^n), times the miss rate -- predicts the curve, and from it a likely useful
  depth: around 2 or less, block drafters rank behind a model's own MTP head. Independent
  routing overcounts (routing correlates); earlier fits' timed curves calibrate it.

Besides:

- **A prompt set** for acceptance: one prose prompt flatters it; code and tool calls differ.
- Turboquant with a speculator stays banned until its wrong output is understood.
- **Batch schedules and MTP** (2026-12-25): with `num_speculative_tokens_per_batch_size`, this
  vLLM's MTP drafter fails its warmup (`TargetDependentARSpeculator._prefill` given
  `num_speculative_steps`); the fit falls back to the length that pays alone. DFlash2 takes
  schedules. Open upstream issues and PRs exist; when one lands, MTP schedules start and are
  kept with no change here.
- ~~Refusals learned within one fit only~~ (2026-12-28): Triton refusing a target, and each
  drafter's backend given unforced and refused, are kept beside the backends' costs -- by
  software and kind of card, drafter and KV type -- and a refit starts on what they say.
- A drafter `max_model_len` (speculation skipped past it): unconfirmed here.

## `recipe-render` -- Recipes generated, not gathered by hand

The plugin's recipes rendered from catalogue intents plus benchmark results, instead of
assembled and formatted by hand. Unblocks keeping recipes and the catalogue from
drifting, and makes the benchmark tables reproducible.

**Open first: where it lives.** Recipes are downstream of the catalogue, so generating
them in the plugin means the plugin carries the catalogue and an intent renderer --
appliance business. Keeping them in the plugin is still attractive because the plugin is
used without the appliance. Settle the home before building the renderer. See
[docs/design.md](docs/design.md).

## `fit-shortlist` -- Model facts, intent requirements, and rendering (tiers 0 and 1)

An intent states what it needs -- quant and revision, options, offload allowance, image size,
context, concurrency and KV reserve -- and renders to candidate configurations per slot
budget, ranked by arithmetic over facts looked up from the hub. Unblocks `fit-launch`, and
intents that no longer need a hand-written configuration.

Steps 1 to 3 exist: model facts (`untwisted facts`), intent requirements with live
revision listing (`untwisted revisions`), and rendering (`untwisted render`). What remains
here is the arithmetic's reach: vision's minimum batched tokens, speculative decoding, and
which KV dtypes a backend takes are system knowledge the renderer does not have yet.

**Candidate approach:** steps 1 to 3 of "Fitting, decomposed" in
[docs/design.md](docs/design.md): model facts through the plugin's installed screening tools
(`preflight-share` first), cached by repo and commit; the requirements on the intent, with
the hand-linked configuration kept as an override; and a renderer over a narrow first set of
knobs whose arithmetic ranks and never decides. Header-first is the candidate because it is
the only tier that answers before a download, and because TP divisibility is not derivable
from `config.json` at all.

## `fit-launch` -- Certify a render by starting it (tier 2)

`untwisted fit INTENT [--slot]`: start candidates in their slot, check the KV capacity the
engine reports against context times reserve, and store the one that holds as a derived
configuration with its provenance. Unblocks intents running renders instead of hand-picked
configurations.

Exists (`untwisted fit`, 2026-12-02): candidates started as non-routable trials in the
estimate's order, the first that holds kept per intent and slot with every attempt, refits
replacing, staleness on requirement and slot-budget changes; run on real vLLM. Intents run
their fits (step 5, same day): placement offers an intent only its fitted slots, each with
the configuration found there. A fit gives back host RAM an offload allowance pinned and
never used, and chooses KV precision against expert residency by an estimated decode
slowdown the intent bounds (same day). What remains for residency: concurrency (the model
and the curve are single-stream; the plugin has data on how hit rate degrades with it,
which looked gradual), whether 512 tokens warms every configuration's cache, and
calibrating the model from what fits measure across boxes.

## `fit-priorities` -- Bounds and priorities rather than targets

An intent states floors and ceilings that must hold and an order of priorities for the rest,
and the fit finds the best a slot can do within the bounds, so an intent is hard to make
impossible and a guider helps set bounds rather than reproducing the fit's knowledge.
Unblocks the guidance layer.

**Candidate approach:** as "Bounds and priorities" in [docs/design.md](docs/design.md):
lexicographic priorities with fixed tolerances (performance, KV precision, context); three
concurrency floors (sequences, KV reserve, LoRAs); exclusions; quants as a scored list
supplied by the intent, surveyed from headers and predicted from one measured
representative; the grid predicted from one measured decode and its winner confirmed; stale
versus improvable; a failure report that names each bound's cheapest compromise.
Step 1 exists (2026-12-02): the shape, exclusions of KV dtypes, priorities stored, and
stale versus improvable judged against what a fit kept. Step 2 exists (same day): the grid
predicted from one measured start, chosen by priority with bands, confirmed by starting,
and a survey mode that returns it. Step 3 exists (same day): each bound's least compromise
when nothing fits. What remains: the three concurrency floors (with what sequences cost,
so they can be compromised on too). Choosing a quant by rule exists end to end -- eval sets,
the rule fitted across a family, the guide's modes and chart (docs/design/quality.md, "Choosing a
quant by quality"). Open there: a new quant or eval making a fit improvable
(needs the hub, so asked for, not judged synchronously), and rendering a rule's intent outside
a fit (`/render` still takes the intent's quant and revision as stated).


**Candidate approach:** explicit only, in the background with progress on the event stream
-- several engine starts is not something a request should set off. One start measures:
0.34 re-measured (2026-12-02), a cold start that compiles gets under 1% less cache than a
warm one and never more, so a cold measurement is conservative and a cache-hit one needs
that 1% spare. The compile state is recorded beside the result.
See [docs/design.md](docs/design.md) ("Fitting, decomposed", "Warm before measuring").

## `slot-management` -- Slots as templates on named devices, and the cards watched

From the user, 2026-12-04 (docs/design/engines.md, "Slots, revisited"). A slot page that reports
each GPU's capabilities and what else is using it, and slots that are templates of resource use --
a share of one or more like cards, bound to the devices themselves -- rather than one engine's
seat each.

**Candidate approach:** in order -- devices by UUID (detect, store, resolve at launch); a VRAM
watcher keeping each card's min/max free since a reset, and what of it is ours; slots as a
share of a set of like cards, placed as many times as the cards hold; the per-engine headroom
measured from runs' startup lines; then the page, with its WSL/non-WSL account of what
overcommitting does.

## `host-resources` -- What the box shares that no slot holds

Host RAM is shared with everything else on the box, and nothing like a slot budgets it: an
intent's offload allowance is taken at its word, checked only against the machine's (or the
container's) total, while the plugin caps what it pins at what vLLM sees free at startup less a
margin. Two engines with expert caches can each be fitted alone and not fit together. Unblocks
placement that knows two offloading engines cannot share a box's RAM, and fits that hold when
something else on the box grows.

Beside it, what a **shared desktop or WSL box** costs: the VRAM other programs take moves over
time and nobody on the box knows how much -- worth profiling, as the slot budgets assume it
fixed; and **disk timing depends on how the cache is mounted** -- a WSL2 bind mount is far
slower than a volume (the plugin measured disk-tier decode at 16 t/s through one against 21-24
from the WSL filesystem), so whether the image shares the host's Hugging Face cache or keeps
its own is a real decision: sharing saves downloads, and costs every engram and disk-tier
read. It depends on whether there is anything to share with, and whether those tiers will be
used.

Not all of it is the offload allowance's: the plugin keeps every EXL3 checkpoint's token
embedding pinned in host RAM regardless (a bf16 one re-quantized to blockq as it loads, so
smaller there than in the file), outside `cpu_offload_gb` -- logscan reads it as
`embedding_host_gib`.

**Candidate approach:** host RAM as a box-level budget beside the slots -- fits record what
their engine pinned (the expert cache's `experts_pinned_gib` and the embedding's
`embedding_host_gib` already say), placement refuses
to start an engine whose pin would overrun what the others hold. The bandwidth probe's disk
figure, measured per cache mount, is the evidence for the mount decision; external VRAM use
sampled over time is the evidence for a desktop box's slot budgets. See
[docs/design.md](docs/design.md) ("The guider, begun").

## `guider-panes` -- The guide as a sequence of topic panes

The one-page guide becomes tabbed panes -- model, use, modes, quality, concurrency,
performance, advanced, explore -- each with defaults and an explanation, navigable in order or
directly. Unblocks a guide a person new to all this can follow.

**Candidate approach:** as "The guider as panes" in [docs/design.md](docs/design.md), built in
the order the backend allows: the quant rule and fit across candidates (`fit-priorities`, step
5) first, then the panes over what exists, then each pane's needs -- a practical minimum VRAM
and the publisher's positioning (agentic or not) as catalogue data, the model card's README,
LoRA ranks and their cost, `max_loras` as a floor, concurrency as a priority.

## `fit-certify` -- Prove a config survives a full-context session

A config that starts is not a config that serves. Certification means a run at
realistic context depth and concurrency that does not OOM mid-session, producing a
statement the appliance can stand behind ("N concurrent at C tokens").

**Candidate approach:** guidellm as the load generator, walking depth and
concurrency until the cliff appears; `memprof` invoked on failure to attribute it.
guidellm is the candidate because it already produces the distributions and
explicitly declines to interpret them, which is precisely the half worth owning.

This is the tier nothing else in the ecosystem produces, and the reason the static
tier cannot be the product. See [docs/design.md](docs/design.md).

## `transient-characterizer` -- Predict the profiler-invisible allocations

Turn the existing pair -- `vllm-exl3-plugin/tools/memprof.py` (reduce) and
`~/ckpt/profile-completion.py` (gather) -- into something that predicts rather than
reports. Unblocks `fit-certify`: it is what converts "OOMs at 60K context" into
"this site costs ~6 KB/token," which is a config change rather than a failure report.

**Candidate approach:** sweep `target_toks` across several depths, run `memprof` on
each snapshot, and regress bytes-per-token per call site. The slope is the candidate
because peak-at-one-depth is exactly the measurement the vLLM profiler already
takes, and it is the one that misses this class.

Keep what the gathering script gets right (alloc conf before torch import, record
window bounded to one call, prefix-cache-busting prefix). The depth sweep stays
in-process -- one engine start, several calls -- because **the config axis must not
migrate inside the process**: vLLM's in-process leak means one engine start per
process, everywhere.

**Open question first:** profiling requires `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and
the leak means that mode can never be the serving mode -- so whether these numbers
transfer to the MP path is assumed, cannot be resolved by serving in-process, and
should be checked before any of them are trusted for sizing. See
[docs/design.md](docs/design.md).

## `preflight-share` -- The screening tools, installed with the plugin

`checkpoint_survey.py`, `tp_preflight.py`, `host_survey.py` and `memprof.py` live in the
plugin repo's `tools/`, which is not installed. Unblocks tier 0 for untwisted, and the tools
for every plugin user rather than only those with the repo checked out.

**Candidate approach:** clean them up into installed modules of the plugin with console
entry points, keeping the plugin as their home -- it uses them for benchmark provenance, and
`tp_preflight` encodes EXL3 padding behaviour that has to change with the plugin itself (MoEs
that now shard unevenly across ranks, other shapes planned). untwisted calls them in the
engine's environment, as it does `probe.py`, rather than carrying a copy.

## `start-latency` -- Measure what a model change costs

Unless sleep mode earns its place, every model change pays a full engine start in the
foreground, now triggered by a request rather than by hand. Unblocks the UX question of
whether "change models" is a setting or an outage, and scopes whether load-time work
(weight load, capture, compile cache) is worth optimizing.

**Candidate approach:** instrument the supervisor and break the wall time down by
phase, on a checkpoint of each shape untwisted claims to serve. Phase breakdown is the
candidate because the aggregate number does not say which lever to pull, and the
levers differ (page cache, capture sizes, compile cache).

**Largely answered for one configuration** (Qwen3.8-27B EXL3 3.00bpw + turboquant, one
16 GiB card, 2026-09-07): **74-81 s on a genuinely cold box, 32.1 s with only vLLM's
compile cache cold, 24.1 s warm.** Compilation is the difference, and torch's inductor
cache is a second, separate cache that a fresh container also lacks. vLLM prints its own phase breakdown, so `logscan` harvests it on
every start rather than needing a special run. What remains is coverage -- other model
shapes and quantizations, where weight load may dominate instead -- and the action the
measurement implies, which is that the shipped image should enable the compile cache.

**The largest obvious lever is unavailable**: process reuse across engine starts is
ruled out by vLLM's in-process leak, so interpreter start, imports and CUDA context
creation are paid every time and cannot be amortized. The warm figure above is what that
floor actually costs.

Separately and still open: this box's profiled `peak_activation` dropped from 0.79 to
0.40 GiB after the second start and stayed there, worth 14% of context, and an
interleaved experiment ruled out the compile cache as the cause. Whatever it is, it is
persistent state outside the configuration that moves measured capacity -- which is a
`fit-shortlist` and `fit-certify` problem, not a latency one. See
[docs/design.md](docs/design.md).

## `format-routing` -- Know which backend serves which checkpoint

Model selection cannot be "any HuggingFace model": untwisted ships specific plugins,
and the mapping from a checkpoint's quantization format to the backend that serves
it is knowledge no upstream project has.

**Candidate approach:** derive from the checkpoint rather than the model name, via
the survey tools that already read headers. Names are not a reliable statement of
format, and getting this wrong is the silent-corruption case rather than a startup
error. See [docs/design.md](docs/design.md).

## `shippable-image` -- A container that runs on a box with nothing on it

One image carrying the vLLM fork, the exllamav3 fork, the shipped plugins, the
manager and the frontend, on agreed CUDA and torch. Unblocks everything else being
worth building: a system this hard to assemble by hand has no users without it.

**Candidate approach:** `FROM` the plugin's published `yeasah/vllm-exl3-serve`, pinned
by digest, adding the manager's own venv and replacing the entrypoint. It is the
candidate because the whole engine environment is already built and published there,
and running the manager in the image early is the only thing that catches what works in
development by accident (see `resource-boundary`). Slot it after `router`.

The base entrypoint's stale-lock sweep moves to manager start and runs exactly once:
engines in one container share the cache, and a per-engine sweep would delete a live
build's lock.

The base image records the commits it was built from in
`/usr/local/share/vllm-exl3-serve/manifest.json`, which the run fingerprint reads. Podman
and CDI are the tested path. See [docs/design.md](docs/design.md).

Exists (2026-12-02, `docker/`): built on the plugin's serve image by tag (`BASE`), the UI
in a Node stage, the manager in `/opt/untwisted`, the sweep at container start, a compose
file; run with podman on the plugin's 0.12 image, a request through the router answered.
Every compiler cache moved onto the cache volume -- the CUDA driver's JIT cache above all --
took a warm start from 191 s to 17 s. On the plugin's 0.13 a fit runs in the container,
probe and trim included. What remains: pinning the base by digest, once one is published.

## `profiling-shared-cards` -- vLLM's memory profiling assumes a card of its own

vLLM profiles an engine's memory by the card's free memory before and after a dummy pass,
asserting nothing else let go meanwhile (`gpu_worker.py`). What moves a card's free memory
is starts and stops, not serving: a running engine's transients stay in torch's caching
allocator, and the expert cache places everything by the end of startup (the user,
2026-12-28). So the manager takes a card for one start or stop at a time -- a start until
ready or failed, a stop until its processes hold nothing there (`Manager._holding`,
`_released`) -- and a start whose profiling found memory let go anyway, by something else on
the card, is tried once more (`Manager.launch`). The extensible cache sizes itself after
warmup within the budget, a hard cap below the card: something else holding more then
shrinks its KV, never past its bounds.

Considered and set aside: pinning `kv_cache_memory_bytes` for served starts. It turns the
extensible cache off and ignores `gpu_memory_utilization`, and the expert cache carves its
slots from what profiling reports. vLLM's `VLLM_ENABLE_STARTUP_PLAN` saves the low
"requested" suggestion, and applies only where a card is as free as when recorded. Back to it
only if starts beside something busy outside untwisted fail past a retry.

Parked, in the plugin (the user, 2026-12-28): at the end of startup, one allocation up to
torch's cap, freed at once, so the caching allocator holds all it ever may and no later
torch peak is seen outside. Not worth it while such peaks are rare -- and they exhaust
themselves, the reservation keeping what it grew to. It would not take post-startup JIT,
whose kernels the driver loads outside torch, and would leave every non-torch allocation
outside the cap's margin; one segment of the whole remainder is also the shape the split
limit around profiling exists to avoid.

## `adaptive-verification` -- vLLM's own verify length, per step and request

vLLM's adaptive verification (`docs/features/speculative_decoding/adaptive_verification.md`
in the plugin's vLLM) admits each request's draft positions by their estimated survival
against a global budget a startup-profiled cost model sets, every step -- what the fit's
batch schedule (`num_speculative_tokens_per_batch_size`) approximates once per batch size,
from a timing start. Where it applies, a fit would draft the whole block, skip the timing
and scheduled starts, and keep the one-stream probe performance is chosen by.

Much less applicable here than hoped (the user, 2026-12-28): it needs an attention backend
that takes device-decided query lengths -- Triton and FLASH_ATTN do; FlashInfer only on
SM100, not consumer cards, so not with fp8 or nvfp4 where FlashInfer carries them; GDN and
mamba2 do, other SSM backends (LFM3's) not -- and not with LoRA, nor `--enforce-eager`.

First, a timed run, to see that it works here at all and what it adds: `untwisted
spec-sweep --spec-set enable_adaptive_verification=true` beside the same without, on intents
with a schedule known -- Qwen3.5-2B with DFlash2 on 16-bit KV (Triton), Ornith-1.5-35B-A3B
with its MTP head (an expert cache: how its misses show in a cost model profiled from
captured graphs is the question), Gemma's MoE with its assistant drafter -- at 1 to 8
streams and at depth. Its cost profile reads an 8K synthetic context unless
`VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` says; a fit would set it to the context kept.

## `kv-bench` -- The KV ladder measured here, and checked on every bump

Every KV format's quality, capacity and speed measured by this appliance's instruments
(`vllm_untwisted.kvbench`), so the ladder (`requirements.KV_DTYPES`, `PRECISION`) and its
prices (`facts.KV_DTYPE_BYTES`, `facts.kv_decode_time`) are measurements rather than the
plugin's older quality-only grid, and a bump that breaks one says which.

It keeps the ladder honest across bumps, and covers the cards and stacks not yet measured:
sm_75, whose kernels differ, and GigaKV (ManifoldKV once) beside a separate drafter (MTP only today).

Approach: `gate` as the bump check, asserting each rung's measured ratios against the
constants within a tolerance -- the candidate because the constants are what the ladder
actually assumes; a `turing` plan for sm_75; and GigaKV's separate drafters re-swept
when they beat fp8's capacity beside a drafter -- on GDN hybrids they now match it, no more
(d2d4f61) -- rendering the drafter's own dtype and backend if they then pay. Evidence: [docs/kv-formats.md](docs/kv-formats.md).

## `kv-outliers` -- A model's K outlier as an input to its KV ladder

A model whose K has an outlier channel costs fp8 and nvfp4 several times their usual
divergence (Qwen3-4B: fp8 3.4x and nvfp4 5x their KL on Ornith), where GigaKV and
turboquant, which rotate or normalize K first, move at most 2.5x; the ladder's precision is one order for
every model. With it, a fit on such a model would rank fp8 and nvfp4 below where they sit.

Approach: read each attention layer's `k_norm` gains in the facts probe (no engine start;
the weights say it -- max/median gain 22.6 on Qwen3-4B, 2.8 on Laguna), and above a
threshold demote fp8 and nvfp4 in `PRECISION` for that model -- the candidate because the
gains already predicted where turboquant's boundary protection mattered; rebalancing does not
mitigate it (fp8 KL -11%). Needs Ornith's gains, and KL on more models with and without an
outlier, to set the threshold and the demotion.
Evidence: [docs/kv-formats.md](docs/kv-formats.md), "ManifoldKV's presets, and KL from 16-bit".

## `audio-input` -- Modalities as features, each with its bound; audio first

Each modality a checkpoint's towers take, served with a bound of its own, sized by the
largest item of any of them -- which is what vLLM's profiler reserves for. Unblocks audio on
Gemma 4 12B, and is the structure video needs.

**Candidate approach:** one entry per modality in `Requirements` in place of `vision` and
`max_pixels`; modality read from the part census, not the processor (Gemma 4 26B and 31B
claim audio and have no tower); a row per modality in the Use pane marking the dominant one;
`supports_audio_input` and `input_modalities`. Then measure the reservation with audio on and
off. Waits on the KV work's edits to `render.py` and `requirements.py`, and its GPUs. See
[docs/design/inputs.md](docs/design/inputs.md).

## `video-input` -- Video bounded by frames and frame size, in the shapes clients send

Video on every vision model in the catalogue but Mistral-Small-4, with its tokens held to a
fitted bound. Unblocks video for clients that send `file` parts, which vLLM does not parse.

**Candidate approach:** `num_frames` through the engine's `media_io_kwargs` and each video
processor's own size limit (`inputs.video_limit`); the router translating `file` parts by MIME
type, and a content-addressed media store serving large inline items to engines as `file://`
under `--allowed-local-media-path` -- inline rather than URLs because vLLM takes `data:` video
already, and the store only because conversations resend it. Both built as the first
transforms of `request-transforms`. See [docs/design/inputs.md](docs/design/inputs.md).

## `request-transforms` -- Rewrites of request content that render the same prompt every turn

A router mechanism for named, versioned, content-memoized rewrites of content parts, applied
to the whole conversation on every request. Unblocks documents without losing the prefix cache
on every turn, and the part translation and media store before them.

**Candidate approach:** transforms pure in the part's bytes, their version and options;
memoized on the router's side by content hash, kept long enough that eviction is the only way
a prefix changes; an upgrade a new version, with old entries still served; failing closed with
a refusal, never a placeholder; listed in `x-untwisted-applied`. The candidate because the mode
rewrite is already stable by being pure, and this extends that to rewrites that are not cheap
or not quite deterministic. See [docs/design/inputs.md](docs/design/inputs.md).

## `document-input` -- PDFs and office documents as text, converted out of process

Documents accepted in the three APIs' document parts and given to any model as Markdown, so
`supports_pdf_input` is true wherever the pipeline is enabled.

**Candidate approach:** Docling's CPU service in an adjacent compose container -- no egress,
no secrets, no state, read-only and capability-less, with page, byte and time limits the
router enforces -- and in development a child process in its own venv. Docling because it is
the permissive, layout-aware, CPU-first one; its and its models' licenses to be confirmed at
the pinned release. Waits on `request-transforms`. See
[docs/design/inputs.md](docs/design/inputs.md).

## `hosted-tools` -- Web search answered as the cloud APIs' hosted tool

A harness that declares hosted web search -- a Messages server tool, Responses' `web_search` --
gets it from the appliance with no setup, rather than losing it on a local endpoint or being
configured per harness through MCP. Unblocks search for Claude Code and Codex on local models.

**Candidate approach:** the router runs the tool loop for requests that declare one -- the
declaration rendered as a fixed, versioned function, the model's calls to it executed and the
engine asked again, each search shown in the API's own form -- with results carried in
Messages history as sealed, self-contained `encrypted_content`, never a reference to stored
state. SearXNG as the bundled backend, in its own container behind an egress proxy that reaches
public addresses only; off unless turned on, and a key scope of its own. Messages first, after
capturing what Claude Code actually sends. Follows `document-input`, on the `inputs` branch.
See [docs/design/tools.md](docs/design/tools.md).

## `mcp-proxy` -- MCP servers configured once, in the appliance, for every harness

One MCP endpoint aggregating the remote servers an administrator configures, filtered by API
key, so a harness is set up for MCP once and every later change -- a server moved, a token
rotated, a tool added or withdrawn -- is made in one place and reaches harnesses by
list-changed notification. stdio servers out of scope.

**Candidate approach:** built into the router rather than adopting a gateway, since keys,
users, pins and the UI already exist; dual-era on both sides (the 2026-07-28 stateless spec
and the 2025 session-based one); tools pinned by definition hash and withheld on drift until
approved, against rug pulls and for prefix stability; toolsets as the unit a key is given;
MRTR state sealed; upstream credentials the appliance's own, never the client's key. First:
tools only, static credentials. On its own branch, `mcp`. See [docs/design/mcp.md](docs/design/mcp.md).
