# Intents: bounds and priorities

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## Bounds and priorities: intents that cannot ask the impossible

Recorded 2026-12-02, as the plan after the fit tiers; not built.

> Proposed to be replaced (2026-12-27): one ordered list of capped priorities, no hard bounds
> but the quant and an implied floor -- [priorities.md](priorities.md).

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
