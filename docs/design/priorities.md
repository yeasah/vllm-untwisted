# Priorities: one ordered list, not bounds and an order

Proposed 2026-12-27 by the user; written up as agreed in discussion the same day. Built
2026-12-27 and 28, step 5 as `TODO.md` (`speculator-fitting`) records it: a speculator's
speedup inside performance, and the fit choosing among them, none included.
It replaces "Bounds and priorities" in [intents.md](intents.md) and the survey loop of
[guider.md](guider.md), and it is the frame step 4 of speculator fitting is built in
(`TODO.md`, `speculator-fitting`).

## Why

An intent today is floors and ceilings that must hold, and an order of priorities above
them. It cannot say a natural thing: **a priority up to a point** -- "context up to 128K,
then quality up to 4.0bpw, then performance". Thresholds give a crude form of it, and the
hard thresholds are what make the rest necessary:

- **Impossible intents.** A floor a slot cannot meet is a fit that finds nothing; the
  compromises machinery and "nothing meets the bounds" exist to explain it.
- **The survey.** Finding bounds a slot can meet is an iterative meta-fit with the user in
  the loop, which overlaps fitting in concept and confuses both.
- **Scale.** One set of bounds cannot say how an intent should grow from a 16 GB card to a
  pair: either the small slot fails or the large one is wasted.

## The list

An intent's requirements become one reorderable list. Each item names one attribute and a
target; the fitter reaches for each in order.

| attribute | relation | value |
|---|---|---|
| quant | one of | EXL3-turboderp-SCP |
| context | at least | 32K tokens |
| quality | at least | 3.00 bpw |
| performance | at least | 70% of base |
| concurrency | at least | 4, sharing 1.5x the KV |
| KV precision | at least | fp8 |
| context | at least | 256K tokens |
| quality | at least | 5.00 bpw |
| performance | best possible | |

```yaml
requirements:
  quant: {lines: [EXL3-turboderp-SCP]}      # any, one of, only -- the one hard item
  priorities:
    - {attribute: context, at_least: 32768}
    - {attribute: quality, at_least: 3.0, measure: bpw}
    - {attribute: performance, at_least: 0.70}
    - {attribute: concurrency, at_least: {sequences: 4, kv_reserve: 1.5}}
    - {attribute: kv_precision, at_least: fp8}
    - {attribute: context, at_least: 262144}
    - {attribute: quality, at_least: 5.0, measure: bpw}
    - {attribute: performance, best: true}   # the last: always uncapped
```

- **The quant item** is always first and the only hard requirement: any quant, one of a
  list of quant lines, or exactly one. Everything else is soft.
- **The last item** is always "best possible" of one attribute: an uncapped tail, so nothing
  the slot could give is left on the table.
- **Items may repeat.** A later item of the same attribute raises its cap at that level.
- **Editing.** Context, KV precision and performance are edited in line; quality and
  concurrency in a modal editor -- quality on the family's bit-rate rungs or the eval set's
  chart, a reference's point taken as "no worse than" it; concurrency on a ladder of
  requests, then the KV they share. The quant item keeps its own pane. Items are added by
  the user, and dragged by a handle to reorder.

### The default

any quant -> context 32K -> quality default -> performance 70% -> concurrency 4 -> KV
precision fp8 -> context best possible.

The quality default: without evals, a bit rate that **shrinks** as the model grows, as
`untwisted practical` reasons -- 4 bpw under 5B parameters, 3 between, 2 from 100B: small
models are badly hurt by low rates, large ones tolerate them (`practical.Params`). With
evals, the best KLD available at that bit rate.

## Semantics

**Capped lexicographic.** Each item's value is the attribute's, capped at its target: the
fitter maximizes min(context, 32K) first, then min(quality, 3.00bpw), then min(performance,
70%), and so on; the uncapped last item settles the rest. In the user's words: the value
chosen for each item is the best possible up to its target which still allows a fit with
every later item at *any* setting -- later items have no floor, so an earlier one never
fails for their sake.

**Bands, as now.** Each attribute keeps a band within which candidates are tied and the
next item decides -- performance ~3%, quality in its measure's own noise, context ~10%, KV
precision exact. Without them the first item decides everything on noise. The steady band
that keeps a refit from changing its mind on noise stays as it is.

**Every slot gets a fit.** With no floors, any slot that can load a quant of the item at all
gets the best configuration it can hold. A small card meets the first items and stops; a
large one meets them all and spends the rest on the tail. One intent, every slot.

### The floor

Without any floor, a slot that can barely load the weights would get a few tokens of
context -- useless for anything, and worse than no fit. Hard thresholds in the list would
fix that and wreck the point: a user who writes "maximum context, always" would mean "as
much as you can" and get "nothing on a small card". So the list stays soft, and there is one
**implied absolute minimum**: a context below which no fit is kept, set in Advanced, not in
the list. `min_slot_gib` stays beside it, for slots not worth fitting.

**By use**, since what is viable depends on it (the intent's `use`, which already weighs
quality by its mix):

- **Chat: 8K.** A conversation is usable in that.
- **Agentic: 16K at the very least, 24K by default.** A harness spends much of a session
  before it starts: opencode's system prompt is 8.4K tokens, 5.4K of them tool definitions,
  with its tool optimization on (the user, 2026-12-27). On top of that a task needs working
  room for its own context and tool returns, and the harness's compaction keeps a margin
  free -- 16K leaves under 8K for all of it.

## The attributes

- **Context**: tokens of the longest session (`max_model_len`).
- **Quality**: one measure per item -- bpw, KLD on a use's mix, retention -- the evals rule's
  measures (`selection.py`), narrowed to what the quant item allows. Different items may use
  different measures; each has its own band.
- **Performance**: decode speed **at one stream**, as a share of the model's fully resident
  decode with no speculator. "Performance seen", not "slowdown paid": everything that moves
  it is inside it -- the expert cache's misses, the KV format's decode cost (turboquant's),
  a speculator's gain. Over 100% means a speculator, and is how one is chosen: it is one way
  to raise this attribute. One stream, not the concurrency accepted at that point in the
  list: interactive latency is what a person feels, and throughput is concurrency's to own.
- **Concurrency**: two attributes in one item, with an order of its own -- sequences at once
  first, then the KV multiplier (`kv_reserve`). Throughput mode may ride on it, applied
  when the item is met.
- **KV precision**: the dtype ladder (auto > fp8 > turboquant > nvfp4). Soft like the rest:
  "at least fp8" where fp8 cannot fit takes the next. Its decode cost is performance's.

## What a fit says

**Each item met or short, and by how much**, per slot: "context 256K ✓, quality 3.50bpw of
5.00, performance 82% ✓". The order is the hardest part of the list to reason about --
"performance at least 70%" placed under "quality 3.00bpw" may come to 52% -- and this makes
it legible. Its cost: some figures are measured by the fit's starts, others predicted
(another quant's KV, a backend not yet seen, a speculator not probed); each is said which,
as the calibration record does (`calibration.py`).

**Lint.** A list can be redundant or nonsensical without being harmful -- a later item lower
than an earlier one of the same attribute is a no-op. Such items are flagged as the list is
edited: the user probably meant something else.

## What stays hard, outside the list

- **System exclusions**: what the stack cannot or must not do -- turboquant with a speculator,
  a KV dtype a model refused, FA2 for a speculator's verify. Not the user's to order.
- **User exclusions**, in Advanced: mostly supplanted by KV precision, but kept for the one
  reason left -- not wanting a particular dtype that sits higher on the ladder.
- **Features** (tools, reasoning, images), on the Use tab as now.
- **The speculator override**, in Advanced: "never use a speculator". Otherwise whether to
  speculate is performance's to decide.
- **The host RAM allowance**, in Advanced, defaulting from the box.

## What goes away

- `at_least` and `at_most` as hard bounds, the compromises and "nothing meets the bounds".
- The survey's loop with the user: what is left is a preview -- what each slot would get, and
  which items it meets -- read only.
- The quality, concurrency and performance tabs, absorbed into the list. The Use tab keeps
  its features; context moves into the list.

## The fitter

The search changes little; the objective does. Points are predicted and measured as now
(quant x KV dtype x context, and a speculator's options), and `choose.best` already filters
lexicographically within bands; what is new is capping each value at its item's target, and
no longer filtering feasibility by bounds -- feasible means only that it holds in memory.
The confirm loop, the trim, the calibration record and the steady band are unchanged.

**Speculation is inside performance**, which absorbs steps 4b and 4c of `speculator-fitting`:
a point's performance is its placement's predicted decode, times its speculator's predicted
speedup at one stream (4a's plan); the speculator, its drafted and verified lengths and
batch schedule are choices that move it, measured and recorded like any other.

## Judging a fit

A fit holds while its configuration still loads and the list is unchanged; a change to the
list is judged item by item: an item now met with room is a refit that may do better; an
item the fit no longer meets is stale. The floor and system exclusions are judged as bounds.

## Migration

Mechanical, and judged against the migrated list so nothing needs refitting on day one:

| today | becomes |
|---|---|
| `quant` / `select` rule | the quant item, with the rule's quality limits as quality items |
| `at_least.context` | context at least that |
| `at_most.slowdown` | performance at least (1 - it) |
| `at_least.sequences`, `kv_reserve` | concurrency |
| `exclude` | user exclusions, in Advanced |
| `prefer` order | uncapped items appended in that order |

## Order of work

1. The list in requirements, its document, and migration from the current one.
2. The fitter's objective: capped lexicographic over its points, with bands and the floor.
3. Judging fits against the list; the per-item report and its measured/predicted marks.
4. The guide: the list, its editors and lint; the tabs as above; the survey reduced to a
   preview.
5. Speculation as part of performance.

## Open

- The agentic floor's default between 16K and 32K, and whether anything but context wants a
  floor.
- How the per-item report shows an estimate that would need another start to measure.
- Where concurrency's throughput mode is best placed.
