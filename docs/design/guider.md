# The guider

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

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
