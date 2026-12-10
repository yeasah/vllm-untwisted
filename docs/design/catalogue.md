# The catalogue: what is known about a base model

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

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
