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

### Every quant is EXL3

Recorded 2026-12-26. The catalogue offered an FP8 quant beside the EXL3 ones of eleven
models, and none of them was being served: what makes this an appliance rather than a
launcher lives in the EXL3 plugin, and an FP8 checkpoint has none of it. The expert cache
and partial offload are the plugin's; so is the switch that lets an EXL3 Qwen4 render with
the Jinja template the appliance pins (vLLM otherwise picks its native Qwen4 encoder, which
needs remote code and refuses any template -- so the FP8 Qwen4 could not have answered a chat
request at all). Each such gap would have to be found and closed for a format nobody here
runs.

Nor is FP8 a better offer that this gives up. An EXL3 quant near 6 bpw is almost always the
better model at a lower rate, and it runs on cards without FP8 support, where FP8 does not.
Offered beside it, FP8 is the obvious-looking choice that is worse -- a trap for exactly the
user the catalogue exists to guide. So the catalogue's quants are EXL3. Fitting and rendering
still handle a configuration that is not (one written by hand may be), and a new non-EXL3
quant is a decision against this, not an addition.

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

## The base model's template, not the quant's

Recorded 2026-12-22, from the user. vLLM lays out every request with the template the
checkpoint it serves ships, and for a quant that is the quantizer's copy. Trusting it is a
relationship nothing needs: a quant is weights, and the template -- with the generation
config beside it -- is the part of a repo most easily changed and least often looked at. And
the copies are stale more often than not: the base model's template is where fixes land, and
of the catalogue's EXL3 quants first compared, Mistral-Small-4's, gemma-4-31B's and
Muse-Glimmer's all carried an older one.

So **every engine starts with the base model's template and generation config**
(`Manager._base_template`): the template given to vLLM as its default (`chat_template`), which
every endpoint renders with and a mode's template still replaces per request, and the base
model's `generation_config.json` as its sampling defaults and stop tokens (`generation_config`
-- `vllm`, none, where the base model has none). The template is read where Hugging Face would
read it -- `chat_template.jinja`, a processor's `chat_template.json`, the tokenizer config --
each settled, cache then hub, before the next is tried; and pinned per base model, as a mode's
template is, the first time an engine needs it. It is always handed over as a file: vLLM
unescapes a template given as text, which changes one with a backslash in it.

What this gives up, knowingly: a template a quant changed on purpose -- which arguably does not
belong in a quant -- and one changed alongside weights that need it. Both are rare enough to
wait for evidence; where one turns up, `trust_quant_template: true` on the model or the quant
runs the quant's own, and says that someone decided to.

**Where the base model's cannot be had, the start is refused**, not run on the quant's: a
gated base model without access, one with no template, or the hub unreachable before the first
pin. Falling back would be trusting the quant without anyone having decided to.

The exceptions are the ones that read no template. vLLM's Mistral tokenizer, which it chooses
itself for a repo with Mistral's own weights and `tekken.json`, lays out the conversation in
mistral_common's code, in the engine's own environment, and refuses a template, so none is
given. (Mistral-Small-4's EXL3 quant has no consolidated weights, so vLLM reads it as a Hugging
Face model, with the template -- the base model's, now.) Where a base model's real template is
Python, as Qwen4's is (`encoding_qwen4.py`, which would take `trust_remote_code`), the
catalogue names its Jinja copy with `base_template_path`.

The tokenizer itself stays the quant's. It is tied to the weights, and swapping the whole of it
for the base model's (`tokenizer`) would change more than the template -- for Mistral-Small-4,
which tokenizer vLLM uses at all.

## Every update is approved

Recorded 2026-12-22, from the user. On the hub, a push to a repo is pulled and run at once by
everyone following its branch. There is no signing, no named release, nothing between a
publisher's account and its users -- so trusting a repo is also trusting its publisher to keep
that account safe for as long as it is followed, which is a different thing from trusting what
they published. That cannot be fixed here, but it need not be joined in. Engines already start
offline and updates were already taken by hand; the rest of the appliance now behaves the
same, and each update is looked at before it is taken.

**Everything read is held to a commit** (`pins.py`). Each (repo, branch) in use has a pin: the
commit first downloaded, or the one the cache held when pins began. A download -- the guide's,
a fit's, one refetching after a prune -- fetches the held commit, never the branch's newest; an
engine is started at it (`revision`, the draft's, the tokenizer's); and the cache's own
`refs/<branch>` is kept there, so everything reading a branch through the cache reads the same
commit. Templates were pinned already, and a LoRA made from the hub index names its commit. A
branch never downloaded is fetched as it is now and held there: choosing it was the approval.

**What a fit uses is a set of components** (`uses.py`), not "this quant at this revision". An
engine reads the quant's weights and tokenizer but not its template; the base model's template
and generation config and nothing else of that repo; an adapter's directory, not the trials
beside it; a draft; another revision's n-gram tables; a mode's template. Each component is a
repo, the branch it follows, the commit it is held to, and the files of it that are read. A
branch that moved upstream is an update only where a file that is read changed -- a README, or
a quant's own template now that the base model's is used, is not.

**Each update is reviewed and approved on its own** (`/api/updates`): the check lists the
components that moved and the files read that changed; a review shows the branch's commits
since the held one -- title, message, authors, date, a link to each on the hub -- and each
changed text file before and after; an approval names the commit that was reviewed, and is
refused if the branch has moved again since. Approving weights downloads that commit and holds
it there once it is here, and marks the fits on it for refit; a template is read and pinned at
the commit; a tokenizer, a LoRA or n-gram tables are held there and fetched at their next
start. Running engines are not touched. There is no "update everything": that is exactly the
mass trust this is here to avoid. The LoRA index and the eval sets are data, not code, and are
read afresh on approval too.

**A held commit the hub has dropped** -- history squashed or force-pushed under it -- is not
replaced quietly. A start that needs it downloaded is refused, saying so, and the component
shows as an update to review, compared with what the cache still holds of the old commit.

A shipped LoRA whose catalogue entry names a commit moves with the catalogue, not here.

## LoRAs come from an index of the hub, not from curation

Recorded 2026-12-10, from the user. Curating LoRAs by hand stopped being possible: the rate
at which adapters are published for a popular base model has exploded, and the hub cannot
say which exist -- its tags are unreliable, and the only way to know is to look, repo by
repo. So a scanner looks (`hub/scan_hub.py`, run on a schedule outside the appliance), and
what it finds is published apart from the application, as eval sets are, to the bucket
`yeasah/untwisted-catalog-metadata`.

**What the scanner records.** One `list_models` query per catalogue base model, every
derived repo with its file listing, is most of it: the listing says whether a repo holds
adapters (an `adapter_config.json` beside weights), where they are, and whether a chat
template sits beside one. Only a repo whose commit has changed has its adapter configs
read, for rank and targets. Each repo gets a file of its own, `<base>/<org>--<repo>.json`;
`lora_index.json.gz` summarises every repo with an adapter, per base model:

- its category, from string matching over its hub tags (`CATEGORIES`, a rule set expected
  to grow as unmatched tags are reviewed), and the hub's popularity counters -- downloads,
  likes, trending;
- when it was created and last modified, as whole days since the Unix epoch;
- **one adapter**, its best: the shortest path, of at most ten inspected. A repo with many
  adapters is almost always carrying old epochs, uninteresting to anyone, so the path is
  not a choice among peers; it is where the one adapter of interest is, which is not
  always the root. Its largest rank -- `r` is the base rank, and `rank_pattern` may raise
  it for some modules (r 32, one module at 96, in ZelligeAI/Tessera-27B-B-CJK-LoRA) --
  whether it adapts routed experts or the embeddings and head, whether it carries modules
  whole (`modules_to_save`), and its chat template if it has one.

**A template is recorded as the base model's when it is one.** Most adapters that ship a
`chat_template.jinja` are carrying a copy of the base model's, written by the tokenizer
save, not a template they need -- 1771 of 1990 when first measured. Binding those would
override what the catalogue chose for the model (a template fix, say) with a possibly stale
copy. Templates churn, so the scanner hashes every template the base model has ever shipped
-- any `.jinja`, or one embedded in a tokenizer config, anywhere in the repo, at every commit
-- and an adapter's that matches one records `chat_template_base`, the first commit that
had it. Only a template beside the adapter is considered: pairing files from elsewhere in a
repo would be speculating, and the aim is fewer templates, not more.

**A copy is left out whichever revision it matches** (decided with the user, 2026-12-10). One
matching an older revision of the base model's template was presumably trained with that
one, and could be bound for it; but a base model's template changes are mostly fixes the
adapter is better off with, and where the old one matters the catalogue can still bind it,
as it does for harness-hub's. So the index says only that a template is a copy; the commit
it matched stays in the repo's own file.

**The routed-expert and embedding flags are hints.** They are read from `target_modules`,
which is not reliable -- dense models list expert modules, and an MoE adapter could adapt
experts without listing them -- and what each means for serving is a property of the
engine (the EXL3 MoE restriction is the plugin's, and may change), so the index states
what the config says and the appliance judges. So with the embeddings and head: vLLM 0.35
serves an adapter of them with `enable_lora_embedding_modules` (`probe.LORA_EMBEDDING`),
rendered when one is chosen -- and it turns off prompt logprobs for its engine where it
adapts the head -- while before 0.35, and without the option, vLLM skips those weights with a
warning. A module carried whole is a different thing: not a delta, and no vLLM serves it as
a LoRA, so those are refused wherever they are.

### The catalogue's LoRAs and the index's are separate

The catalogue keeps its LoRAs, fully specified -- repo, path, and what goes with them -- since
it exists for exactly the judgements the index cannot make: that this adapter, at this path,
with this template or none, is the one worth having, under a short name. The index offers
everything else, and the two are not reconciled: no catalogue entry overrides an index entry
or hides it. The catalogue's modes are presented first; the index is browsed, by popularity
and category.

**A browsed LoRA becomes catalogue entries when it is chosen**, not before: the index holds
thousands, and nothing about one needs an id until an intent points at it. Choosing it
makes, in the store, the LoRA (repo and adapter path, pinned to the commit the repo's file
records) and a mode binding it -- origin `hub`, keyed by base model, repo and adapter path, so
choosing it again finds the same entries. The LoRA is not offered on its own; only the mode.

**An adapter's own template is run only by choice** (decided with the user, 2026-12-22). It
is a program its publisher wrote, run on every request -- it decides what the model is shown,
can add instructions nobody sees, and change how tools are called -- so choosing the adapter
does not choose it. Where the adapter brings one that is not a copy of the base model's, the
guide offers it beside a line-by-line comparison with the base model's (`/chat-templates/
compare`), and running it makes the template entry, under the mode's name, and binds it
(`template_opt_in`). Modes made when choosing the adapter bound its template too were let go
when the store was next opened. The guide says, wherever an adapter is chosen, that one can
change the model's behaviour arbitrarily and that using it trusts its publisher.
The mode is named from the repo, without the org and without the base model's name and
suffixes like `-LoRA` that only repeat what it is under; where that name is taken, the org
is added back. Same-named repos from different orgs exist, mostly copies of one another,
and wanting two is not a case worth more than that.

A mode reference resolves by id, then by name, then as `hub:<org>/<repo>`, which makes the
entries on first resolution. So a draft intent can carry a browsed mode before anything is
stored, and saving it, or surveying with it, makes it real.

**Entries made from the index are kept, whatever the index later says.** A repo leaves the
index when it is deleted, gated, or loses its adapter; an intent using it should keep
working from what it pinned, as one using a withdrawn catalogue entry does. A catalogue
reload withdraws only shipped entries, so it never touches these.

**Fetching it.** The index is fetched as eval sets are: from a local tree if one is set
(`hub/work/models`, in development), else from the bucket, at most every so often, and the
last copy kept for when the hub cannot be reached. A repo's own file is read when someone
looks at it. Engines still never ask the hub: a chosen adapter is downloaded before its
engine starts, as a catalogue one is.

**Not attempted:** a model whose card names an intermediate base the hub never resolved to
the real one is missed. Finding those would mean guessing which derived repos are bases of
others and searching under each; the hub has no field that says, and it is not worth it.

## A mode's parts may be written inside it

Recorded 2026-12-10, from the user. A mode that wants a LoRA with its own template and
sampling needs three or four lists in the file -- the LoRA, the template, the sampling
configuration, the mode naming each -- usually under overlapping names, one referring to
the others. That is error-prone to write, and a tool to manage it would be the wrong fix
for a loader that could simply be smarter.

So a mode's `lora`, `chat_template` and `sampling_config` take either a name, as before, or
the entry itself, inline and unnamed:

```yaml
  modes:
  - name: 'Anthropos'
    lora: { repo: 'SubMaroon/Anthropos-LoRA-v2-EXP', path: 'l07' }
    sampling_config: { temperature: 0.85, min_p: 0.05 }
```

It is a parser's convenience and nothing more: the loader makes an ordinary entry of that
kind, with the mode's name and earlier names and `standalone: false`, since a part written
inside a mode is not wanted on its own. An entry that was named and is rewritten inline
keeps its name and kind, so it keeps its id. An inline part whose name a named entry of its
kind already has fails the load rather than choosing between them.

How every one of these objects is identified and referred to is in
[identity.md](identity.md).
