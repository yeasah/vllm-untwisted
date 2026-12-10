# Identity: ids, names and handles

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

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
