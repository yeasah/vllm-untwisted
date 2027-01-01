# The router: modes, templates, and what a client may reach

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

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

### Reasoning efforts are measured, and one a model lacks becomes the nearest it has

Recorded 2026-12-26. Which reasoning efforts a model takes is rarely on its card and never in
one place. Inkling's template turns seven efforts into numbers it tells the model; Qwen4's
Jinja template takes `off`, `low`, `high` and `xhigh` and refuses the rest -- `medium`, the
default of most harnesses, among them -- while its native encoder spells `off` as `none`;
Qwen3.8-27B's takes `medium` but not `high`; a mode's template can add efforts its model was
never given. A harness set up by hand gets this wrong, and the request that results is a 400.

So it is measured, never written down (`efforts.py`). When a fit keeps a configuration for a
slot, vLLM's GPU-less render server is started with what the intent would start with there,
and one conversation is rendered at
each effort, with nothing said about reasoning, and with `enable_thinking` false and true --
once with the configuration's own template and once with each mode's. That is the request
path a chat completion takes, so it sees what the engine sees: the renderer vLLM picks for
the architecture, the plugin's corrections to that choice, the pinned template, and vLLM's own
mapping of an effort onto `enable_thinking`. It reads no template, and so is the same for
one in Python. About ten seconds, cached by the configuration less its sizing, the templates'
pins and the software: measured again only when one of those changes, and so once for a
configuration however many slots keep it. It runs after the fit's trial is down and before
the next starts, since a render server loading beside a trial would disturb what it measures;
and it runs at the fit, not the first start, because a harness reads `/model/info` to set
itself up before the request that first starts an intent. What a fit did not measure -- a
configuration linked by hand -- is measured once its engine is up.

Comparing the token ids gives, for each template:

- **the efforts**: one name for each distinct rendering, in order. Efforts that render the
  same are one effort under two names, and a harness offered both is offered a choice that
  does nothing -- so it is offered one. Which name does not matter so long as the order holds:
  `high`, `medium` and `low` are preferred, being what harnesses most often send.
- **the default**: whichever renders as a request that says nothing does.
- **whether thinking can be turned off**: by `none`, or failing that by `enable_thinking`.

What a harness is told comes from these (`/model/info`). And the router rewrites a request
for an effort the configuration refuses, rather than relay it to a 400: to the next effort up,
else the next down -- never to `none` for one that asked for thinking -- and `none`, where the
renderer refuses it but `enable_thinking` false turns thinking off, to that. A harness's
default effort is seldom a choice its user made, and the nearest effort is a better answer to
it than an error. It applies after a mode's own default effort, which can be one the model
lacks too, and what was changed is named in `x-untwisted-applied`
(`reasoning_effort:medium->high`).

A configuration that renders nothing at all -- every case refused -- cannot answer any chat
request, and is reported as such. By reading vLLM's code, the FP8 Qwen4 the catalogue offered
until this day would have been one: vLLM's native encoder, which refuses the pinned template.

### What each model can do, said where harnesses look

Recorded 2026-12-26. `/v1/models` names models and says almost nothing else -- not whether
one calls tools, sees images or reasons, nor how long its replies may run -- so every harness
is told these by hand, and told wrong as often as not. LiteLLM answers it with `/model/info`
(and `/v1/model/info`): per model, its limits, `supports_function_calling`, `supports_vision`,
`supports_reasoning` and the reasoning efforts, `supported_openai_params`, its endpoints.
Harnesses read it -- Roo Code and OpenCode natively, the LiteLLM provider for Copilot Chat,
OpenCode plugins and pi's LiteLLM extension -- so the router answers it, at both paths, in
LiteLLM's shape (`model_info.py`), for every model a key may use and whether or not it is
running: tools from the configuration's tool parser, images from a multimodal checkpoint not
started for text alone, reasoning from its reasoning parser and the efforts measured for it
(above), the context as `/v1/models` already reports it. Each harness reads its own subset;
a field is left out where it is not known, since a harness guesses well enough at a field it
was not given and is misled by one given wrongly.

**The reply's budget is chosen, since vLLM has none.** Nothing short of the context limits a
reply, and a harness given no `max_output_tokens` guesses (8K, 16K, 32K, half the context,
0), while one given the whole context reserves it all for the reply. So it is a share of the
context with a cap -- 25% and 32768 tokens, a box setting an intent can override -- which
scales down with a short context, where a flat figure would not.

**`max_input_tokens` depends on who asks.** Most harnesses read it as the context, the reply
included, and keep room for the reply inside it. The Copilot provider reads it as the
prompt's budget alone, beside the reply's, and asks for the whole reply budget as
`max_tokens` on every request -- so told the context, it packs prompts that vLLM, which
allows prompt and reply together no more than the context, refuses near the end. Told the
context less the reply, it uses all of it. Either answer given to everyone is wrong for
someone: one makes the end of the context unusable for most, the other unsafe for this one.
It is told apart by its User-Agent, which it always sends and which cannot be overridden
(`model_info.INPUT_BUDGET_AGENTS`, each entry with the source that justifies it); an unknown
client gets the context.

`/v1/models` entries also carry what LiteLLM lists inline -- `mode`, `max_input_tokens`,
`max_output_tokens`, `supported_endpoints` -- and OpenRouter's `architecture.input_modalities`,
which harnesses that fall back to the plain list read. `litellm_params.model` is
`hosted_vllm/<name>`: present because Roo Code skips an entry without one, and not a name
any catalogue knows, so no harness fills in what it reads from elsewhere.

An intent linked by hand to a configuration is not measured until its engine first runs, and
until then is reported as reasoning without saying how.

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
| inference | `GET /v1/models`, `/model/info`, `/v1/model/info`; `POST /v1/` `chat/completions`, `completions`, `responses`, `messages`, `messages/count_tokens`, `embeddings` | allowed |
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
mid-session OOM); and any `uuid` in a request's content, which vLLM takes as a media item's
cache identity in place of its content's hash -- with it, another request's image can be
named without being sent (2027-01-01, `docs/design/inputs.md`). Content parts carrying
serialized tensors (`image_embeds`, `audio_embeds`, `video_embeds`, `prompt_embeds`) or
`image_pil` refuse the request outright. Removed fields are named in an
`x-untwisted-scrubbed` response header rather than silently. The engine is sent the router's own serialization of what it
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

### Seeing what a key's requests carry: a live tap, if ever

Recorded 2026-12-26, as a design kept for if the balance tips; not built. Wanting the raw
requests and responses is common -- a harness sending something odd, a rewrite that should
have happened, a model claiming its context held what nothing sent (opencode on Qwen3.8-27B,
the same day: a "pre-seeded tool result" with no tool call before it in the client's own
record). It is also a way to read people's conversations, which is the reason it does not
exist. If it ever does, it takes this shape, every part of which is there to keep it from
becoming the way someone's data leaves:

- **Authorized by the key, not by a login.** It lives on the key's status page (see
  "Progress the API cannot carry"), opened with the key's secret. An admin cannot open it:
  secrets are shown once and kept as hashes. What it cannot defend against is whoever has a
  shell on the box, who runs the router and can read anything; the aim is that the feature
  never widens that.
- **Nothing kept.** Forwarded to the page while it is open and enabled, and dropped when the
  page cannot keep up rather than buffered. Tapped bodies never reach an access or error log.
- **The client opts in, per request.** Only requests carrying a header the harness is set to
  send (`x-untwisted-tap`) are tapped, so a leaked key alone exposes nothing: without this, a
  key's leak escalates from using the models to reading every conversation on it, live.
  Harnesses take custom headers (opencode, the Copilot provider), and one line of config while
  debugging is when it is wanted anyway. An unstored tap only ever serves what can be
  reproduced, so being always available is worth little.
- **Bounded and visible.** Enabled for minutes, never indefinitely, and ended by closing the
  page; a tapped response says so in a header.
- **The page treats what it shows as hostile.** Model output and pasted prompts are
  adversarial by nature: shown as text only, never as markup, under a strict
  Content-Security-Policy -- or the tap becomes a way to attack whoever reads it.
- **Both sides of the router.** What the client sent and what the engine was given --
  scrubbed, a mode's defaults applied, efforts rewritten -- since the difference is often the
  point.
