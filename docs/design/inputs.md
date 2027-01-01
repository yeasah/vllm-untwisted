# Inputs beyond text and images: audio, video, documents

Recorded 2027-01-01, as a research and design pass; nothing here is built but the scrub of
media uuids (below). The evidence is the
fork at `2f3e2a7db` (`vllm/multimodal/`, `vllm/entrypoints/chat_utils.py`), the facts the store
holds for the catalogue, and the state of the open document converters as of this date.

Images are served today as one feature with one knob: `vision` and `max_pixels`, rendered to
the image processor's own limit, with video and audio turned off so images are what the
profiler reserves for (`inputs.py`). This note extends that to audio and video, and adds a
third kind of input that is not a modality of the model at all -- documents, converted to text
before the engine sees them -- which needs a mechanism the router does not have yet: a
request transformation that renders the same prompt every time a conversation is resent.

## What the catalogue can take

From the store's facts, 2027-01-01:

| model family | image | video | audio |
|---|---|---|---|
| Qwen3.5 / 3.6 / 3.8 / 4, Ornith | yes | yes, through the vision tower | no |
| Muse-Glimmer-30B | yes | yes | no |
| Hy4-flash | yes | yes | no |
| Gemma 4 12B | yes | yes, 70 soft tokens a frame | **yes** |
| Gemma 4 26B-A4B, 31B | yes | yes | **no**, though the processor says yes |
| Mistral-Small-4 | yes | no | no |

So video is nearly free to offer -- every vision model in the catalogue but one takes it, with
no tower of its own -- and audio is one model.

**A modality is the tower's, not the processor's.** `facts_probe._processor` sets `audio` when
the processor has a feature extractor, and Gemma 4's 26B and 31B ship the family's shared
processor: both say audio, while their configs have `audio_config: null` and their part census
has no audio part. The 12B's census has one (its `parts.audio`, 4.9 MB stored -- small enough
to check that the plugin is not filing the rest of the audio encoder under vision). What a
checkpoint takes has to be read as: audio where the census has an audio part; video where the
processor has a video processor *and* the census has a vision part. The processor flags stay
as what they are -- evidence that a kind of input is parsed, not that it is served.

## One budget, set by the largest item of any modality

The constraint that `inputs.py` records for images generalizes, and it is the centre of the
design: vLLM's profiler reserves encoder memory for the **one modality whose largest item has
the most tokens**, and sizes nothing else. With images at 280 soft tokens and audio allowed at
750, Gemma 4's image limit moves nothing; with a 32-frame clip allowed, nothing else does.

So a configuration serving several modalities is sized by the maximum over them, and the fit
should treat them that way:

- **Each modality is a feature of its own, with its own bound** -- image pixels, audio seconds
  or items, video frames and frame pixels -- generalizing `vision`/`max_pixels` in
  `Requirements` to one entry per modality. `limit_mm_per_prompt` gets a count for each
  modality served and `0` for each the model parses but the intent does not want, which both
  refuses it and keeps it out of the profiler's choice.
- **The cost shown is the dominant item's.** The Use pane's one image knob becomes a row per
  modality the checkpoint takes, each with its bound and the tokens its largest item costs, and
  the row that sets the reservation marked -- since raising a bound on a non-dominant row costs
  nothing until it overtakes, and a user tuning images under a video budget should see that.
- **Per-prompt counts cost tokens, not reservation.** Four images in a prompt are four items'
  tokens against the context, but the encoder reservation is still one item's (the encoder runs
  an item at a time, with its outputs held in the encoder cache). What needs measuring is the
  encoder cache's size against the largest item -- vLLM sizes it to at least one item, and an
  item larger than the batched-token budget interacts with chunked prefill -- on this fork,
  before a video budget is offered that exceeds `max_num_batched_tokens`.

Everything sizing-related stays out of the client's reach as it is now: `mm_processor_kwargs`
and `media_io_kwargs` are already scrubbed, and video's loader merges request kwargs over the
engine's (`video.py`, `fps` and `num_frames`), so the scrub is load-bearing for video too.

## Audio

**Serving.** vLLM takes OpenAI's own `input_audio` part (base64 and a format) and its
`audio_url` extension (data, `http(s)`, or `file` URLs). Clients that send audio send
`input_audio`, so there is no translation to do for chat completions. The audio's bytes are
small enough -- a 30 s clip is ~1 MB of WAV -- that inline is the right transport.

**The budget is mostly fixed.** Gemma 4's processor caps an item at `audio_seq_length` tokens
(750), at `audio_ms_per_token` each; a longer clip is logged and cut, not refused. So the bound
a user sets is the count per prompt, and the choice is whether to serve audio at all -- which,
at 750 tokens against images' 280, makes audio the dominant item and raises the reservation
past what images alone cost. The facts probe should record `audio_seq_length` and
`audio_ms_per_token`, so the guide can say "30 s a clip" rather than "750 tokens", and the
router can say that a clip was cut: that a model heard only the first half of what it was sent
is the kind of silent failure the appliance exists to name. Reading a WAV or Ogg header for the
duration is cheap; a container needing a decoder is not, and is left to vLLM's warning.

**Advertised** as `supports_audio_input` in `/model/info` and `audio` in OpenRouter's
`input_modalities`. Transcription and translation (`/v1/audio/*`) stay refused: they are a
different surface, served only by models that implement them, and no catalogue model is
chosen for that.

**Needs a GPU**, after the KV work: Gemma 4 12B's profiled reservation with audio on and off,
at the image bounds the guide offers.

## Video

### The budget

An item is frames times tokens a frame, and both are bounded by the appliance:

- **Frames**: the loader's `num_frames` (32 by default) or `fps`, set through the engine's
  `media_io_kwargs` (`{"video": {"num_frames": N}}`). Gemma 4 samples at most 32.
- **Tokens a frame**: the video processor's own size limit, as with images -- Qwen2-VL's
  family has a video processor with its own `max_pixels` and merges frames in pairs
  (`temporal_patch_size` 2); Gemma 4 is fixed at 70 soft tokens a frame, so a 32-frame clip is
  ~2,500 tokens whatever is set.

A Qwen-family clip at 32 frames of 0.25 MP is 16 frame pairs of ~320 tokens: ~5,100 tokens, an
order past a 1 MP image, which makes video the dominant item for any intent that serves it.
`inputs.py` would gain a `video_limit(processor, frames, pixels)` beside `image_limit`, in each
processor's terms, and the guide one row (frames, frame size) showing the tokens a clip costs.

Two costs besides VRAM: a processed clip at that size is ~100 MB of float32 in vLLM's processor
cache, against the 0.5 GiB each copy is given, so clips are mostly served uncached and
re-processed on each turn that resends them (CPU and latency, not memory); and the tower's
activations over a clip are a larger working set than one image's, which the plugin's MLP
chunking bounds for the MLP and which needs measuring for attention.

**Needs a GPU**: profiled reservation and time to first token for a 32-frame clip on one
Qwen-family model and Gemma 4, at two frame sizes.

### The API: inline works; the shape clients send does not

The premise that vLLM wants URLs is partly out of date for this fork. `video_url` accepts
`data:` URLs, and `VideoMediaIO.load_base64` decodes a base64 container (or, for
`video/jpeg`, a comma-separated list of frames). What does not work is everything around it:

- **Nobody sends `video_url`.** It is a vLLM extension. OpenAI-shaped clients that carry
  non-image files send a `file` part (`{"type": "file", "file": {"file_data": "data:...",
  "filename": ...}}`, or a `file_id`), the Responses API an `input_file` part, and LiteLLM
  routes Gemini-bound video through `file` parts. vLLM parses none of these: its part parsers
  are `image_url`, `input_image`, `audio_url`, `input_audio`, `video_url` and the embeds types.
  So the router has to translate a `file` part by its MIME type -- `video/*` to `video_url`,
  `audio/*` to `input_audio`, `image/*` to `image_url`, `application/pdf` and the office types
  to the document pipeline below -- and refuse what it cannot place, by name.
- **Inline video is large, and conversations resend it.** A 50 MB clip is a 67 MB JSON string,
  which the router parses and re-serializes (deliberately -- see "Request bodies are scrubbed")
  and vLLM's API server parses again, on every turn of the conversation that contains it.
- **`http(s)` fetches are what `TODO: media-fetch` wants closed**, not a transport to lean on.

**Candidate: a content-addressed media store in the router.** On ingress, an inline media item
above a size threshold is written once to a store keyed by the SHA-256 of its decoded bytes and
replaced in the body with a `file://` URL into it; engines start with
`--allowed-local-media-path` set to the store, which vLLM confines to that directory
(`_load_file_url` checks the resolved path's parents). The body the router re-serializes and
the engine parses then carries a path, not the clip; the store is bounded by size, oldest first,
and an item evicted mid-conversation is simply written again from the next turn's copy. It
applies to images too, where a screenshot-heavy agent session resends megabytes a turn.

This is a transport change only. vLLM hashes a multimodal item by its decoded content (below),
so the prefix cache hits whether a clip arrives as `data:` or `file://`.

**Later: the Files API.** Clients that upload once (`POST /v1/files`) and cite a `file_id` send
no media after the first turn at all, which is the real fix for resending. It is stored state
owned by a key -- the same reason stored responses are refused until keys can say whose a
response is -- so it waits on that, and the media store is already the storage it needs.

### Found on the way: the media cache key was client-chosen

Every media content part accepts a `uuid` field, and vLLM uses it **in place of hashing the
content** (`ProcessorInputs.get_mm_hashes`; with processor kwargs set, it hashes the uuid with
them -- still not the content). That hash is the item's identity in the processor cache, the
encoder cache and the prefix cache's block keys. And with a uuid given, a part need carry no
media at all (`"image_url": null`): the uuid alone names a cached item. So a client that knew
or guessed another request's uuid could be served that request's image -- and ask the model to
describe it -- or, sending different media under it first, change what it meant. Images were
served with the router passing it through.

**Built 2027-01-01:** the router removes every `uuid` from a request's content (`messages`,
`input`), at any depth, and names it in `x-untwisted-scrubbed` as `content.uuid`. Setting it to
the content's SHA-256 instead would be safe, and would save vLLM hashing a clip twice, but
only once the router has the decoded bytes anyway (the media store above). Alongside, as
defence in depth, a request carrying `image_embeds`, `audio_embeds`, `video_embeds`,
`prompt_embeds` or `image_pil` parts -- by type, or by key, which is how vLLM reads an untyped
part -- is refused. vLLM refuses them unless an engine enables embeds, and no configuration
does, but the top-level `prompt_embeds` is already scrubbed for the same reason, and the part
forms should not depend on a flag staying off.

## Documents

### The converter

No catalogue model reads PDFs; the capability is the appliance's, offered to every model as
text. LiteLLM has a field for it (`supports_pdf_input`), which becomes true for every model
once the pipeline is enabled. The candidates, CPU modes only:

| converter | license | what it reads | CPU quality and speed | for this |
|---|---|---|---|---|
| [Docling](https://github.com/docling-project/docling) | MIT; layout and table models from the project | PDF with layout and tables, DOCX, PPTX, XLSX, HTML, images (OCR), more | CPU by default; the best of the layout-aware ones on CPU in third-party tests | **candidate** |
| [MarkItDown](https://github.com/microsoft/markitdown) | MIT | broadest: Office, HTML, EPUB, CSV, ZIP | fast; PDFs as the text layer only, no layout or tables | a fast path at most |
| [MinerU](https://github.com/opendatalab/MinerU) | AGPL-3.0 until 2026, then its own Apache-based license with conditions above a size threshold | PDF, strong on scientific layout | pipeline backend runs on CPU, 16 GB RAM stated minimum | heavy; non-OSI terms |
| [Marker](https://github.com/datalab-to/marker) | GPL-3.0 code; weights under a modified OpenRAIL-M with a revenue limit | PDF, EPUB, Office | good structure; slow on CPU | not shippable as a default |

Docling is the candidate because it is the only one that is permissive, layout-aware on CPU,
broad in formats, and maintained under a foundation (LF AI & Data), and because it ships as a
CPU-only service image (`docling-serve-cpu`) whose API is a converter and little else. Its
licenses -- and the layout and table models' own -- need confirming from the repositories at
the pinned release before anything ships; the table above is from third-party comparisons, which
disagree with each other on Marker's and MinerU's terms. Whatever runs sits behind the sidecar's
contract (bytes and a filename in, Markdown out), so swapping it is a container change.

What the pipeline does not do at first: OCR of scanned pages (slow on CPU, and the wrong tool
when the model has vision -- a scanned page is better sent as an image, which is a later
transform of its own), picture description (which is a model call), and embedded images in the
output (data URIs in Markdown are tokens for nothing; stripped).

### Out of process, in a container of its own

`platform.md` puts everything in one container, and its reason is GPUs: engines in separate
containers would each believe they owned the card, with nothing arbitrating. A CPU-only
converter holds no GPU, so the reason does not reach it, and isolation is the point of it. So
in the appliance's compose, the converter is an adjacent container, and the single-container
rule is restated as what it was: one container *for what holds a GPU*.

What the isolation has to assume is that a document is hostile and the converter is not
hardened against it -- PDF rendering is PDFium, in C++; Office formats are ZIPs of XML (zip
bombs, entity expansion); HTML and DOCX can name remote resources. The converter is given
nothing worth taking:

- **No network but the router.** An internal compose network with no egress (`internal:
  true`), so a document that names a URL -- and docling-serve's own `http_sources` -- reaches
  nothing. Remote services off (`enable_remote_services` false) anyway, so a failure of the
  network rule is not the only one.
- **No secrets, no state.** No Hugging Face token, no store, no cache; models baked into the
  image at build and the hub offline at run. The converted-text cache lives on the router's
  side, so a compromised converter cannot reach earlier documents through it.
- **Contained.** Non-root, read-only root filesystem with a tmpfs for scratch, all
  capabilities dropped, `no-new-privileges`, the default seccomp profile, and limits on memory,
  CPU and processes -- with a page limit, a byte limit and a wall-clock limit on every request,
  enforced by the router (which kills and replaces the worker on a timeout) as well as set in
  the converter.
- **One trust domain for what is in flight.** Documents being converted concurrently share the
  converter's processes, so a document that compromised it could read another in flight.
  Process-per-document removes that at the cost of loading the layout model per request; the
  candidate is worker recycling (a fresh process after N documents or on any crash), revisited
  if the box is ever shared by people who should not see each other's documents.

The converter's output is untrusted too, in the one way it cannot be made safe: a document's
text reaching the model is a prompt-injection channel, exactly as if the user had pasted it.
That is inherent in the feature, and the router's first duty is not to widen it -- the output
goes in as text parts, never into a system prompt or a template variable.

One part of it can be narrowed, though: **text the model reads and a person viewing the
document never sees.** Most formats can carry it, by accident or on purpose -- white or
zero-size text, text under an image or outside the page box, hidden spans and runs in HTML and
Office, invisible text layers over a scanned page, PDF optional content turned off,
speaker-notes and comments, zero-width and bidirectional-control characters. A person who
checked the document before sending it has checked something the model is not shown. Only the
converter knows where text sat and how it was drawn, so this depends on what its API and output
can say: where it reports an element's visibility, colour, size and position, the appliance can
drop what is invisible or mark it as such; where its output is Markdown alone, the most that
can be done afterwards is removing invisible Unicode. Which of those Docling's document model
carries is a question for the prototype. What is dropped is said, as everything transformed is
(below) -- silently editing a document is its own kind of surprise.

In development, where there is no container (`platform.md`), the converter runs as a child
process in a venv of its own, as engines do, with resource limits and -- where `unshare` or
bubblewrap is available -- no network namespace; where neither is, it says so rather than
pretending to the container's properties.

### Which clients send documents, and how

| API | document part |
|---|---|
| Chat completions | `file` with `file_data` (a base64 data URL and a filename), or `file_id` |
| Responses | `input_file` with `file_data`, `file_id`, or `file_url` |
| Messages | `document` with a `base64` source, or `text`, or `url` |

vLLM parses none of them. Each becomes text parts in the position the document held; URL forms
are refused under the same rule as `http(s)` media, and `file_id` waits on the Files API.

## Prefix-stable request transformation

Converting a document is expensive, and conversations resend it every turn. What makes that
correct as well as affordable is a property the router has to guarantee for every rewrite of a
request's content: **the same input renders the same prompt, every time it is sent** -- or turn
N+1 misses the prefix cache for everything from the document on, and pays prefill for the whole
conversation again. The mode rewrite already has this property, by being a pure function of the
request and the mode. Documents, part translation and the media store each need it, and so do
rewrites not yet designed; so it is a mechanism, not a feature of the document path.

A **transform** is a named, versioned rewrite of a content part. The router's rules for them:

- **Pure in its inputs, and its inputs are content.** A transform's output depends on the part's
  bytes, its own version and its options -- never on time, on which key sent it, or on anything
  else in the conversation. What the transform knows about the appliance (the converter's
  release, the options) is part of its version.
- **Memoized by content.** Keyed by SHA-256 of the canonical part, the transform's name, version
  and options, and kept on the router's side, bounded by size with the oldest evicted. For a
  deterministic transform the memo is only a cache; for one that is not quite -- a layout model's
  float reductions on CPU threads can differ by run -- the memo is what makes it stable, for as
  long as it holds the entry. So the memo for documents is kept for days, not minutes, and
  eviction is the only way a conversation's prefix changes.
- **An evicted entry is made again, not refused.** A conversation revisited after its entry is
  gone is transformed afresh, and may render slightly differently. Refusing it instead would
  leave the user no practical way to continue the conversation, to protect a prefix cache that
  is long gone anyway; and a document converted a second time differs from the first, if at all,
  by little enough that a capable model reconciles it with the replies already on record.
- **Applied to the whole conversation, every request.** The router stays stateless per request:
  each request's every message is transformed, history included, and the memo makes history
  cheap. Transforming only "the new turn" would need the router to know which turn is new, and
  would render differently from a conversation resent from scratch.
- **An upgrade does not rewrite history.** A converter upgrade is a new version, so new
  documents get it; an entry made by the old version is still served for the same bytes until
  it is evicted, so a conversation in progress keeps its prefix across the upgrade.
- **Fails closed, never different.** If a transform cannot run -- the converter is down, a
  limit is hit -- the request is refused with the reason (a 429 where a retry could work, 503
  where it could not), never sent on with a placeholder: a placeholder on a turn that
  succeeded before would silently change what the model was shown. Running again after an
  eviction is not this: it shows the model the document, where a placeholder shows it nothing.
- **Named.** What was transformed is listed in `x-untwisted-applied`, as modes' defaults are
  (`file:pdf->text:docling-2.x`), so a harness's oddity can be told from the appliance's.

They run after the scrub and before a mode is applied, in a fixed order: part translation
(`file` to the engine's own part types), then conversion (documents to text), then the media
store (inline to `file://`). The first is in-process and cheap; conversion is the first that
is out of process and slow, and a large document's first conversion -- minutes, on CPU, for
hundreds of pages -- is a wait that `TODO: request-progress` should be able to name.

Other rewrites this is the shape for, when they are wanted: downscaling an image to the
configuration's bound before vLLM does (saving the upload and the processor's work, with a
pinned resampler so it is stable); a scanned page sent as an image to a vision model; stripping
prior turns' reasoning where a template expects it gone.

## Order of work

Not all of it waits on GPUs; the KV work holds them, and holds uncommitted edits to `render.py`
and `requirements.py`, so what touches those waits too.

1. **Done, router only:** `uuid` stripped and the embeds part types refused (2027-01-01).
2. **Modalities as features** (`TODO: audio-input`): per-modality bounds in `Requirements`,
   `inputs.py` and `render.py`; modality read from the tower, not the processor; the Use pane's
   rows; `/model/info` and `input_modalities`. Audio first, for one model, then the profiler
   measurement on Gemma 4 12B.
3. **Video** (`TODO: video-input`): the frame bounds, then the router's `file`-part translation
   and the media store -- built as the first two transforms of `TODO: request-transforms`, so the
   mechanism exists before the expensive transform arrives.
4. **Documents** (`TODO: document-input`): the converter container and its contract, the memo,
   and the three APIs' document parts.
