# Experience is reviewed when a session ends, and weights are the last place it goes

Recorded 2026-12-07. A proposal; nothing here is built.

untwisted sees every request a client makes, and most boxes it runs on are idle for
much of the day. That puts it in a position to do something no client can: review what
happened in finished sessions, keep what was learned, and offer it back -- as memory a
client can query, as a block injected into requests, or, last and least certainly, as an
adapter trained overnight. The idea started as the last of those alone. Most of the
reasoning below is about why it should not be the first.

The whole of it is opt-in, per API key. Every form it takes either rewrites requests or
changes what a model does without being asked, and nothing that does either is on by
default.

## Review a session when it goes idle, not a request when it completes

A completed request shows what the model did, not whether it worked. That evidence
arrives in the next turn -- a tool error, a failed test, a user saying "no, that's
wrong" -- so a reviewer handed one completion is grading the work without the answer
key, and will mostly find it fine.

A session is reviewed instead once no request has extended its prefix for some minutes,
using the longest prefix. That prefix holds the outcomes, it costs one review instead of
one per turn, and a queue of idle sessions is a fairer sample than "whatever completed
while no review was running".

## The reviewer is the frozen base model, so it sees a compacted transcript

If the reviewer runs with the adapter its findings train, each generation's mistakes are
the next one's ground truth. The reviewer is always the base model without the adapter,
and each night's adapter is trained from the base on the whole curated set, never on
top of the last one. That cuts the recursion.

It has a price: vLLM keys prefix-cache blocks by LoRA, so a session served with the
adapter shares no cache with a review on the base, and a long prefix is a full prefill.
The transcript is made short before the base model reads it, in two passes:

- **Mechanical compaction**, from the request structure the router already has. User
  turns are kept whole: corrections are the best outcome signal there is, and they are
  short. Tool calls are kept, and tool results kept as head, tail, exit status and
  errors -- the nearest thing to ground truth. Assistant reasoning is dropped or cut
  hard: it is the model's own account of itself, the most self-serving part of the
  transcript and usually the largest.
- **Pointing**, by the model that served the session, on its still-warm prefix: the
  top N turns that mattered, each with a reason (`correction | failure | insight |
  fact`), and a scope (`general | language | tool | project | session`) with one short
  line on what the scope is. Guided decoding holds it to a schema, so it costs a few
  dozen decoded tokens. It may choose what is looked at but cannot rewrite any of it:
  the turns it names are copied verbatim.

What is known of scope mechanically is recorded beside the model's account: the API
key, and a hash of the system prompt, which identifies the harness and its setup more
reliably than anything at the API level says outright.

Whether compaction alone is enough, and whether pointing earns its pass, depends on
prefill throughput and prefix length, and is decided per session by measured numbers.
A session served on the base model -- the control arm below -- is already warm for the
reviewer, and costs almost nothing to review in full; those reviews are also the check
on how much compaction changes what is found.

The reviewer reports in short questions with correct and incorrect answers: assumptions
that led to bad outcomes, insight that led to good ones, facts learned, understanding
overturned.

## Triage sorts by scope, and memory comes first

An overnight pass consolidates the day's findings: duplicates merged, contradictions
linked, each item counted against the distinct scopes it was independently found in.
An item found in one scope is memory for that scope. Only an item found in several
scopes and contradicted in none is a candidate for anything wider.

Most of what review finds is fact-shaped, and facts are what an adapter is worst at.
Fine-tuning on facts the model did not know makes it more willing to invent things
generally (Gekhman et al., 2024); a fact learned from a short question answers that
question rather than informing other work; and most facts here are local and expire --
a build system, a file layout, a preference -- which weights cannot scope and cannot
cleanly forget. So the store is the product, and the adapter is one possible consumer
of it.

The store is an off-the-shelf memory or retrieval system embedded in the container,
chosen for a metadata model that takes arbitrary fields: scope, provenance (session and
turns), how often an item was retrieved ahead of a success or ahead of a correction,
confirmations, contradictions. Consolidation stays ours. Any extraction the product does
on its own is turned off, or pointed at the box's own model; otherwise it is a second,
unreviewed pipeline, possibly calling out.

## Three ways to reach the store

| Mode | How | Opt-in |
|---|---|---|
| Explicit | MCP over HTTP, or a REST API described by a `skill.md`; the harness owns the tool loop | the user configures their harness |
| Transparent | a memory block chosen at a session's first request, then frozen | per-key policy |
| Implicit | an adapter, holding only items promoted to it | per-key policy |

**Explicit.** Retrievals appear in the transcript like any tool call, so nothing is
hidden. Setup is the cost -- too many harnesses want hand-written JSON to an undocumented
schema -- so the box generates the snippet for each harness it knows, with URL and key
filled in, and authenticates with the key the client already has. The `skill.md` form
needs nothing but a shell and curl, and is a first-class route, not a fallback.

**Transparent.** A block chosen once and held fixed for the session, at a stable
position after the system prompt, costs one cache miss per session and needs nothing of
the harness. What it gives up is the model deciding mid-task what to look up. The
alternative, injecting a tool the harness does not know and running its loop inside one
response, hides turns the harness never sends back: the model loses what it retrieved
and the cache no longer matches the history. It is built only if replay shows the frozen
block losing clearly to retrieval on demand. Either way, what was injected is named in a
response header.

**Implicit.** Below.

Because retrievals are visible, review can judge memories by outcome: one retrieved in
sessions that then hit corrections is demoted or flagged, one retrieved ahead of clean
successes is reinforced. That loop runs on what happened rather than on the model's
opinion of itself, and it is how stale project facts leave the store.

## The adapter holds what would be retrieved every time

Memory costs context on every request; an adapter costs none. That is its whole case,
and it sets the rule for promotion: an item moves from the store to the adapter only once
it is general enough that it would otherwise be injected always. The test is replay with
the item in memory against replay with it in the adapter and out of memory -- promoted if
quality holds and context shrinks.

What trains well is procedural, not factual: what to check first, which tool misleads
and how, when to go and look something up. The best training data for it is not
reworded questions but the real trajectories. A recorded incorrect assumption names the
turn it happened in; the transcript truncated before that turn, with what was done as
rejected and what should have been done as chosen, is a preference pair in real context,
for DPO or KTO. Plain fine-tuning cannot learn from a wrong answer, only repeat it.
Positive items alone go to SFT.

The adapter can also teach use of the explicit tools -- when to retrieve, what to ask for
-- so their descriptions stay short. That ties it to the tools' interface: the schema is
versioned with the adapter, and a schema change retrains or drops it.

## Provenance, and whose experience it is

Anything in a context can phrase itself as a fact learned: a web page, a README, a
tool's output. Today an injection lasts a session; this would make it permanent. So a
lesson is accepted only when tied to an outcome that cannot be forged -- a test passed, a
command succeeded, the user confirmed -- never on a claim that came from content in the
context.

The store and the adapter belong to one API key by default. Sharing either across keys
can surface one user's context to another, and is allowed only with a loud warning.

## What it needs of the box

- **Training against the served weights.** Served models are EXL3, which is an inference
  format; nothing backpropagates through its dequantisation. Training is QLoRA in nf4, or
  against bf16 where that fits, and keeping a 16-bit reference copy is acceptable. That is
  three approximations of one model, so the adapter is always evaluated on the EXL3
  engine that serves it, and the two training bases can be compared there.
- **Dense models first.** LoRA on expert layers is in progress; until it lands an MoE
  adapter is limited to attention.
- **Idle time.** Training evicts the served model or shares the card with it, which is a
  scheduling feature of its own. A box busy around the clock is not a candidate.

## Evidence before belief

Without measurement this is one more thing people swear by. From cheapest and weakest:

1. **A held-out quiz** from the collected questions. Passing it shows memorisation and
   nothing else; it is necessary and nearly uninformative.
2. **Replay at the point of decision.** Some recorded incorrect assumptions are held
   out; each transcript is cut before the bad turn and continued with and without the
   memory or adapter, and a judge -- the base model, or another -- decides whether the
   mistake recurred. This tests the actual claim: a mistake seen before is avoided in a
   situation not trained on. The pipeline produces these cases as it runs, and the same
   harness evaluates memory and adapter alike.
3. **Drift:** perplexity on held-out recent traffic from the same key, and a small fixed
   general benchmark. Cheap and sensitive, and the first place damage shows.
4. **Controls:** memory alone with no adapter, and an adapter trained on as much
   unrelated data. If memory alone gets the gain, the adapter has not earned its cost; if
   the unrelated adapter does, the gain came from fine-tuning at all, not from what was
   learned.
5. **Online A/B** on correction rate, tool error rate, turns to completion. For one user
   these are noisy and slow to reach significance -- possibly months -- and a week of them
   means nothing.

LoRA trained on small data learns little and forgets little (Biderman et al., 2024), so
the likely failure is not a model wrecked by its own feedback but one that changes
nothing measurable, or grows confident about one domain. Both are invisible without the
above.

So the order of work is:

1. Review and the scoped store only, read by hand for a while. If the reviews are not
   useful as text, they will not be useful as training data, and that is learned before
   any training exists.
2. The replay harness, built from what step 1 collected.
3. Training, deployed only on a replay gain, no drift, and a margin over both controls,
   with the previous adapter kept for rollback.

## Speculative: an advisor of hunches, not judgements

Recorded the same day, further from anything buildable.

Much of what experience gives a person is not recall and not judgement. Some structure
feels wobbly in a context because it bit a few times too many; some pattern feels good
because it worked. These cannot be recited or justified, they need no deep knowledge of
the domain, and they come first: the impulse prompts the recall or the research. The
model for it is the vague, unaccountable thing a user sometimes says -- not the
instruction, but "this feels that-ish" -- where drawing one line changes everything.

The proposal is an adjunct advisor that says only that: asked at each turn what the
situation feels like, it offers an association, with no reason given and none needed. It
is not a critic. It has no notion of how well things are going and is not asked to
judge; it only has to be insightful often enough to be worth hearing. The serving model
is left untouched and keeps its whole capability, and is the one that decides whether a
hunch is worth acting on.

**Narrowing is the training, and forgetting is the point.** A model is mostly
associations already, drawn from a ridiculously broad corpus. What the advisor needs is
those associations narrowed to what is relevant to the work actually done on this box.
That is what continued plain language-model training on the box's own transcripts does:
no labels, no labeller, no judgement, just next-token prediction over experience. The
associations it strengthens are the ones the work keeps exercising, and the ones it
weakens are the rest -- the forgetting that is fine-tuning's usual failure, here wanted,
in a model whose structure is expendable. A small model, with less to begin with, suits
it. Outcomes are in the transcripts, after the moments that led to them, so whatever
tends to come before trouble is absorbed without anyone writing down that it did.

**The long view comes from the advisor reading its own record.** A person corrects their
hunches by regarding them over time -- that feeling again, and last time it came to
nothing -- by the same process that produced them, not a separate judge. The advisor can
do the same without critics all the way down: its hunches are spliced into the box's
copy of each transcript, where the harness never sees them, so the next round of training
reads each hunch followed by what the serving model did with it and what came of it. The
association between a kind of hunch and its consequences is learned like any other.

That also changes what happens when advice works. Caution that prevented a failure would
teach a judge that all was well; here the transcript shows the hunch, the check it
prompted and what the check found, so the hunch is reinforced rather than unlearned.

What it would still have to get right:

- **Grounding.** A model trained on its own output can collapse into its own
  idiosyncrasies, and fast: small models in an earlier, unrelated experiment developed
  coherent, detached personal mythologies about their relationship to their tools,
  stopped calling the tools in favour of inventing plausible results, and compounded
  each invented success into a stranger plan. The antidote is novel content from the
  world -- tool results above all, users a little -- and its share of the corpus is known
  at all times, mechanically, from message roles. Only tool-role content the harness
  actually returned counts as world; anything the model wrote, including its own claims
  about results, does not. The release valves, in order of bluntness: the loss weight on
  hunch tokens (starting at 0: hunches are context, never targets, so what the advisor
  says is shaped only by real experience), then redacting model-written content from the
  training copies until the world's share recovers. The signs are cheap to watch:
  hunches converging on stock phrases; hunches whose referents are not in the
  transcript, which is detachment measured directly; and hunches about the advisor
  itself or its relation to its surroundings, which is that earlier failure's first
  symptom.
- **Presentation.** Models are suggestible. A hunch is injected labelled as what it is --
  an unreliable association from a side channel -- and the advisor is sampled for it
  rarely enough that it is not a constant murmur.
- **Evidence.** Replay at the point of decision, with and without hunches. The controls
  are the same small model unadapted (if its hunches do as well, narrowing did nothing),
  hunches drawn from someone else's transcripts (if those do as well, any interruption
  helps, not this one), and the advisor trained with hunch-token weight 0 against one
  above it (if they do as well, the self-record adds nothing beyond the narrowing).
- **Cost and latency.** It runs on every turn, but in the gap: it can start the moment a
  response completes, while the harness runs tools, and be finished before the next
  request, short only of the tool result. Its own prefix cache stays warm across a
  session, and it reads the compacted transcript, since small models handle long
  contexts poorly. Injected at the tail of the latest message, which the harness never
  sends back, it costs the next turn almost none of its cache.

It reuses compaction and replay from above and needs nothing of review, triage or the
store: its training data is the raw transcripts. That makes it independent of the memory
pipeline -- and, needing no labeller at all, possibly the cheaper of the two experiments.
