# Choosing a quant by quality

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## Choosing a quant by quality

Recorded 2026-12-03. The guide's "what" starts with a base model, always; past that, a quant
can be chosen three ways, and the last two make the quant a **rule** the fit resolves rather
than a fixed choice:

- **exactly**: a quant and a revision, as now;
- **by bit rate**: a quant and a floor -- "4bpw or better" is a meaningful enough intent when
  nothing better is known;
- **by evals**: a use case, limits on the metrics that matter -- an absolute threshold, picked
  off a chart of what exists, or "no worse than" a reference (FP8, Q4_K_M) -- and which metric
  is "quality" in the priority order.

**Within one family.** Candidates of one rule share a family -- EXL3, FP8, ... -- not because
comparing families is wrong but because they serve too differently to fit together: one has
an expert cache and a disk tier, the other neither, and one measured start cannot predict the
other.

**The metrics**, as the model cards compute them: **scored KLD** -- KLD in excess of each
slice's noise floor, weighted across slices -- **fact retention** and the **confident error
rate**. The cards weight KLD one way per model, by whether its publisher positions it for agent
work; here the person says what they use it for, **chat** (real user prompts 0.8, agent
sessions 0.2: qbench's defaults) or **agentic** (0.3, 0.7). Bands for ties, to start: KLD
within 10% relative, retention and confident errors within their 95% interval. The numbers do
not always rise with bits -- turboderp's 3.50bpw Qwen3.8-27B keeps fewer facts than its
3.00bpw (0.852 against 0.899) -- which is the case for a rule by evals beside one by bits.

**Eval sets**, kept apart from the catalogue and published apart from the application, so they
can be kept current without a release: one per base model, qbench's own output (`qb_<slice>.json`),
every checkpoint scored and labelled for where it came from, `ref:<repo>@<revision>` -- no
model-card ladder of bare rungs, which only a card cares about -- and a manifest of the commit
each was scored at, so an eval of a revision since replaced reads as stale. Reference arms are
scored as untwisted serves them (with the plugin's serving-time embedding quantization).

*Step 1 built 2026-12-03* (`evals.py`; `GET /api/evals?model=`; settings `evals_repo`,
`evals_dir`). Eval sets are published as `yeasah/exl3-evals` (the plugin's docs/evalset.md): a
directory per base model, `<org>/<model>/`, with `eval.json` (the set's structure version --
one this does not know is refused, not misread -- and its base commit), `members.json` (each
member's repo, revision, commit, the last commit touching its weights, engine, sizes) and
qbench's rows; an `index.json` at the root. A set carries no slice weights: combining them for
a use is the reader's decision. The manager fetches a model's JSON files, never its traces,
and uses them for ten minutes; a local tree laid out the same stands in for one being
developed. Each member is tied to the catalogue quant it is -- its repo, ignoring case as the
hub does, and a revision its pattern matches, since several quants share a repo -- with that
quant's family from its own config, or to none, a reference the catalogue does not carry
(GGUF). **Stale means the weights moved**: a revision whose commit has moved is checked for the
last commit touching its weights (a GGUF quant's own files on main), so a branch that only
gained a README is not. Size is the cards' axis, the language model without embedding, encoder
or MTP head -- for yeasah's 4.00bpw Qwen3.8-27B, 12.28 GiB, as the facts make it from headers.
First read, Qwen3.8-27B: 35 members (43 less 8 uncalibrated baselines), every one tied, none
stale, in about two seconds. Next: the rule in requirements and the fit across a family's
candidates; then the guide's modes and charts.

*Step 2 built 2026-12-03* (`selection.py`; `select` in requirements; `choose.Variant`). The
rule, beside `quant`:

    select: {by: bits, min_bits: 4.0}                  # the intent's quant, at 4 bits or more
    select: {by: evals, family: exl3, use: agentic, rank_by: kld,
             limits: [{metric: retention, at_least: 0.95},
                      {metric: kld, no_worse_than: "ref:unsloth/Qwen3.8-27B-GGUF@UD-Q4_K_M"}]}

**Resolved when fitting**, never stored resolved: by bits, the hub's branches of the quant
that its pattern allows, the rate read from the branch name; by evals, every member of the
family within every limit, a reference found among every member of any family. A limit holds
within its band -- a KLD up to 10% over, a recall figure whose interval reaches it -- since
the figures are measurements. **A stale eval is kept**, its old scores flagged: quants are
rarely republished worse, and leaving one out most likely leaves out the winner.

**A slot out of reach is not started in** (2026-12-04, from use: a 27B rule fitted to a
half-card slot spent a series of starts finding nothing). Before any start, a slot whose
weights-on-the-GPU alone -- at the least of the quants allowed, with as much offloaded as the
intent permits -- exceed its budget is unrenderable, with the figure (`render.out_of_reach`).
Only that obvious case: the KV cache and overhead are estimates, and settling them is the fit's.

**What a start held corrects what was predicted** (2026-12-04, from use). Without an expert
cache, a KV type's capacity is predicted from the base's by bytes an element; nvfp4 on
Qwen3.8-27B held 7% less (61,952 tokens, predicted 66,382). Refused at 64K, the fit marked that
one point and tried the next step, 63K -- refused again, its confirming starts spent, the base
kept. Now every start's measurement -- its cache, or the context vLLM says it could hold when it
refuses -- rescales every prediction of its KV type, every quant's, and the longest context it
holds (60K, which the steps never offered) is offered where context is preferred.
The refusal's figure is a floor, not the capacity: it is vLLM's estimate of the longest single
request, rounded to its blocks -- 3,072 tokens on this hybrid model -- and the same memory, at
60K, then served a 63,421-token cache. So the correction is conservative by up to a block or
two (here 1K of context, 61,440 against 62,464); not worth a further start.

**A quant is downloaded before it is started** (2026-12-04, from use: a 9B fit on a 16 GiB
card chose 6.00bpw, not on the box, and its confirming start sat in the slot downloading until
it timed out at 600 s). A start whose weights are not all there -- every file the weight index
names -- fetches them first, through the same download a guide asks for, with its progress on
the stream, outside the slot and the start's timeout; a failed download fails that attempt
without an engine, once per fit; cancelling the fit leaves the download to finish.

**One start predicts them all.** The fit measures one quant -- the best that fits by the
estimate -- and predicts the others from it by their weights on the GPU, read from headers:
without an expert cache, KV tokens gained or lost at a token's cost; with one, VRAM taken from or given to expert
slots, and every expert scaled by the size of its experts. A token's resident time is taken
as the measured one's; the confirming start corrects it. A KV dtype short at the floor is
short for the quant measured, not for a smaller one; one a backend refuses is refused for all.
**"quality" is a priority** like the others, banded by its metric; what no priority settles
goes to the better quant. What is kept records the quant chosen and its scores, so a limit
raised past them stales the fit without the eval set; another change of the rule -- and a new
quant or eval, which needs the hub -- only makes a refit worth asking for. Surveys take the
rule too, and evaluate the whole grid of quant, dtype and context.

**A token's cost is bounded, not known.** First real run (Qwen3.8-27B, one 5060 Ti, 32K
context, retention at least 0.90): sixteen EXL3 quants across yeasah's and turboderp's
lines, resolved in two seconds; 4.00bpw measured (nvfp4 the only KV that held), the 5 and
6 bit quants left no room, the rest predicted. vLLM's KV memory moved by the weights almost
exactly -- 2.59 GiB to 4.18 for 1.56 GiB less of them -- but the tokens did not move at the
bytes a token the start averaged (2.59 GiB over its tokens: 81 KB in nvfp4), since that
counts the linear-attention layers' fixed state, nor at the headers' 32 KB fp8, which counts
none of vLLM's paging: a fp8 token cost 42 KB. Predicted 44K tokens for 3.50bpw with fp8,
started 60K. So each direction takes the pessimistic bound -- a larger quant loses tokens at
the headers' cost, a smaller one gains them at the average -- and a misprediction costs an
option, never a start that fails. Two measured quants would pin the real cost; a fit that
confirms another quant has them, and does not use them yet.

*Step 3 built 2026-12-03* (the guide's `QuantRule`, `QualityChart`; `POST /api/quants/select`;
`select` and `quants` in a survey's evaluation). The guide chooses a quant exactly, by a bit
rate floor within one quant, or by evals within a family: the eval set drawn as the cards draw
it -- size as served across, a metric up, KLD on a log scale -- the family in colour, filled
where the rule allows a quant and hollow where its limits leave it out, everything else grey to
compare with; **a click on a point makes it a limit** -- one of the family, "this value or
better"; any other, "no worse than" it -- and a limit is a dashed line. The manager resolves
the rule as it changes, so the chart and the count it allows are its answer, not the browser's.
**A survey resolves the broadest rule** -- the family without limits, or the lowest bit rate --
and each evaluation applies the rule as it stands, re-scoring the quants for its use and metric:
only a change of family, or of mode, needs another start. A survey measures a downloaded quant
where the rule allows one, since any predicts the rest. The grid gains a table of quants, best
first, each with the best it can do in the slot or why nothing; a row shows its grid, and a cell
chosen by hand makes the intent name that quant exactly. Seen on the first real survey: a quant
unscored for the use slipped past quality and won on KV precision -- unscored now ranks behind
every scored quant.

*Revised the same day, from the user's first use.* **Nobody knows what an SC is**: a rule is
upfront and across the whole family -- by evals where there is an eval set, else by bit rate,
which no longer needs a quant line chosen ("4bpw or better" of every EXL3 quant; `GET
/api/quants` lists each line's revisions, rates, downloads and family). Narrowing either rule
to some quant lines (`select.quants`), and one quant exactly, are under "advanced". The KLD
chart joins each line's points into a trace -- KLD falls smoothly with size -- and the recall
views stay points, too noisy for lines; a dragged box zooms. **A survey measures at a modest
context** (8K, or the floor if less), whatever the floor: a floor left at 128K from an earlier
draft had a survey find nothing to measure, when any start that holds predicts the rest and the
floor is a bound each evaluation applies. **A start short of memory rules out every later one
needing as much** -- a KV dtype as wide or wider, offloading no more -- where one that failed
otherwise rules out nothing: the fit had tried 4-bit KV, short, then 8 and 16-bit. **One fit at
a time, really**: two survey requests at once (a double click) both passed the check, since
reading the checkpoint lies between it and the task; the check and the start now hold a lock,
the button disables before anything awaits, and a trial whose name is taken gets its own. The
quant table says which quants are downloaded -- a download is part of what one costs -- and a
fit's or survey's first start prefers a downloaded quant.
