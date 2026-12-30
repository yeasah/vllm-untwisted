"""Measuring a speculator on a running engine: replies streamed and timed from their first
token, each stream its own prompt, after a fill of context if asked -- and of what the
drafter proposed, how much was kept at each draft position, by vLLM's counters' growth.

What `untwisted spec-sweep` measures with, and a fit measures a speculator's start with.
"""

from __future__ import annotations

import asyncio
import functools
import gzip
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

#: What a speculator is asked for: a long reply, the same each time -- and no length asked for
#: in words. Asked for "about 1024 words", Qwen3.8-27B wrote its story as it thought, then
#: copied it out word by word, counting ("In2 the3 kitchen,4"): text already in context, the
#: easiest a drafter will see, and DFlash2 kept 5 tokens a step where prose written once kept
#: 2.5 (the user's sweeps, 2026-12-26). The reply's length is `max_tokens`' to bound.
SPEC_PROMPT = ("Write a detailed account of how a lighthouse keeper on a remote island prepares "
               "for a winter storm, hour by hour.")
#: Concurrent streams each ask their own: the same reply on every stream would route every
#: token through the same experts, and price a batch's expert traffic at one stream's.
SPEC_PROMPTS = (
    SPEC_PROMPT,
    "Write a detailed account of how a small bakery gets through its busiest morning of the "
    "year, from before dawn to the last loaf.",
    "Write a detailed account of how a river ferry crew handles a day of spring flooding, "
    "crossing by crossing.",
    "Write a detailed account of how a mountain hut warden prepares for a party of climbers "
    "caught out by an early snowfall.",
)
#: The context a deep point is measured at: a novel, in the public domain (`data/README.md`).
NOVEL = Path(__file__).with_name("data") / "pride_and_prejudice.txt.gz"
#: What is asked of it: about what was read, as the plugin's own bench asks for an analysis
#: of a novel -- a realistic prompt, and a reply that depends on it (the user, 2026-12-23).
FILL_TASK = "Summarize the story so far, then say what you think happens next."
#: What a point's warm-up asks of each prompt before anything is timed: enough to decode a
#: few drafts' verifies.
WARM_TOKENS = 16
#: Asked of every request measured, by the names reasoning templates take it under: no
#: thinking. A thought stream's note-taking -- a story copied out counting its words, an hour
#: by hour list restated -- is a drafter's easiest text, and how much of it there is, and of
#: what, is the model's whim: DFlash2's acceptance moved from 2.5 to 5 tokens a step on it
#: (the user, 2026-12-26). Without it, what is measured is the drafter on content -- and,
#: note-taking being easy, low if anything for an intent that thinks.
NO_THINKING = {"enable_thinking": False, "thinking": False}
#: How much of a reply is kept with its figures: enough to see a loop in.
SAMPLE_CHARS = 400
#: Tokens a word of prose comes to, about: a fill is sized by it where the engine cannot
#: count -- its prompt's tokens, as the engine counted them, are kept beside it.
FILL_TOKENS_PER_WORD = 1.3
#: vLLM's counters of what the drafter proposed and what was kept, by draft position.
SPEC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
SPEC_VERIFIED = "vllm:spec_decode_num_verified_tokens_per_pos_total"

@functools.cache
def _novel() -> list[str]:
    return gzip.decompress(NOVEL.read_bytes()).decode("utf-8").split("\n\n")


def fill_text(tokens: int, start: float = 0.0) -> str:
    """About `tokens` of a novel's text, whole paragraphs, from a share `start` of the way
    through it -- wrapping round to its beginning: a real document at that depth, rather
    than noise a model may only echo. Another `start` for each stream at once: the same text
    on every stream would route every token through the same experts."""
    if tokens <= 0:
        return ""
    paragraphs = _novel()
    want = tokens / FILL_TOKENS_PER_WORD
    out, words, at = [], 0, int(start % 1.0 * len(paragraphs))
    while words < want and len(out) < len(paragraphs):
        para = paragraphs[(at + len(out)) % len(paragraphs)]
        out.append(para)
        words += len(para.split())
    return "\n\n".join(out)


def ask(fill: int, stream: int, streams: int, tokens: int) -> str:
    """What one stream of a point asks: with no fill, its own writing prompt; with one, a
    part of the novel of its own and a task about what it read. No length in words -- the
    reply's `tokens` bound it (`SPEC_PROMPT`)."""
    if not fill:
        return SPEC_PROMPTS[stream % len(SPEC_PROMPTS)]
    text = fill_text(fill, stream / max(streams, 1))
    return f"Read the following text:\n\n{text}\n\n{FILL_TASK}"


def spec_positions(metrics: str) -> tuple[list[int], list[int]]:
    """Accepted and verified draft tokens by position, from an engine's /metrics text."""
    found: dict[str, dict[int, float]] = {SPEC_ACCEPTED: {}, SPEC_VERIFIED: {}}
    for line in metrics.splitlines():
        for name in found:
            if line.startswith(name + "{"):
                m = re.search(r'position="(\d+)"', line)
                if m:
                    found[name][int(m[1])] = found[name].get(int(m[1]), 0) + float(line.split()[-1])
    n = max([*found[SPEC_ACCEPTED], *found[SPEC_VERIFIED], -1]) + 1
    return ([int(found[SPEC_ACCEPTED].get(i, 0)) for i in range(n)],
            [int(found[SPEC_VERIFIED].get(i, 0)) for i in range(n)])


async def stream_reply(direct: httpx.AsyncClient, served: str, content: str,
                       tokens: int, thinking: bool = False) -> dict:
    """One reply, streamed: when its first token came and its last, and how many -- its
    decode timed apart from its prefill, which at a deep fill is seconds."""
    import time as _time
    began = _time.monotonic()
    first = end = None
    made = prompt = 0
    sample = tail = ""
    text: list[str] = []
    async with direct.stream("POST", "/v1/chat/completions", json={
            "model": served, "temperature": 0, "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True},
            **({} if thinking else {"chat_template_kwargs": NO_THINKING}),
            "messages": [{"role": "user", "content": content}]}) as reply:
        if reply.status_code != 200:
            return {"error": (await reply.aread()).decode(errors="replace")[:500]}
        async for line in reply.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            # A token of thinking is a token: reasoning streams apart from the answer.
            said = "".join(str((c.get("delta") or {}).get(k) or "")
                           for c in chunk.get("choices") or ()
                           for k in ("reasoning_content", "reasoning", "content"))
            if said:
                end = _time.monotonic()
                first = first or end
                text.append(said)
                if len(sample) < SAMPLE_CHARS:
                    sample += said
                tail = (tail + said)[-SAMPLE_CHARS:]
            if chunk.get("usage"):
                made = chunk["usage"].get("completion_tokens") or made
                prompt = chunk["usage"].get("prompt_tokens") or prompt
    return {"tokens": made, "prompt_tokens": prompt, "began": began,
            "first": first, "end": end, "sample": sample[:SAMPLE_CHARS], "tail": tail,
            "text": "".join(text)}


def agreement(texts: list[str], ref: list[str]) -> float | None:
    """How much of each reply is the reference's before they first differ, as a share of the
    longer, averaged over streams: 1.0 the same reply. Speculation is lossless -- greedy, a
    drafter changes how fast, never what -- so short of 1.0 is either batch numerics, which
    flip a token late, or a fault, which flips it early: turboquant with a drafter gave
    "dramatically wrong output" (the user, 2026-12-23). Compare it against a type's own: fp8's
    with and without a drafter is the floor numerics alone leave."""
    if not texts or not ref or len(texts) != len(ref):
        return None
    shares = []
    for a, b in zip(texts, ref):
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        shares.append(n / max(len(a), len(b), 1))
    return round(sum(shares) / len(shares), 3)


async def measure_point(direct: httpx.AsyncClient, served: str, streams: int, fill: int,
                        tokens: int, thinking: bool = False) -> dict:
    """One point of a sweep: `streams` replies at once, each its own prompt after `fill`
    tokens of context -- the decode rate of them all, and of what the drafter proposed in
    them, how much was kept at each position (its counters' growth over the point)."""
    asks = [ask(fill, i, streams, tokens) for i in range(streams)]
    # Warmed first, nothing timed cold: FlashInfer builds a kernel for each draft length's
    # verify on first use, minutes of it inside the first decode -- DFlash2 at 0.82x at 32K
    # where it was 1.29x warm (the user, 2026-12-24). And the prompts are then cached: the
    # timed replies' prefill all but free.
    warm = await asyncio.gather(*(stream_reply(direct, served, a, WARM_TOKENS, thinking)
                                  for a in asks))
    before = spec_positions((await direct.get("/metrics")).text)
    got = await asyncio.gather(*(stream_reply(direct, served, a, tokens, thinking)
                                 for a in asks))
    after = spec_positions((await direct.get("/metrics")).text)
    point = {"concurrency": streams, "fill": fill}
    if failed := next((g["error"] for g in got if g.get("error")), None):
        return {**point, "error": failed}
    # Each stream's decode, from its first token: summed, what the streams decode at once.
    rates = [(g["tokens"] - 1) / (g["end"] - g["first"]) for g in got
             if g["first"] and g["end"] and g["end"] > g["first"] and g["tokens"] > 1]
    accepted = [a - b for a, b in zip(after[0], before[0] + [0] * len(after[0]))]
    verified = [a - b for a, b in zip(after[1], before[1] + [0] * len(after[1]))]
    drafts = verified[0] if verified else 0
    return {**point, "tokens": sum(g["tokens"] for g in got),
            "prompt_tokens": max(g["prompt_tokens"] for g in got),
            "tokens_per_s": round(sum(rates), 1) if rates else None,
            "per_stream": round(sum(rates) / len(rates), 1) if rates else None,
            # The warm-up's: the timed replies' prompts were cached by it.
            "prefill_s": round(max(g["first"] - g["began"] for g in warm if g.get("first")), 2)
            if any(g.get("first") for g in warm) else None,
            # Every stream's whole reply: greedy, so a speculator's should be the plain
            # start's (`agreement`) -- turboquant's with a drafter was not (2026-12-23).
            "texts": [g.get("text") or "" for g in got],
            # How a reply began: a drafter's figures too good to be true beside a reply
            # caught in a loop are the loop's, not the drafter's.
            "sample": got[0].get("sample") or "",
            # And how it ended: a reasoning model drafting its answer as it thinks, then
            # writing it again, gives a drafter the second copy all but free -- Qwen3.8-27B's
            # DFlash2 kept 2.48 tokens a step in prose written once, 5 where replies ran long
            # (the user's sweeps, 2026-12-26).
            "tail": got[0].get("tail") or "",
            "accepted": accepted, "verified": verified,
            # Of the drafts, how many kept each position: the rate a longer draft is
            # worth having for.
            "per_position": [round(a / drafts, 3) for a in accepted] if drafts else [],
            "mean_accepted": round(1 + sum(accepted) / drafts, 2) if drafts else None}


#: A fit's probe of a speculator: a reply at no context, and one at depth -- half the
#: intent's context, at most this many tokens, so a fit does not spend minutes prefilling.
#: 1,024 tokens, some 300 steps: at 256, acceptance moved a tenth between two starts of one
#: configuration, as much as a choice of draft length (the user, 2026-12-26).
PROBE_TOKENS = 1024
DEEP_FILL_MAX = 32768
#: Too little context for depth to tell anything: no deep probe.
DEEP_FILL_MIN = 4096
#: A speculator whose rate at depth falls below this share of its rate at none collapses
#: there: FA2's verify ran at 0.45x of plain decode at 64K where it was 1.23x at none, and
#: plain decode itself kept 0.84 of its rate (Qwen3.6-35B-A3B, the user, 2026-12-22).
COLLAPSES_BELOW = 0.5


async def probe(port: int, model: str, context: int) -> dict | None:
    """A speculator's rate and acceptance on a running engine, at no context and at depth --
    and whether it collapses there. None if it could not be measured."""
    deep_fill = min(context // 2, DEEP_FILL_MAX)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                     timeout=httpx.Timeout(300.0, connect=5.0)) as direct:
            shallow = await measure_point(direct, model, 1, 0, PROBE_TOKENS)
            deep = (await measure_point(direct, model, 1, deep_fill, PROBE_TOKENS)
                    if deep_fill >= DEEP_FILL_MIN else None)
    except (httpx.HTTPError, ValueError):
        return None
    if shallow.get("error") or not shallow.get("tokens_per_s"):
        return None
    out: dict = {"shallow": shallow, "deep": deep if deep and not deep.get("error") else None}
    if out["deep"] and out["deep"].get("tokens_per_s"):
        ratio = out["deep"]["tokens_per_s"] / shallow["tokens_per_s"]
        out["depth_ratio"] = round(ratio, 2)
        out["collapses"] = ratio < COLLAPSES_BELOW
    return out


async def plain_at_depth(port: int, model: str, context: int) -> dict | None:
    """Plain decode at the depth a speculator's probe goes to, on the same text: what its
    rate there is set against. Its rate falls with depth too -- a step reads the context's
    KV, a quarter of a 2B model's whole step at 32K -- so the probe alone cannot say how much
    of a fall at depth is the speculator's (the user, 2026-12-28). None where the probe goes
    no deeper than none, or it could not be timed."""
    deep_fill = min(context // 2, DEEP_FILL_MAX)
    if deep_fill < DEEP_FILL_MIN:
        return None
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                     timeout=httpx.Timeout(300.0, connect=5.0)) as direct:
            got = await measure_point(direct, model, 1, deep_fill, PROBE_TOKENS)
    except (httpx.HTTPError, ValueError):
        return None
    return None if got.get("error") or not got.get("tokens_per_s") else got


def at_depth(probe: dict | None, plain_deep: dict | None, timed: dict | None) -> dict | None:
    """A speculator's speedup at no context and at depth, each against plain decode there:
    the curve's one stream at none, `plain_deep` at the probe's depth. None without both."""
    shallow = (probe or {}).get("shallow") or {}
    deep = (probe or {}).get("deep") or {}
    if not (shallow.get("tokens_per_s") and deep.get("tokens_per_s") and plain_deep
            and plain_deep.get("tokens_per_s") and timed):
        return None
    plain_none = 1000.0 / step_ms(timed, 1)
    return {"fill": deep.get("fill"), "plain_tokens_per_s": plain_deep["tokens_per_s"],
            "speedup_none": round(shallow["tokens_per_s"] / plain_none, 2),
            "speedup_deep": round(deep["tokens_per_s"] / plain_deep["tokens_per_s"], 2)}


# -- Where a speculator pays: the draft length, by batch ----------------------------------
#
# speedup(B, k) = E(k) x t(B) / (t(B(k+1)) + t_draft(k)): a step of B streams gains E(k)
# tokens each, at the cost of verifying B(k+1) tokens -- which a plain decode of that many
# streams prices, an MoE's expert traffic included -- and of drafting.

#: Streams the plain decode is timed at: enough for B(k+1) at a draft of 7 and four streams.
CURVE_STREAMS = (1, 2, 4, 8, 16, 32)
#: Tokens each stream decodes there, and the context each reads first: a part of the novel
#: of its own -- the same reply on every stream would route each token through the same
#: experts, and price a batch's expert traffic at one stream's.
CURVE_TOKENS = 64
CURVE_FILL = 512
#: What a draft length must gain over plain decode to be scheduled: less is within noise.
PAYS_BY = 0.10
#: What verifying a token more costs a block drafter, as a share of the plain decode curve's
#: slope, where only one step was measured: 0.14 on Qwen3.8-27B's DFlash2, twice (2026-12-26).
BLOCK_VERIFY_SCALE = 0.15
#: Drafters that propose a whole block in one pass: their cost is not in the draft's length.
PARALLEL_DRAFTERS = ("dflash", "dspark")


#: What a speculator drafts that declares nothing -- a head of the model's own, which drafts
#: any length: enough for the plan to choose among, and within Triton's (`TRITON_MAX_DRAFT`).
UNDECLARED_DRAFT = 7


def declared_draft(config: dict | None, method: str | None) -> int | None:
    """The tokens a drafter drafts, as its checkpoint declares: its `speculators` config's
    proposal, the most explicit; else its block -- a DFlash block an anchor and its mask
    tokens, a DSpark block all drafts. None where it declares nothing (MTP, an assistant):
    the catalogue's lengths are recipes' own tests, of no use here (the user, 2026-12-26)."""
    c = config or {}
    for proposal in ((c.get("speculators_config") or {}).get("proposal_methods") or ()):
        if isinstance(proposal.get("speculative_tokens"), int):
            return proposal["speculative_tokens"]
    block = c.get("block_size") or (c.get("dflash_config") or {}).get("block_size")
    if not isinstance(block, int) or block < 2:
        return None
    return block if (method or "") == "dspark" else block - 1


def block_verified(method: str | None) -> bool:
    """Whether a shorter draft is to be verified of a whole block drafted, not drafted
    shorter: a block drafter's whole block costs what part of it would, and drafted short its
    early positions are worse. vLLM's batch schedule does it -- the drafter drafts all of
    `num_speculative_tokens`, and the first k of it is verified -- so its length is the
    block's, and k is the schedule's, at every batch, one stream included (the user,
    2026-12-26)."""
    return (method or "") in PARALLEL_DRAFTERS


async def curve(port: int, model: str, streams: Sequence[int] = CURVE_STREAMS) -> dict | None:
    """Milliseconds a step of plain decode takes at each number of streams -- a step being a
    token on every stream. None if not even one stream could be timed."""
    out: dict[int, float] = {}
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                     timeout=httpx.Timeout(300.0, connect=5.0)) as direct:
            for n in streams:
                point = await measure_point(direct, model, n, CURVE_FILL, CURVE_TOKENS)
                if point.get("error") or not point.get("per_stream"):
                    break
                out[n] = round(1000.0 / point["per_stream"], 3)
    except (httpx.HTTPError, ValueError):
        pass   # what was timed before stands
    return out or None


def step_ms(timed: dict, n: float) -> float:
    """A step's time at `n` tokens a step, from the curve: between the streams timed, on the
    line between them; past the most, on from the last two."""
    xs = sorted(int(k) for k in timed)
    ys = [float(timed[x] if x in timed else timed[str(x)]) for x in xs]
    if n <= xs[0] or len(xs) == 1:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if n <= x1:
            return y0 + (y1 - y0) * (n - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = (xs[-2], ys[-2]), (xs[-1], ys[-1])
    return y1 + max(y1 - y0, 0.0) * (n - x1) / (x1 - x0)


def best_alone(per_position: Sequence[float], rate: float, plain_ms: float,
               method: str | None) -> tuple[int, float]:
    """A speculator's best draft length at one stream, and its speedup there, from one probe
    and plain decode alone -- before plain decode is timed at every batch (`plan`). The
    probe's step past plain decode is what drafting and verifying its whole draft cost: a
    head drafting token by token pays it in proportion to the tokens drafted; a block
    drafter drafts its whole block whatever is verified, only its verify's share shorter
    (`BLOCK_VERIFY_SCALE`). Ornith-1.5-35B-A3B's MTP head probed at three drafted came to
    0.95x, and the fit tried DFlash2 for it -- at one, as scheduled after, it kept 1.28x
    (2026-12-28)."""
    probed = len(per_position)
    if not probed or not rate or not plain_ms:
        return 0, 1.0
    gained = lambda k: 1.0 + sum(per_position[:k])  # noqa: E731
    measured = 1000.0 * gained(probed) / rate
    excess = max(measured - plain_ms, 0.0)
    share = BLOCK_VERIFY_SCALE if block_verified(method) else 1.0

    def step(k: int) -> float:
        return plain_ms + excess * (1 - share) + excess * share * k / probed
    speedup, k = max((gained(k) * plain_ms / step(k), k) for k in range(1, probed + 1))
    return k, round(speedup, 2)


def plan(timed: dict, per_position: Sequence[float], rate: float, method: str | None,
         max_batch: int, max_k: int | None = None, fixed_k: int | None = None,
         second: tuple[int, float] | None = None) -> dict:
    """The draft length to use at each batch size up to `max_batch`, from the plain decode's
    curve and one probe of the speculator at one stream -- its rate, `rate` tokens a second,
    and its acceptance at each of the draft's positions. 0 where no length gains `PAYS_BY`.
    Lengths past the probe's are not known, and not offered; nor past `max_k`. `fixed_k`: a
    length asked for -- scheduled where it pays, none where it does not, no other offered."""
    probed = len(per_position)
    longest = min(probed, max_k or probed)
    gained = lambda k: 1.0 + sum(per_position[:k])  # noqa: E731
    t1 = step_ms(timed, 1)
    measured = 1000.0 * gained(probed) / rate          # the probe's step, as it was
    # Verifying a draft of n is priced as plain decode of n streams -- near enough at three
    # or four, but one sequence's sixteen tokens are far cheaper than sixteen streams' one:
    # Qwen3.8-27B's DFlash2 stepped 42 ms at fifteen drafted, where sixteen streams took 72
    # (the user's refit, 2026-12-25). Where the probe's step is shorter than verifying alone
    # by the curve, the verify is scaled to it, and nothing is left to drafting; else the
    # curve stands, and the rest is the drafter's.
    curve_verify = step_ms(timed, probed + 1)
    parallel = (method or "") in PARALLEL_DRAFTERS
    shorter = step_ms(timed, second[0] + 1) if second else None
    if second and parallel and second[0] < probed and curve_verify > shorter:
        # Two steps measured, the whole block drafted in each and more or less of it
        # verified: what verifying a token more costs, and the rest the block's drafting --
        # 14 ms of Qwen3.8-27B's DFlash2's 42, its verify a seventh of the curve's slope,
        # where one step alone put it all on verifying (the user's refit, 2026-12-26).
        scale = min(max((measured - second[1]) / (curve_verify - shorter), 0.0), 1.0)
        drafting = max(measured - t1 - scale * (curve_verify - t1), 0.0)
    elif parallel and curve_verify > t1:
        # One step only: a block drafter's is mostly its drafting, which a shorter verify
        # does not shorten -- Qwen3.8-27B's DFlash2 stepped 36 ms verifying three of seven,
        # 38 verifying all, its verify a seventh of the curve's slope both times it was told
        # apart (the user's refits, 2026-12-26). That share, and the rest drafting -- until a
        # second step tells them apart here.
        scale = min(BLOCK_VERIFY_SCALE, max((measured - t1) / (curve_verify - t1), 0.0))
        drafting = max(measured - t1 - scale * (curve_verify - t1), 0.0)
    elif measured < curve_verify and curve_verify > t1:
        scale, drafting = max((measured - t1) / (curve_verify - t1), 0.0), 0.0
    else:
        scale, drafting = 1.0, measured - curve_verify

    def verify_ms(batch: int, k: int) -> float:
        tb = step_ms(timed, batch)
        return tb + scale * (step_ms(timed, batch * (k + 1)) - tb)

    def draft_ms(k: int, batch: int) -> float:
        # Its own forward, as memory-bound as the target's: as the curve grows with batch.
        each = drafting if parallel else drafting * k / probed
        return each * step_ms(timed, batch) / t1
    by_batch: dict[int, dict] = {}
    for b in range(1, max_batch + 1):
        tb = step_ms(timed, b)
        # A shorter length is verified, not drafted: a block drafter still drafts its whole
        # block, and the first k of it is what a verify of k sees -- the probe's first k
        # positions, as they are (`block_verified`). Drafted shorter, Qwen3.8-27B's DFlash2
        # at five kept 2.58 a step where ten's first five kept 3.00 (2026-12-26).
        lengths = [min(fixed_k, longest)] if fixed_k else range(1, longest + 1)
        speedup, k = max(((gained(k) * tb / (verify_ms(b, k) + draft_ms(k, b)), k)
                          for k in lengths), default=(1.0, 0))
        k = k if speedup >= 1 + PAYS_BY else 0
        if b > 1:
            # Never longer than at fewer streams: verifying only grows with the batch, and a
            # longer draft at four than at three was a curve's noise (2026-12-24).
            k = min(k, by_batch[b - 1]["k"])
        by_batch[b] = {"k": k, "speedup": round(speedup, 2)}
    schedule: list[list[int]] = []
    for b, got in by_batch.items():
        if schedule and schedule[-1][2] == got["k"]:
            schedule[-1][1] = b
        else:
            schedule.append([b, b, got["k"]])
    return {"draft_ms": round(drafting, 2), "plain_ms": round(t1, 2),
            "drafted_ms": round(measured, 2), "verify_scale": round(scale, 3),
            "by_batch": by_batch, "schedule": schedule,
            "k": max((g["k"] for g in by_batch.values()), default=0)}


# -- which speculator first, where the fit chooses (docs/design/priorities.md, step 5) ----

#: The speedup a speculator never measured is weighed at, the first in the order of trial
#: only: enough to be chosen where a list could gain from a gain, and so probed -- a
#: confirm start measures it, and that replaces this (`fit`). The rest count none until
#: that one is measured and loses.
PROVISIONAL_SPEEDUP = 1.2

@dataclass(frozen=True, slots=True)
class SpecOption:
    """A speculator the catalogue lists for a model, as the fit weighs it before a start."""
    #: As a requirement names it: `{"method": ..., "model": ...}`.
    spec: dict
    #: Its drafter's weights in VRAM, GiB: a head of the model's own, its layer; None where
    #: not known (a drafter not downloaded, its facts unread).
    drafter_gib: float | None
    #: A block drafter (DFlash, DSpark): it drafts its whole block a step, its value in
    #: verifying deep.
    block: bool = False
    #: Its speedup alone at one stream as earlier fits of the model measured it, and the ms
    #: a step its drafting took there -- None where it was never measured.
    learned: float | None = None
    drafting_ms: float | None = None

    @property
    def own_head(self) -> bool:
        return not self.spec.get("model")


def trial_order(options, *, expert_cache: bool, room_gib: float | None = None,
                depth: int | None = None) -> list[tuple[SpecOption, str]]:
    """The speculators in the order a fit tries them, each with why -- from what is known
    before a start. What earlier fits measured first: the best gain first, and one that
    lost last. Then, never measured, by what they cost (the user, 2026-12-28):

    - **With an expert cache**, a drafter's VRAM is expert slots given up -- the cost that
      most offsets its gain -- so the cheapest first, a model's own MTP head before any
      drafter of its own; and where the slot can verify no deeper than two (`depth`,
      `decode_cost.useful_depth`), a block drafter last, its value in depth gone.
    - **Without**, a drafter's VRAM is context or KV only: the finest the room buys first --
      a block drafter, then a drafter of its own, then a head -- those that do not fit the
      room (`room_gib`) last.

    Drafting is what learning is for: Ornith-1.5-35B-A3B's MTP head drafted at 32 ms a step
    and DFlash2 at 52, against 14 ms of plain decode (2026-12-28) -- not to be told from
    either's weights."""
    def known(o: SpecOption) -> bool:
        return o.learned is not None
    measured = sorted((o for o in options if known(o)), key=lambda o: -o.learned)
    gained = [(o, f"{o.learned:g}x alone before") for o in measured if o.learned > 1.0]
    lost = [(o, f"{o.learned:g}x alone before: slower than none") for o in measured
            if o.learned <= 1.0]
    fresh = [o for o in options if not known(o)]
    shallow = depth is not None and depth <= 2
    if expert_cache:
        def cost(o: SpecOption) -> tuple:
            return (o.block and shallow, o.drafter_gib is None, o.drafter_gib or 0.0)
        ranked = [(o, "never measured; with an expert cache, the cheapest first"
                   + ("; a block drafter last, the slot verifying no deeper than "
                      f"{depth}" if o.block and shallow else ""))
                  for o in sorted(fresh, key=cost)]
    else:
        def fits(o: SpecOption) -> bool:
            return room_gib is None or o.drafter_gib is None or o.drafter_gib <= room_gib
        def finest(o: SpecOption) -> tuple:
            return (not fits(o), 0 if o.block else 2 if o.own_head else 1,
                    -(o.drafter_gib or 0.0))
        ranked = [(o, "never measured; the finest the room buys first"
                   + ("" if fits(o) else f"; its {o.drafter_gib:.1f} GiB more than the "
                      f"{room_gib:.1f} GiB left"))
                  for o in sorted(fresh, key=finest)]
    return gained + ranked + lost
