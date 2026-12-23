"""Measuring a speculator on a running engine: replies streamed and timed from their first
token, each stream its own prompt, after a fill of context if asked -- and of what the
drafter proposed, how much was kept at each draft position, by vLLM's counters' growth.

What `untwisted spec-sweep` measures with, and a fit measures a speculator's start with.
"""

from __future__ import annotations

import asyncio
import json
import re

import httpx

#: What a speculator is asked for: long enough a reply that the drafter is exercised at every
#: position, the same each time.
SPEC_PROMPT = ("Write a detailed account, of about {words} words, of how a lighthouse keeper "
               "on a remote island prepares for a winter storm, hour by hour.")
#: Concurrent streams each ask their own: the same reply on every stream would route every
#: token through the same experts, and price a batch's expert traffic at one stream's.
SPEC_PROMPTS = (
    SPEC_PROMPT,
    "Write a detailed account, of about {words} words, of how a small bakery gets through "
    "its busiest morning of the year, from before dawn to the last loaf.",
    "Write a detailed account, of about {words} words, of how a river ferry crew handles a "
    "day of spring flooding, crossing by crossing.",
    "Write a detailed account, of about {words} words, of how a mountain hut warden prepares "
    "for a party of climbers caught out by an early snowfall.",
)
#: Words a context fill is made of: plain ones, in an order nothing can predict.
FILL_WORDS = ("harbour field ledger copper window season orchard signal market winter "
              "bridge garden letter engine valley candle meadow pocket thunder lantern "
              "village shadow whistle marble harvest kettle compass ribbon tunnel blanket "
              "granite feather mirror cottage beacon saddle basket chimney ladder pebble "
              "quarry timber velvet anchor barrel canvas furnace glacier hammer island").split()
#: Tokens a fill word comes to, about: a fill is sized by it where the engine cannot count.
FILL_TOKENS_PER_WORD = 1.3
#: vLLM's counters of what the drafter proposed and what was kept, by draft position.
SPEC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
SPEC_VERIFIED = "vllm:spec_decode_num_verified_tokens_per_pos_total"

def fill_text(tokens: int) -> str:
    """About `tokens` of context the reply does not depend on: a drafter is then guessing
    the reply at that depth, and the step attending over all of it."""
    import random
    rng = random.Random(tokens)
    words = [rng.choice(FILL_WORDS) for _ in range(int(tokens / FILL_TOKENS_PER_WORD))]
    lines = (" ".join(words[i:i + 12]) + "." for i in range(0, len(words), 12))
    return "\n".join(lines)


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
                       tokens: int) -> dict:
    """One reply, streamed: when its first token came and its last, and how many -- its
    decode timed apart from its prefill, which at a deep fill is seconds."""
    import time as _time
    began = _time.monotonic()
    first = end = None
    made = prompt = 0
    async with direct.stream("POST", "/v1/chat/completions", json={
            "model": served, "temperature": 0, "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": content}]}) as reply:
        if reply.status_code != 200:
            return {"error": (await reply.aread()).decode(errors="replace")[:500]}
        async for line in reply.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            # A token of thinking is a token: reasoning streams apart from the answer.
            if any((c.get("delta") or {}).get(k) for c in chunk.get("choices") or ()
                   for k in ("content", "reasoning_content", "reasoning")):
                end = _time.monotonic()
                first = first or end
            if chunk.get("usage"):
                made = chunk["usage"].get("completion_tokens") or made
                prompt = chunk["usage"].get("prompt_tokens") or prompt
    return {"tokens": made, "prompt_tokens": prompt, "began": began,
            "first": first, "end": end}


async def measure_point(direct: httpx.AsyncClient, served: str, streams: int, fill: int,
                        tokens: int) -> dict:
    """One point of a sweep: `streams` replies at once, each its own prompt after `fill`
    tokens of context -- the decode rate of them all, and of what the drafter proposed in
    them, how much was kept at each position (its counters' growth over the point)."""
    before = spec_positions((await direct.get("/metrics")).text)
    filler = fill_text(fill)
    asks = [(f"{filler}\n\n" if filler else "")
            + SPEC_PROMPTS[i % len(SPEC_PROMPTS)].format(words=tokens // 2)
            for i in range(streams)]
    got = await asyncio.gather(*(stream_reply(direct, served, a, tokens) for a in asks))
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
            "prefill_s": round(max(g["first"] - g["began"] for g in got if g["first"]), 2)
            if any(g["first"] for g in got) else None,
            "accepted": accepted, "verified": verified,
            # Of the drafts, how many kept each position: the rate a longer draft is
            # worth having for.
            "per_position": [round(a / drafts, 3) for a in accepted] if drafts else [],
            "mean_accepted": round(1 + sum(accepted) / drafts, 2) if drafts else None}


#: A fit's probe of a speculator: a short reply at no context, and one at depth -- half the
#: intent's context, at most this many tokens, so a fit does not spend minutes prefilling.
PROBE_TOKENS = 256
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
