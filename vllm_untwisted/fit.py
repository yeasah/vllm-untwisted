"""Fit an intent to a slot by starting what it renders to (tier 2).

Step 4 of fitting (`docs/design.md`, "Fitting, decomposed"). Rendering ranks candidates by
an estimate that never decides; this decides, by starting them -- in the estimate's order,
in the slot, one at a time -- and keeping the first the engine itself says holds what the
intent needs. Explicit only: several engine starts is not something a client's request
should set off, so a fit runs when someone asks for one.

**What decides is the engine's own count.** An intent needs `context` times `kv_reserve`
tokens of KV cache. vLLM refuses to start a `max_model_len` it cannot hold one of -- in 0.34
it checks again after warmup -- so a reserve of one is decided by whether it starts at all,
and anything larger by the cache size it reports once it has. A start that fails for any
other reason (a KV dtype the backend does not take, say) says nothing about capacity: it is
recorded, and the next candidate tried.

**One start measures** (`docs/design.md`, "Warm before measuring"). Since 0.34 a start
that compiles gets at most about 1% less cache than one that loads its compilation, and
never more: a measurement on a start that compiled, or that compiles nothing, stands; one
on a compile-cache hit needs that 1% to spare, since a later start may be cold.

What a fit keeps is a derived configuration, named for the intent and slot, and a record of
what it was measured against and every attempt it made -- including the ones that did not
hold, whose own configurations and runs are not kept. A fit that finds nothing is kept too:
that this slot cannot take this intent is worth knowing without starting anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from vllm_untwisted import decode_cost as D
from vllm_untwisted import facts as F
from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.engine.state import FailureKind
from vllm_untwisted.manager import Engine, NoRoom, Started
from vllm_untwisted.placement import WHOLE_BOX
from vllm_untwisted.render import Candidate
from vllm_untwisted.requirements import Requirements
from vllm_untwisted.store import Intent, Slot, Store

GiB = 2**30

#: The intent's offload families, as vLLM's `cpu_offload_params` names them.
OFFLOAD_FAMILY = {"experts": "experts", "vision": "visual"}

#: Tier 2: started in the slot and measured. (3 will be: served at depth.)
TIER = 2

#: How much more cache than it needs a measurement on a compile-cache hit must show: what a
#: cold start of a compiled model was measured to lose on 0.34.
MARGIN_ON_HIT = 0.01

FITS = "fits"
#: Not enough room: too little cache, or out of memory starting.
SHORT = "short"
#: Failed for some other reason, which says nothing about room.
FAILED = "failed"

#: What the expert cache reports about where its experts went, kept with an attempt --
#: with everything offloaded, which the host allowance is spent on.
EXPERT_FACTS = ("experts_vram_pct", "experts_host_pct", "experts_disk_pct",
                "experts_vram_gib", "experts_host_gib", "experts_disk_gib",
                "experts_pinned_gib", "experts_spare_gib", "experts_idle_gib",
                "offloaded_gib", "moe_layers", "experts_per_layer",
                "experts_offloadable_gib", "expert_kv_planned_gib")

#: Decode tokens a trial with an expert cache generates to be timed: the second half is
#: what counts, once the cache has had the first to warm.
DECODE_TOKENS = 512
#: How often the expert cache reports its hit rate while a trial decodes; kept only on
#: trials, and taken off the configuration that is kept.
STATS_ENV = "EXL3_CACHE_STATS"
STATS_EVERY = "64"
HIT_LINE = re.compile(r"expert cache: step \d+; last \d+: VRAM hit ([\d.]+)% of routed")
#: Something to say at length, varied enough to route like ordinary use.
DECODE_PROMPT = ("Write a long, detailed essay on how cities shaped the history of science: "
                 "the libraries of Alexandria and Baghdad, the universities of medieval "
                 "Europe, the coffee houses of London, and the laboratories of the "
                 "twentieth century. Include dates, people, and the ideas they argued about.")

#: Host RAM pinned and idle below which trimming the allowance is not worth a start.
TRIM_AT_GIB = 1.0
#: A trimmed start is kept only if this much of the experts' share in VRAM, at most, is
#: lost -- the rounding of slots per layer moves it by a point either way.
TRIM_VRAM_SLACK_PCT = 1
#: An attempt that trimmed the host allowance and was not kept: no worse, or not at all.
UNTRIMMED = "untrimmed"
#: An alternative started on the estimate's advice that did not do better.
UNCHOSEN = "unchosen"
#: How much faster a less precise KV must decode, measured, to be kept over a more
#: precise one -- more than timing noise.
FASTER_BY = 0.02


@dataclass
class Attempt:
    n: int
    kv_cache_dtype: str
    offload_gib: float
    outcome: str = "starting"
    detail: str = ""
    run_id: str | None = None
    #: The KV cache the engine reported, in tokens.
    tokens: int | None = None
    compile_state: str | None = None
    startup_seconds: float | None = None
    #: The expert cache's placement, when there is one.
    experts: dict[str, str] | None = None
    #: The `max_lora_rank` it started with, for the intent's adapters; None without LoRA.
    lora_rank: int | None = None
    #: Whether it was the winner again with less host RAM allowed (`trimmed_allowance`).
    trim: bool = False
    #: Whether it was started because another held but decoded too slowly, and the
    #: estimate said this would do better (`alternative`).
    choice: bool = False
    #: With an expert cache, a timed decode: ms a token over the first and second halves,
    #: and the hit rate the cache reported at the end.
    decode: dict | None = None
    #: With an expert cache, the estimate from that decode (`decode_cost.py`).
    slowdown: float | None = None
    resident_ms: float | None = None

    def to_doc(self) -> dict:
        return asdict(self)


@dataclass
class SlotResult:
    slot: Slot
    attempts: list[Attempt] = field(default_factory=list)
    #: The configuration that held, if one did.
    config_id: str | None = None
    #: What to call it: the candidate's own name, intent and slot.
    name: str | None = None
    #: Why the slot was not measured to the end -- in use, say. A result with this set is
    #: not a finding about the slot, and is not kept.
    interrupted: str | None = None

    @property
    def measured(self) -> bool:
        return self.interrupted is None


def need_tokens(req: Requirements) -> int:
    return math.ceil(req.context * req.kv_reserve)


def judge(req: Requirements, *, ready: bool, facts: dict[str, str],
          compile_state: str | None, failure_kind: FailureKind | str | None,
          failure: str | None) -> tuple[str, str]:
    """Whether one start holds what the intent needs: an outcome and why."""
    need = need_tokens(req)
    if not ready:
        kind = str(failure_kind) if failure_kind is not None else None
        if kind == str(FailureKind.NO_KV_CACHE):
            most = facts.get("estimated_max_model_len")
            return SHORT, (f"vLLM refused {req.context:,} tokens of context"
                           + (f"; it could hold {int(most):,}" if most else ""))
        if kind == str(FailureKind.OOM):
            return SHORT, "out of memory while starting"
        return FAILED, failure or "did not start"
    tokens = _tokens(facts)
    if tokens is None:
        return FAILED, "started, but reported no KV cache size to judge by"
    if tokens < need:
        return SHORT, f"{tokens:,} tokens of KV cache, {need:,} needed"
    if compile_state == "hit" and tokens < need * (1 + MARGIN_ON_HIT):
        return SHORT, (f"{tokens:,} tokens of KV cache for {need:,} needed, measured on a "
                       f"compile-cache hit: a cold start gets up to "
                       f"{MARGIN_ON_HIT:.0%} less")
    return FITS, f"{tokens:,} tokens of KV cache, {need:,} needed"


def _tokens(facts: dict[str, str]) -> int | None:
    raw = facts.get("kv_cache_size_tokens")
    return int(raw.replace(",", "")) if raw else None


def trimmed_allowance(config: EngineConfig, experts: dict[str, str] | None) -> int | None:
    """The `cpu_offload_gb` a configuration that held actually used, when it pinned
    enough more than that to be worth a start to give back -- else None.

    With an explicit context the plugin hosts every expert the allowance lets it, then the
    expert cache's VRAM slots take theirs out of the host rows, and the rows they empty stay
    pinned for the engine's life. So what it needs is everything offloaded less what sits
    idle -- held rows, spare rows to swap through, and whatever else was offloaded -- in
    whole GiB, rounded up."""
    allowed = config.option("cpu_offload_gb")
    if not allowed or not experts or "experts_idle_gib" not in experts \
            or "offloaded_gib" not in experts:
        return None
    idle = float(experts["experts_idle_gib"])
    if idle < TRIM_AT_GIB:
        return None
    need = math.ceil(float(experts["offloaded_gib"]) - idle)
    return need if 0 < need < float(allowed) else None


def no_worse(before: Attempt, after: Attempt) -> str | None:
    """Why a trimmed start is worse than the one it trims, or None if it is not: it must
    hold, keep the experts' share in VRAM, and put nothing more on disk. Less host RAM
    leaves more experts out of host rows at load -- read from disk where the disk tier can
    run, but held resident in VRAM before the KV cache is sized where it cannot."""
    if after.outcome != FITS:
        return f"it did not hold with less: {after.detail}"
    b, a = before.experts or {}, after.experts or {}
    if "experts_vram_pct" not in a:
        return "it reported no expert placement to compare"
    if int(a["experts_vram_pct"]) < int(b["experts_vram_pct"]) - TRIM_VRAM_SLACK_PCT:
        return (f"{a['experts_vram_pct']}% of experts in VRAM against "
                f"{b['experts_vram_pct']}%")
    if float(a.get("experts_disk_gib", 0)) > float(b.get("experts_disk_gib", 0)) + 0.05:
        return (f"{a['experts_disk_gib']} GiB of experts on disk against "
                f"{b.get('experts_disk_gib', '0')}")
    return None


async def fit_slot(*, store: Store, manager, intent: Intent, slot: Slot,
                   candidates: Sequence[Candidate], launcher: Sequence[str],
                   launch: Callable[[Engine], Awaitable[Started | None]],
                   stop: Callable[[str], Awaitable[None]],
                   publish: Callable[..., None], limit: int | None = None,
                   moe: tuple[int, int] | None = None,
                   bandwidth: Callable[[], Awaitable[D.Link | None]] | None = None,
                   ) -> SlotResult:
    """Start a slot's candidates in order until one holds. With an expert cache, if it
    decodes slower than the intent allows, start the alternative the estimate says does
    better (`alternative`), and keep whichever measures faster. Then, if the one kept
    pinned host RAM it never used, once more with less allowed (`trimmed_allowance`), kept
    only if it measures
    no worse. Each runs as the intent's trial -- with its adapters and templates, since they
    take memory too -- and is stopped once measured. Configurations not kept are removed
    whatever happens."""
    req = intent.requirements
    result = SlotResult(slot)
    trials: list[str] = []
    tried = candidates[:limit] if limit else candidates
    of = len(tried)

    async def trial(attempt: Attempt, name: str, config: EngineConfig) -> str | None:
        """Start one configuration and judge it into `attempt`; its id, or None if the slot
        was taken (and the result marked interrupted)."""
        result.attempts.append(attempt)
        env = dict(config.env)
        if "experts" in (config.option("cpu_offload_params") or []):
            env[STATS_ENV] = STATS_EVERY
        cid = store.add(EngineConfig(name=f"{name} (fit trial {attempt.n})",
                                     options=config.options, env=env,
                                     launcher=tuple(launcher)),
                        origin="derived", derived_by="fit",
                        description=f"a trial of fitting {intent.name!r} to {slot.name}")
        trials.append(cid)
        try:
            engine = manager.reserve(cid, slot=slot.id or None, intent=intent, trial=True)
        except NoRoom as exc:
            attempt.outcome, attempt.detail = FAILED, f"the slot is in use: {exc}"
            result.interrupted = (f"{slot.name} is in use ({exc}); stop what runs there, "
                                  f"or fit another slot")
            _publish_attempt(publish, intent, slot, attempt, of)
            return None
        attempt.run_id = engine.id
        _publish_attempt(publish, intent, slot, attempt, of)
        try:
            started = await launch(engine)
            # Read before stopping it, which settles its state as stopped.
            ready = started is not None and started.ok
            record = started.record if started is not None else None
            facts = dict(record.facts) if record is not None else {}
            failure = record.failure if record is not None else None
            if ready and "experts_vram_gib" in facts:
                attempt.decode = await measure_decode(record.port, engine.id)
                if attempt.decode is not None:
                    hits = [m for line in engine.supervisor.log_tail(400)
                            if (m := HIT_LINE.search(line))]
                    attempt.decode["hit_pct"] = float(hits[-1][1]) if hits else None
        finally:
            # Measured, or failed: either way it has done its job. Shielded, so a
            # cancelled fit still stops what it started.
            with contextlib.suppress(Exception):
                await asyncio.shield(stop(engine.id))
        attempt.outcome, attempt.detail = judge(
            req, ready=ready, facts=facts, compile_state=engine.supervisor.compile_state,
            failure_kind=failure.kind if failure else None,
            failure=(failure.summary if failure else engine.error))
        attempt.tokens = _tokens(facts)
        launched = engine.launched
        if launched is not None and launched.option("enable_lora"):
            attempt.lora_rank = int(launched.option("max_lora_rank"))
        attempt.compile_state = engine.supervisor.compile_state
        attempt.startup_seconds = record.startup_seconds if record else None
        attempt.experts = {k: facts[k] for k in EXPERT_FACTS if k in facts} or None
        return cid

    link: D.Link | None = None

    async def estimate(attempt: Attempt) -> D.Estimate | None:
        nonlocal link
        if attempt.decode is None or moe is None or bandwidth is None:
            return None
        if link is None:
            link = await bandwidth()   # with the trial stopped: the probe needs the card
        est = _estimate(attempt, moe, link)
        if est is not None:
            attempt.slowdown = round(est.slowdown, 4)
            attempt.resident_ms = round(est.resident_ms, 2)
        return est

    async def _trim(attempt: Attempt, cand: Candidate) -> None:
        less = trimmed_allowance(cand.config, attempt.experts)
        if less is None:
            return
        allowed = cand.config.option("cpu_offload_gb")
        trimmed = Attempt(len(result.attempts) + 1, attempt.kv_cache_dtype, float(less),
                          trim=True)
        detail = (f"{attempt.experts['experts_idle_gib']} GiB of the {allowed} GiB host "
                  f"allowance pinned and idle")
        tcid = await trial(trimmed, cand.config.name,
                           cand.config.with_options(cpu_offload_gb=less))
        if tcid is None:
            result.interrupted = None   # what held is still a finding
            trimmed.outcome = UNTRIMMED
            return
        if trimmed.outcome == FITS:
            await estimate(trimmed)
        if (worse := no_worse(attempt, trimmed)) is None:
            result.config_id = tcid
            trimmed.detail = f"{detail}; {trimmed.detail}; kept with {less} GiB rather than {allowed}"
        else:
            trimmed.outcome = UNTRIMMED
            trimmed.detail = f"{detail}; kept {allowed} GiB allowed: with {less}, {worse}"
        _publish_attempt(publish, intent, slot, trimmed, of)

    try:
        for n, cand in enumerate(tried, 1):
            attempt = Attempt(n, cand.config.option("kv_cache_dtype") or "auto",
                              round(cand.estimate.offloaded / GiB, 2))
            cid = await trial(attempt, cand.config.name, cand.config)
            if cid is None:
                return result
            if attempt.outcome != FITS:
                _publish_attempt(publish, intent, slot, attempt, of)
                continue
            result.config_id, result.name = cid, cand.config.name
            kept, kept_cand = attempt, cand
            est = await estimate(attempt)
            if est is not None:
                attempt.detail += (f"; decode ~{est.slowdown:.0%} slower than resident, "
                                   f"estimated ({req.max_slowdown:.0%} allowed)")
            alt = None
            if est is not None and est.slowdown > req.max_slowdown:
                alt = alternative(attempt, est, moe, link, tried[n:], req.max_slowdown)
                if alt is not None:
                    attempt.detail += (f"; {alt[0].config.option('kv_cache_dtype') or 'auto'} "
                                       f"KV predicted {alt[1].slowdown:.0%} -- trying it")
            _publish_attempt(publish, intent, slot, attempt, of)
            if alt is not None:
                other, predicted = alt
                chosen = Attempt(len(result.attempts) + 1,
                                 other.config.option("kv_cache_dtype") or "auto",
                                 round(other.estimate.offloaded / GiB, 2), choice=True)
                ocid = await trial(chosen, other.config.name, other.config)
                if ocid is None:
                    result.interrupted = None   # what held is still a finding
                    return _settled(store, result)
                oest = await estimate(chosen) if chosen.outcome == FITS else None
                if oest is not None and better(oest, est, req.max_slowdown):
                    result.config_id, result.name = ocid, other.config.name
                    kept, kept_cand = chosen, other
                    chosen.detail += (f"; decode {oest.token_ms:.1f} ms a token (~"
                                      f"{oest.slowdown:.0%} slower than resident) against "
                                      f"{est.token_ms:.1f} with {attempt.kv_cache_dtype} KV -- "
                                      f"kept")
                elif chosen.outcome == FITS:
                    chosen.outcome = UNCHOSEN
                    chosen.detail += ("; " + (f"decode {oest.token_ms:.1f} ms a token "
                                              f"(~{oest.slowdown:.0%} slower than resident), "
                                              f"no better than {est.token_ms:.1f}"
                                              if oest is not None
                                              else "its decode could not be timed")
                                      + f" -- kept {attempt.kv_cache_dtype} KV")
                _publish_attempt(publish, intent, slot, chosen, of)
            await _trim(kept, kept_cand)
            return _settled(store, result)
        return _settled(store, result)
    except asyncio.CancelledError:
        # Nothing is kept from a cancelled fit, even a winner found before the trim.
        result.config_id = None
        raise
    finally:
        for cid in trials:
            if cid != result.config_id:
                with contextlib.suppress(Exception):
                    store.delete(cid)


async def measure_decode(port: int, model: str, tokens: int | None = None) -> dict | None:
    """Time one greedy decode of `tokens` on a running engine: ms a token over the first
    half and the second, once the expert cache has warmed. None if it could not be timed."""
    tokens = tokens or DECODE_TOKENS
    body = {"model": model, "messages": [{"role": "user", "content": DECODE_PROMPT}],
            "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True}
    stamps: list[float] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0)) as client:
            async with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json=body) as r:
                if r.status_code != 200:
                    return None
                async for line in r.aiter_lines():
                    if not line.startswith("data: {"):
                        continue
                    delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                    if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                        stamps.append(time.perf_counter())
    except (httpx.HTTPError, ValueError):
        return None
    if len(stamps) < 16:
        return None
    half = len(stamps) // 2

    def per_token(a: int, b: int) -> float:
        return (stamps[b] - stamps[a]) / (b - a) * 1000

    return {"tokens": len(stamps), "first_ms": round(per_token(0, half), 2),
            "warm_ms": round(per_token(half, len(stamps) - 1), 2)}


PROBE = str(Path(__file__).with_name("bandwidth_probe.py"))


async def box_link(store: Store, gpu: int, snapshot, launcher: Sequence[str]) -> D.Link | None:
    """This box's rates for expert misses: the link to `gpu`, and the disk the checkpoint
    at `snapshot` is on. Measured once each (`bandwidth_probe.py`), kept as observations,
    and measured again only if forgotten. None if the link cannot be measured."""
    import os
    from vllm_untwisted import engine_env

    link_key = f"link:gpu{gpu}"
    disk_key = None
    files: list[str] = []
    if snapshot is not None:
        disk_key = f"disk:dev{os.stat(snapshot).st_dev}"
        files = sorted(str(p.resolve()) for p in snapshot.glob("*.safetensors"))
    request: dict = {}
    if store.observation(link_key) is None:
        request["gpu"] = gpu
    if disk_key and files and store.observation(disk_key) is None:
        request["files"] = files
    if request:
        try:
            got = await engine_env.run(PROBE, request, launcher, timeout=120.0)
        except engine_env.EngineEnvError:
            return None
        if "link" in got:
            store.observe(link_key, got["link"])
        if "disk" in got and disk_key:
            store.observe(disk_key, got["disk"])
    link = store.observation(link_key)
    if link is None:
        return None
    disk = store.observation(disk_key) if disk_key else None
    return D.Link(float(link["uva_gbps"]), float(disk["gbps"]) if disk else None)


def _shape(experts: dict[str, str], moe: tuple[int, int]) -> D.Shape | None:
    """What a token's routing reads, from the placement line -- printed whatever the
    allowance -- and the checkpoint's routing: (top-k, routed experts a layer). The layer
    count cancels: a token reads top-k of a layer's experts in every layer."""
    placement = D.Placement.of(experts)
    top_k, per_layer = moe
    if placement is None or not placement.total or not per_layer:
        return None
    try:
        layers = int(experts.get("moe_layers") or 1)
    except ValueError:
        layers = 1
    return D.Shape(layers, top_k, placement.total * GiB / (layers * per_layer))


def _estimate(attempt: Attempt, moe: tuple[int, int],
              link: D.Link | None) -> D.Estimate | None:
    """An attempt's decode slowdown, from its timed decode at its own placement."""
    e = attempt.experts or {}
    placement, shape = D.Placement.of(e), _shape(e, moe)
    if placement is None or shape is None or link is None or not attempt.decode:
        return None
    hit = attempt.decode.get("hit_pct")
    scale = D.calibrate(placement, None if hit is None else hit / 100)
    return D.from_measurement(shape, placement, link, attempt.decode["warm_ms"], scale)


def alternative(attempt: Attempt, est: D.Estimate, moe: tuple[int, int], link: D.Link,
                later: Sequence[Candidate], allowed: float):
    """The candidate to try when one held but decodes too slowly: of those not yet tried,
    the first the estimate says decodes within what is allowed, or else the one it says
    decodes fastest if that is a real improvement -- with its prediction. None if no
    candidate is predicted to do better.

    A smaller KV dtype frees VRAM the expert cache gives to slots: what the KV was planned
    at, less the same tokens in the smaller dtype. Predicted from the measured attempt's
    T0 and hit rate -- the decode kernels a dtype brings can move T0 too, which is why the
    prediction is then started and measured, not trusted."""
    e = attempt.experts or {}
    placement, shape = D.Placement.of(e), _shape(e, moe)
    try:
        kv = float(e["expert_kv_planned_gib"])
        rows = float(e["experts_pinned_gib"]) - float(e["experts_spare_gib"])
    except (KeyError, ValueError):
        return None
    if placement is None or shape is None:
        return None
    hit = (attempt.decode or {}).get("hit_pct")
    scale = D.calibrate(placement, None if hit is None else hit / 100)
    size = F.KV_DTYPE_BYTES[attempt.kv_cache_dtype]
    predicted = []
    for cand in later:
        dtype = cand.config.option("kv_cache_dtype") or "auto"
        freed = kv * (1 - F.KV_DTYPE_BYTES[dtype] / size)
        if freed <= 0:
            continue
        p = D.predict(est, shape, D.moved(placement, freed, rows), link, scale)
        predicted.append((cand, p))
    within = [c for c in predicted if c[1].slowdown <= allowed]
    if within:
        return within[0]
    best = min(predicted, key=lambda c: c[1].slowdown, default=None)
    if best is not None and best[1].slowdown < est.slowdown - 0.01:
        return best
    return None


def better(alt: D.Estimate, held: D.Estimate, allowed: float) -> bool:
    """Whether a less precise KV that held is worth keeping over the more precise one.

    The intent's allowance is a floor on residency, set by estimated slowdown: one within
    it beats one outside it, unless it decodes measurably slower -- possible, since each
    slowdown is relative to its own resident time, and a dtype with slower kernels has a
    larger one. Both outside it, or both within: only for decoding measurably faster."""
    if alt.slowdown <= allowed < held.slowdown:
        return alt.token_ms <= held.token_ms * (1 + FASTER_BY)
    return alt.token_ms < held.token_ms * (1 - FASTER_BY)


def _settled(store: Store, result: SlotResult) -> SlotResult:
    """Take the trial-only stats setting off the configuration that is kept."""
    if result.config_id is not None:
        entry = store.get(result.config_id)
        if entry is not None and STATS_ENV in entry.config.env:
            env = {k: v for k, v in entry.config.env.items() if k != STATS_ENV}
            store.update(entry.id, EngineConfig(name=entry.name, options=entry.config.options,
                                                env=env, launcher=entry.config.launcher))
    return result


def _publish_attempt(publish, intent: Intent, slot: Slot, attempt: Attempt, of: int) -> None:
    publish("fit.attempt", intent=intent.id, name=intent.name, slot=slot.name, of=of,
            **attempt.to_doc())


def keep(store: Store, intent: Intent, result: SlotResult, *,
         software: dict[str, str] | None) -> None:
    """Record what a measured slot found, replacing an earlier fit of it. The intent runs
    it there from now on (`Manager.runnables`), unless it runs a configuration of its own.

    The configuration an earlier fit found is replaced by this one -- another intent linked
    to it by hand runs the new one -- unless nothing holds now, when it is kept for any
    intent still linked to it, since a hand-made choice is not this function's to undo.
    This intent's own link to one of its fits is undone: it is what fitting did before
    intents ran their fits, and now only hides the rest of them.
    """
    if not result.measured:
        raise ValueError(f"{result.slot.name} was not measured: {result.interrupted}")
    slot = result.slot
    old = store.get_fit(intent.id, slot.id)
    old_cid = old.config_id if old else None
    if old_cid is not None and store.get(old_cid) is None:
        old_cid = None
    own = {f.config_id for f in store.fits(intent.id) if f.config_id}
    if store.get_intent(intent.id).configuration_id in own:
        store.update_intent(intent.id, clear_configuration=True)
    if result.config_id is not None:
        winner = result.config_id
        if old_cid is not None:
            for other in store.intents():
                if other.configuration_id == old_cid:
                    store.update_intent(other.id, configuration=winner)
            store.delete(old_cid)
        try:
            store.rename(winner, result.name)
        except ValueError:
            # The name is someone else's configuration: keep both, and say when.
            store.rename(winner, f"{result.name} (fitted "
                         f"{datetime.now(UTC):%Y-%m-%d %H%M})")
        won = next(a for a in reversed(result.attempts) if a.outcome == FITS)
        store.describe(winner, f"fitted {intent.name!r} to {slot.name} (tier {TIER}): "
                               f"{won.detail}")
    elif old_cid is not None and not any(i.configuration_id == old_cid
                                         for i in store.intents()):
        store.delete(old_cid)
    # The last that held: a trimmed allowance, when one was kept.
    winning = next((a for a in reversed(result.attempts) if a.outcome == FITS), None)
    store.put_fit(intent.id, slot.id, result.config_id, TIER, {
        "requirements": intent.requirements.to_doc(),
        "need_tokens": need_tokens(intent.requirements),
        "slot": {"name": slot.name, "gpus": list(slot.gpus), "vram_gib": slot.vram_gib},
        "measured": winning.to_doc() if winning else None,
        # What the configuration kept provides, which later bounds are judged against.
        "kept": _provides(store, result.config_id, winning),
        # What a change of modes is judged against (`lora_outgrown`).
        "lora_rank": winning.lora_rank if winning else None,
        "attempts": [a.to_doc() for a in result.attempts],
        "software": software or {},
    })


#: The LoRA rank an intent's modes need, when that cannot be known without a download.
UNKNOWN = object()


def _provides(store: Store, config_id: str | None, winning: Attempt | None) -> dict | None:
    entry = store.get(config_id) if config_id else None
    if entry is None or winning is None:
        return None
    c = entry.config
    return {"context": c.option("max_model_len"), "sequences": c.option("max_num_seqs"),
            "kv_cache_dtype": c.option("kv_cache_dtype") or "auto",
            "offload_gib": c.option("cpu_offload_gb") or 0,
            "offload_params": list(c.option("cpu_offload_params") or []),
            "tokens": winning.tokens, "slowdown": winning.slowdown}


def lora_outgrown(fit_doc: dict, needed) -> str | None:
    """Whether the intent's modes now need more LoRA than its fit was measured with.

    The one way a change of modes reaches GPU memory. vLLM sizes its LoRA buffers from
    `max_loras` (a concurrency knob, the configuration's) times `max_lora_rank`, and loads
    adapters into them on demand -- so which adapters, how many, and every template and
    sampling choice leave a fit standing, and so does a smaller rank. A larger rank bucket
    does not, nor does LoRA where the fit had none. `needed` is the bucketed rank, None
    for no LoRA, or `UNKNOWN`; a fit from before ranks were recorded is not judged."""
    if "lora_rank" not in fit_doc or needed is UNKNOWN or needed is None:
        return None
    was = fit_doc["lora_rank"]
    if was is None:
        return f"its modes now use LoRA (rank {needed}), and it was fitted without"
    if needed > was:
        return f"its modes now need LoRA rank {needed}, and it was fitted with {was}"
    return None


def _sizing(doc: dict | None) -> dict | None:
    """A fit's recorded requirements as `Requirements.sizing` gives them -- a fit from
    before a field existed read with its default."""
    if doc is None:
        return None
    try:
        return Requirements.from_doc(doc).sizing()
    except (TypeError, KeyError):
        return None


@dataclass(frozen=True, slots=True)
class Assessment:
    #: Why it no longer holds: it does not meet the bounds, or what it was measured on
    #: has changed. A stale fit is not run.
    stale: list[str]
    #: Why a refit might do better, though it still holds: a bound loosened, a preference
    #: changed. Reported, never acted on.
    improvable: list[str]


def stale(fit, intent: Intent, slot: Slot | None, *, lora_rank=UNKNOWN) -> list[str]:
    return assess(fit, intent, slot, lora_rank=lora_rank).stale


def assess(fit, intent: Intent, slot: Slot | None, *, lora_rank=UNKNOWN) -> Assessment:
    """Whether a fit still holds for its intent and slot, and whether a refit might do
    better (`docs/design.md`, "Bounds and priorities").

    Judged against what the configuration kept provides, not against the requirements it
    was fitted to: a floor lowered still holds -- a refit might use the room -- and one
    raised past what was kept does not. What shapes the configuration itself -- the quant,
    the features -- has to match. Of the intent's modes, only LoRA rank can make it stale
    (`lora_outgrown`). Software is not judged here -- which changes matter is a question
    for the system-knowledge layer, and the fingerprint is kept for it."""
    stale_, better = [], []
    if (outgrown := lora_outgrown(fit.doc, lora_rank)) is not None:
        stale_.append(outgrown)
    if slot is None and fit.slot_id != WHOLE_BOX:
        stale_.append("the slot is gone")
    elif slot is not None:
        was = fit.doc.get("slot") or {}
        if (was.get("gpus"), was.get("vram_gib")) != (list(slot.gpus), slot.vram_gib):
            stale_.append("the slot's budget has changed")
    req = intent.requirements
    if req is None:
        stale_.append("the intent states no requirements now")
        return Assessment(stale_, better)
    kept = fit.doc.get("kept")
    try:
        then = Requirements.from_doc(fit.doc["requirements"])
    except (KeyError, TypeError):
        then = None
    if kept is None or then is None:
        # A fit from before what it kept was recorded: any change of sizing is stale.
        if _sizing(fit.doc.get("requirements")) != req.sizing():
            stale_.append("the intent's requirements have changed")
        return Assessment(stale_, better)

    if (then.quant, then.revision) != (req.quant, req.revision):
        stale_.append("the intent's quant has changed")
    if (then.tools, then.reasoning, then.vision, then.max_pixels) != \
            (req.tools, req.reasoning, req.vision, req.max_pixels):
        stale_.append("the intent's features have changed")

    def floor(name: str, now, was, provided, unit: str = "") -> None:
        if provided is not None and now > provided:
            stale_.append(f"it needs at least {now:,}{unit} {name} now; the fit provides "
                          f"{provided:,}{unit}")
        elif now < was:
            better.append(f"{name} needed fell from {was:,}{unit} to {now:,}{unit}")

    floor("context", req.context, then.context, kept.get("context"))
    floor("sequences", req.concurrency, then.concurrency, kept.get("sequences"))
    need = need_tokens(req)
    if kept.get("tokens") is not None and need > kept["tokens"]:
        stale_.append(f"it needs {need:,} tokens of KV now; the fit measured "
                      f"{kept['tokens']:,}")
    elif req.kv_reserve < then.kv_reserve:
        better.append(f"the KV reserve fell from {then.kv_reserve:g} to {req.kv_reserve:g}")

    slowdown = kept.get("slowdown")
    if slowdown is not None and slowdown > req.max_slowdown:
        stale_.append(f"decode was estimated {slowdown:.0%} slower than resident; "
                      f"{req.max_slowdown:.0%} is allowed now")
    elif req.max_slowdown > then.max_slowdown and slowdown is not None:
        better.append(f"the slowdown allowed rose from {then.max_slowdown:.0%} to "
                      f"{req.max_slowdown:.0%}")

    dtype = kept.get("kv_cache_dtype", "auto")
    if not req.allows("kv_cache_dtype", dtype):
        stale_.append(f"{dtype} KV is excluded now")
    freed = [d for d in then.exclude.get("kv_cache_dtype", ())
             if req.allows("kv_cache_dtype", d)]
    if freed:
        better.append(f"{', '.join(freed)} KV is no longer excluded")

    allowed = {OFFLOAD_FAMILY.get(f, f) for f in req.offload}
    if kept.get("offload_gib") and (kept["offload_gib"] > req.offload_gib
                                    or not set(kept["offload_params"]) <= allowed):
        stale_.append(f"it offloads {kept['offload_gib']:g} GiB of "
                      f"{', '.join(kept['offload_params'])}; the intent allows "
                      f"{req.offload_gib:g} GiB of {', '.join(req.offload) or 'nothing'}")
    elif req.offload_gib > then.offload_gib or set(req.offload) > set(then.offload):
        better.append("more may be offloaded now")

    if req.prefer != then.prefer:
        better.append(f"the priorities changed from {' > '.join(then.prefer) or 'none'} to "
                      f"{' > '.join(req.prefer) or 'none'}")
    return Assessment(stale_, better if not stale_ else [])