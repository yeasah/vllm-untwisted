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
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.engine.state import FailureKind
from vllm_untwisted.manager import Engine, NoRoom, Started
from vllm_untwisted.placement import WHOLE_BOX
from vllm_untwisted.render import Candidate
from vllm_untwisted.requirements import Requirements
from vllm_untwisted.store import Intent, Slot, Store

GiB = 2**30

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
                "offloaded_gib")

#: Host RAM pinned and idle below which trimming the allowance is not worth a start.
TRIM_AT_GIB = 1.0
#: A trimmed start is kept only if this much of the experts' share in VRAM, at most, is
#: lost -- the rounding of slots per layer moves it by a point either way.
TRIM_VRAM_SLACK_PCT = 1
#: An attempt that trimmed the host allowance and was not kept: no worse, or not at all.
UNTRIMMED = "untrimmed"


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
                   publish: Callable[..., None], limit: int | None = None) -> SlotResult:
    """Start a slot's candidates in order until one holds; then, if it pinned host RAM it
    never used, once more with less allowed (`trimmed_allowance`), kept only if it measures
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
        cid = store.add(EngineConfig(name=f"{name} (fit trial {attempt.n})",
                                     options=config.options, env=config.env,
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
            less = trimmed_allowance(cand.config, attempt.experts)
            if less is None:
                _publish_attempt(publish, intent, slot, attempt, of)
                return result
            idle = attempt.experts["experts_idle_gib"]
            attempt.detail += (f"; {idle} GiB of the {cand.config.option('cpu_offload_gb')} "
                               f"GiB host allowance pinned and idle -- trying {less}")
            _publish_attempt(publish, intent, slot, attempt, of)
            trimmed = Attempt(n + 1, attempt.kv_cache_dtype, float(less), trim=True)
            tcid = await trial(trimmed, cand.config.name,
                               cand.config.with_options(cpu_offload_gb=less))
            if tcid is None:
                result.interrupted = None   # what held is still a finding
                result.attempts[-1].outcome = UNTRIMMED
                return result
            if (worse := no_worse(attempt, trimmed)) is None:
                result.config_id = tcid
                trimmed.detail += (f"; with {less} GiB of host RAM allowed rather than "
                                   f"{cand.config.option('cpu_offload_gb')}")
            else:
                trimmed.outcome = UNTRIMMED
                trimmed.detail = (f"kept {cand.config.option('cpu_offload_gb')} GiB allowed: "
                                  f"with {less}, {worse}")
            _publish_attempt(publish, intent, slot, trimmed, of)
            return result
        return result
    except asyncio.CancelledError:
        # Nothing is kept from a cancelled fit, even a winner found before the trim.
        result.config_id = None
        raise
    finally:
        for cid in trials:
            if cid != result.config_id:
                with contextlib.suppress(Exception):
                    store.delete(cid)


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
        # What a change of modes is judged against (`lora_outgrown`).
        "lora_rank": winning.lora_rank if winning else None,
        "attempts": [a.to_doc() for a in result.attempts],
        "software": software or {},
    })


#: The LoRA rank an intent's modes need, when that cannot be known without a download.
UNKNOWN = object()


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


def stale(fit, intent: Intent, slot: Slot | None, *, lora_rank=UNKNOWN) -> list[str]:
    """Why a fit no longer says anything about its intent and slot, if it does not: what
    it was measured against has changed. Of the intent's modes, only LoRA rank can
    (`lora_outgrown`). Software is not judged here -- which changes matter is a question
    for the system-knowledge layer, and the fingerprint is kept for it."""
    reasons = []
    if (outgrown := lora_outgrown(fit.doc, lora_rank)) is not None:
        reasons.append(outgrown)
    if intent.requirements is None:
        reasons.append("the intent states no requirements now")
    elif fit.doc.get("requirements") != intent.requirements.to_doc():
        reasons.append("the intent's requirements have changed")
    if slot is None and fit.slot_id != WHOLE_BOX:
        reasons.append("the slot is gone")
    elif slot is not None:
        was = fit.doc.get("slot") or {}
        if (was.get("gpus"), was.get("vram_gib")) != (list(slot.gpus), slot.vram_gib):
            reasons.append("the slot's budget has changed")
    return reasons
