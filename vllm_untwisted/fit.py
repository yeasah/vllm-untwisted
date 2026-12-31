"""Fit an intent to a slot by starting what it renders to (tier 2).

Step 4 of fitting (`docs/design/fitting.md`, "Fitting, decomposed"). Rendering ranks candidates by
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

**One start measures** (`docs/design/fitting.md`, "Warm before measuring"). Since 0.34 a start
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
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx

from vllm_untwisted import choose as C
from vllm_untwisted import decode_cost as D
from vllm_untwisted import facts as F
from vllm_untwisted import selection, speculation
from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.engine.state import FailureKind
from vllm_untwisted.manager import Engine, NoRoom, Started
from vllm_untwisted.placement import WHOLE_BOX
from vllm_untwisted import render as R
from vllm_untwisted.render import Candidate
from vllm_untwisted.requirements import Requirements, PRECISION
from vllm_untwisted.store import Intent, Slot, Store

GiB = 2**30

#: The intent's offload families, as a configuration's `cpu_offload_params` names them: a
#: part, or -- kept before the plugin took parts -- a module name segment (`render`).
OFFLOAD_FAMILY = {"experts": ("part:experts", "experts"), "vision": ("part:vision", "visual")}


def offloads_experts(params) -> bool:
    """Whether a configuration's `cpu_offload_params` offload routed experts."""
    return bool(set(params or ()) & set(OFFLOAD_FAMILY["experts"]))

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
                "experts_offloadable_gib", "expert_kv_planned_gib", "offloaded_dense_gib",
                "expert_slots_per_layer")

#: Decode tokens a trial with an expert cache generates to be timed: the second half is
#: what counts, once the cache has had the first to warm.
DECODE_TOKENS = 512
#: How often the expert cache reports its hit rate while a trial decodes; kept only on
#: trials, and taken off the configuration that is kept.
STATS_ENV = "EXL3_CACHE_STATS"
#: The plugin's expert cache slots a layer, fixed: plain decode timed without a drafter at
#: the residency it had with one (`_schedule`).
SLOTS_ENV = "EXL3_EXPERT_SLOTS"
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
#: Started and measured within the bounds, but another point was kept.
UNCHOSEN = "unchosen"
#: Held its KV, but decodes slower than the intent allows.
SLOW = "slow"
#: The band's default (`Requirements.steady_slowdown`): a decode timed again lands a point
#: or so either side -- Qwen4 on half measured 40.1% against 40%, and a refit may as well
#: land on 39.9% and keep the other quant (2026-12-11). The bar a refit downloads nothing
#: is judged at this default.
SLOWDOWN_SLACK = 0.02
#: Starts a fit spends confirming predicted points, beyond its base.
CONFIRMS = 2
#: Smaller quants a rule's fit may measure instead, when the one it measured holds nothing at
#: the floor (`smaller_quant`).
CASCADES = 2
#: Lines of a trial's log kept with its attempt.
TRIAL_LOG_LINES = 150
#: Fetching a start's weights before it, outside the slot (`fit_slot`'s `fetch`).
DOWNLOADING = "downloading"
#: Not a finding about the configuration: kept from starting, or from starting properly,
#: by something that passes -- a download that failed (a full disk, the network), card
#: memory something outside untwisted holds. Rules nothing out and teaches nothing; the
#: fit goes on with what it can still measure, and what it keeps says it was hindered.
HINDERED = "hindered"
#: How long a start waits for card memory something else holds -- often a trial just
#: stopped, still letting go -- before it is hindered, and how often it looks.
OCCUPIED_WAIT_S = 30.0
OCCUPIED_POLL_S = 2.0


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
    #: The `max_loras` it started with: adapters one batch may mix.
    max_loras: int | None = None
    #: Whether it was the winner again with less host RAM allowed (`trimmed_allowance`).
    trim: bool = False
    #: Whether it was started to confirm the point the priorities chose from predictions.
    choice: bool = False
    #: The context it was started with.
    context: int | None = None
    #: Refused for want of KV: the context vLLM said it could have held instead.
    could_hold: int | None = None
    #: With an expert cache, a timed decode: ms a token over the first and second halves,
    #: and the hit rate the cache reported at the end.
    decode: dict | None = None
    #: With an expert cache, the estimate from that decode (`decode_cost.py`).
    slowdown: float | None = None
    resident_ms: float | None = None
    #: Where its own resident time could not be told (`TRUSTED_SLOWDOWN`): a trusted one's
    #: taken instead, and what the misses then cost against what the rates say they would.
    resident_from: str | None = None
    miss_scale: float | None = None
    #: Tokens of KV it needed, as judged: with sliding layers, each request's window too.
    need: int | None = None
    #: The attention backend its language model got, as its log said (`logscan`).
    backend: str | None = None
    #: The KV reserve it was started to hold, a context's worth each (`need.kv_reserve`).
    reserve: float | None = None
    #: Started with a speculator: its decode is not one token a step, so it is not timed as
    #: the expert cache's (`measure_decode`) -- its slowdown is predicted from its placement
    #: -- and teaches nothing of the model's resident time.
    speculating: bool = False
    #: Its speculator's method, where it speculates: a block drafter's probe is read apart
    #: (`speculation.best_alone`).
    spec_method: str | None = None
    #: Its speculator's rate and acceptance at no context and at depth (`speculation.probe`).
    speculation: dict | None = None
    #: Started to time plain decode at each number of streams (`speculation.curve`), and
    #: what it found: for a speculator's draft length by batch (`speculation.plan`).
    measure_curve: bool = False
    curve: dict | None = None
    #: And plain decode at the speculator's probe's depth, on its text (`plain_at_depth`);
    #: with it, the speedup there against the speedup at none (`speculation.at_depth`).
    plain_deep: dict | None = None
    depth: dict | None = None
    #: The draft length chosen for each batch size, and why (`speculation.plan`).
    plan: dict | None = None
    #: Its speculator's speedup alone, as measured: its probe's rate at no context against
    #: plain decode's at one stream -- what `predicted["speedup"]` is judged by.
    speedup: float | None = None
    #: Its drafter's attention backend, where it has one: a workspace of its own -- Gemma's
    #: DFlash drafter on FlashInfer, its target on Triton (the user, 2026-12-23).
    draft_backend: str | None = None
    #: Its backend chosen for it, not vLLM's own choice for its KV type: for a speculator
    #: (`render.speculation_backend`). Not what the type gets, nor its refusal the type's.
    backend_forced: bool = False
    #: The KV cache's memory as vLLM reported it, GiB: with `tokens`, its bytes a token.
    kv_gib: float | None = None
    #: Tokens a step schedules, as the engine said: what a sliding layer holds past its
    #: window (`choose.Sliding`).
    batched_tokens: int | None = None
    #: With a quant chosen by a rule: which it started (`choose.Variant.key`).
    quant: str | None = None
    #: The trial configuration it started, while the fit runs: what accepting it keeps.
    config_id: str | None = None
    #: Over the slowdown allowed by less than `SLOWDOWN_SLACK`, and let pass: why.
    lenient: str | None = None
    #: Where its memory went, as vLLM said (`MEMORY_FACTS`): what tells two starts of one
    #: quant apart, besides their KV types (`backend_costs`).
    memory: dict | None = None
    #: Out of memory before its weights had loaded: the quant does not fit, whatever its KV
    #: -- no other KV type of it is started (gemma-4-12B on 6 GiB tried all three, of three
    #: quants, 2026-12-13).
    weights_oom: bool = False
    #: Its weights would not load (`FailureKind.WEIGHTS`): the quant is what failed, for
    #: every KV type -- out of the fit, and learned (`refusals`).
    unloadable: bool = False
    #: Refused because no attention backend here takes its KV type (`KV_UNSUPPORTED`):
    #: the type is ruled out, for every quant, and learned (`refusals`).
    refused_kv: bool = False
    #: What it is started for, said while it runs: the outcome's detail replaces it.
    purpose: str = ""
    #: Started to confirm a prediction: what was predicted of it -- KV tokens, slowdown --
    #: to be judged against what it measured (`regress.py`).
    predicted: dict | None = None
    #: The last lines its engine wrote, kept as it was stopped: a trial's log goes with it,
    #: and why a start came up short is often only there.
    log: list[str] = field(default_factory=list)
    #: The file it was started with -- `vllm serve --config` takes it as is, its
    #: environment in header comments -- and the command: to start it again by hand.
    config_yaml: str | None = None
    command: str | None = None

    def to_doc(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QuantOption:
    """One quant a rule allows (`selection.py`), as a fit takes it: how it differs from the
    one measured, the configurations it renders to in the slot, and what it is."""
    variant: C.Variant
    candidates: Sequence[Candidate]
    choice: dict
    #: Its routed experts, bytes, the whole model's: where it has any.
    experts_bytes: float | None = None
    #: How its KV grows by dtype, where it differs from the measured quant's: with a
    #: speculator, its drafter's layers beside the target's (`facts.drafted_shape`).
    kv_shape: Callable[[str], tuple[float, float, int] | None] | None = None


#: Host rows the expert cache keeps spare to swap through, a rank, at most: carved from
#: the pinned share, so as many experts' worth go to disk however large the allowance.
#: 0.10-0.94 GiB on Qwen4's starts, never more than its experts in VRAM (2026-12-11).
EXPERT_SPARE_GIB = 0.6


@dataclass(frozen=True)
class Prior:
    """A decode measured before, of this model on cards like the slot's: what predicts
    another placement's speed before anything is started here (`predicted_slowdown`).
    The resident time (T0) held within a slot across quants -- 14-16 ms on Qwen4's half,
    18-19 on single -- but not across slots (26-28 on dual, split over two cards), so the
    slot's own is taken first, and otherwise the least of like slots': a T0 too high
    predicts too little slowdown (2026-12-11)."""
    resident_ms: float
    scale: float
    link: D.Link
    #: Where it was measured, to say so.
    source: str
    #: GiB a rank its start held besides the weights, the KV the headers predict and its
    #: experts in VRAM: what the expert cache's own estimate leaves out -- vLLM's KV over
    #: the headers', activations, graphs, the plugin's staging -- 1.2-1.6 GiB more than
    #: the render's overhead on Qwen4's half (2026-12-11). None where it cannot be told.
    unplaced_gib: float | None = None
    #: Not measured at all: a resident time assumed, for a model no fit has decoded yet --
    #: enough to choose among, too little to fetch a better quant on.
    assumed: bool = False


def unplaced(vram_gib: float, ranks: int, facts: dict, context: int, dtype: str,
             reserve: float, experts_vram_gib: float) -> float:
    """`Prior.unplaced_gib`, from a start's slot (`vram_gib` a card, `ranks` of them), its
    checkpoint's facts, the context, KV type and reserve it started with, and the experts
    its expert cache placed in VRAM, a rank."""
    weights = F.weight_bytes(facts, vision=False, embedding=not F.exl3(facts))
    dense = weights - facts["bytes"].get("experts", 0)
    kv = F.kv_bytes(facts, context, dtype) * reserve
    return vram_gib - (dense + kv) / ranks / GiB - experts_vram_gib


def predicted_slowdown(cand: Candidate, experts_bytes: float | None,
                       moe: tuple[int, int] | None, prior: Prior | None) -> float | None:
    """How much slower than resident a candidate decodes, before it is started: its
    experts placed as the expert cache places them -- VRAM what the budget leaves after
    the rest of the weights, the KV at its reserve and the overhead; the host allowance,
    less its spare rows, what it can; the disk the rest -- and costed from a decode
    measured before (`Prior`). 0 for a candidate with nothing offloaded; None without a
    prior or what to place."""
    e = cand.estimate
    kv = cand.config.option("kv_cache_dtype") or "auto"
    if not e.offloaded:
        return F.kv_slowdown(kv)
    if prior is None or not experts_bytes or moe is None or not moe[1]:
        return None
    ranks = max(len(cand.slot.gpus), 1) if not cand.slot.any_of else 1
    dense = e.weights - experts_bytes
    rest = prior.unplaced_gib * GiB * ranks if prior.unplaced_gib is not None else e.overhead
    vram = min(max(e.budget - rest - e.kv - dense, 0.0), experts_bytes)
    outside = experts_bytes - vram
    spare = min(vram, EXPERT_SPARE_GIB * GiB * ranks)
    # Spare rows come out of the allowance, not out of the experts: with an allowance to
    # spare, none of them is on disk (8 GiB's start: 15.91 pinned, 1.63 spare, 14.28 hosted).
    host = min(outside, max(e.offloaded - spare, 0.0))
    placement = D.Placement(vram / ranks / GiB, host / ranks / GiB,
                            (outside - host) / ranks / GiB)
    top_k, per_layer = moe
    shape = D.Shape(1, top_k, experts_bytes / ranks / per_layer)
    base = D.Estimate(prior.resident_ms, 0.0, prior.resident_ms)
    est = D.predict(base, shape, placement, prior.link, prior.scale)
    token = est.token_ms + prior.resident_ms * (F.kv_decode_time(kv) - 1.0)
    return (token - prior.resident_ms) / token if token else 0.0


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
    #: Every point considered, predicted or measured (`choose.Point.to_doc`).
    points: list[dict] = field(default_factory=list)
    #: A survey: points predicted, nothing kept.
    surveyed: bool = False
    #: When nothing met the bounds: each bound's least compromise (`choose.compromises`).
    compromises: list[dict] = field(default_factory=list)
    #: A survey's base, the dtypes it can predict, and those that failed at its floor.
    base: C.Base | None = None
    #: The start that measured it, and the configuration it was started from: what a fit
    #: of the same, soon after, takes as its own base start (`fit_slot`, `measured_base`).
    base_attempt: Attempt | None = None
    base_config: EngineConfig | None = None
    dtypes: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    #: With a quant chosen by a rule: each quant it allows, and the one kept.
    variants: list[C.Variant] = field(default_factory=list)
    variant_dtypes: list[str] = field(default_factory=list)
    quant: dict | None = None
    #: Accepted short of the bounds (`accept`): how, and the start it was kept from.
    degraded: str | None = None
    accepted: Attempt | None = None
    #: What passing conditions kept starts from being measured (`HINDERED`): what is kept
    #: anyway is the best the fit could measure, and a refit may do better.
    hindered: list[str] = field(default_factory=list)
    #: Weights downloaded for its starts, repo@revision: a refit with nothing changed
    #: should download nothing (the user's bar, 2026-12-11).
    downloaded: list[str] = field(default_factory=list)
    #: How long it took, start to end.
    seconds: float | None = None

    @property
    def measured(self) -> bool:
        return self.interrupted is None


def per_rank(kv_bytes, kv_shape, degree: int):
    """The headers' KV bytes as one rank of a `degree`-way split holds them: what its
    measured KV -- one rank's -- is compared with, and grown by."""
    if degree <= 1:
        return kv_bytes, kv_shape
    rank_bytes = (lambda d: kv_bytes(d) / degree) if kv_bytes else None

    def rank_shape(d):
        whole = kv_shape(d)
        return None if whole is None else (whole[0] / degree, whole[1] / degree, whole[2])
    return rank_bytes, (rank_shape if kv_shape else None)


class Accepted(Exception):
    """The fit of this slot was told to stop and keep the best it has found (`accept`)."""


#: What a start that was stopped to accept another is called.
STOPPED = "stopped"


def pct(x: float, beside: float) -> str:
    """`x` as a percentage, to as many places as tell it from `beside` -- a bound it is
    judged against: 40.3% over a 40% limit, not "40% slower, 40% allowed"."""
    for places in (0, 1, 2):
        if f"{x:.{places}%}" != f"{beside:.{places}%}" or x == beside:
            return f"{x:.{places}%}"
    return f"{x:.2%}"


def of_base(slowdown: float, allowed: float) -> str:
    """A slowdown as performance is said: a share of base, the model's fully resident decode
    -- "72%" for 28% slower -- to as many places as tell it from what is allowed (`pct`)."""
    return pct(1.0 - slowdown, 1.0 - allowed)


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
        if kind == str(FailureKind.WEIGHTS):
            return FAILED, (f"its weights did not load -- a file missing, or a checkpoint "
                            f"this software cannot map"
                            + (f": {failure}" if failure else ""))
        if kind == str(FailureKind.KV_UNSUPPORTED):
            return FAILED, (f"no attention backend here takes this KV type"
                            + (f": {failure}" if failure else ""))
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
    whole GiB, rounded up. Whatever else includes dense weights the allowance hosts first,
    which the expert layers' lines never count: Qwen3.6-35B-A3B's 0.83 GiB vision tower,
    left out, trimmed it from 16 GiB to 3 where it needed 4, and spilled 0.62 GiB of experts
    to disk (2026-12-11)."""
    allowed = config.option("cpu_offload_gb")
    if not allowed or not experts or "experts_idle_gib" not in experts \
            or "offloaded_gib" not in experts:
        return None
    idle = float(experts["experts_idle_gib"])
    if idle < TRIM_AT_GIB:
        return None
    dense = float(experts.get("offloaded_dense_gib") or 0.0)
    need = math.ceil(float(experts["offloaded_gib"]) + dense - idle)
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
                   max_context: int | None = None, survey: bool = False,
                   quants: Sequence[QuantOption] | None = None,
                   kv_bytes: Callable[[str], float] | None = None,
                   kv_shape: Callable[[str], tuple[float, float, int] | None] | None = None,
                   kv_split: bool = True,
                   confirms: int = CONFIRMS,
                   fetch: Callable[[str, str, Callable[[], None]], Awaitable[str | None]]
                   | None = None,
                   accept: asyncio.Event | None = None,
                   refused_before: dict[str, str] | None = None,
                   learn_refusal: Callable[[str, str], None] | None = None,
                   occupied: Callable[[], Awaitable[str | None]] | None = None,
                   prior: Prior | None = None,
                   measured_before: Sequence[dict] = (),
                   backend_before: dict[str, float] | None = None,
                   backends_before: dict[str, str] | None = None,
                   passed_over: Sequence[tuple[str, str]] = (),
                   learn_backend: Callable[[dict[str, float], dict[str, str]], None] | None = None,
                   use: str | None = None, quality_default: float | None = None,
                   quality_refs: dict | None = None, speedup_before: float | None = None,
                   speculation_before: dict | None = None,
                   measured_base: tuple[Attempt, EngineConfig] | None = None,
                   kv_scratch: Callable[[str, int, int], float] | None = None,
                   learn_speculation: Callable[[dict], None] | None = None,
                   ) -> SlotResult:
    """Fit an intent to one slot (`docs/design/intents.md`, "Bounds and priorities").

    1. **A base**: the slot's candidates, in the estimate's order at the context floor,
       until one holds -- measured, and with an expert cache, its decode timed.
    2. **Every point predicted** from it -- each allowed KV dtype, and with context
       preferred, each context up to what the model takes (`choose.predict`).
    3. **The best confirmed**: the point the intent's priorities choose is started and
       measured, and the measurement replaces the prediction; again, if the measurement
       moved the ranking, up to `CONFIRMS` starts. What is kept is the best of the points
       measured -- never one only predicted.
    4. **The allowance trimmed**, if what was kept pinned host RAM it never used.

    With a quant chosen by a rule, `quants` are what it allows, the first measured and the
    rest predicted from it (`choose.rebase`); `candidates` are ignored for the first's.
    `kv_bytes(dtype)` is the headers' KV bytes a token, one bound on what a quant's weights
    cost in tokens (`choose.Base.token_bytes`). `fetch(repo, revision, announce)` downloads
    weights before a start that needs them -- outside the slot and the start's timeout --
    calling `announce` first if there is anything to download, and says why not if it could
    not. `occupied()` says why the slot's cards lack the memory it is budgeted, held by
    something outside untwisted, or None.

    Three ways a start can come to nothing. Short or refused is a finding: it rules out
    what needs as much or more. A KV type refused on a quant that otherwise loads is also
    knowledge, about the model on this software and card (`refusals`): `refused_before`
    are skipped, and `learn_refusal` told what is found. And `HINDERED` -- a download
    failed, something else holds the cards -- is neither: the fit goes on with what can
    still be measured (only what is downloaded, after a download fails; nothing more,
    while the cards are held), and what it keeps says so (`SlotResult.hindered`). If
    nothing could be measured, the slot is not a finding either: interrupted.

    A survey stops after 2: the points are what it is for, and nothing is kept. Each start
    runs as the intent's trial -- with its adapters and templates, since they take memory
    too -- and is stopped once measured. Configurations not kept are removed whatever
    happens."""
    req = intent.requirements
    prefer = fitting_priorities(req, moe)
    # An intent with a list of its own is fitted by it (`docs/design/priorities.md`): no
    # bound but the floor -- its context the least kept, no slowdown ruled out, its
    # concurrency the list's -- and every choice capped lexicographic (`choose.best_by`).
    items = req.priorities
    if items:
        from vllm_untwisted import priorities as P
        conc = next((p.target for p in items if p.attribute == "concurrency" and not p.best),
                    {"sequences": req.concurrency, "kv_reserve": req.kv_reserve})
        req = replace(req, context=P.floor_context(use, req.floor_context), max_slowdown=1.0,
                      concurrency=int(conc["sequences"]),
                      kv_reserve=float(conc.get("kv_reserve", 1.0)),
                      prefer=("context",), steady_slowdown=0.0)
        prefer = ("context",)      # every context predicted: the list reaches for it
    # The concurrencies a list's concurrency items are reached for through, its largest the
    # top (`choose.concurrency_ladder`); none without a list -- the intent's own, a bound.
    ladder = None
    if items:
        asked = [p.target for p in items if p.attribute == "concurrency" and not p.best]
        top_s = max([int(t["sequences"]) for t in asked] or [req.concurrency])
        top_r = max([float(t.get("kv_reserve", 1.0)) for t in asked] or [req.kv_reserve])
        ladder = C.concurrency_ladder(top_s, top_r)

    def gained(points, name: str, chosen: Attempt, est) -> list:
        """A speculator's speedup as its confirm start's probe measured it, against the
        base's plain decode -- its placement's, predicted, with an expert cache -- set on
        every point of it, for the provisioned figure it was chosen by. Where it lost to
        that figure, the next never measured is provisioned in its place, the order of
        trial's (`speculation.trial_order`): each probed only where a list could gain."""
        plain = (base[0].decode or {}).get("warm_ms") if base else None
        got = probed_gain(chosen, est, plain)
        if got is None:
            return points
        chosen.speedup = got
        chosen.detail += f"; its speculator {got:g}x alone at its best length, by its probe"
        out = [replace(p, speedup=got) if speculator_of(p.quant) == name else p
               for p in points]
        # Only one that loses to none makes way: a gain short of the provisional figure is
        # still a gain, and the next a start more (Ornith's MTP head, 2026-12-28).
        if got < 1.0:
            seen = []
            for key in options:
                n = speculator_of(key)
                if n and n != name and n not in seen:
                    seen.append(n)
            fresh = next((n for n in seen if all(
                p.speedup is None for p in out if speculator_of(p.quant) == n)), None)
            if fresh is not None:
                out = [replace(p, speedup=speculation.PROVISIONAL_SPEEDUP)
                       if speculator_of(p.quant) == fresh else p for p in out]
        return out

    asked_conc = P.concurrency_target(items) if items else None

    def throughput_at(sequences: int) -> bool:
        """vLLM's throughput mode, at so many at once: past `THROUGHPUT_PAST` always -- the
        expert cache scales poorly past it without -- and where the list's concurrency item
        asks it, once the item is met (the user, 2026-12-30)."""
        return sequences > R.THROUGHPUT_PAST or bool(
            asked_conc and asked_conc.get("throughput")
            and sequences >= int(asked_conc["sequences"]))

    def borrowed_base(cand: Candidate) -> Attempt | None:
        """A survey's base start, where it was of this candidate exactly -- the same
        quant, options and environment -- and held: else None, and the candidate started."""
        if measured_base is None or survey:
            return None
        got, config = measured_base
        if got.outcome != FITS or got.quant != rep_key:
            return None
        if (config.options, config.env) != (cand.config.options, cand.config.env):
            return None
        return got

    # What a start measuring a base must hold: by a list, only the floor, at one request --
    # concurrency is an item like any other, predicted from the base, not a bound it must
    # meet to be measured at all.
    base_need = replace(req, concurrency=1, kv_reserve=1.0) if items else req

    def at_concurrency(p: C.Point) -> C.Point:
        """A point measured at the intent's own concurrency, keyed as a ladder's is."""
        return replace(p, sequences=req.concurrency, reserve=req.kv_reserve) if ladder else p

    # Its speculator's speedup at one stream: this fit's base start's, measured against its
    # plain decode as predicted, once there is one; before, what earlier fits of the model
    # with it measured; none without either -- a gain not known is not counted.
    gain = speedup_before if req.speculator else None

    def pick(points):
        """The point the intent's list or its order chooses."""
        if items:
            if gain:
                points = [replace(p, speedup=gain) for p in points]
            return C.best_by(points, items, floor=req.context,
                             defaults={"quality": quality_default, "refs": quality_refs})
        return C.best(points, prefer)
    result = SlotResult(slot)
    began = time.monotonic()
    # The headers' KV bytes are the whole model's; an engine split across cards measures
    # one rank's share of them, which is what they are compared with.
    # Not where every rank holds all of it -- an MLA latent (`facts.kv_replicated`).
    kv_degree = 1 if slot.any_of or not kv_split else max(len(slot.gpus), 1)
    kv_bytes, kv_shape = per_rank(kv_bytes, kv_shape, kv_degree)
    # What a KV type's backend reserves beside its cache at a context, GiB, a rank: its
    # scratch for the whole context (`facts.kv_scratch_bytes`), not a fixed workspace.
    scratch = (lambda d, ctx: kv_scratch(d, ctx, kv_degree) / GiB) if kv_scratch else None
    # The tokens a step schedules by vLLM's default for the slot's card, where neither the
    # configuration nor the engine says: what a sliding layer holds past its window.
    cards = [g for g in getattr(manager, "gpus", ()) if g.index in slot.gpus]
    batched = default_batched_tokens(min((g.total_gib for g in cards), default=0.0),
                                     cards[0].name if cards else "")
    # The cards a start runs across: what it measures is a card's (`choose.Base.ranks`).
    ranks = 1 if slot.any_of else max(len(slot.gpus), 1)
    trials: list[str] = []
    unfetchable: dict[str, str] = {}
    rep_key = quants[0].variant.key if quants else None
    if quants:
        candidates = quants[0].candidates
    options = {o.variant.key: o for o in quants or ()}
    def shape_for(key: str | None, dtype: str):
        """How an option's KV grows -- its speculator's drafter's layers too -- else the
        measured quant's, a rank's share as `per_rank` makes it."""
        own = options.get(key).kv_shape if key and options.get(key) is not None else None
        if own is not None:
            return per_rank(None, own, kv_degree)[1](dtype)
        return kv_shape(dtype) if kv_shape else None

    # The fit choosing the speculator, none among them: an option of each quant with each
    # (`api.app._speculator_options`), in the order they are tried.
    chooses = any("speculator" in (o.choice or {}) for o in options.values())

    def speculator_of(key: str | None) -> str | None:
        o = options.get(key) if key else None
        spec = (o.choice or {}).get("speculator") if o is not None else None
        return R.speculator_name(spec) if spec else None
    if items:
        # Rendered for the bounds: started at the floor, from which a list reaches, and at
        # its concurrency -- the expert cache told the reserve that takes, or it plans the
        # bounds' and the start is short of the list's: Ornith-1.5-35B-A3B on single held
        # 25K of 36K needed, told 1 for 1.5, 8.85 GiB of expert slots idle (2026-12-28).
        def at_floor(cands, key=None):
            out = []
            for c in cands:
                config = c.config.with_options(
                    max_model_len=req.context, max_num_seqs=req.concurrency,
                    performance_mode="throughput" if throughput_at(req.concurrency) else None)
                if "EXL3_KV_RESERVE" in config.env:
                    dtype = config.option("kv_cache_dtype") or "auto"
                    planned = F.shaped_reserve(shape_for(key, dtype),
                                               req.context, req.kv_reserve, req.concurrency)
                    config = replace(config, env={**config.env,
                                                  "EXL3_KV_RESERVE": f"{round(planned, 3):g}"})
                out.append(replace(c, config=config))
            return out
        candidates = at_floor(candidates)
        options = {k: replace(o, candidates=at_floor(o.candidates, k)) for k, o in options.items()}
    # KV types this model's engines refused on an earlier start, with this software
    # (`refusals`): not started again -- every quant's candidates without them -- and said.
    skipped = dict(refused_before or {})
    # Quants whose weights would not load, before: out of the rule's choice -- the first to
    # measure, if it was one, the next instead.
    wont_load = {k.removeprefix(QUANT_KEY): v for k, v in skipped.items()
                 if k.startswith(QUANT_KEY)}
    skipped = {k: v for k, v in skipped.items() if not k.startswith(QUANT_KEY)}
    if wont_load and options:
        for n, (key, why) in enumerate(wont_load.items(), 1):
            if key in options:
                note = Attempt(-100 - n, "", 0.0, outcome=FAILED, quant=key,
                               detail=f"not started: its weights would not load before -- {why}")
                result.attempts.append(note)
                _publish_attempt(publish, intent, slot, note, len(candidates))
        options = {k: o for k, o in options.items() if k not in wont_load}
        if rep_key in wont_load and options:
            first = next(iter(options.values()))
            options, rep_key = rebased(options, first.variant), first.variant.key
            candidates = options[rep_key].candidates
    # What the rule allows and the plan would not consider here (`_quant_plan`): said.
    for n, (key, why) in enumerate(passed_over, 1):
        note = Attempt(-400 - n, "", 0.0, outcome=FAILED, quant=key, detail=f"not considered: {why}")
        result.attempts.append(note)
        _publish_attempt(publish, intent, slot, note, len(candidates) if quants else 0)
    unloadable: set[str] = set(wont_load)
    # Quants whose weights did not fit the slot, out of memory before they had loaded: out
    # of this fit -- every KV type, every context -- though not learned, being the slot's.
    too_big: set[str] = set()
    if skipped:
        def without(cands):
            return [c for c in cands if (c.config.option("kv_cache_dtype") or "auto") not in skipped]
        candidates = without(candidates)
        options = {k: replace(o, candidates=without(o.candidates)) for k, o in options.items()}
        for n, (dtype, why) in enumerate(skipped.items(), 1):
            note = Attempt(-n, dtype, 0.0, outcome=FAILED, quant=rep_key,
                           detail=f"not started: refused before -- {why}")
            result.attempts.append(note)
            _publish_attempt(publish, intent, slot, note, len(candidates))
    tried = candidates[:limit] if limit else candidates
    of = len(tried)
    # Why the cards are held by something else, once a start found them so: nothing more
    # is started on them (`HINDERED`).
    blocked: str | None = None

    def hinder(why: str) -> None:
        if why not in result.hindered:
            result.hindered.append(why)

    def blocked_now(why: str) -> None:
        nonlocal blocked
        blocked = why
        hinder(why)

    async def held_by_others() -> str | None:
        """Why the slot's cards lack the memory it is budgeted, after waiting a while for
        it -- or None. Once held for good, held from then on."""
        if blocked is not None:
            return blocked
        if occupied is None:
            return None
        waited = 0.0
        while (why := await occupied()) is not None and waited < OCCUPIED_WAIT_S:
            await asyncio.sleep(OCCUPIED_POLL_S)
            waited += OCCUPIED_POLL_S
        if why is not None:
            blocked_now(why)
        return why

    # With a speculator, what each KV type's backend was seen to be here, unforced, and the
    # types whose start Triton would not take -- as earlier fits found, here, and this one.
    rendered: EngineConfig | None = None   # the trial's configuration as rendered
    seen_backends: dict[str, str] = {}
    known_spec = speculation_before or {}
    triton_refused: set[str] = set(known_spec.get("triton_refused") or ())
    # And each drafter's of its own, by drafter and KV type: seen unforced, and refused
    # Triton. Not learned again each fit at a start each (the user, 2026-12-28).
    drafters_known = known_spec.get("drafters") or {}
    draft_seen: dict[tuple[str, str], str] = {
        (d, t): b for d, m in drafters_known.items() for t, b in (m.get("seen") or {}).items()}
    draft_refused: set[tuple[str, str]] = {
        (d, t) for d, m in drafters_known.items() for t in m.get("refused") or ()}

    def drafter_of(config: EngineConfig) -> str:
        spec = config.option("speculative_config")
        return (spec.get("model") if isinstance(spec, dict) else None) or OWN_HEAD

    def speculating(config: EngineConfig) -> tuple[EngineConfig, str | None]:
        known = {**(backends_before or {}), **backends_of(result.attempts), **seen_backends}
        dtype = config.option("kv_cache_dtype") or "auto"
        key = (drafter_of(config), dtype)
        return R.speculation_backend(config, known, {R.SPECULATOR_BACKEND}
                                     if dtype in triton_refused else set(),
                                     draft_seen.get(key), key in draft_refused)

    def drafter_forced(config: EngineConfig) -> bool:
        spec = config.option("speculative_config")
        return isinstance(spec, dict) and bool(spec.get("attention_backend")) and not (
            (rendered_spec := rendered.option("speculative_config") or {})
            .get("attention_backend"))

    async def trial(attempt: Attempt, name: str, config: EngineConfig,
                    need: Requirements) -> str | None:
        """Start one configuration and judge it into `attempt` against `need`; its id, or
        None if the slot was taken (and the result marked interrupted) -- or "" if its
        weights could not be downloaded, judged failed without a start.

        With a speculator, on a backend whose verify holds up (`render.speculation_backend`):
        chosen before the start where its KV type's backend is known, and started again
        where the start says it ran on one that collapses -- or on FlashInfer, where Triton
        would not take it. What is kept never verifies on FA2."""
        nonlocal rendered
        rendered = config
        config, why = speculating(rendered)
        attempt.backend_forced = attempt.backend_forced or (
            config.option("attention_backend") is not None and why is not None)
        cid = await start_trial(attempt, name, config, need)
        if not isinstance(config.option("speculative_config"), dict):
            return cid
        dtype, said = attempt.kv_cache_dtype, []
        drafted = (drafter_of(config), dtype)
        # A few times again at most: the target off FA2 onto Triton, off Triton onto
        # FlashInfer; its drafter off FlashInfer onto Triton, and back where Triton refuses.
        for _ in range(4):
            if not cid:
                return cid
            refused_here = attempt.outcome == FAILED and any(
                BACKEND_REFUSED in line for line in attempt.log or ())
            if refused_here and drafter_forced(config) and drafted not in draft_refused:
                draft_refused.add(drafted)
                said.append(f"its drafter's {R.SPECULATOR_BACKEND} would not take it")
                if config.option("attention_backend") != R.SPECULATOR_BACKEND \
                        or not attempt.backend_forced:
                    config, why = speculating(rendered)
                    result.attempts.remove(attempt)
                    attempt.decode, attempt.memory, attempt.experts = None, None, None
                    attempt.backend_forced = config.option("attention_backend") is not None
                    cid = await start_trial(attempt, name, config, need)
                    said.append(why or "")
                    continue
            if attempt.draft_backend == R.DRAFTER_AVOIDS and not drafter_forced(config) \
                    and (config.option("speculative_config") or {}).get("model") \
                    and drafted not in draft_refused and drafted not in draft_seen:
                draft_seen[drafted] = attempt.draft_backend
                said.append(f"its drafter ran on {attempt.draft_backend}")
                config, why = speculating(rendered)
                result.attempts.remove(attempt)
                attempt.decode, attempt.memory, attempt.experts = None, None, None
                attempt.backend_forced = config.option("attention_backend") is not None
                cid = await start_trial(attempt, name, config, need)
                said.append(why or "")
                continue
            if not attempt.backend_forced and attempt.backend in R.VERIFY_COLLAPSES:
                seen_backends[dtype] = attempt.backend
                said.append(f"it ran on {attempt.backend}, whose verify of a draft collapses "
                            f"at depth")
            elif not attempt.backend_forced and attempt.backend == R.SPECULATOR_BACKEND and \
                    int(config.option("speculative_config").get("num_speculative_tokens")
                        or 0) > R.TRITON_MAX_DRAFT:
                # Triton by vLLM's own choice, its type's backend not known before: a draft
                # longer than its 3D path takes (Gemma-4-12B kept 15, the user, 2026-12-23).
                seen_backends[dtype] = attempt.backend
                said.append(f"it ran on {attempt.backend} with a draft longer than "
                            f"{R.TRITON_MAX_DRAFT}")
            elif attempt.backend_forced and attempt.outcome == FAILED and \
                    config.option("attention_backend") == R.SPECULATOR_BACKEND and \
                    any(BACKEND_REFUSED in line for line in attempt.log or ()):
                triton_refused.add(dtype)
                said.append(f"{R.SPECULATOR_BACKEND} would not take it")
            else:
                break
            config, why = speculating(rendered)
            result.attempts.remove(attempt)
            attempt.decode, attempt.memory, attempt.experts = None, None, None
            attempt.backend_forced = config.option("attention_backend") is not None
            cid = await start_trial(attempt, name, config, need)
            said.append(why or "")
        if said:
            attempt.detail = f"{attempt.detail} -- started again: {'; '.join(filter(None, said))}"
        return cid

    async def start_trial(attempt: Attempt, name: str, config: EngineConfig,
                          need: Requirements) -> str | None:
        result.attempts.append(attempt)
        attempt.reserve = need.kv_reserve
        if fetch is not None and config.option("model"):
            where = f"{config.option('model')}@{config.option('revision') or 'main'}"
            problem = unfetchable.get(where)
            if problem is None:
                announced = False

                def announce() -> None:
                    nonlocal announced
                    announced = True
                    attempt.outcome, attempt.detail = DOWNLOADING, f"downloading {where} first"
                    _publish_attempt(publish, intent, slot, attempt, of)
                problem = await fetch(config.option("model"),
                                      config.option("revision") or "main", announce)
                if announced and problem is None and where not in result.downloaded:
                    result.downloaded.append(where)
                if announced:
                    attempt.detail = attempt.purpose
            if problem is not None:
                # Once is enough: every other start on these weights would fail the same.
                unfetchable[where] = problem
                attempt.outcome, attempt.detail = HINDERED, problem
                hinder(f"a download failed ({problem[:160]})")
                return ""
            attempt.outcome = "starting"
        env = dict(config.env)
        if offloads_experts(config.option("cpu_offload_params")):
            env[STATS_ENV] = STATS_EVERY
        trial_name = f"{name} (fit trial {attempt.n})"
        if store.get(trial_name) is not None:
            # Another's, left behind or still running: this one's own name.
            trial_name = f"{name} (fit trial {attempt.n}, {intent.id[-6:]})"
        again = 1
        while store.get(trial_name) is not None:
            # This fit's own, started again on another backend (`trial`).
            again += 1
            trial_name = f"{name} (fit trial {attempt.n}, {intent.id[-6:]}, {again})"
        cid = store.add(EngineConfig(name=trial_name,
                                     options=config.options, env=env,
                                     launcher=tuple(launcher)),
                        origin="derived", derived_by="fit",
                        description=f"a trial of fitting {intent.name!r} to {slot.name}")
        trials.append(cid)
        attempt.config_id = cid
        if accept is not None and accept.is_set():
            raise Accepted
        if (why := await held_by_others()) is not None:
            attempt.outcome, attempt.detail = HINDERED, f"not started: {why}"
            return ""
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
            started = await _unless_accepted(launch(engine), accept, attempt)
            # Read before stopping it, which settles its state as stopped.
            ready = started is not None and started.ok
            record = started.record if started is not None else None
            facts = dict(record.facts) if record is not None else {}
            failure = record.failure if record is not None else None
            attempt.speculating = isinstance(config.option("speculative_config"), dict)
            if attempt.speculating:
                attempt.spec_method = config.option("speculative_config").get("method")
            if ready and attempt.measure_curve:
                attempt.curve = await speculation.curve(record.port, engine.id)
                attempt.plain_deep = await speculation.plain_at_depth(record.port, engine.id,
                                                                      need.context)
            elif ready and attempt.speculating:
                attempt.speculation = await speculation.probe(record.port, engine.id,
                                                              need.context)
            elif ready and ("experts_vram_gib" in facts or chooses):
                # Timed with an expert cache, for its placement; and choosing a speculator,
                # for plain decode to set each one's probe against.
                attempt.decode = await measure_decode(record.port, engine.id)
                if attempt.decode is not None:
                    hits = [m for line in engine.supervisor.log_tail(400)
                            if (m := HIT_LINE.search(line))]
                    attempt.decode["hit_pct"] = float(hits[-1][1]) if hits else None
        finally:
            attempt.log = list(engine.supervisor.log_tail(TRIAL_LOG_LINES))
            if engine.launched is not None:
                attempt.config_yaml, attempt.command = launched_as(engine)
            # Measured, or failed: either way it has done its job. Shielded, so a
            # cancelled fit still stops what it started.
            with contextlib.suppress(Exception):
                await asyncio.shield(stop(engine.id))
        # With sliding layers, the promise in whole requests: vLLM's tokens are requests
        # at this context times it, fractions of one included, and each request that may
        # run at once pays its window besides (`facts.effective_reserve`).
        promised = need
        shape = shape_for(attempt.quant, attempt.kv_cache_dtype)
        if shape is not None:
            full, sliding, window = shape
            in_flight = 2 * int(facts.get("max_num_batched_tokens")
                                or (engine.launched.option("max_num_batched_tokens")
                                    if engine.launched is not None else None) or batched)
            share = F.window_share(full, sliding, window - 1 + in_flight + SLIDING_BLOCK_SLACK,
                                   attempt.context or need.context)
            promised = replace(need, kv_reserve=F.effective_reserve(
                need.kv_reserve, need.concurrency, share))
        attempt.outcome, attempt.detail = judge(
            promised, ready=ready, facts=facts, compile_state=engine.supervisor.compile_state,
            failure_kind=failure.kind if failure else None,
            failure=(failure.summary if failure else engine.error))
        attempt.need = need_tokens(promised)
        if (spec := attempt.speculation) and spec.get("collapses"):
            attempt.detail += (f" -- its speculator collapses at depth: "
                               f"{spec['deep']['tokens_per_s']:g} tok/s at "
                               f"{spec['deep']['fill']:,} tokens of context, "
                               f"{spec['shallow']['tokens_per_s']:g} at none")
        if promised.kv_reserve > need.kv_reserve + 1e-9 and attempt.outcome == SHORT:
            attempt.detail += (f" -- {max(need.concurrency, math.ceil(need.kv_reserve))} "
                               f"requests at once, each with its sliding window")
        if attempt.outcome != FITS:
            # Short of memory something else took: nothing learned about the configuration.
            why = await held_by_others()
            if why is None and failure is not None and failure.kind == FailureKind.OCCUPIED:
                if PROFILING_MOVED in (failure.summary or ""):
                    # Memory let go while vLLM profiled, twice: the manager starts it once
                    # more before it says so (`Manager.launch`). Nothing of ours did it --
                    # starts and stops take a card in turn -- so something else on the card.
                    why = PROFILE_MOVED_SAID
                    hinder(why)
                else:
                    why = "vLLM found too little of the cards free: something else held them"
                    hinder(why)     # and has let go since: the next start may get them
            if why is None and failure is not None and failure.kind == FailureKind.DISK_FULL:
                # The box's state, not the configuration's: nothing learned of it.
                why = "a disk it writes to is full"
                hinder(why)
            if why is not None:
                attempt.outcome, attempt.detail = HINDERED, f"{why}; {attempt.detail}"
        attempt.memory = {k: float(facts[k]) for k in MEMORY_FACTS if k in facts} or None
        attempt.backend = facts.get("attention_backend")
        attempt.draft_backend = facts.get("draft_attention_backend")
        attempt.refused_kv = failure is not None and failure.kind == FailureKind.KV_UNSUPPORTED
        attempt.weights_oom = (failure is not None and failure.kind == FailureKind.OOM
                               and "weights_gib" not in facts)
        if attempt.weights_oom:
            attempt.detail = "out of memory before its weights had loaded: smaller weights, not a smaller KV"
            if attempt.quant:
                too_big.add(attempt.quant)
        attempt.unloadable = failure is not None and failure.kind == FailureKind.WEIGHTS
        if attempt.unloadable and attempt.quant:
            unloadable.add(attempt.quant)
        attempt.tokens = _tokens(facts)
        if facts.get("estimated_max_model_len"):
            attempt.could_hold = int(facts["estimated_max_model_len"])
        launched = engine.launched
        if launched is not None and launched.option("max_num_batched_tokens"):
            attempt.batched_tokens = int(launched.option("max_num_batched_tokens"))
        if launched is not None and launched.option("enable_lora"):
            attempt.lora_rank = int(launched.option("max_lora_rank"))
            attempt.max_loras = int(launched.option("max_loras") or 1)
        attempt.compile_state = engine.supervisor.compile_state
        attempt.startup_seconds = record.startup_seconds if record else None
        attempt.experts = {k: facts[k] for k in EXPERT_FACTS if k in facts} or None
        # The cache its tokens are, not the profile run's first figure: the extensible
        # cache re-sizes itself after warmup. Muse-Glimmer's 3.50bpw: 3.3 GiB available,
        # 2.56 GiB the cache -- and every prediction from it 0.74 GiB too generous, all of
        # a larger quant's room on a model whose 100K tokens are 100 MiB (2026-12-18).
        kv = facts.get("kv_extended_gib") or facts.get("available_kv_cache_gib")
        if kv:
            attempt.kv_gib = float(kv)
        if facts.get("max_num_batched_tokens"):         # what the engine settled on
            attempt.batched_tokens = int(facts["max_num_batched_tokens"])
        return cid

    link: D.Link | None = None

    async def estimate(attempt: Attempt) -> D.Estimate | None:
        nonlocal link
        if (attempt.decode is None and not attempt.speculating) or moe is None \
                or bandwidth is None:
            return None
        if link is None:
            link = await bandwidth()   # with the trial stopped: the probe needs the card
        est = (_predicted(attempt, moe, link, prior) if attempt.speculating
               else _estimate(attempt, moe, link, prior))
        if est is not None:
            attempt.slowdown = round(est.slowdown, 4)
            attempt.resident_ms = round(est.resident_ms, 2)
        return est

    # What the slot's last fit kept: a start of the same, a hair over the bound, is let pass
    # -- a refit should not change its mind on a decode's noise.
    before = store.get_fit(intent.id, slot.id)
    anchor_was = anchor_of(before.doc if before is not None else None)

    def lenient(attempt: Attempt, slowdown: float, points: list[C.Point],
                key: tuple) -> str | None:
        """Why a start over the slowdown allowed by less than `SLOWDOWN_SLACK` is let
        pass: it is what the last fit kept, or what the priorities choose instead would
        have to be downloaded. None if neither, or if it is over by more."""
        if not 0 < slowdown - req.max_slowdown <= req.steady_slowdown:
            return None
        if anchor_was is not None and (anchor_was["quant"], anchor_was["kv_cache_dtype"]) == \
                (attempt.quant, attempt.kv_cache_dtype):
            return "it is what the last fit kept"
        instead = pick([p for p in points if p.key != key])
        if instead is not None and not instead.measured and not instead.cached:
            return f"{instead.quant or 'the next choice'} would have to be downloaded instead"
        return None

    def over(attempt: Attempt) -> str:
        """What a slow start's detail says of the bound: over it, or let pass."""
        if attempt.lenient:
            return (f" -- over the {req.max_slowdown:.0%} allowed by under "
                    f"{req.steady_slowdown * 100:g} points, let pass: {attempt.lenient}")
        return f" -- over the {req.max_slowdown:.0%} allowed" if attempt.outcome == SLOW else ""

    def within(attempt: Attempt, est: D.Estimate | None,
               points: list[C.Point] | None = None, key: tuple | None = None) -> str | None:
        """Why a start that held misses a bound, or None -- None too for one a hair over
        that `lenient` lets pass, when the points to choose among instead are given."""
        if est is not None and est.slowdown > req.max_slowdown:
            if points is not None and (why := lenient(attempt, est.slowdown, points, key)):
                attempt.lenient = why
                return None
            attempt.outcome = SLOW
            return (f"decode ~{of_base(est.slowdown, req.max_slowdown)} of base, at least "
                    f"{1 - req.max_slowdown:.0%} allowed")
        return None

    async def _trim(attempt: Attempt, name: str, config: EngineConfig,
                    need: Requirements) -> None:
        less = trimmed_allowance(config, attempt.experts)
        if less is None:
            return
        allowed = config.option("cpu_offload_gb")
        detail = (f"{attempt.experts['experts_idle_gib']} GiB of the {allowed} GiB host "
                  f"allowance pinned and idle")
        # Said while it runs: the same configuration again looks redundant, and is not.
        purpose = (f"trimming: the start kept {detail}; the same again with {less} GiB, to give "
                   f"host RAM back if it holds as well")
        trimmed = Attempt(len(result.attempts) + 1, attempt.kv_cache_dtype, float(less),
                          trim=True, context=attempt.context, lenient=attempt.lenient,
                          detail=purpose, purpose=purpose)
        tcid = await trial(trimmed, name, config.with_options(cpu_offload_gb=less), need)
        if not tcid:
            result.interrupted = None   # what held is still a finding
            trimmed.detail = f"{detail}; kept {allowed} GiB allowed: {trimmed.detail}"
            trimmed.outcome = UNTRIMMED
            _publish_attempt(publish, intent, slot, trimmed, of)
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

    async def _without_speculator(name: str, config: EngineConfig, kept: Attempt,
                                  need: Requirements) -> bool:
        """A speculator the fit chose, scheduled at no batch: kept, it would load its
        drafter to draft nothing -- its VRAM the expert cache's, or the KV's, for nothing.
        The kept configuration started again without it, and kept if it holds as well;
        whether that was done."""
        dtype = kept.kv_cache_dtype
        plain = config.with_options(speculative_config=None)
        if "EXL3_KV_RESERVE" in plain.env:
            # The reserve without the drafter's layers: the plain option's (`shape_for`).
            planned = F.shaped_reserve(shape_for(C.quant_key(kept.quant or ""), dtype),
                                       need.context, need.kv_reserve, need.concurrency)
            plain = replace(plain, env={**plain.env, "EXL3_KV_RESERVE": f"{round(planned, 3):g}"})
        purpose = "without its speculator: it pays at no batch, and its drafter would take VRAM for nothing"
        alone = Attempt(len(result.attempts) + 1, dtype, kept.offload_gib, context=kept.context,
                        detail=purpose, purpose=purpose, backend_forced=kept.backend_forced,
                        quant=C.quant_key(kept.quant) if kept.quant else None)
        cid = await trial(alone, name, plain, need)
        if cid and alone.outcome == FITS:
            await estimate(alone)
            result.config_id = cid
            kept.outcome = UNCHOSEN
            if result.quant:
                result.quant = {k: v for k, v in result.quant.items()
                                if k not in ("speculator", "speculator_why")}
            alone.detail = f"{alone.detail}; kept, without its speculator"
            _publish_attempt(publish, intent, slot, alone, of)
            return True
        alone.outcome = UNCHOSEN if alone.outcome == FITS else alone.outcome
        alone.detail = f"{alone.detail}; not kept: it did not hold"
        _publish_attempt(publish, intent, slot, alone, of)
        return False

    async def _schedule(name: str, need: Requirements) -> None:
        """A speculator's draft length at each batch size, 0 where it does not pay: plain
        decode timed at each number of streams, on the kept configuration without its
        drafter -- its expert slots pinned as they were with it -- and the kept start's probe
        (`speculation.plan`). Started again so scheduled, and kept if it holds as well."""
        held = store.get(result.config_id) if result.config_id else None
        spec = held.config.option("speculative_config") if held is not None else None
        kept = next((a for a in result.attempts if a.config_id == result.config_id), None)
        probe = ((kept.speculation or {}).get("shallow") or {}) if kept is not None else {}
        if not isinstance(spec, dict) or not probe.get("per_position") \
                or not probe.get("tokens_per_s"):
            return
        config = held.config
        # Without its drafter, the expert cache's slots pinned to the count it had with it:
        # its experts placed as with the drafter (the plugin's fixed slots put them on disk
        # until fixed, 2026-12-24). Not the drafter loaded and scheduled to draft nothing:
        # with a schedule, this vLLM's MTP drafter fails in warmup (`_prefill` given
        # `num_speculative_steps`, which its signature lacks).
        plain = config.with_options(speculative_config=None,
                                    max_num_seqs=max(speculation.CURVE_STREAMS))
        if kept.experts and kept.experts.get("expert_slots_per_layer"):
            plain = replace(plain, env={**plain.env, SLOTS_ENV:
                                        str(kept.experts["expert_slots_per_layer"])})
        purpose = ("timing plain decode at 1 to 32 streams, without its speculator: where "
                   "a draft pays, and how long, by batch")
        timing = Attempt(len(result.attempts) + 1, kept.kv_cache_dtype, kept.offload_gib,
                         context=kept.context, detail=purpose, purpose=purpose,
                         measure_curve=True,
                         # On the backend the kept one was given: not what its type gets.
                         backend_forced=kept.backend_forced)
        await trial(timing, name, plain, need)
        if timing.curve:   # measured: what it held is not the question, nor ever kept
            timing.outcome = UNCHOSEN
        if not timing.curve:
            timing.detail = f"{timing.detail} -- not timed: the draft length stays as it was"
            _publish_attempt(publish, intent, slot, timing, of)
            return
        # A draft length the intent asks is kept -- as rendered, Triton's hold included --
        # and only scheduled on or off by batch.
        asked = (intent.requirements.speculator or {}).get("tokens")
        if (moved := placement_moved(kept, timing)) is not None:
            purpose = f"{purpose}; its experts placed otherwise than the kept start's: {moved}"
        chosen = speculation.plan(timing.curve, probe["per_position"], probe["tokens_per_s"],
                                  spec.get("method"), int(config.option("max_num_seqs") or 1),
                                  fixed_k=int(spec.get("num_speculative_tokens") or 1)
                                  if asked else None)
        timing.plan = chosen
        timing.detail = f"{purpose} -- {plan_said(chosen)}"
        timing.depth = speculation.at_depth(kept.speculation, timing.plain_deep, timing.curve)
        if timing.depth is not None:
            d = timing.depth
            timing.detail += (f"; at {k_tokens(d['fill'])}, plain decode "
                              f"{d['plain_tokens_per_s']:g} tok/s: the speculator "
                              f"{d['speedup_deep']:g}x there, {d['speedup_none']:g}x at none")
            if d["speedup_none"] > 1.0 >= d["speedup_deep"]:
                timing.detail += " -- its gain lost at depth"
        _publish_attempt(publish, intent, slot, timing, of)
        if chooses and not any(s[2] for s in chosen["schedule"]) \
                and await _without_speculator(name, config, kept, need):
            return
        drafted = int(spec.get("num_speculative_tokens") or 1)
        # Planned, started so scheduled, and for a block drafter planned again from both its
        # steps -- its probe's and the scheduled start's -- and started again if that plan
        # differs: what drafting costs and what verifying does, apart (`speculation.plan`).
        for again_planned in range(2):
            scheduled = scheduled_config(spec, chosen, drafted)
            current = (store.get(result.config_id).config.option("speculative_config")
                       if result.config_id else spec)
            if scheduled == current:
                # Already as planned: the plan is the kept start's, its speedup with it.
                if kept.plan is None:
                    kept.plan = chosen
                return
            purpose = f"scheduling its speculator: {plan_said(chosen)}"
            again = Attempt(len(result.attempts) + 1, kept.kv_cache_dtype, kept.offload_gib,
                            context=kept.context, detail=purpose, purpose=purpose,
                            backend_forced=kept.backend_forced)
            cid = await trial(again, name, config.with_options(speculative_config=scheduled), need)
            if again.outcome == FAILED and "num_speculative_tokens_per_batch_size" in scheduled \
                    and chosen["by_batch"][1]["k"] and chosen["by_batch"][1]["k"] != \
                    spec.get("num_speculative_tokens"):
                # A schedule this vLLM will not start (its MTP drafter's warmup): the length
                # that pays alone, for every batch -- the best of it without one.
                alone_spec = {**spec, "num_speculative_tokens": chosen["by_batch"][1]["k"]}
                again.outcome = UNCHOSEN
                again.detail = (f"{again.detail}; not started so scheduled -- "
                                f"{alone_spec['num_speculative_tokens']} drafted at any batch instead")
                _publish_attempt(publish, intent, slot, again, of)
                purpose = (f"its speculator drafting {alone_spec['num_speculative_tokens']} at any "
                           f"batch: scheduled by batch, it would not start")
                again = Attempt(len(result.attempts) + 1, kept.kv_cache_dtype, kept.offload_gib,
                                context=kept.context, detail=purpose, purpose=purpose,
                                backend_forced=kept.backend_forced)
                cid = await trial(again, name, config.with_options(speculative_config=alone_spec),
                                  need)
            short_by: list[tuple[int, int]] = []     # (context, tokens short) of each start
            for _ in range(3):
                # Short only of context past the intent's floor -- a longer verify reserves
                # more of the KV a request: a shorter context, not the schedule given up
                # (Qwen3.8-27B's seven verified, 220,800 of 240,640, 2026-12-26). vLLM's
                # word is for one request; short of the fit's promise -- four, each with its
                # sliding window -- by what that start says. And a shorter context leaves
                # fewer tokens too, its windows paged as vLLM pages them: 3,894 less context
                # closed 2,035 of a 3,766 shortfall. Where the shortfall comes to none: on the
                # line through two starts, else twice the one's.
                floor_ctx = intent.requirements.context
                if again.outcome != SHORT or not again.context:
                    break
                if again.could_hold and again.could_hold < again.context and not again.tokens:
                    held_ctx = again.could_hold
                elif again.tokens and again.need and again.need > again.tokens:
                    short_by.append((again.context, again.need - again.tokens))
                    held_ctx = context_short_of_none(short_by)
                else:
                    break
                if held_ctx < floor_ctx:
                    break
                again.outcome = UNCHOSEN
                again.detail = f"{again.detail}; started again at {held_ctx:,} context"
                _publish_attempt(publish, intent, slot, again, of)
                purpose = (f"scheduling its speculator at {held_ctx:,} context, the most its "
                           f"draft leaves room for: {plan_said(chosen)}")
                again = Attempt(len(result.attempts) + 1, kept.kv_cache_dtype, kept.offload_gib,
                                context=held_ctx, detail=purpose, purpose=purpose,
                                backend_forced=kept.backend_forced)
                cid = await trial(again, name, config.with_options(
                    speculative_config=scheduled, max_model_len=held_ctx),
                    replace(need, context=held_ctx))
            # What it predicted alone, against what its own probe then measured -- where a
            # draft was scheduled alone: scheduled off, its probe is plain decode, and says
            # nothing of the draft predicted (Gemma-26B's 0.53x "measured" 1.02x, 2026-12-25).
            alone = chosen["by_batch"].get(1) or {}
            if again.speculation is not None and not any(s[2] for s in chosen["schedule"]):
                # Scheduled off at every batch: what its probe timed is plain decode.
                again.speculation["off"] = True
            shallow = (again.speculation or {}).get("shallow") or {}
            rate = shallow.get("tokens_per_s")
            if alone.get("k"):
                again.predicted = {"speedup": alone.get("speedup")}
            if rate and alone.get("k"):
                again.speedup = round(rate * speculation.step_ms(timing.curve, 1) / 1000.0, 2)
                again.detail += (f"; {again.speedup}x measured alone, "
                                 f"{again.predicted['speedup']}x predicted")
            worse = None
            if cid and again.outcome == FITS:
                await estimate(again)
                # Its experts no worse placed, where they are: else holding the need is enough.
                worse = no_worse(kept, again) if kept.experts else None
            held_up = bool(cid and again.outcome == FITS and worse is None)
            if held_up:
                again.plan = chosen
                result.config_id = cid
                again.detail = f"{again.detail}; kept, scheduled"
            else:
                again.outcome = UNCHOSEN if again.outcome == FITS else again.outcome
                if again.outcome == FAILED and "num_speculative_tokens_per_batch_size" in scheduled:
                    # Its draft as it was, every batch: LFM3-1.7B's mamba layers will not take
                    # a length that varies by batch (`mamba_attn`'s decode-only assert,
                    # 2026-12-28), as this vLLM's MTP drafter will not.
                    worse = "this vLLM would not start it scheduled by batch; its draft kept as it was"
                again.detail = f"{again.detail}; not kept: {worse or 'it did not hold'}"
            _publish_attempt(publish, intent, slot, again, of)
            # Again, from both steps, only for a block drafter whose prediction missed.
            if again_planned or not held_up or not speculation.block_verified(spec.get("method")) \
                    or not again.speedup or not alone.get("k") or alone["k"] >= drafted \
                    or abs(again.speedup - alone["speedup"]) <= 0.10 * alone["speedup"]:
                return
            step = 1000.0 * float(shallow.get("mean_accepted") or 1.0) / rate
            chosen = speculation.plan(timing.curve, probe["per_position"], probe["tokens_per_s"],
                                      spec.get("method"), int(config.option("max_num_seqs") or 1),
                                      fixed_k=int(spec.get("num_speculative_tokens") or 1)
                                      if asked else None, second=(alone["k"], step))

    def shortfall(dtype: str, held: int, need: int) -> float | None:
        """Bytes of KV a start was short by: `need` tokens wanted, `held` had. With sliding
        layers, past their reach only the full-attention layers grow -- priced as if every
        layer held every token, gemma-4-12B's 20K short at 32K came to more than any smaller
        quant saves, and its fit stopped after two starts (2026-12-13)."""
        shape = kv_shape(dtype) if kv_shape else None
        if shape is not None:
            full, sliding, window = shape
            reach = window - 1 + 2 * batched + SLIDING_BLOCK_SLACK
            return (full * max(need - held, 0)
                    + sliding * max(min(need, reach) - min(held, reach), 0))
        return max(need - held, 0) * kv_bytes(dtype) if kv_bytes else None

    def predicted_short(dtype: str, offloaded: float) -> str | None:
        """Why a KV type need not be started on the quant being measured, or None: a start
        of it with another type, offloading as much, was short, and what that held, at this
        type's bytes a token less what its backend is known to cost past the profile, is
        still short of what it needed. Muse-Glimmer's 16-bit start held 33,951 tokens of
        68,623: fp8 at twice that is short, and nvfp4 behind FlashInfer's 0.76 GiB holds a
        tenth of it -- both started, on two quants (the user, 2026-12-18)."""
        costs = {**(backend_before or {}), **backend_costs(result.attempts, backend_before, backends_before, scratch)}
        for a in result.attempts:
            if not (a.n > 0 and a.quant == rep_key and a.outcome == SHORT and a.tokens
                    and a.need and a.kv_cache_dtype != dtype
                    and a.offload_gib >= round(offloaded / GiB, 2) - 1e-6) or held_its_plan(a):
                continue
            held = a.tokens * F.KV_DTYPE_BYTES[a.kv_cache_dtype] / F.KV_DTYPE_BYTES[dtype]
            extra = max(costs.get(dtype, 0.0) - costs.get(a.kv_cache_dtype, 0.0), 0.0)
            if scratch is not None and a.context:
                extra = max(extra + scratch(dtype, a.context) - scratch(a.kv_cache_dtype, a.context), 0.0)
            if extra and a.kv_gib:
                held *= max(a.kv_gib - extra, 0.0) / a.kv_gib
            if held < a.need:
                return (f"not started: {a.kv_cache_dtype} held {a.tokens:,} tokens of KV, so "
                        f"{dtype} would hold about {int(held):,}"
                        + (f" behind its backend's {extra:g} GiB" if extra else "")
                        + f", {a.need:,} needed")
        return None

    def recall(points: list[C.Point]) -> list[C.Point]:
        """What the slot's last fit measured and found wanting, where it still is: a start
        slower than the slowdown allowed now rules out its quant and KV type at that context
        and above; one short of KV, every context whose need is past what it held. Not
        predicted again -- nor downloaded and started -- to fail the same: Qwen3.8-Flash-Next
        on single predicted 2.18bpw ~40% slower from 2.05bpw, fetched it, and measured 56%,
        every refit (2026-12-11). And what held within the bounds is not predicted away:
        measured again, where now predicted too slow -- Gemma 4 26B's 3.10bpw with nvfp4
        held 27% slower against 30% allowed, and once nvfp4's backend cost was learned, was
        predicted over and never tried again (the user, 2026-12-14). Which of the last fit's
        starts still apply -- same slot, software and sizing -- is the caller's to say
        (`measured_before`)."""
        points = [replace(p, feasible=False, why="its weights do not load here")
                  if p.quant in unloadable and p.feasible and not p.measured else
                  replace(p, feasible=False, why="its weights did not fit the slot")
                  if p.quant in too_big and p.feasible and not p.measured else p
                  for p in points]
        for a in measured_before:
            q, dtype, ctx = a.get("quant"), a.get("kv_cache_dtype"), a.get("context")
            if not ctx:
                continue
            if a.get("outcome") == FITS:
                slowdown, held = a.get("slowdown"), a.get("tokens")
                if slowdown is None or slowdown > req.max_slowdown or not held:
                    continue
                points = [replace(p, feasible=True, why=None, slowdown=slowdown,
                                  token_ms=(a.get("decode") or {}).get("warm_ms", p.token_ms))
                          if (p.quant, p.kv_cache_dtype) == (q, dtype) and not p.feasible
                          and not p.measured and p.slowdown is not None
                          and p.slowdown > req.max_slowdown
                          and math.ceil(p.context * req.kv_reserve) <= held else p
                          for p in points]
                continue
            if a.get("outcome") == SLOW and a.get("slowdown") is not None \
                    and a["slowdown"] > req.max_slowdown:
                why = (f"measured ~{1 - a['slowdown']:.0%} of base by the last fit, at least "
                       f"{1 - req.max_slowdown:.0%} allowed")
                hit = lambda p, ctx=ctx: p.context >= ctx              # noqa: E731
            elif a.get("outcome") == SHORT and (a.get("tokens") or a.get("could_hold")):
                held = a.get("tokens") or a["could_hold"]
                why = f"the last fit measured {held:,} tokens of KV here"
                hit = lambda p, held=held: math.ceil(p.context * req.kv_reserve) > held  # noqa: E731
            else:
                continue
            points = [replace(p, feasible=False, why=why)
                      if (p.quant, p.kv_cache_dtype) == (q, dtype) and p.feasible
                      and not p.measured and hit(p) else p for p in points]
        return points

    async def offloading_base(points: list[C.Point]) -> tuple[list[C.Point], set[str]]:
        """A base measured resident predicts nothing of a quant that needs the rest of its
        experts off the card: "its weights leave no room". Where the priorities would choose
        one of those if it did start -- better quality, with speed behind it -- the best of
        them is measured offloading, and what needs offload is predicted from that instead.
        Qwen4 on dual: 4.17bpw measured resident, and 6.08bpw, which single ran offloading,
        never tried with twice the VRAM (2026-12-11)."""
        no_room = {p.quant for p in points if not p.feasible and p.why == C.NO_ROOM}
        if not no_room or not options:
            return points, set()
        # Speed before quality: offloading is slower than resident, whatever it predicts.
        order = list(prefer)
        if "quality" not in order or ("performance" in order
                                      and order.index("performance") < order.index("quality")):
            return points, set()
        hoped = pick([replace(p, feasible=True, why=None, context=req.context)
                        if p.quant in no_room else p for p in points])
        if hoped is None or hoped.quant not in no_room:
            return points, set()
        key = hoped.quant
        dtype = attempt0.kv_cache_dtype
        cand = by_quant.get(key, {}).get(dtype)
        if cand is None or not cand.estimate.offloaded:
            return points, set()
        # Predicted too slow, from a decode of the model -- measured, or assumed: not a
        # start, nor a download, to find that out.
        slow = predicted_slowdown(cand, options[key].experts_bytes, moe, prior)
        if slow is not None and slow > req.max_slowdown:
            return points, set()
        attempt0.detail += (f"; {key} would be better, and starts only offloading: "
                            f"measuring it")
        _publish_attempt(publish, intent, slot, attempt0, of)
        two = Attempt(len(result.attempts) + 1, dtype, round(cand.estimate.offloaded / GiB, 2),
                      context=req.context, quant=key)
        cid = await trial(two, cand.config.name, cand.config, base_need)
        if cid is None:
            result.interrupted = None       # what held is still a finding
            return points, set()
        mine = rebased(options, options[key].variant)
        tag2 = lambda p: at_concurrency(C.tagged([p], mine[key].variant)[0])   # noqa: E731
        if two.outcome != FITS:
            _publish_attempt(publish, intent, slot, two, of)
            if two.outcome == HINDERED:
                return points, set()
            return _replace(points, tag2(C.Point(dtype, req.context, False, two.detail,
                                                 measured=True))), set()
        est2 = await estimate(two)
        missed = within(two, est2, points,
                        (key, dtype, req.context))
        if est2 is not None:
            two.detail += (f"; decode ~{of_base(est2.slowdown, req.max_slowdown)} of base, "
                           f"estimated" + over(two))
        _publish_attempt(publish, intent, slot, two, of)
        grid2 = _base(two, est2, moe, link, req, quant=key, ranks=ranks,
                      floor=kv_bytes(dtype) if kv_bytes else None,
                      sliding_shape=kv_shape(dtype) if kv_shape else None, batched=batched)
        grid2 = replace(grid2, backend={**(backend_before or {}),
                                        **backend_costs(result.attempts, backend_before, backends_before, scratch)},
                        scratch=scratch)
        if grid2.experts is None:
            return _replace(points, C.measured(tag2(C.Point(dtype, req.context, missed is None,
                                                            missed)),
                                               feasible=missed is None, why=missed,
                                               estimate=est2)), set()
        dtypes = [d for d in by_quant.get(key, {}) if d not in failed_types]
        fresh = C.predict(grid2, floor=req.context, max_context=max_context,
                          max_slowdown=req.max_slowdown, dtypes=dtypes,
                          prefer_context="context" in prefer,
                          variants=[mine[k].variant for k in sorted(no_room) if k in mine],
                          ladder=ladder)
        fresh = [p if p.kv_cache_dtype in by_quant.get(p.quant, {}) or not p.feasible
                 else replace(p, feasible=False,
                              why=f"{p.quant} renders no {p.kv_cache_dtype} configuration here")
                 for p in fresh]
        here2 = tag2(C.Point(dtype, req.context, missed is None, missed))
        fresh = _replace(fresh, C.measured(here2, feasible=missed is None, why=missed,
                                           estimate=est2))
        started[here2.key] = (two, cand.config.name, cand.config, cid, req)
        return [p for p in points if p.quant not in no_room] + fresh, no_room

    try:
        # 1. A base: the first candidate that holds at the floor. One short of memory
        # rules out every later one that needs at least as much -- a KV dtype as wide or
        # wider, offloading no more; one that failed otherwise rules out nothing.
        base = None
        n = 0
        cascades = 0
        while True:
            short: list[tuple[float, float]] = []
            fetch_failed = False
            for cand in tried:
                dtype = cand.config.option("kv_cache_dtype") or "auto"
                offloaded = cand.estimate.offloaded
                if any(F.KV_DTYPE_BYTES[dtype] >= width and offloaded <= off
                       for width, off in short):
                    continue
                # Refused by a start of this fit -- another quant's: the type, not the quant,
                # is what failed (`refusals`). Muse-Glimmer tried turboquant on two quants,
                # refused both times (the user, 2026-12-18).
                if any(a.refused_kv and a.kv_cache_dtype == dtype for a in result.attempts):
                    continue
                if (why := predicted_short(dtype, offloaded)) is not None:
                    note = Attempt(-300 - len(result.attempts), dtype, round(offloaded / GiB, 2), outcome=SHORT,
                                   context=req.context, quant=rep_key, detail=why)
                    result.attempts.append(note)
                    _publish_attempt(publish, intent, slot, note, of)
                    continue
                if (borrowed := borrowed_base(cand)) is not None:
                    # Measured by this slot's preview, of this very configuration: its
                    # start, not another (the user, 2026-12-30). Not kept itself -- the
                    # preview kept no configuration -- so a point chosen at it is started.
                    n += 1
                    attempt = replace(borrowed, n=n, config_id=None,
                                      detail=f"{borrowed.detail}; measured by this slot's preview")
                    result.attempts.append(attempt)
                    base = (attempt, cand, None, await estimate(attempt))
                    break
                n += 1
                attempt = Attempt(n, dtype, round(offloaded / GiB, 2), context=req.context,
                                  quant=rep_key)
                failing = len(unfetchable)
                cid = await trial(attempt, cand.config.name, cand.config, base_need)
                if cid is None:
                    return result
                if attempt.outcome == FITS:
                    base = (attempt, cand, cid, await estimate(attempt))
                    # As it was judged, before what the fit goes on to say of it.
                    result.base_attempt, result.base_config = replace(attempt), cand.config
                    gain = probed_gain(attempt, base[3]) or gain
                    break
                if attempt.outcome == SHORT:
                    short.append((F.KV_DTYPE_BYTES[dtype], offloaded))
                _publish_attempt(publish, intent, slot, attempt, of)
                fetch_failed = len(unfetchable) > failing
                if blocked is not None or fetch_failed or attempt.unloadable \
                        or attempt.weights_oom:
                    break       # the cards, or its weights: the same for every candidate
            if base is not None or blocked is not None:
                break
            mine = [a for a in result.attempts if a.quant == rep_key]
            if not mine:
                # Nothing of it started, nor said why: every KV type it renders ruled out
                # before a start -- refused before, or by this fit on another quant. Said, and
                # what follows is said of it (LFM3-1.7B on single: "list index out of range",
                # 2026-12-28).
                note = Attempt(-400 - len(result.attempts), "", 0.0, outcome=FAILED,
                               quant=rep_key, detail="not started: every KV type it renders "
                                                     "here is ruled out")
                result.attempts.append(note)
                mine = [note]
            if options and rep_key in unloadable:
                # Its weights will not load, whatever the KV: the best of the rest instead.
                tried_keys = {a.quant for a in result.attempts}
                nxt = next((o for k, o in options.items()
                            if k not in tried_keys and k not in unloadable), None)
                if nxt is None:
                    break
                mine[-1].detail += f"; {nxt.variant.key} instead"
            elif options and fetch_failed:
                # Not downloaded, and downloading failed: a quant that is here instead,
                # the best the rule allows of those -- not a cascade, which is about size.
                tried_keys = {a.quant for a in result.attempts}
                nxt = next((o for k, o in options.items()
                            if o.variant.cached and k not in tried_keys), None)
                if nxt is None:
                    break
                mine[-1].detail += f"; {nxt.variant.key} is downloaded: measuring it instead"
            else:
                if not options or cascades >= CASCADES:
                    break
                shorts = [a for a in mine if a.n > 0 and a.outcome == SHORT and a.tokens]
                if shorts and all(held_its_plan(a) for a in shorts):
                    # The KV the expert cache was told to plan, held: a smaller quant gives
                    # its room to experts, not to KV.
                    mine[-1].detail += ("; each start held the KV the expert cache planned, "
                                        "so a smaller quant would hold no more")
                    _publish_attempt(publish, intent, slot, mine[-1], of)
                    break
                # With a quant chosen by a rule, nothing holding at the floor is a finding
                # about the quant measured, not the rule: what the refusals say was
                # missing, in weights, picks a smaller quant to measure instead -- once a
                # download has failed, of those already here.
                pool = options if not unfetchable else {
                    k: o for k, o in options.items() if o.variant.cached or k == rep_key}
                # A smaller quant, not the same with a speculator: what held is the question.
                pool = {k: o for k, o in pool.items() if speculator_of(k) is None}
                def likely(o: QuantOption) -> bool:
                    c = next(iter(o.candidates), None)
                    slow = None if c is None else predicted_slowdown(c, o.experts_bytes, moe,
                                                                     prior)
                    return slow is not None and slow <= req.max_slowdown
                nxt = smaller_quant(pool, rep_key, mine, req, kv_bytes, likely, shortfall)
                if nxt is None:
                    break
                cascades += 1
                c0 = next(iter(nxt.candidates), None)
                slow = None if c0 is None else predicted_slowdown(c0, nxt.experts_bytes, moe,
                                                                  prior)
                mine[-1].detail += (f"; {nxt.variant.key} is small enough to try instead"
                                    + (f", predicted ~{of_base(slow, req.max_slowdown)} of base "
                                       f"(from {prior.source})"
                                       if slow and prior is not None else ""))
            _publish_attempt(publish, intent, slot, mine[-1], of)
            options = rebased(options, nxt.variant)
            rep_key = nxt.variant.key
            tried = nxt.candidates[:limit] if limit else nxt.candidates
            candidates = tried
        if base is None and result.hindered:
            result.interrupted = ("nothing could be measured: " + "; ".join(result.hindered))
            return result
        if base is None:
            result.compromises = C.compromises_unstarted(
                {a.kv_cache_dtype: a.could_hold for a in result.attempts if a.could_hold},
                floor=req.context, reserve=req.kv_reserve)
            return _settled(store, result)
        attempt, cand, cid, est = base
        attempt0 = attempt
        missed = within(attempt, est)

        # 2. Every point, predicted from it -- of every quant the rule allows.
        by_quant = {rep_key: {c.config.option("kv_cache_dtype") or "auto": c for c in tried}}
        for key, o in options.items():
            if key != rep_key:
                by_quant[key] = {c.config.option("kv_cache_dtype") or "auto": c
                                 for c in o.candidates}
        by_dtype = by_quant[rep_key]
        # A dtype that failed at the floor is off the grid: short at the floor is short
        # above it, and a backend that refuses it refuses it at any length.
        failed = {a.kv_cache_dtype: a for a in result.attempts
                  if a.outcome not in (FITS, HINDERED) and (a.quant == rep_key or a.n < 0)}
        variants = [o.variant for o in options.values()] or None
        own = options[rep_key].variant if options else None

        def tag(p: C.Point) -> C.Point:
            return at_concurrency(C.tagged([p], own)[0])

        grid = _base(attempt, est, moe, link, req, quant=rep_key, ranks=ranks,
                     floor=kv_bytes(attempt.kv_cache_dtype) if kv_bytes else None,
                     sliding_shape=kv_shape(attempt.kv_cache_dtype) if kv_shape else None,
                     batched=batched)
        # What each KV type's backend costs, as this fit's starts measured it or an earlier
        # fit's did: out of the KV's room, before predicting it (`backend_costs`).
        grid = replace(grid, backend={**(backend_before or {}), **backend_costs(result.attempts, backend_before, backends_before, scratch)},
                       scratch=scratch)
        # Short at the floor is short for the quant measured; another's weights may leave
        # room. Refused is refused for every quant.
        refused = [d for d, a in failed.items() if a.outcome == FAILED]
        failed_types = refused
        others = [d for d in by_dtype if d not in refused]
        points = []
        for group, dtypes in (([own] if own else None, [d for d in by_dtype
                                                        if d not in failed]),
                              ([v for v in variants or () if v is not own], others)):
            if group is None or group:
                points += C.predict(grid, floor=req.context,
                                    max_context=max_context, max_slowdown=req.max_slowdown,
                                    dtypes=dtypes, prefer_context="context" in prefer,
                                    variants=group, ladder=ladder)
        # A quant that renders no configuration with a dtype cannot be started with it.
        points = [p if p.quant is None or p.kv_cache_dtype in by_quant.get(p.quant, {})
                  or not p.feasible else replace(p, feasible=False,
                                                 why=f"{p.quant} renders no {p.kv_cache_dtype} "
                                                     f"configuration here")
                  for p in points]
        for dtype, miss in failed.items():
            points = _replace(points, tag(C.Point(dtype, req.context, False, miss.detail,
                                                  measured=True)))
        # A quant measured before this one and short at the floor is short above it too,
        # whatever is predicted from the one measured since.
        for a in result.attempts:
            if a.quant not in (None, rep_key) and a.outcome == SHORT:
                points = [replace(p, feasible=False, why=a.detail,
                                  measured=p.context == req.context)
                          if (p.quant, p.kv_cache_dtype) == (a.quant, a.kv_cache_dtype)
                          and p.context >= req.context else p for p in points]
        here = tag(C.Point(attempt.kv_cache_dtype, req.context, missed is None, missed))
        if missed and est is not None:
            # Judged again, now that what would be chosen instead is known.
            attempt.outcome = FITS
            missed = within(attempt, est, points, here.key)
            here = replace(here, feasible=missed is None, why=missed)
        if est is not None:
            attempt.detail += (f"; decode ~{of_base(est.slowdown, req.max_slowdown)} of base, "
                               f"estimated" + over(attempt))
        measured_here = C.measured(here, feasible=missed is None, why=missed, estimate=est)
        if cid is None:
            # A preview's start: what it measured stands, but nothing of it can be kept --
            # chosen, it is started as any prediction is.
            measured_here = replace(measured_here, measured=False)
        points = _replace(points, measured_here)
        started = {here.key: (attempt, cand.config.name, cand.config, cid, req)} if cid else {}
        # Quants predicted from a second base, one measured offloading (`offloading_base`).
        offloaded: set[str] = set()
        if not survey and grid.experts is None:
            points, offloaded = await offloading_base(points)
        points = recall(points)
        top = pick(steady(points, anchor_was, req.max_slowdown, req.steady_slowdown))
        if top is not None and not top.measured:
            attempt.detail += (f"; the priorities choose "
                               + (f"{top.quant} with " if top.quant else "")
                               + f"{top.kv_cache_dtype} at "
                               f"{top.context:,} context, predicted"
                               + (f" {performance_said(top)}"
                                  if top.slowdown is not None or top.speedup
                                  else "") + ("" if survey else " -- trying it"))
        _publish_attempt(publish, intent, slot, attempt, of)
        result.points = [replace(p, speedup=gain).to_doc() if gain and items else p.to_doc()
                         for p in points]
        publish("fit.points", intent=intent.id, name=intent.name, slot=slot.name,
                points=result.points)
        if survey:
            result.surveyed = True
            # What a survey keeps: the base, to predict from again for any bounds.
            result.base = grid
            result.dtypes = [d for d in by_dtype if d not in failed]
            result.failed = {d: m.detail for d, m in failed.items()}
            result.variants = variants or []
            result.variant_dtypes = others
            return result

        # 3. The best, confirmed by starting it, until a measured point is best.
        spent = 0
        refunded: set[tuple] = set()
        while top is not None and not top.measured and spent < confirms:
            spent += 1
            cand = by_quant[top.quant][top.kv_cache_dtype]
            need = replace(req, context=top.context)
            config = cand.config.with_options(max_model_len=top.context)
            if top.sequences is not None:
                # At the point's own concurrency: as many at once, its reserve the expert
                # cache's to plan by, and judged by what it promises.
                need = replace(need, concurrency=top.sequences, kv_reserve=top.reserve)
                config = config.with_options(
                    max_num_seqs=top.sequences,
                    performance_mode="throughput" if throughput_at(top.sequences) else None)
                if "EXL3_KV_RESERVE" in config.env:
                    # As the promise is judged: with sliding layers, a window a request.
                    planned = F.shaped_reserve(shape_for(top.quant, top.kv_cache_dtype),
                                               top.context, top.reserve, top.sequences)
                    config = replace(config, env={**config.env,
                                                  "EXL3_KV_RESERVE": f"{round(planned, 3):g}"})
            chosen = Attempt(len(result.attempts) + 1, top.kv_cache_dtype,
                             round(cand.estimate.offloaded / GiB, 2), choice=True,
                             context=top.context, quant=top.quant,
                             predicted={"kv_tokens": top.kv_tokens, "slowdown": top.slowdown})
            chosen.purpose = chosen.detail = (
                "confirming what the priorities chose"
                + (f", predicted {performance_said(top)}"
                   if top.slowdown is not None or top.speedup else "")
                + (f", {top.kv_tokens:,} tokens of KV" if top.kv_tokens else ""))
            failing = len(unfetchable)
            ccid = await trial(chosen, cand.config.name, config, need)
            if ccid is None:
                result.interrupted = None   # what held is still a finding
                break
            if len(unfetchable) > failing:
                # A download failed -- a full disk, as often as not: the rest is chosen from
                # what is here, not by fetching the next quant only for it to fail too.
                gone = f"not downloaded, and downloading failed ({chosen.detail[:120]})"
                points = [replace(p, feasible=False, why=gone)
                          if not p.measured and not p.cached else p for p in points]
            if chosen.refused_kv:
                spent -= 1      # refused at once, and settles the type: not a confirm spent
                # The type, not the point: every quant's every context of it is out --
                # not the next context down, refused the same (gemma-4-26B, turboquant,
                # twice, until the confirms were spent and nothing was kept).
                no = f"{chosen.kv_cache_dtype} KV refused: {chosen.detail[:120]}"
                points = [replace(p, feasible=False, why=no)
                          if p.kv_cache_dtype == chosen.kv_cache_dtype and not p.measured
                          and p.feasible else p for p in points]
            if chosen.outcome == HINDERED:
                # Not measured: out of the running for this fit, and for no other reason.
                points = _replace(points, replace(top, feasible=False, why=chosen.detail))
                _publish_attempt(publish, intent, slot, chosen, of)
                if blocked is not None:
                    break       # nothing more starts while the cards are held
                points = recall(points)
                top = pick(steady(points, anchor_was, req.max_slowdown, req.steady_slowdown))
                continue
            cest = await estimate(chosen) if chosen.outcome == FITS else None
            why = (within(chosen, cest, points, top.key) if chosen.outcome == FITS
                   else chosen.detail)
            if cest is not None:
                chosen.detail += (f"; decode {cest.token_ms:.1f} ms a token, ~"
                                  f"{of_base(cest.slowdown, req.max_slowdown)} of base"
                                  + over(chosen))
            # The decode model's miss, where it was measured: every other prediction of the
            # grid corrected by it before the next choice -- not a sibling started with the
            # same error (Laguna-S on single: tq4 predicted 49%, measured 46%, then nvfp4 at
            # the same context predicted 52%, measured 45%; the user, 2026-12-30).
            if cest is not None and grid.experts is not None and not chosen.speculating:
                points = corrected(points, top.slowdown, cest.slowdown)
            points = _replace(points, C.measured(top, feasible=why is None, why=why,
                                                 estimate=cest))
            if chosen.outcome == SHORT and not chosen.tokens and not chosen.could_hold:
                # No room for any KV at all -- 0 blocks: a step down in context frees next to
                # nothing of what took it, and only the floor is worth a start of the quant
                # and type. Muse-Glimmer's 4.00bpw with nvfp4 had none at 128K, and was tried
                # at 124K, none again (the user, 2026-12-18).
                none = f"no room for any KV at {top.context:,}: only the floor is worth a start"
                points = [replace(p, feasible=False, why=none)
                          if (p.quant, p.kv_cache_dtype) == (top.quant, top.kv_cache_dtype)
                          and not p.measured and p.feasible and p.context > req.context else p
                          for p in points]
            # What it held -- started, or as vLLM said when it refused -- corrects every
            # prediction of its KV type, so the next start is not the next step down.
            held = chosen.tokens if chosen.outcome == FITS else chosen.could_hold
            if grid.experts is None and top.quant not in offloaded and held:
                # What the resident base predicted; the offloading one's stand apart.
                points = C.recalibrated([p for p in points if p.quant not in offloaded],
                                        top, held, reserve=req.kv_reserve,
                                        floor=req.context, max_context=max_context,
                                        prefer_context="context" in prefer,
                                        base=grid) + \
                    [p for p in points if p.quant in offloaded]
            elif held and chosen.outcome != FITS:
                # Predicted from an expert cache's start, whose KV trades with its slots, the
                # predictions are not rescaled -- but what vLLM said this quant and KV type
                # hold caps them: the next start is within it, not a step down that is short
                # too, spending the confirms (4.0bpw predicted from an offloading 6.0bpw).
                cap = f"{held:,} tokens of KV held at {top.context:,}"
                points = [replace(p, feasible=False, why=cap)
                          if (p.quant, p.kv_cache_dtype) == (top.quant, top.kv_cache_dtype)
                          and p.feasible and not p.measured
                          and math.ceil(p.context * req.kv_reserve) > held else p
                          for p in points]
            if chooses and (name_ := speculator_of(top.quant)) is not None:
                points = gained(points, name_, chosen, cest)
            started[top.key] = (chosen, cand.config.name, config, ccid, need)
            points = recall(points)
            top = pick(steady(points, anchor_was, req.max_slowdown, req.steady_slowdown))
            pair = (chosen.quant, chosen.kv_cache_dtype)
            if chosen.outcome == SHORT and chosen.could_hold and top is not None \
                    and (top.quant, top.kv_cache_dtype) == pair and pair not in refunded \
                    and top.kv_tokens is not None and top.kv_tokens <= chosen.could_hold:
                # Refused, but vLLM said what it could hold, and the next is the same quant
                # and type at a context that holds by its word, not a prediction's: not a
                # confirm spent -- once a pair. Muse-Glimmer's SC_4.00bpw_H5 with nvfp4 could
                # hold 119,616 where 44,720 were needed, and the confirms ran out before it
                # was started at any context that did (the user, 2026-12-18).
                refunded.add(pair)
                spent -= 1
            _publish_attempt(publish, intent, slot, chosen, of)
        result.points = [replace(p, speedup=gain).to_doc() if gain and items else p.to_doc()
                         for p in points]

        # What is kept: the best measured point.
        final = pick([p for p in points if p.measured])
        if final is None and result.hindered:
            result.interrupted = ("nothing measured meets the bounds, and what might "
                                  "could not be: " + "; ".join(result.hindered))
            return _settled(store, result)
        if final is None:
            result.compromises = C.compromises(
                grid, floor=req.context, max_slowdown=req.max_slowdown,
                dtypes=[d for d in by_dtype if d not in failed],
                excluded=[d for d in req.exclude.get("kv_cache_dtype", ())],
                allowance=req.offload_gib if "experts" in req.offload else None,
                ranks=ranks)
            return _settled(store, result)
        kept, name, config, cid, need = started[final.key]
        result.config_id, result.name = cid, name
        if final.quant is not None:
            result.quant = options[final.quant].choice
        for other, *_ in started.values():
            if other is not kept and other.outcome == FITS:
                other.outcome = UNCHOSEN
        # 4. The allowance, trimmed.
        await _trim(kept, name, config, need)
        # 5. With a speculator, its draft length by batch.
        await _schedule(name, need)
        return _settled(store, result)
    except Accepted:
        # Told to stop here and keep the best start so far, short of the bounds as it is.
        return _settled(store, _accepted(store, intent, slot, result, req))
    except asyncio.CancelledError:
        # Nothing is kept from a cancelled fit, even a winner found before the trim.
        result.config_id = None
        raise
    finally:
        result.seconds = round(time.monotonic() - began, 1)
        if learn_refusal is not None:
            for dtype, why in refusals(result.attempts).items():
                learn_refusal(dtype, why)
        # And which backend each KV type gets -- a start redone on another for a speculator
        # included, for the next fit to choose before it starts.
        seen = {**seen_backends, **backends_of(result.attempts)}
        costs = backend_costs(result.attempts, backend_before, backends_before, scratch)
        if learn_backend is not None and (costs or seen):
            learn_backend(costs, seen)
        # And what a speculator's backends would not take, or were given unforced.
        if learn_speculation is not None and (triton_refused or draft_seen or draft_refused):
            drafters: dict[str, dict] = {}
            for (d, t), b in draft_seen.items():
                drafters.setdefault(d, {"seen": {}, "refused": []})["seen"][t] = b
            for d, t in sorted(draft_refused):
                drafters.setdefault(d, {"seen": {}, "refused": []})["refused"].append(t)
            learn_speculation({"triton_refused": sorted(triton_refused), "drafters": drafters})
        for cid in trials:
            if cid != result.config_id:
                with contextlib.suppress(Exception):
                    store.delete(cid)


#: A learned refusal of a whole quant, not a KV type: its weights would not load.
QUANT_KEY = "quant:"

#: Attention backends with workspaces vLLM's profile does not see, and what one costs, GiB,
#: where nothing here measured it: FlashInfer's, 0.76 on Muse-Glimmer, 0.78 in the user's
#: kernel analysis (2026-12-18, 2026-12-23). Every other backend's is taken as none.
COSTLY_BACKENDS = {"FLASHINFER": 0.76}

def costed_backend(attempt: Attempt) -> str:
    """What a start's workspace is the cost of: its backend, and its drafter's where it has
    one -- a drafter on FlashInfer costs its workspace whatever its target is on."""
    return attempt.backend + (f"+{attempt.draft_backend}" if attempt.draft_backend else "")


def backend_cost_prior(backends: str | None) -> float:
    """What a start's backends cost past the profile where nothing here measured it: each
    costly one's workspace (`COSTLY_BACKENDS`), a drafter's as a target's."""
    return sum(COSTLY_BACKENDS.get(b, 0.0) for b in (backends or "").split("+"))


#: vLLM's word that an attention backend given to it will not take the configuration.
BACKEND_REFUSED = "is not valid for this configuration"

#: vLLM's account of a start's memory: its profile summary, and what was free after warmup.
MEMORY_FACTS = ("consumed_memory_gib", "peak_activation_gib", "cudagraph_memory_gib",
                "warmup_free_gib")


def fitting_priorities(req: Requirements, moe) -> tuple[str, ...]:
    """What a fit maximizes, in order: the intent's priorities -- and, where a longer context
    costs nothing, context last of all. Below every stated priority, it only settles what they
    leave even: Gemma-4-12B kept 32K where its KV held 128K, one sequence at a time (the user,
    2026-12-23). Not with experts in the expert cache, which plans KV for the context it is
    given, and takes it from the slots."""
    cached = bool(moe) and "experts" in req.offload and req.offload_gib > 0
    if "context" in req.prefer or cached:
        return tuple(req.prefer)
    return (*req.prefer, "context")


def context_short_of_none(short_by: list[tuple[int, int]]) -> int:
    """The context at which a start would be short of nothing, from starts short by so many
    tokens at so much context: on the line through the last two -- a shorter context leaves
    fewer tokens too, where sliding windows are paged, and 3,894 less closed 2,035 of a 3,766
    shortfall (Qwen3.8-27B, 2026-12-26) -- else, from one, twice its shortfall below it. A
    block below that, for what pages round to."""
    if len(short_by) >= 2:
        (c0, s0), (c1, s1) = short_by[-2:]
        if c0 != c1 and s0 > s1:
            return int(c1 - s1 * (c0 - c1) / (s0 - s1)) - SLIDING_BLOCK_SLACK
    context, short = short_by[-1]
    return context - 2 * short - SLIDING_BLOCK_SLACK


def placement_moved(before: Attempt, after: Attempt) -> str | None:
    """How a start's experts sit otherwise than another's, by more than a tenth of a GiB in
    VRAM or on disk -- or None: what a curve timed on it prices is then not the other's."""
    a, b = before.experts or {}, after.experts or {}
    try:
        vram = float(b["experts_vram_gib"]) - float(a["experts_vram_gib"])
        disk = float(b.get("experts_disk_gib") or 0) - float(a.get("experts_disk_gib") or 0)
    except (KeyError, ValueError):
        return None
    if abs(vram) <= 0.1 and abs(disk) <= 0.1:
        return None
    return f"{vram:+.2f} GiB in VRAM, {disk:+.2f} GiB on disk"


def scheduled_config(spec: dict, chosen: dict, drafted: int) -> dict:
    """A speculator's config as its plan schedules it: a block drafter drafting its whole
    block and verifying the plan's length of it at each batch; another drafting the plan's
    longest, its length by batch where it varies -- none at all scheduled off."""
    if speculation.block_verified(spec.get("method")):
        out = {**spec, "num_speculative_tokens": drafted}
        if any(s[2] != drafted for s in chosen["schedule"]):
            out["num_speculative_tokens_per_batch_size"] = chosen["schedule"]
        return out
    out = {**spec, "num_speculative_tokens": max(chosen["k"], 1)}
    if len({s[2] for s in chosen["schedule"]}) > 1 or chosen["k"] == 0:
        out["num_speculative_tokens_per_batch_size"] = chosen["schedule"]
    return out


#: vLLM's profiling finding free memory moved under it, and how a fit says so.
PROFILING_MOVED = "Error in memory profiling"
PROFILE_MOVED_SAID = ("the cards' free memory moved while vLLM profiled, twice -- memory let "
                      "go by something else on them")


#: A model's own draft head, where knowledge is kept by drafter: it has no repo of its own.
OWN_HEAD = "(its own head)"


def k_tokens(n: int | None) -> str:
    """Tokens as said in a log: "32K"."""
    return f"{(n or 0) // 1024}K" if (n or 0) % 1024 == 0 else f"{n or 0:,}"


def performance_said(p: C.Point) -> str:
    """A point's performance as said: its share of base, and its speculator's part in it."""
    return f"~{C.performance(p):.0%} of base" + (
        f" (~{1 - (p.slowdown or 0):.0%} plain, its speculator {p.speedup:g}x)"
        if p.speedup else "")


def plan_said(chosen: dict) -> str:
    """A speculator's schedule as said: the draft length at each range of batch sizes."""
    parts = [f"{lo}{'' if lo == hi else f'-{hi}'} at once: "
             + (f"{k} drafted" if k else "none")
             for lo, hi, k in chosen["schedule"]]
    one = chosen["by_batch"].get(1) or {}
    return "; ".join(parts) + (
        f" ({one.get('speedup')}x predicted alone: plain decode {chosen.get('plain_ms')} ms a "
        f"token, drafting {chosen.get('drafted_ms')} ms a step)" if one else "")


def backends_of(attempts: list[Attempt]) -> dict[str, str]:
    """The attention backend each KV type got, as starts' logs said -- of vLLM's own choice,
    not one a start was given."""
    return {a.kv_cache_dtype: a.backend for a in attempts
            if a.n > 0 and a.backend and not a.backend_forced}


def backend_costs(attempts: list[Attempt], known: dict[str, float] | None = None,
                  backends: dict[str, str] | None = None,
                  scratch: Callable[[str, int], float] | None = None) -> dict[str, float]:
    """What a KV type's attention backend costs past the profile run, GiB, by type, from a
    fit's starts -- one slot, one budget. What vLLM's profile accounts for -- memory consumed
    (weights and what is not torch's), graphs -- and what is free after warmup come to the
    same total in every start whatever its weights, but for what the profile does not see:
    FlashInfer's workspaces. Muse-Glimmer on 16 GiB, memory consumed, graphs and free after
    warmup: 15.26-15.27 GiB at 16-bit on three quants and two contexts, 14.51 at fp8 and
    nvfp4 (2026-12-18); gemma-4-12B 5.00bpw on 10 GiB, 7.46 GiB free after warmup at fp8 and
    6.63 at nvfp4 on the same summary (2026-12-13). Measured, not inferred from a prediction
    missed.

    A gap is only a difference, so it is anchored: against 16-bit (`auto`), the profile's
    own, which costs 0 -- or against a type among them whose cost is `known`. Unanchored it
    says nothing: a refit that started fp8 and nvfp4 only, both FlashInfer's, learned both
    free, where each costs 0.76 GiB (the user, 2026-12-18).

    And the cost is the backend's: what one KV type measured is every type's that gets the
    same backend -- by these starts' logs, or `backends` known before -- started or not. On
    Muse-Glimmer fp8's start priced FlashInfer, and nvfp4, which got FlashInfer before, need
    not be started to be priced (the user, 2026-12-20)."""
    known = known or {}
    totals: dict[str, float] = {}
    for a in attempts:
        m = a.memory or {}
        if a.n > 0 and all(k in m for k in MEMORY_FACTS):
            # Not the peak activation: what is free after warmup does not move with it --
            # 0.32 GiB at 32K, 0.70 at 128K, the same 3.75 GiB free, and counted it halved
            # FlashInfer's 0.76 GiB (the user, 2026-12-18).
            total = sum(m[k] for k in MEMORY_FACTS if k != "peak_activation_gib")
            # And what its backend reserved for the context, which grows with it and is
            # priced apart (`scratch`): the gap left is the workspace alone -- ManifoldKV's
            # 0.04-0.06 GiB, not the 2.03 its scratch at 1M came to (2026-12-30).
            if scratch is not None and a.context:
                total += scratch(a.kv_cache_dtype, a.context)
            totals[a.kv_cache_dtype] = max(totals.get(a.kv_cache_dtype, 0.0), total)
    measured: dict[str, float] = {}
    # The backends each type ran on here -- given or chosen, its drafter's with them -- else
    # as known before.
    ran = {**(backends or {}),
           **{a.kv_cache_dtype: costed_backend(a) for a in attempts if a.n > 0 and a.backend}}

    def free(d: str) -> bool:
        # No workspace past the profile: its backends' say so, or, not known, 16-bit's --
        # what every start was taken to be before backends were read.
        return not backend_cost_prior(ran[d]) if ran.get(d) else d == "auto"
    anchor = next((d for d in sorted(totals, key=lambda d: d != "auto") if free(d)), None)
    cost = 0.0
    if anchor is None:
        anchor = next((d for d in totals if d in known), None)
        cost = known.get(anchor, 0.0) if anchor else 0.0
    if anchor is None and totals and all(backend_cost_prior(ran.get(d)) for d in totals):
        # Every type on FlashInfer -- Gemma with a DFlash drafter, 16-bit too: their gaps
        # are noise between starts on one backend, 0.02 GiB, and say nothing of what it
        # costs. Its cost as measured where it could be (the user, 2026-12-23).
        anchor = next(iter(totals))
        cost = backend_cost_prior(ran[anchor])
    if anchor is not None and (len(totals) >= 2 or cost):
        measured = {d: round(max(cost + totals[anchor] - t, 0.0), 2)
                    for d, t in totals.items()}
    of = {**(backends or {}),
          **{a.kv_cache_dtype: costed_backend(a) for a in attempts if a.n > 0 and a.backend}}
    # Each backend's cost: measured on one of its types here, else known on one before.
    workspace: dict[str, float] = {}
    for d, c in measured.items():
        if d in of:
            workspace[of[d]] = c
    for d, c in known.items():
        if d in of:
            workspace.setdefault(of[d], c)
    out = dict(measured)
    for d, b in of.items():
        if b in workspace and (d not in measured or of.get(d) in workspace):
            out[d] = workspace[b]
    return out if measured or any(d not in known for d in out) else {}


def refusals(attempts: list[Attempt]) -> dict[str, str]:
    """KV types the engine itself refused, as opposed to holding too little: one that failed
    to start on a quant where another KV type got as far as loading -- KV of any size, or
    vLLM's word on what it could have held. Then the type is what failed, not the model or
    the slot. Qwen4-35B-A3B takes bf16 and fp8 KV only; every slot of every fit tried the
    rest before (2026-12-11)."""
    out = {}
    loaded = {a.quant for a in attempts if a.n > 0 and (a.tokens or a.could_hold)}
    for a in attempts:
        if a.backend_forced:
            continue    # a backend chosen for it refused, not the type (`speculation_backend`)
        if a.n > 0 and a.unloadable and a.quant:
            out.setdefault(QUANT_KEY + a.quant, f"{a.quant}: {a.detail[:200]}")
            continue
        if a.n > 0 and a.refused_kv:
            # vLLM's own word that the type is the trouble: whatever loaded or not.
            out.setdefault(a.kv_cache_dtype, f"{a.kv_cache_dtype} KV: {a.detail[:200]}")
            continue
        # A failure vLLM did not put on the type, learned against it only of a plain start
        # made to measure: one with a speculator failed as the speculator, one made for a
        # schedule or a trim as that -- LFM3-1.7B's batch schedule, on its mamba layers,
        # was learned as fp8 and nvfp4 refused (the user, 2026-12-28).
        if a.n > 0 and a.outcome == FAILED and a.quant in loaded and not a.speculating \
                and not a.purpose and not a.detail.startswith(
                ("downloading", "the slot is in use", "not started")):
            out.setdefault(a.kv_cache_dtype, f"{a.kv_cache_dtype} KV did not start on "
                                              f"{a.quant or 'this model'}: {a.detail[:200]}")
    return out


def offers_gib(slot: Slot) -> float:
    """The VRAM a slot offers an engine in all: its budget on each card it spans -- one,
    for any one of several."""
    return slot.vram_gib * (1 if slot.any_of else max(len(slot.gpus), 1))


#: How far under an intent's minimum a slot may offer and still be taken: the minimum is
#: nominal. Written as the card ("16", for a card vLLM sees as 15.5) or as a slot's budget
#: today (7.75, made 7.6 tomorrow) -- slots differ by halves and quarters, not by this.
NOMINAL_SLACK = 0.10


def too_small(req: Requirements | None, slot: Slot | None) -> str | None:
    """Why an intent is not fitted to a slot, nor run there: it offers less than the
    intent's minimum (`Requirements.min_slot_gib`), nominally. None if it offers enough."""
    if req is None or slot is None or not req.min_slot_gib:
        return None
    has = offers_gib(slot)
    if has + 1e-6 >= req.min_slot_gib * (1 - NOMINAL_SLACK):
        return None
    return (f"{slot.name} offers {has:.1f} GiB; the intent asks for slots of at least "
            f"{req.min_slot_gib:g}")


def evidence_of(result: SlotResult) -> str | None:
    """The quant a slot's fit rests on, with a quant chosen by a rule: the one kept, or --
    nothing holding -- the last measured, the smallest the walk reached. What a refit
    with nothing changed measures first, so it downloads nothing: Laguna on dual measured
    3.00bpw first, kept 3.5bpw, and with 3.00bpw pruned as unused, fetched it again for the
    refit; on half, nothing fits at 2.0bpw, which nothing else uses (2026-12-11)."""
    if result.quant:
        return f"{result.quant['quant']}@{result.quant['revision']}"
    measured = [a for a in result.attempts if a.n > 0 and a.quant and a.run_id
                and a.outcome != HINDERED]
    return measured[-1].quant if measured else None


def steady(points: list[C.Point], anchor: dict | None, allowed: float,
           band: float = 0.02) -> list[C.Point]:
    """The points a refit chooses among: leaving the anchor -- what the last fit chose --
    for a prediction within `SLOWDOWN_SLACK` of the slowdown allowed is no gain worth a
    start, let alone a download, on a prediction that close. The other side of the band
    that lets a start a hair over pass (`lenient`): Laguna on dual predicted 4.0bpw at
    49.99% against 50% and fetched it, leaving 3.5bpw (2026-12-11). Only while the anchor
    still has a point that holds: one that does not leaves the rest to choose from."""
    if anchor is None:
        return points
    mine = (anchor.get("quant"), anchor.get("kv_cache_dtype"))
    if not any((p.quant, p.kv_cache_dtype) == mine and p.feasible for p in points):
        return points
    return [replace(p, feasible=False,
                    why=f"predicted ~{1 - p.slowdown:.1%} of base, within {band * 100:g} "
                        f"points of the {1 - allowed:.0%} allowed: not worth leaving the last fit's "
                        f"{anchor.get('quant') or ''} {anchor.get('kv_cache_dtype')}".replace("  ", " "))
            if p.feasible and not p.measured and p.slowdown is not None
            and (p.quant, p.kv_cache_dtype) != mine
            and p.slowdown > allowed - band else p
            for p in points]


def evidence_in(doc: dict | None) -> str | None:
    """`evidence_of`, as a fit recorded it -- or, recorded before it was, as its kept quant
    or last measured start say."""
    if doc is None:
        return None
    if "evidence" in doc:
        return doc["evidence"]
    q = (doc.get("kept") or {}).get("quant") or {}
    if q.get("quant"):
        return f"{q['quant']}@{q['revision']}"
    measured = [a for a in doc.get("attempts") or [] if a.get("n", 0) > 0 and a.get("quant")
                and a.get("run_id") and a.get("outcome") != HINDERED]
    return measured[-1]["quant"] if measured else None


def anchor_of(doc: dict | None) -> dict | None:
    """What a slot's fit chose within the bounds as they stand -- its quant and KV type --
    and what a refit a hair over them keeps to (`SLOWDOWN_SLACK`). Not what was kept by
    being let pass: that carries the anchor before it, so a refit's leniency never moves
    the anchor and refits cannot creep up or down the ladder by it. A fit from before
    anchors was recorded: what it kept, unless that was let pass."""
    if doc is None:
        return None
    if "anchor" in doc:
        return doc["anchor"]
    kept = doc.get("kept") or {}
    if not kept or kept.get("lenient"):
        return None
    q = kept.get("quant") or {}
    return {"quant": f"{q['quant']}@{q['revision']}" if q.get("quant") else None,
            "kv_cache_dtype": kept.get("kv_cache_dtype", "auto")}


def launched_as(engine) -> tuple[str, str]:
    """An engine's configuration file as it was written, and the command that started it --
    the port its own, the file wherever it is saved, and the environment it was given in
    front: its cards, and what the platform needs (`runtime.platform_env`), which the file
    carries only as comments vLLM ignores."""
    import shlex

    from vllm_untwisted.engine.runtime import platform_env
    port = engine.record.port if engine.record and engine.record.port else 8000
    return runs_as(engine.launched, port)


def runs_as(config: EngineConfig, port: int = 8000) -> tuple[str, str]:
    """A configuration's file, and the command that starts it with its environment in front:
    to run it by hand, or to see what would run."""
    import shlex

    from vllm_untwisted.engine.runtime import platform_env
    env = {**platform_env(), **config.env}
    return config.render(), " ".join(
        [*(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())),
         shlex.join(config.argv(port, "config.yaml"))])


def held_its_plan(a: Attempt) -> bool:
    """Whether a start's KV was what the expert cache planned, not what memory allowed: it
    held its plan, and experts had the rest. What it held then says nothing of what another
    KV type, or a smaller quant, would -- told too small a reserve, Qwen3.6-35B-A3B held 8,355
    tokens at every quant, and fp8 was predicted to hold none behind its backend's workspace
    (the user, 2026-12-27)."""
    planned = (a.experts or {}).get("expert_kv_planned_gib")
    vram = (a.experts or {}).get("experts_vram_gib")
    return bool(planned and a.kv_gib and float(vram or 0) > 0
                and a.kv_gib >= 0.95 * float(planned))


def smaller_quant(options: dict[str, QuantOption], measured: str, attempts: list[Attempt],
                  req: Requirements, kv_bytes,
                  likely: Callable[[QuantOption], bool] | None = None,
                  shortfall: Callable[[str, int, int], float | None] | None = None
                  ) -> QuantOption | None:
    """The quant to measure next, when `measured` held nothing at the floor: the best the
    rule allows whose weights are smaller by what the refusals said was missing -- the
    context short of what vLLM said it could hold, in the KV type that held the most, at
    the headers' bytes a token (more, so a smaller quant, than the real cost on a hybrid
    model: the safer error). Without a refusal to go by -- out of memory at load -- the
    best that is smaller at all. None if none is."""
    # What a start held: what vLLM said it could, refusing -- or, started and short, its
    # cache. Not only the first: Muse-Glimmer's 16-bit start held 33,951 tokens of 68,623, and
    # with nothing said to go by the next quant was one barely smaller (the user, 2026-12-18).
    def held_by(a: Attempt) -> int | None:
        return a.could_hold or (a.tokens if a.outcome == SHORT else None)
    held = [a for a in attempts if held_by(a)]
    gap = 0.0
    if held and (shortfall is not None or kv_bytes is not None):
        best = max(held, key=held_by)
        # What it needed as judged -- each request's window too, with sliding layers.
        need = best.need or math.ceil(req.context * req.kv_reserve)
        short = (shortfall(best.kv_cache_dtype, held_by(best), need) if shortfall is not None
                 else max(need - held_by(best), 0) * kv_bytes(best.kv_cache_dtype))
        gap = (short or 0) / GiB
    here = options[measured].variant.weights_gib
    small = [o for key, o in options.items()    # best first, as the rule ranks them
             if key != measured and o.variant.weights_gib < here - max(gap, 0.01)]
    # Of those, the best predicted to decode within the slowdown allowed, where that can be
    # predicted: the one likeliest kept, rather than each step down measured -- and perhaps
    # downloaded -- on the way to it.
    return next((o for o in small if likely is not None and likely(o)),
                small[0] if small else None)


def rebased(options: dict[str, QuantOption], new: C.Variant) -> dict[str, QuantOption]:
    """Every quant again as it differs from `new`, now the one to measure."""
    out = {}
    for key, o in options.items():
        v = o.variant
        out[key] = replace(o, variant=replace(
            v, weights_gib=v.weights_gib - new.weights_gib, dense_gib=v.dense_gib - new.dense_gib,
            expert_ratio=v.expert_ratio / new.expert_ratio if new.expert_ratio else 1.0))
    # The one measured first, as `fit_slot` expects of its first.
    return {new.key: out[new.key], **{k: v for k, v in out.items() if k != new.key}}


def _replace(points: list[C.Point], point: C.Point) -> list[C.Point]:
    found = [point if p.key == point.key else p for p in points]
    return found if any(p.key == point.key for p in points) else [*found, point]


def default_batched_tokens(card_gib: float, name: str = "") -> int:
    """The tokens a step schedules where nothing set it: vLLM's API-server default for the
    card (`EngineArgs._set_default_max_num_seqs_and_batched_tokens_args`) -- 2048 below
    70 GiB, as on a 16 GB card, where a Gemma 4 start held its sliding layers to 5.2K tokens
    (2026-12-04), and more on the largest."""
    if card_gib >= 160:
        return 16384
    if card_gib >= 70 and "a100" not in name.lower():
        return 8192
    return 2048


#: Past its window and the steps in flight, the block a sliding window may start inside.
SLIDING_BLOCK_SLACK = 128


def _base(attempt: Attempt, est: D.Estimate | None, moe, link, req: Requirements,
          quant: str | None = None, floor: float | None = None,
          sliding_shape: tuple[float, float, int] | None = None,
          batched: int = 2048, ranks: int = 1) -> C.Base:
    tokens = attempt.tokens or need_tokens(req)
    token_bytes = (attempt.kv_gib * GiB / attempt.tokens
                   if attempt.kv_gib and attempt.tokens else None)
    experts = None
    e = attempt.experts or {}
    placement = D.Placement.of(e)
    if est is not None and placement is not None and moe is not None and link is not None:
        try:
            kv = float(e["expert_kv_planned_gib"])
            rows = float(e["experts_pinned_gib"]) - float(e["experts_spare_gib"])
        except (KeyError, ValueError):
            kv = None
        shape = _shape(e, moe)
        if kv is not None and shape is not None:
            hit = (attempt.decode or {}).get("hit_pct")
            scale = D.calibrate(placement, None if hit is None else hit / 100)
            experts = C.ExpertBase(shape, placement, effective_link(link, attempt.miss_scale),
                                   est, scale, kv, rows)
    sliding = None
    if sliding_shape is not None:
        full, slid, window = sliding_shape
        batched = attempt.batched_tokens or batched
        # The window and what is in flight: two steps' worth, as vLLM reserves with async
        # scheduling -- which it does not say it has on, and had on the measured start.
        sliding = C.Sliding(full, slid, window - 1 + 2 * batched + SLIDING_BLOCK_SLACK)
    return C.Base(attempt.kv_cache_dtype, req.context, req.kv_reserve, tokens, experts,
                  token_bytes, floor or None, quant, sliding, req.concurrency, ranks=ranks)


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


async def box_link(store: Store, gpu: int | None, snapshot, launcher: Sequence[str],
                   fresh: bool = False,
                   measured: Callable[[list[str]], None] | None = None) -> D.Link | None:
    """This box's rates for expert misses: the link to `gpu`, and the disk the checkpoint
    at `snapshot` is on. Measured once each (`bandwidth_probe.py`), kept as observations,
    and measured again only if forgotten -- or `fresh`: asked for again, a disk changed or
    quiet now (the user, 2026-12-12). `gpu` None measures the disk alone. None if the link
    cannot be measured."""
    import os
    from vllm_untwisted import engine_env

    link_key = f"link:gpu{gpu}" if gpu is not None else None
    disk_key = None
    files: list[str] = []
    if snapshot is not None:
        disk_key = f"disk:dev{os.stat(snapshot).st_dev}"
        files = sorted(str(p.resolve()) for p in snapshot.glob("*.safetensors"))
    request: dict = {}
    if link_key and (fresh or store.observation(link_key) is None):
        request["gpu"] = gpu
    if disk_key and files and (fresh or store.observation(disk_key) is None):
        request["files"] = files
    if request:
        try:
            got = await engine_env.run(PROBE, request, launcher, timeout=120.0)
        except engine_env.EngineEnvError:
            # A disk that cannot be read is no reason to forget a link already measured:
            # what is known is used, and the disk's rate assumed as unmeasured.
            got = {}
        if "link" in got and link_key:
            store.observe(link_key, got["link"])
        if "disk" in got and disk_key:
            store.observe(disk_key, got["disk"])
        # Told, for what shows the box's rates: a fit's first measure of a disk was not
        # seen there until a reload (the user, 2026-12-14).
        if measured is not None and (said := [k for k in ("link", "disk") if k in got]):
            measured(said)
    link = store.observation(link_key) if link_key else None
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


#: Past this share of a measured token put down to misses, the resident time backed out of
#: it -- what is left -- is a small remainder of a large estimate, and is not trusted: the
#: misses are reckoned one after another, and a start reading most of its experts from
#: outside VRAM overlaps them with its compute. Gemma 4 26B at 6.10bpw on 8 GiB, 91% of its
#: experts outside: 41.8 ms a token, 41.05 of it reckoned misses, 0.72 ms left resident where
#: the model's starts with fewer misses say 13 -- and from that, every smaller quant
#: predicted over 90% slower, 3.10bpw among them, which held within 35% (2026-12-13).
TRUSTED_SLOWDOWN = 0.6


def _predicted(attempt: Attempt, moe: tuple[int, int], link: D.Link | None,
               prior: Prior | None) -> D.Estimate | None:
    """A start with a speculator's slowdown: its experts' placement, as measured, costed
    from the resident time measured before (`prior`) -- not from a decode of its own, whose
    steps are a draft verified, not a token. The slowdown allowed is the expert cache's to
    answer for, until it is judged with the speculator's gain (the user, 2026-12-23)."""
    e = attempt.experts or {}
    placement, shape = D.Placement.of(e), _shape(e, moe)
    if placement is None or shape is None or link is None or prior is None:
        return None
    base = D.Estimate(prior.resident_ms, 0.0, prior.resident_ms)
    est = D.predict(base, shape, placement, link, prior.scale)
    # Its KV's decode cost lost performance too, as `predicted_slowdown` has it.
    token = est.token_ms + prior.resident_ms * (F.kv_decode_time(attempt.kv_cache_dtype) - 1.0)
    attempt.resident_from = prior.source      # never a source of a resident time itself
    return D.Estimate(token, token - prior.resident_ms, prior.resident_ms)


def _estimate(attempt: Attempt, moe: tuple[int, int], link: D.Link | None,
              prior: Prior | None = None) -> D.Estimate | None:
    """An attempt's decode slowdown, from its timed decode at its own placement. Where too
    much of it is misses to tell its resident time (`TRUSTED_SLOWDOWN`), one measured with
    fewer is taken (`prior`) -- or, with none measured, the one assumed -- and the misses
    are the rest: what they cost against what the
    rates say is kept on the attempt (`miss_scale`), for what is predicted from it."""
    e = attempt.experts or {}
    placement, shape = D.Placement.of(e), _shape(e, moe)
    if placement is None or shape is None or link is None or not attempt.decode:
        return None
    hit = attempt.decode.get("hit_pct")
    scale = D.calibrate(placement, None if hit is None else hit / 100)
    est = D.from_measurement(shape, placement, link, attempt.decode["warm_ms"], scale)
    if (kv := F.kv_decode_time(attempt.kv_cache_dtype)) != 1.0:
        # Its resident time at the fastest KV's, as every other start's: what the cache's
        # format costs is lost performance too, not the model's (`F.kv_slowdown`).
        resident = est.resident_ms / kv
        est = D.Estimate(est.token_ms, est.token_ms - resident, resident)
    # An assumed resident time too: a guess near the mark predicts better than what is left
    # of 42 ms -- a fresh store's first start of Gemma 4 26B left 1.3 ms and gave up, as
    # did Qwen3.8-Flash-Next's, 0.0 (the user, 2026-12-14).
    if est.slowdown > TRUSTED_SLOWDOWN and prior is not None \
            and est.resident_ms < prior.resident_ms < est.token_ms and est.miss_ms:
        miss = est.token_ms - prior.resident_ms
        attempt.miss_scale = round(miss / est.miss_ms, 4)
        attempt.resident_from = prior.source
        return D.Estimate(est.token_ms, miss, prior.resident_ms)
    return est


def effective_link(link: D.Link, miss_scale: float | None) -> D.Link:
    """The rates a start's misses were measured at: what it read, as fast as it was read."""
    if not miss_scale:
        return link
    return D.Link(link.host_gbps / miss_scale,
                  link.disk_gbps / miss_scale if link.disk_gbps else None)


async def _unless_accepted(start: Awaitable, accept: asyncio.Event | None, attempt: Attempt):
    """A start, unless the fit is told meanwhile to keep what it has: then the start is
    stopped where it is -- its engine stopped as any cancelled start's is -- and Accepted."""
    if accept is None:
        return await start
    starting = asyncio.ensure_future(start)
    told = asyncio.ensure_future(accept.wait())
    try:
        await asyncio.wait({starting, told}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        told.cancel()
    if starting.done():
        return starting.result()
    starting.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await starting
    attempt.outcome, attempt.detail = STOPPED, "stopped to keep the best found so far"
    raise Accepted


def _accepted(store: Store, intent: Intent, slot: Slot, result: SlotResult,
              req: Requirements) -> SlotResult:
    """Keep the start that came closest, at what it held: the longest context any start
    showed room for -- its KV cache, or what vLLM said it could have held when it refused
    -- then the least slowdown. Its configuration is kept at that context, and the fit is
    degraded by what it misses. Nothing is kept if no start got as far as loading."""
    def held(a: Attempt) -> int | None:
        if a.config_id is None or a.context is None:
            return None
        if a.tokens:
            return min(a.context, int(a.tokens / max(req.kv_reserve, 1e-9)))
        return a.could_hold
    found = [(h, a) for a in result.attempts if (h := held(a))]
    if not found:
        result.interrupted = "accepted before any start loaded: nothing to keep"
        return result
    context, best = max(found, key=lambda x: (x[0], -(x[1].slowdown or 0.0)))
    context = context if context >= best.context else context // 1024 * 1024
    entry = store.get(best.config_id)
    if entry is None or context <= 0:
        result.interrupted = "the start to keep is gone: nothing to keep"
        return result
    misses = []
    if context < req.context:
        misses.append(f"{context:,} tokens of context of the {req.context:,} asked")
    if best.slowdown is not None and best.slowdown > req.max_slowdown:
        misses.append(f"decode ~{of_base(best.slowdown, req.max_slowdown)} of base, at least "
                      f"{1 - req.max_slowdown:.0%} allowed")
    name = f"{intent.name} @ {slot.name}"
    config = EngineConfig(name=f"{name} (accepted)", options={**entry.config.options,
                                                              "max_model_len": context},
                          env=entry.config.env, launcher=entry.config.launcher)
    result.config_id = store.add(config, origin="derived", derived_by="fit",
                                 description=f"fitted to {slot.name}, accepted short of "
                                             f"{intent.name!r}'s bounds")
    result.name = name
    result.accepted = best
    result.degraded = "; ".join(misses) or "accepted before the fit could confirm it"
    return result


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


def unreachable(store: Store, intent: Intent, slot: Slot, why: str) -> None:
    """Record that nothing of the intent can start in the slot as it stands -- its weights
    alone more than the slot has, nothing its rule allows renderable there -- replacing what
    an earlier fit kept. Left as it was, an intent changed past a slot kept that slot's old
    fit, stale for ever: offered for every refit, and part of each (the user, 2026-12-15).
    Judged by its requirements as any fit is: changed again, it is stale, and fitted again."""
    store.drop_fit(intent.id, slot.id)
    store.put_fit(intent.id, slot.id, None, TIER, {
        "requirements": intent.requirements.to_doc(),
        "need_tokens": need_tokens(intent.requirements),
        "slot": {"name": slot.name, "gpus": list(slot.gpus), "vram_gib": slot.vram_gib,
                 "devices": list(slot.devices), "any_of": slot.any_of},
        "unrenderable": why, "attempts": [], "points": [], "compromises": []})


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
    # Kept beside the new, before its configuration goes: how a refit changed things.
    previous = previous_of(old, store.get(old_cid) if old_cid else None)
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
        if result.degraded:
            store.describe(winner, f"fitted {intent.name!r} to {slot.name} (tier {TIER}), "
                                   f"accepted short: {result.degraded}")
        elif result.hindered:
            store.describe(winner, f"fitted {intent.name!r} to {slot.name} (tier {TIER}), "
                                   f"hindered: {'; '.join(result.hindered)}")
        else:
            won = next(a for a in reversed(result.attempts) if a.outcome == FITS)
            store.describe(winner, f"fitted {intent.name!r} to {slot.name} (tier {TIER}): "
                                   f"{won.detail}")
    elif old_cid is not None and not any(i.configuration_id == old_cid
                                         for i in store.intents()):
        store.delete(old_cid)
    # The last that held: a trimmed allowance, when one was kept.
    winning = result.accepted or next((a for a in reversed(result.attempts)
                                        if a.outcome == FITS), None)
    provides = _provides(store, result.config_id, winning, result.quant)
    if provides is not None and winning is not None and not winning.lenient \
            and not result.degraded:
        q = result.quant or {}
        anchor = {"quant": f"{q['quant']}@{q['revision']}" if q.get("quant") else None,
                  "kv_cache_dtype": provides["kv_cache_dtype"]}
    else:
        anchor = anchor_of(old.doc if old is not None else None)
    store.put_fit(intent.id, slot.id, result.config_id, TIER, {
        **({"previous": previous} if previous is not None else {}),
        "requirements": intent.requirements.to_doc(),
        "need_tokens": need_tokens(intent.requirements),
        "slot": {"name": slot.name, "gpus": list(slot.gpus), "vram_gib": slot.vram_gib,
                 "devices": list(slot.devices), "any_of": slot.any_of},
        "measured": winning.to_doc() if winning else None,
        # What the configuration kept provides, which later bounds are judged against.
        "kept": provides,
        # What the bounds chose, strictly: what a refit a hair over keeps to.
        "anchor": anchor,
        # What a change of modes is judged against (`lora_outgrown`): without a winner,
        # what its starts ran with.
        "lora_rank": winning.lora_rank if winning else max(
            (a.lora_rank for a in result.attempts if a.lora_rank is not None), default=None),
        "max_loras": winning.max_loras if winning else max(
            (a.max_loras for a in result.attempts if a.max_loras is not None), default=None),
        "attempts": [a.to_doc() for a in result.attempts],
        "points": result.points,
        "compromises": result.compromises,
        "software": software or {},
        # Accepted short of the bounds: what it misses (`assess` runs it, degraded).
        **({"degraded": result.degraded} if result.degraded else {}),
        # Kept despite starts it could not measure (`HINDERED`): degraded until refitted.
        **({"hindered": result.hindered} if result.hindered else {}),
        "downloaded": result.downloaded,
        "seconds": result.seconds,
        # The quant what was found rests on: a refit measures it first, and the Storage
        # page keeps it as this fit's evidence (`evidence_of`).
        "evidence": evidence_of(result),
    })


#: The LoRA rank an intent's modes need, when that cannot be known without a download.
UNKNOWN = object()


#: How far one measurement may move the grid's predictions: a factor on their slowdown.
CORRECTION_LIMITS = (0.5, 2.0)


def corrected(points: list[C.Point], predicted: float | None,
              measured: float | None) -> list[C.Point]:
    """The grid's predictions not measured, corrected by one that was: each slowdown -- the
    share of decode spent on experts outside VRAM, which is where the decode model errs --
    scaled by measured over predicted, within `CORRECTION_LIMITS`. A point with few misses
    moves little; one with many, much. Nothing where there was no slowdown to miss."""
    if not predicted or measured is None or predicted < 0.02:
        return points
    lo, hi = CORRECTION_LIMITS
    factor = min(max(measured / predicted, lo), hi)
    if abs(factor - 1.0) < 0.02:
        return points
    return [replace(p, slowdown=min(p.slowdown * factor, 0.99))
            if not p.measured and p.slowdown is not None else p for p in points]


def probed_gain(attempt: Attempt, est: D.Estimate | None,
                plain_ms: float | None = None) -> float | None:
    """A speculating start's speedup at one stream, as far as it can be told before plain
    decode is timed at every batch: its probe's rate at no context against its placement's
    plain decode as predicted (`_predicted`), or a plain start's as timed (`plain_ms`, a
    model without an expert cache). None without either."""
    shallow = (attempt.speculation or {}).get("shallow") or {}
    rate = shallow.get("tokens_per_s")
    token_ms = est.token_ms if est is not None and est.token_ms else plain_ms
    if not attempt.speculating or not rate or not token_ms:
        return None
    if shallow.get("per_position"):
        # At its best length, not only the length probed: what a schedule then drafts.
        return speculation.best_alone(shallow["per_position"], rate, token_ms,
                                      attempt.spec_method)[1]
    return round(rate * token_ms / 1000.0, 2)


def kept_speedup(winning: Attempt) -> float | None:
    """What a kept start's speculator gains at one stream: measured, where its scheduled
    start's probe was set against plain decode timed; else as its plan predicted."""
    if winning.speedup:
        return winning.speedup
    by_batch = (winning.plan or {}).get("by_batch") or {}
    alone = by_batch.get(1) or by_batch.get("1") or {}
    return alone.get("speedup") if alone.get("k") else None


def previous_of(old, entry) -> dict | None:
    """What the fit a refit replaces kept, to show beside what the refit keeps: its record --
    without its own previous, so one generation is kept, and without its starts' engine
    lines, which are long -- and what its configuration was (the user, 2026-12-28: an
    anomaly on single went with the fit its refit overwrote)."""
    if old is None:
        return None
    doc = {k: v for k, v in old.doc.items() if k != "previous"}
    doc["attempts"] = [{k: v for k, v in a.items() if k != "log"}
                       for a in doc.get("attempts") or ()]
    doc["fitted_at"] = old.fitted_at
    if entry is not None:
        doc["config"] = {"name": entry.name, "options": entry.config.options,
                         "env": entry.config.env}
    return doc


def kept_performance(kept: dict | None) -> float | None:
    """What a kept configuration's decode comes to at one stream, as a share of base: its
    placement's, times its speculator's speedup (`choose.performance`)."""
    if not kept or kept.get("slowdown") is None and not kept.get("speedup"):
        return None
    return (1.0 - (kept.get("slowdown") or 0.0)) * (kept.get("speedup") or 1.0)


def changes(before: dict | None, after: dict | None) -> list[str]:
    """What a refit changed of what was kept, each as said: "EXL3@6.00bpw → EXL3@5.00bpw",
    "context 126K → 189K". Empty where nothing that is said moved."""
    if not before and not after:
        return []
    if not before:
        return ["nothing was kept before"]
    if not after:
        return ["nothing is kept now"]
    out = []

    def quant(k: dict) -> str | None:
        q = k.get("quant") or {}
        return q.get("revision") and f"{q.get('quant')}@{q['revision']}"

    def said(a, b, label: str = "", fmt=str) -> None:
        if a != b:
            out.append(f"{label}{'none' if a is None else fmt(a)} → "
                       f"{'none' if b is None else fmt(b)}")
    if quant(before) and quant(after):      # one not known: nothing said of it
        said(quant(before), quant(after))
    said(before.get("kv_cache_dtype"), after.get("kv_cache_dtype"), "KV ")
    said(before.get("context"), after.get("context"), "context ", k_tokens)
    said(before.get("sequences"), after.get("sequences"), "at once ")
    said(before.get("kv_reserve"), after.get("kv_reserve"), "KV reserve ", lambda x: f"{x:g}x")

    def spec(k: dict) -> str:
        s = k.get("speculator")
        # As a requirement names one, or by its name already, as a point's key carries it.
        return (s.get("name") or R.speculator_name(s)) if s else "none"
    said(spec(before), spec(after), "speculator ")
    p0, p1 = kept_performance(before), kept_performance(after)
    if p0 is not None and p1 is not None and round(p0, 2) != round(p1, 2):
        out.append(f"performance {p0:.0%} → {p1:.0%}")
    return out


def _provides(store: Store, config_id: str | None, winning: Attempt | None,
              quant: dict | None = None) -> dict | None:
    entry = store.get(config_id) if config_id else None
    if entry is None or winning is None:
        return None
    c = entry.config
    return {"quant": quant,
            "context": c.option("max_model_len"), "sequences": c.option("max_num_seqs"),
            "kv_cache_dtype": c.option("kv_cache_dtype") or "auto",
            "offload_gib": c.option("cpu_offload_gb") or 0,
            "offload_params": list(c.option("cpu_offload_params") or []),
            "tokens": winning.tokens, "slowdown": winning.slowdown,
            # LoRAs one batch may mix, and throughput mode: the concurrency item's to judge.
            **({"loras": int(c.option("max_loras") or 1)} if c.option("enable_lora") else {}),
            **({"throughput": True} if c.option("performance_mode") == "throughput" else {}),
            **({"speedup": gain} if (gain := kept_speedup(winning)) is not None else {}),
            # The speculator it runs, as a requirement names one: the fit's choice, or the
            # intent's own -- what later fits learn its speedup by.
            **({"speculator": {k: spec[k] for k in ("method", "model") if spec.get(k)}}
               if isinstance(spec := c.option("speculative_config"), dict) else {}),
            **({"kv_reserve": winning.reserve} if winning.reserve is not None else {}),
            **({"lenient": winning.lenient} if winning.lenient else {})}


def lora_outgrown(fit_doc: dict, needed, loras: int = 1) -> str | None:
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
    if was is None and fit_doc.get("attempts"):
        # Where nothing held, nothing won to take the rank from: its starts ran with it --
        # what a fit before this recorded as "without" (2026-12-05).
        ranks = [a.get("lora_rank") for a in fit_doc["attempts"] if a.get("config_yaml")]
        if not ranks:
            return None                       # nothing launched: nothing to judge
        was = max((r for r in ranks if r is not None), default=None)
    if was is None:
        return f"its modes now use LoRA (rank {needed}), and it was fitted without"
    if needed > was:
        return f"its modes now need LoRA rank {needed}, and it was fitted with {was}"
    # Buffers are rank x `max_loras`: more adapters in a batch than measured is more VRAM.
    batch = fit_doc.get("max_loras") or 1
    if loras > batch:
        return (f"it now mixes up to {loras} LoRAs in a batch, and was fitted with "
                f"{batch}")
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
    #: How it falls short, though it still runs: its slot shrank within the intent's
    #: degraded band, or it was accepted short of the bounds (`accept`).
    degraded: list[str] = field(default_factory=list)
    #: Started with `max_model_len: auto`, not the context it was fitted at: its slot
    #: shrank, and without an expert cache to give up slots, its KV has less room.
    auto_context: bool = False


def _assess_list(then: Requirements, req: Requirements, kept: dict, stale_: list,
                 better: list) -> None:
    """A fit by a list of priorities, judged against it (`docs/design/priorities.md`): the
    floor a bound -- a context kept below it stale; the list unchanged, an item not met only
    what the slot could do; the list changed, an item the fit no longer meets stale, a refit
    may do better -- and every item met, a refit that might use the room."""
    from vllm_untwisted import priorities as P
    floor = P.floor_context((req.select or {}).get("use"), req.floor_context)
    if kept.get("context") is not None and kept["context"] < floor:
        stale_.append(f"it keeps {kept['context']:,} context; the least kept is {floor:,} now")
    if then.ordered() == req.ordered():
        return
    short = [m for m in items_met(req.ordered(), kept) if m["met"] is False]
    for m in short:
        stale_.append(f"with the priorities changed, item {m['n']} ({m['said']}) is not met: "
                      f"{m['achieved_said']}")
    if not short:
        better.append("the priorities changed; every item is still met, and a refit might "
                      "use the room")


def _assess_kept_rest(fit, then: Requirements, req: Requirements, kept: dict, stale_: list,
                      better: list) -> None:
    """What a fit by a list is judged by besides it, as any fit is: KV exclusions, and what
    it offloads against what the intent allows."""
    dtype = kept.get("kv_cache_dtype", "auto")
    if not req.allows("kv_cache_dtype", dtype):
        stale_.append(f"{dtype} KV is excluded now")
    allowed = {name for f in req.offload for name in OFFLOAD_FAMILY.get(f, (f,))}
    where = fit.doc.get("slot") or {}
    ranks = 1 if where.get("any_of") else max(len(where.get("gpus") or ()), 1)
    if kept.get("offload_gib") and (kept["offload_gib"] * ranks > req.offload_gib + 1e-9
                                    or not set(kept["offload_params"]) <= allowed):
        stale_.append(f"it offloads {kept['offload_gib'] * ranks:g} GiB of "
                      f"{', '.join(kept['offload_params'])}; the intent allows "
                      f"{req.offload_gib:g} GiB of {', '.join(req.offload) or 'nothing'}")


def items_met(items, kept: dict | None, quality_default: float | None = None,
              quality_refs: dict | None = None) -> list[dict]:
    """Each item of a list against what a fit kept: what it achieved, and whether that
    meets the item -- None for a best-possible item, which has no target -- and whether
    the figure was estimated rather than measured (a slowdown is the decode model's)."""
    from vllm_untwisted import priorities as P
    from vllm_untwisted import selection
    kept = kept or {}
    q = kept.get("quant") or {}
    scores = q.get("scores") or {}
    bits = selection.bits_of(q.get("revision") or "") or scores.get("bits")
    out = []
    for n, item in enumerate(items, 1):
        a, t = item.attribute, item.target
        estimated = False
        if a == "context":
            got, said = kept.get("context"), f"{kept.get('context') or 0:,} tokens"
            met = None if t is None or got is None else got >= t
        elif a == "performance":
            slow = kept.get("slowdown")
            got = None if slow is None else 1.0 - slow
            if got is None:
                got = 1.0 - (F.kv_slowdown(kept.get("kv_cache_dtype", "auto")) or 0)
            # With a speculator, its gain at one stream on top (`choose.performance`).
            sped = kept.get("speedup")
            got = round(got * (sped or 1.0), 3)
            estimated = slow is not None
            said = f"{got:.0%} of base" + (f", its speculator {sped:g}x" if sped else "") \
                + (", estimated" if estimated else "")
            met = None if t is None else got >= t - 1e-9
        elif a == "kv_precision":
            got = kept.get("kv_cache_dtype", "auto")
            said = f"{got} KV"
            # By precision, not ladder position: tied types (fp8, int8, manifold_4b4b) meet each other.
            met = None if t is None else PRECISION.get(got, -1) >= PRECISION[t]
        elif a == "concurrency":
            s_, r_ = kept.get("sequences") or 1, kept.get("kv_reserve") or 1.0
            l_ = kept.get("loras") or 1
            got = (s_, r_)
            said = (f"{s_} at once, {r_:g}x the KV" + (f", {l_} LoRAs a batch" if l_ > 1 else "")
                    + (", throughput mode" if kept.get("throughput") else ""))
            # LoRAs in a batch, where it serves any: none served, none to mix.
            met = None if t is None else (s_ >= t["sequences"]
                                          and r_ >= t.get("kv_reserve", 1.0) - 1e-9
                                          and ("loras" not in kept or l_ >= t.get("loras", 1)))
        else:   # quality
            measure = item.measure or "bpw"
            got = bits if measure == "bpw" else scores.get(measure)
            target = P.quality_target(item, quality_default, quality_refs)
            said = "not known" if got is None else f"{got:g} {measure}"
            if t is None or got is None or target is None:
                met = None      # nothing asked, or not known: neither met nor short
            else:
                met = got <= target if measure in P.LOWER_IS_BETTER else got >= target
        out.append({"n": n, "item": item.to_doc(), "said": P.said(item), "achieved": got,
                    "achieved_said": said, "met": met, "estimated": estimated})
    return out


def _assess_rule(then: Requirements, req: Requirements, kept: dict | None,
                 stale_: list[str], better: list[str]) -> None:
    """A fit of a quant chosen by a rule, against the rule now: the quant it kept judged
    by the limits that can be judged from its recorded scores, and any other change of the
    rule a reason a refit might choose another (`selection.py`). Whether the quants the
    rule allows have changed -- a new one published, an eval updated -- needs the hub, and
    is not judged here."""
    was, now = then.select, req.select
    if kept is None:
        if was != now:
            stale_.append("the intent's quant rule has changed")
        return
    if (was.get("by"), was.get("family"), was.get("use", "agentic")) != \
            (now.get("by"), now.get("family"), now.get("use", "agentic")):
        stale_.append("the intent's quant rule has changed")
        return
    if now["by"] == "bits":
        if req.quant != then.quant:
            stale_.append("the intent's quant has changed")
        elif (kept.get("quality") or 0) < now.get("min_bits", 0):
            stale_.append(f"{kept['quant']}@{kept['revision']} has fewer than "
                          f"{now['min_bits']:g} bits")
        elif now.get("min_bits", 0) < was.get("min_bits", 0):
            better.append(f"the bits needed fell from {was.get('min_bits', 0):g} to "
                          f"{now.get('min_bits', 0):g}")
        return
    scored = selection.from_scores(kept.get("scores") or {})
    for limit in now.get("limits") or []:
        if "no_worse_than" in limit:
            continue
        if (why := selection.meets(scored, limit, now.get("use", "agentic"), None)) is not None:
            stale_.append(f"{kept['quant']}@{kept['revision']} misses a quality limit: {why}")
    if not stale_ and (now.get("limits") != was.get("limits")
                       or now.get("rank_by", "kld") != was.get("rank_by", "kld")):
        better.append("the quant rule's limits or ranking changed")


def stale(fit, intent: Intent, slot: Slot | None, *, lora_rank=UNKNOWN,
          budget_capped: bool = False) -> list[str]:
    return assess(fit, intent, slot, lora_rank=lora_rank, budget_capped=budget_capped).stale


#: A start's share of its card, as its configuration file gave it.
SHARE_LINE = re.compile(r"^gpu_memory_utilization:\s*([\d.]+)", re.M)


def borrowed(fit_doc: dict) -> bool:
    """Whether a fit was measured on part of a card before the budget was a hard cap
    (`probe.HARD_BUDGET`): its start may have held more than its share -- its context, its
    startup, torch's reserve beyond the budget -- and fitted by borrowing. On a whole card,
    or measured under the cap, nothing was borrowed. A gemma-4-26B that started at 32K so
    fits about 8K honestly (the plugin's docs/memory-accounting.md, 2026-12-09)."""
    if (fit_doc.get("software") or {}).get("capability.hard_budget") == "yes":
        return False
    measured = fit_doc.get("measured") or {}
    m = SHARE_LINE.search(measured.get("config_yaml") or "")
    return m is not None and float(m[1]) < 1.0


def assess(fit, intent: Intent, slot: Slot | None, *, lora_rank=UNKNOWN,
           budget_capped: bool = False) -> Assessment:
    """Whether a fit still holds for its intent and slot, and whether a refit might do
    better (`docs/design/intents.md`, "Bounds and priorities").

    Judged against what the configuration kept provides, not against the requirements it
    was fitted to: a floor lowered still holds -- a refit might use the room -- and one
    raised past what was kept does not. What shapes the configuration itself -- the quant,
    the features -- has to match. Of the intent's modes, only LoRA rank can make it stale
    (`lora_outgrown`). Software is not judged here -- which changes matter is a question
    for the system-knowledge layer, and the fingerprint is kept for it."""
    stale_, better, degraded = [], [], []
    auto_context = False
    req = intent.requirements
    accepted = fit.doc.get("degraded")
    if accepted:
        degraded.append(f"accepted short of its bounds: {accepted}")
    if fit.doc.get("hindered"):
        degraded.append(f"fitted while {'; '.join(fit.doc['hindered'])}: a refit may do "
                        f"better once that has passed")

    def short(why: str) -> None:
        # A bound it falls short of: stale -- or, accepted that way, what it is degraded by.
        (degraded if accepted else stale_).append(why)
    batch = intent.requirements.loras if intent.requirements is not None else 1
    if (outgrown := lora_outgrown(fit.doc, lora_rank, batch)) is not None:
        stale_.append(outgrown)
    if budget_capped and fit.config_id and borrowed(fit.doc):
        stale_.append("it was measured on part of a card before the budget was a hard cap, "
                      "and may have held more than its share: refit it")
    if fit.doc.get("upstream"):
        # Its weights replaced since: new ones may not measure as the old did.
        stale_.append(fit.doc["upstream"])
    if slot is None and fit.slot_id != WHOLE_BOX:
        stale_.append("the slot is gone")
    elif slot is not None:
        was = fit.doc.get("slot") or {}
        # The cards themselves where both say which: a card that only moved to another
        # index is the same card, and what was fitted to it still holds.
        where = ((was.get("devices"), list(slot.devices)) if was.get("devices") and slot.devices
                 else (was.get("gpus"), list(slot.gpus)))
        # Any one of like cards: one card more or less is not another budget.
        if slot.any_of and was.get("any_of"):
            where = (None, None)
        before = was.get("vram_gib")
        if where[0] != where[1]:
            stale_.append("the slot's cards have changed")
        elif before is not None and slot.vram_gib > before:
            # More room: what was kept still starts -- its share is of the cards as they
            # are at launch -- and a refit may find more.
            better.append(f"the slot's budget grew from {before:.1f} to "
                          f"{slot.vram_gib:.1f} GiB a card")
        elif before != slot.vram_gib:
            band = req.degraded if req is not None else 0.0
            if before is not None and (before - slot.vram_gib) <= band * before + 1e-6:
                # Within the intent's band: run as kept -- an expert cache gives up slots;
                # without one the kept context may not fit, and vLLM finds what does.
                degraded.append(f"the slot's budget shrank from {before:.1f} to "
                                f"{slot.vram_gib:.1f} GiB a card, within its "
                                f"{band:.0%} band")
                kept_ = fit.doc.get("kept") or {}
                auto_context = not offloads_experts(kept_.get("offload_params"))
            else:
                stale_.append(f"the slot's budget shrank from {before:.1f} to "
                              f"{slot.vram_gib:.1f} GiB a card" if before is not None
                              else "the slot's budget has changed")
    if req is None:
        stale_.append("the intent states no requirements now")
        return Assessment(stale_, better, degraded, auto_context)
    kept = fit.doc.get("kept")
    try:
        then = Requirements.from_doc(fit.doc["requirements"])
    except (KeyError, TypeError):
        then = None
    if kept is None or then is None:
        # A fit from before what it kept was recorded: any change of sizing is stale.
        if _sizing(fit.doc.get("requirements")) != req.sizing():
            stale_.append("the intent's requirements have changed")
        return Assessment(stale_, better, degraded, auto_context)

    listed = bool(req.priorities or then.priorities)
    if listed:
        # A rule under a list names the lines, its limits the list's to reach for: what
        # stales is the lines, the family, or the quant asked for exactly.
        def lines(r: Requirements):
            sel = {k: v for k, v in (r.select or {}).items()
                   if k not in ("limits", "min_bits", "rank_by", "use")}
            return (r.quant if not r.select else None, r.revision if not r.select else None, sel)
        if lines(then) != lines(req):
            stale_.append("the intent's quant has changed")
    elif req.select is not None and then.select is not None:
        _assess_rule(then, req, kept.get("quant"), stale_, better)
    elif (then.quant, then.revision, then.select) != (req.quant, req.revision, req.select):
        stale_.append("the intent's quant has changed")
    if (then.tools, then.reasoning, then.vision, then.max_pixels) != \
            (req.tools, req.reasoning, req.vision, req.max_pixels):
        stale_.append("the intent's features have changed")
    if then.speculator != req.speculator:
        stale_.append("the intent's speculator has changed")
    elif then.choose_speculator != req.choose_speculator:
        # The fit choosing now: what it kept still holds, and a refit may do better. No
        # longer: a drafter it chose is one the intent did not ask for.
        if req.choose_speculator:
            better.append("the fit may now choose a speculator")
        elif kept.get("speculator") and not req.speculator:
            stale_.append("it runs a speculator the fit chose, and the intent no longer "
                          "lets it choose")
    if listed:
        _assess_list(then, req, kept, stale_, better)
        _assess_kept_rest(fit, then, req, kept, stale_, better)
        return Assessment(stale_, better if not stale_ else [], degraded if not stale_ else [],
                          auto_context and not stale_)

    def floor(name: str, now, was, provided, unit: str = "") -> None:
        if provided is not None and now > provided:
            short(f"it needs at least {now:,}{unit} {name} now; the fit provides "
                  f"{provided:,}{unit}")
        elif now < was:
            better.append(f"{name} needed fell from {was:,}{unit} to {now:,}{unit}")

    floor("context", req.context, then.context, kept.get("context"))
    floor("sequences", req.concurrency, then.concurrency, kept.get("sequences"))
    if req.batch_loras < then.batch_loras and fit.doc.get("lora_rank") is not None:
        better.append(f"LoRAs in a batch needed fell from {then.batch_loras} to {req.batch_loras}")
    need = need_tokens(req)
    if kept.get("tokens") is not None and need > kept["tokens"]:
        short(f"it needs {need:,} tokens of KV now; the fit measured {kept['tokens']:,}")
    elif req.kv_reserve < then.kv_reserve:
        better.append(f"the KV reserve fell from {then.kv_reserve:g} to {req.kv_reserve:g}")

    slowdown = kept.get("slowdown")
    # Let pass a hair over when kept (`SLOWDOWN_SLACK`): over by as much again is not stale.
    slack = req.steady_slowdown if kept.get("lenient") else 0.0
    if slowdown is not None and slowdown > req.max_slowdown + slack:
        short(f"decode was estimated {of_base(slowdown, req.max_slowdown)} of base; at least "
                      f"{1 - req.max_slowdown:.0%} is allowed now")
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

    allowed = {name for f in req.offload for name in OFFLOAD_FAMILY.get(f, (f,))}
    # `cpu_offload_gb` is a rank's; the intent's allowance the whole engine's.
    where = fit.doc.get("slot") or {}
    ranks = 1 if where.get("any_of") else max(len(where.get("gpus") or ()), 1)
    if kept.get("offload_gib") and (kept["offload_gib"] * ranks > req.offload_gib + 1e-9
                                    or not set(kept["offload_params"]) <= allowed):
        stale_.append(f"it offloads {kept['offload_gib'] * ranks:g} GiB of "
                      f"{', '.join(kept['offload_params'])}; the intent allows "
                      f"{req.offload_gib:g} GiB of {', '.join(req.offload) or 'nothing'}")
    elif req.offload_gib > then.offload_gib or set(req.offload) > set(then.offload):
        better.append("more may be offloaded now")

    if req.prefer != then.prefer:
        better.append(f"the priorities changed from {' > '.join(then.prefer) or 'none'} to "
                      f"{' > '.join(req.prefer) or 'none'}")
    return Assessment(stale_, better if not stale_ else [], degraded if not stale_ else [],
                      auto_context and not stale_)