"""Which configuration a fit should keep: every point it could start, predicted from one it
did, and ranked by the intent's priorities (`docs/design.md`, "Bounds and priorities").

Pure. A point is a KV dtype and a context; from one measured start -- the base -- each is
predicted:

- **without an expert cache**, the engine gives the KV cache all it can, so the base's
  token count is the slot's capacity in that dtype, and another dtype holds it scaled by
  bytes per element. A point holds if its context times the reserve fits. Decode speed is
  taken not to depend on either (its kernels may; that is system knowledge to come).
- **with an expert cache**, KV is planned at exactly context times reserve and expert
  slots get the rest, so a point's KV against the base's is VRAM moved to or from slots --
  its placement, and from that its decode slowdown (`decode_cost.py`). A point holds if
  there is VRAM left for slots and it decodes within the intent's ceiling.

**Priorities are lexicographic with tolerance bands**: of the points that meet the bounds,
those within a band of the best on the first priority go on, the next priority decides
among them, and so on. Without bands the first priority would decide everything --
performance first would take a smaller KV for a 1% gain. What no priority settles goes to
the most precise KV, then the dtype preference order, then -- unless context is preferred
-- the smallest context, the floor.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from vllm_untwisted import decode_cost as D
from vllm_untwisted import facts as F
from vllm_untwisted.requirements import KV_DTYPES

GiB = 2**30

#: Within this much of the fastest a token, points count as tied on performance -- about the
#: run-to-run noise measured on real starts (2026-12-02).
PERFORMANCE_BAND = 0.03
#: Within this share of the longest, points count as tied on context.
CONTEXT_BAND = 0.10
#: Contexts tried above the floor step up by this much, in whole KiB of tokens.
CONTEXT_STEP = 1.25

#: Precision, which is not size: higher is more precise, equal is a peer.
PRECISION = {"auto": 2, "fp8": 1, "nvfp4": 0, "turboquant_4bit_nc": 0}


@dataclass(frozen=True, slots=True)
class Point:
    kv_cache_dtype: str
    context: int
    #: Whether it meets the bounds, by prediction or, once started, by measurement.
    feasible: bool
    #: Why not, when it does not.
    why: str | None = None
    #: With an expert cache: ms a token, and the share of it spent on misses.
    token_ms: float | None = None
    slowdown: float | None = None
    #: With an expert cache: the share of experts in VRAM.
    vram_share: float | None = None
    #: Without one: the KV cache it would get, in tokens.
    kv_tokens: int | None = None
    measured: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return (self.kv_cache_dtype, self.context)

    def to_doc(self) -> dict:
        return {"kv_cache_dtype": self.kv_cache_dtype, "context": self.context,
                "feasible": self.feasible, "why": self.why,
                "token_ms": None if self.token_ms is None else round(self.token_ms, 2),
                "slowdown": None if self.slowdown is None else round(self.slowdown, 4),
                "vram_share": None if self.vram_share is None else round(self.vram_share, 3),
                "kv_tokens": self.kv_tokens, "measured": self.measured}


@dataclass(frozen=True, slots=True)
class ExpertBase:
    """What the base start measured of its expert cache, to predict others from."""
    shape: D.Shape
    placement: D.Placement
    link: D.Link
    estimate: D.Estimate
    #: Misses against the hit curve, as measured (`decode_cost.calibrate`).
    scale: float
    #: KV planned at the reserve, GiB, and the host rows the allowance holds, GiB.
    kv_gib: float
    rows_gib: float


@dataclass(frozen=True, slots=True)
class Base:
    kv_cache_dtype: str
    context: int
    kv_reserve: float
    #: The KV cache it got, in tokens.
    tokens: int
    experts: ExpertBase | None = None


def contexts(floor: int, cap: int) -> list[int]:
    """The floor, then steps up to `cap` -- which is included, rounded down to a KiB."""
    out = [floor]
    while True:
        nxt = int(math.ceil(out[-1] * CONTEXT_STEP / 1024) * 1024)
        if nxt >= cap:
            break
        out.append(nxt)
    top = cap // 1024 * 1024
    if top > out[-1]:
        out.append(top)
    return out


def predict(base: Base, *, floor: int, max_context: int | None, max_slowdown: float,
            dtypes: Sequence[str], prefer_context: bool) -> list[Point]:
    """Every point worth ranking, predicted from the base. Above the floor only when
    context is preferred: otherwise a longer one is never chosen, and is not predicted."""
    limit = max_context or floor
    points = []
    base_bytes = F.KV_DTYPE_BYTES[base.kv_cache_dtype]
    for dtype in dtypes:
        ratio = F.KV_DTYPE_BYTES[dtype] / base_bytes
        if base.experts is None:
            capacity = int(base.tokens / ratio)
            cap = min(int(capacity / base.kv_reserve), limit)
            for ctx in (contexts(floor, cap) if prefer_context and cap > floor else [floor]):
                need = math.ceil(ctx * base.kv_reserve)
                ok = need <= capacity
                points.append(Point(dtype, ctx, ok, None if ok else
                                    f"{capacity:,} tokens of KV, {need:,} needed",
                                    kv_tokens=capacity))
            continue
        e = base.experts
        per_token = e.kv_gib / (base.context * base.kv_reserve)    # GiB, in the base dtype
        cap = limit if prefer_context else floor
        for ctx in contexts(floor, cap) if cap > floor else [floor]:
            kv = per_token * ratio * ctx * base.kv_reserve
            freed = e.kv_gib - kv
            if e.placement.vram + freed <= 0:
                points.append(Point(dtype, ctx, False,
                                    f"{kv:.2f} GiB of KV leaves no VRAM for expert slots"))
                continue
            placement = D.moved(e.placement, freed, e.rows_gib)
            est = D.predict(e.estimate, e.shape, placement, e.link, e.scale)
            ok = est.slowdown <= max_slowdown
            points.append(Point(dtype, ctx, ok, None if ok else
                                f"decode ~{est.slowdown:.0%} slower than resident, "
                                f"{max_slowdown:.0%} allowed",
                                token_ms=est.token_ms, slowdown=est.slowdown,
                                vram_share=placement.share))
    return points


def best(points: Iterable[Point], prefer: Sequence[str]) -> Point | None:
    """The point the priorities choose among those that meet the bounds, or None."""
    cand = [p for p in points if p.feasible]
    if not cand:
        return None
    for dim in prefer:
        if dim == "performance":
            timed = [p.token_ms for p in cand if p.token_ms is not None]
            if timed:
                fastest = min(timed)
                cand = [p for p in cand
                        if p.token_ms is None or p.token_ms <= fastest * (1 + PERFORMANCE_BAND)]
        elif dim == "kv_precision":
            top = max(PRECISION[p.kv_cache_dtype] for p in cand)
            cand = [p for p in cand if PRECISION[p.kv_cache_dtype] == top]
        elif dim == "context":
            longest = max(p.context for p in cand)
            cand = [p for p in cand if p.context >= longest * (1 - CONTEXT_BAND)]
    # What no priority settled: the most precise KV, the preference order, then the
    # longest context if it is preferred and the floor if it is not.
    longer = "context" in prefer
    return min(cand, key=lambda p: (-PRECISION[p.kv_cache_dtype],
                                    KV_DTYPES.index(p.kv_cache_dtype),
                                    -p.context if longer else p.context))


def ranked(points: Iterable[Point], prefer: Sequence[str]) -> list[Point]:
    """Every feasible point, best first."""
    rest = [p for p in points if p.feasible]
    out = []
    while rest:
        top = best(rest, prefer)
        out.append(top)
        rest = [p for p in rest if p.key != top.key]
    return out


def measured(point: Point, *, feasible: bool, why: str | None,
             estimate: D.Estimate | None) -> Point:
    """A point as its own start measured it."""
    return replace(point, feasible=feasible, why=why, measured=True,
                   token_ms=estimate.token_ms if estimate else point.token_ms,
                   slowdown=estimate.slowdown if estimate else point.slowdown)
