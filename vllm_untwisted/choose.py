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


def point(base: Base, dtype: str, context: int, *, max_slowdown: float,
          reserve: float | None = None) -> Point:
    """One point predicted from the base -- at the base's reserve, or another."""
    reserve = base.kv_reserve if reserve is None else reserve
    ratio = F.KV_DTYPE_BYTES[dtype] / F.KV_DTYPE_BYTES[base.kv_cache_dtype]
    if base.experts is None:
        capacity = int(base.tokens / ratio)
        need = math.ceil(context * reserve)
        ok = need <= capacity
        return Point(dtype, context, ok,
                     None if ok else f"{capacity:,} tokens of KV, {need:,} needed",
                     kv_tokens=capacity)
    e = base.experts
    per_token = e.kv_gib / (base.context * base.kv_reserve)    # GiB, in the base dtype
    kv = per_token * ratio * context * reserve
    freed = e.kv_gib - kv
    if e.placement.vram + freed <= 0:
        return Point(dtype, context, False,
                     f"{kv:.2f} GiB of KV leaves no VRAM for expert slots")
    placement = D.moved(e.placement, freed, e.rows_gib)
    est = D.predict(e.estimate, e.shape, placement, e.link, e.scale)
    ok = est.slowdown <= max_slowdown
    return Point(dtype, context, ok, None if ok else
                 f"decode ~{est.slowdown:.0%} slower than resident, {max_slowdown:.0%} allowed",
                 token_ms=est.token_ms, slowdown=est.slowdown, vram_share=placement.share)


def predict(base: Base, *, floor: int, max_context: int | None, max_slowdown: float,
            dtypes: Sequence[str], prefer_context: bool) -> list[Point]:
    """Every point worth ranking, predicted from the base. Above the floor only when
    context is preferred: otherwise a longer one is never chosen, and is not predicted."""
    limit = max_context or floor
    points = []
    for dtype in dtypes:
        if base.experts is None:
            ratio = F.KV_DTYPE_BYTES[dtype] / F.KV_DTYPE_BYTES[base.kv_cache_dtype]
            cap = min(int(base.tokens / ratio / base.kv_reserve), limit)
        else:
            cap = limit
        steps = contexts(floor, cap) if prefer_context and cap > floor else [floor]
        points += [point(base, dtype, ctx, max_slowdown=max_slowdown) for ctx in steps]
    return points


def compromises(base: Base, *, floor: int, max_slowdown: float, dtypes: Sequence[str],
                excluded: Sequence[str], reserve: float | None = None) -> list[dict]:
    """When nothing meets the bounds: for each bound, the least it would have to give for
    some point to -- the others held where they are. What a guider offers a user."""
    if reserve is not None and reserve != base.kv_reserve:
        base = _at_reserve(base, reserve)
    out = []
    at_floor = [point(base, d, floor, max_slowdown=1.0) for d in dtypes]
    slow = [p for p in at_floor if p.slowdown is not None]   # VRAM left: a ceiling apart
    if slow:
        least = min(slow, key=lambda p: p.slowdown)
        need = math.ceil(least.slowdown * 100) / 100
        if need > max_slowdown:
            out.append({"bound": "slowdown", "from": max_slowdown, "to": need,
                        "with": least.kv_cache_dtype,
                        "detail": f"at most {need:.0%} slower, with {least.kv_cache_dtype} KV"})
    longest = None
    for d in dtypes:
        lo, hi = 0, floor // 1024        # in KiB of tokens: lo fits (or is 0), hi does not
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if point(base, d, mid * 1024, max_slowdown=max_slowdown).feasible:
                lo = mid
            else:
                hi = mid
        if lo and (longest is None or lo * 1024 > longest[0]):
            longest = (lo * 1024, d)
    if longest is not None:
        out.append({"bound": "context", "from": floor, "to": longest[0], "with": longest[1],
                    "detail": f"at least {longest[0]:,} context, with {longest[1]} KV"})
    if base.kv_reserve > 1.0:
        best_reserve = None
        for d in dtypes:
            lo, hi = 1.0, base.kv_reserve
            if not point(base, d, floor, max_slowdown=max_slowdown, reserve=lo).feasible:
                continue
            while hi - lo > 0.05:
                mid = (lo + hi) / 2
                if point(base, d, floor, max_slowdown=max_slowdown, reserve=mid).feasible:
                    lo = mid
                else:
                    hi = mid
            lo = math.floor(lo * 20) / 20
            if best_reserve is None or lo > best_reserve[0]:
                best_reserve = (lo, d)
        if best_reserve is not None:
            out.append({"bound": "kv_reserve", "from": base.kv_reserve, "to": best_reserve[0],
                        "with": best_reserve[1],
                        "detail": f"a KV reserve of {best_reserve[0]:g}, with "
                                  f"{best_reserve[1]} KV"})
    for d in excluded:
        if point(base, d, floor, max_slowdown=max_slowdown).feasible:
            out.append({"bound": "exclude", "from": d, "to": None, "with": d,
                        "detail": f"allowing {d} KV"})
    return out


def _at_reserve(base: Base, reserve: float) -> Base:
    """The base as if measured at another reserve: the same KV per token, planned for more
    or fewer of them -- so its slots' VRAM moves the other way."""
    if base.experts is None:
        return replace(base, kv_reserve=reserve)
    e = base.experts
    kv = e.kv_gib * reserve / base.kv_reserve
    placement = D.moved(e.placement, e.kv_gib - kv, e.rows_gib)
    est = D.predict(e.estimate, e.shape, placement, e.link, e.scale)
    return replace(base, kv_reserve=reserve,
                   experts=replace(e, placement=placement, estimate=est, kv_gib=kv))


#: Contexts a grid shows: enough to see the shape, few enough to read.
COLUMNS = 10


def columns(low: int, high: int, floor: int, n: int = COLUMNS) -> list[int]:
    """`n` contexts from `low` to `high`, evenly spaced on a log scale and rounded to a KiB,
    with the floor among them -- not the fixed steps a fit predicts at, which over a wide
    range make a grid of near-identical columns."""
    if high <= low:
        return sorted({low, floor})
    ratio = (high / low) ** (1 / (n - 1))
    steps = {max(int(round(low * ratio**i / 1024)) * 1024, 1024) for i in range(n - 1)}
    return sorted(steps | {high, floor})


def evaluate(base: Base, *, floor: int, display_floor: int, max_context: int | None,
             max_slowdown: float, reserve: float, dtypes: Sequence[str],
             excluded: Sequence[str], failed: dict[str, str], prefer: Sequence[str]) -> dict:
    """The whole grid a slot offers, against a set of bounds: every point from
    `display_floor` to the model's limit, each feasible or why not; the one the
    priorities choose; and, if none, what each bound would have to give. Arithmetic over a
    measured base, so it can be asked again for every change a person makes."""
    at = _at_reserve(base, reserve)
    top = max(max_context or floor, floor)
    steps = columns(min(display_floor, floor), top, floor)
    points = []
    for d in [*dtypes, *excluded, *failed]:
        for ctx in steps:
            if d in failed:
                points.append(Point(d, ctx, False, failed[d], measured=ctx == base.context))
                continue
            p = point(at, d, ctx, max_slowdown=max_slowdown)
            why = ("excluded" if d in excluded
                   else f"below the {floor:,} context floor" if ctx < floor else p.why)
            points.append(replace(p, feasible=why is None, why=why,
                                  measured=(d, ctx) == (base.kv_cache_dtype, base.context)
                                  and reserve == base.kv_reserve))
    choice = best(points, prefer)
    return {
        "points": [p.to_doc() for p in points],
        "choice": choice.to_doc() if choice else None,
        "compromises": [] if choice else compromises(
            base, floor=floor, max_slowdown=max_slowdown, dtypes=list(dtypes),
            excluded=list(excluded), reserve=reserve),
    }


def compromises_unstarted(could_hold: dict[str, int], *, floor: int,
                          reserve: float) -> list[dict]:
    """When nothing even started at the floor: vLLM's own account of what each dtype
    could have held is all there is to go on -- context and reserve."""
    if not could_hold:
        return []
    dtype, most = max(could_hold.items(), key=lambda kv: kv[1])
    out = []
    ctx = int(most / reserve) // 1024 * 1024
    if ctx:
        out.append({"bound": "context", "from": floor, "to": ctx, "with": dtype,
                    "detail": f"at least {ctx:,} context, with {dtype} KV"})
    if reserve > 1.0 and most / floor >= 1.0:
        r = math.floor(most / floor * 20) / 20
        out.append({"bound": "kv_reserve", "from": reserve, "to": r, "with": dtype,
                    "detail": f"a KV reserve of {r:g}, with {dtype} KV"})
    return out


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
