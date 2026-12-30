"""Which configuration a fit should keep: every point it could start, predicted from one it
did, and ranked by the intent's priorities (`docs/design/intents.md`, "Bounds and priorities").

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

**A quant chosen by a rule** (`selection.py`) adds an axis: each candidate quant is a
`Variant`, predicted from the one measured by the difference in its weights on the GPU --
without an expert cache, KV tokens gained or lost at the base's bytes a token -- whichever of
two bounds on it is pessimistic for the direction (`Base.token_bytes`); with one,
VRAM moved from or to expert slots, and every expert's size scaled. A token's resident time
is taken to be the base's; confirming a point corrects it. "quality" is then a priority
like the others, with its band from the metric: 10% of a KLD, a recall figure's interval.
What no priority settles goes to the better quant first.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

from vllm_untwisted import decode_cost as D
from vllm_untwisted import facts as F
from vllm_untwisted.requirements import KV_DTYPES, PRECISION

GiB = 2**30

#: Within this much of the fastest a token, points count as tied on performance -- about the
#: run-to-run noise measured on real starts (2026-12-02).
PERFORMANCE_BAND = 0.03
#: Within this share of the longest, points count as tied on context.
CONTEXT_BAND = 0.10
#: Contexts tried above the floor step up by this much, in whole KiB of tokens.
CONTEXT_STEP = 1.25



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
    #: With a quant chosen by a rule: which (`Variant.key`), and its quality.
    quant: str | None = None
    quality: float | None = None
    quality_band: float = 0.0
    quality_higher: bool = True
    #: With a quant chosen by a rule: whether it is downloaded.
    cached: bool = True
    #: Short only of the slowdown allowed: it holds, and is too slow for the bound. Under a
    #: list of priorities, which has no bound, such a point is as good as any that holds.
    slow: bool = False
    #: The quant's bit rate, and its scores by measure (`priorities.QUALITY_MEASURES`), for
    #: quality items in a measure of their own.
    bits: float | None = None
    scores: dict | None = None
    #: Its concurrency, where points vary in it (a list's concurrency item): sequences at
    #: once and the KV reserve, each a context's worth. None: the intent's own.
    sequences: int | None = None
    reserve: float | None = None
    #: Its speculator's speedup at one stream, where it speculates: performance is its plain
    #: decode's share of base times this (`performance`).
    speedup: float | None = None

    @property
    def holds(self) -> bool:
        """Whether it fits the slot at all -- its KV held -- whatever bound it misses."""
        return self.feasible or self.slow

    @property
    def key(self) -> tuple:
        base = (self.quant, self.kv_cache_dtype, self.context)
        return base if self.sequences is None else (*base, self.sequences, self.reserve)

    def to_doc(self) -> dict:
        return {"quant": self.quant, "quality": self.quality,
                "kv_cache_dtype": self.kv_cache_dtype, "context": self.context,
                "feasible": self.feasible, "why": self.why,
                "token_ms": None if self.token_ms is None else round(self.token_ms, 2),
                "slowdown": None if self.slowdown is None else round(self.slowdown, 4),
                "vram_share": None if self.vram_share is None else round(self.vram_share, 3),
                "kv_tokens": self.kv_tokens, "measured": self.measured,
                **({"sequences": self.sequences, "kv_reserve": self.reserve}
                   if self.sequences is not None else {}),
                **({"speedup": self.speedup} if self.speedup is not None else {}),
                # What choosing by a list reads again, of a fit's points (`from_doc`): quality
                # in its measures, downloaded or not, and short only of a bound.
                **({"bits": self.bits} if self.bits is not None else {}),
                **({"scores": self.scores} if self.scores else {}),
                **({"cached": False} if not self.cached else {}),
                **({"slow": True} if self.slow else {}),
                **({"quality_band": self.quality_band} if self.quality_band else {}),
                **({"quality_higher": False} if not self.quality_higher else {})}

    @classmethod
    def from_doc(cls, doc: dict) -> Point:
        """A point as `to_doc` keeps it: a fit's grid, chosen from again by another list."""
        return cls(kv_cache_dtype=doc["kv_cache_dtype"], context=int(doc["context"]),
                   feasible=bool(doc["feasible"]), why=doc.get("why"),
                   token_ms=doc.get("token_ms"), slowdown=doc.get("slowdown"),
                   vram_share=doc.get("vram_share"), kv_tokens=doc.get("kv_tokens"),
                   measured=bool(doc.get("measured")), quant=doc.get("quant"),
                   quality=doc.get("quality"),
                   quality_band=float(doc.get("quality_band") or 0.0),
                   quality_higher=bool(doc.get("quality_higher", True)),
                   cached=bool(doc.get("cached", True)), slow=bool(doc.get("slow")),
                   bits=doc.get("bits"), scores=doc.get("scores"),
                   sequences=doc.get("sequences"), reserve=doc.get("kv_reserve"),
                   speedup=doc.get("speedup"))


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
    #: KV bytes a token in its dtype, two ways: the KV memory vLLM reported over its tokens,
    #: and the attention layers' own from the headers (`facts.kv_bytes`). The first counts
    #: state that does not grow with tokens -- a hybrid model's linear-attention layers --
    #: and the second none of what vLLM's paging adds, so a token's real cost lies between
    #: them (Qwen3.8-27B, measured 2026-12-03: 81 KB average, 32 from the headers, 42 real).
    token_bytes: float | None = None
    token_bytes_min: float | None = None
    #: The quant it measured, with a quant chosen by a rule.
    quant: str | None = None
    #: With sliding-window layers, how its KV grows: not with every token (`Sliding`).
    sliding: Sliding | None = None
    #: Requests the intent may run at once: with sliding layers, each its window besides
    #: the tokens (`facts.effective_reserve`).
    sequences: int = 1
    #: What each KV type's attention backend costs past the profile, GiB, as measured
    #: (`fit.backend_costs`): FlashInfer's workspaces for nvfp4, out of the KV's room.
    backend: dict = field(default_factory=dict)
    #: Cards it ran across: what it measured -- its KV, its experts' placement -- is a
    #: card's, and a quant's weights are spread over all of them (`rebase`).
    ranks: int = 1
    #: KV a token against what it measured, for a variant whose KV grows otherwise: a
    #: speculator's drafter adds its own layers' (`Variant.kv_ratio`).
    kv_scale: float = 1.0
    #: What a KV type's backend reserves beside its cache at a context, GiB, a rank -- not a
    #: fixed workspace, which `backend` is: ManifoldKV's scratch (`facts.kv_scratch_bytes`).
    scratch: Callable[[str, int], float] | None = None


@dataclass(frozen=True, slots=True)
class Sliding:
    """A model whose sliding-window layers hold only their reach of a sequence: past it,
    only the full-attention layers' KV grows. Gemma 4 26B has 25 of its 30 layers sliding
    over 1024 tokens; scaled as if every layer grew, its survey at 8K predicted 42 GiB of KV
    at 128K where the full layers add about 5 (2026-12-04)."""
    #: Bytes a token, in the base's KV dtype, as vLLM pages them (`facts.sliding_shape`).
    full_bytes: float
    sliding_bytes: float
    #: Tokens a sliding layer holds at most: its window, and the tokens in flight.
    reach: int


def seq_bytes(base: Base, context: int) -> float | None:
    """KV bytes one sequence of `context` takes, in the base's dtype: what the base measured
    a sequence at its own context, and the difference -- the full-attention layers' tokens,
    and the sliding layers' up to their reach. None without a sliding shape or a measure."""
    s = base.sliding
    if s is None:
        return None
    if base.experts is not None:
        at = base.experts.kv_gib * GiB / base.kv_reserve
    elif base.token_bytes:
        # vLLM's token count is sequences at the base's context times that context.
        at = base.token_bytes * base.context
    else:
        return None
    b = base.context
    grown = (s.full_bytes * (context - b)
             + s.sliding_bytes * (min(context, s.reach) - min(b, s.reach)))
    # The measurement stands, and only the growth comes from the headers: a floor of the
    # full layers' whole context, as there once was, put a TP=2 Laguna's 2.20 GiB at 320K
    # at 6.0 -- the whole model's bytes against one rank's measured KV (2026-12-05).
    return max(at + grown, 1.0)


def _held(base: Base, ratio: float, context: int) -> int:
    """KV tokens a sliding model's cache holds at `context`, as vLLM counts them: sequences
    that fit, times the context."""
    pool = base.token_bytes * base.tokens
    return int(pool / (ratio * seq_bytes(base, context)) * context)


def _sliding(base: Base) -> bool:
    return base.sliding is not None and seq_bytes(base, base.context) is not None


@dataclass(frozen=True, slots=True)
class Variant:
    """A candidate quant, against the one the base measured."""
    key: str
    quality: float | None
    higher_is_better: bool = True
    band: float = 0.0
    #: GiB more weights on the GPU than the base's: all of them, and those that are not
    #: routed experts -- which an expert cache places apart.
    weights_gib: float = 0.0
    dense_gib: float = 0.0
    #: Its routed experts' size over the base's.
    expert_ratio: float = 1.0
    #: Whether its weights are downloaded: within every priority's band, one that is wins
    #: over one that would have to be fetched (`best`).
    cached: bool = True
    #: Its bit rate, and its scores by measure, for priorities in a measure of their own.
    bits: float | None = None
    scores: dict | None = None
    #: With a speculator, as the fit chooses among them: KV a token over the measured
    #: quant's -- its drafter's layers besides -- and its speedup at one stream, as known
    #: or provisioned (`fit`); None counts no gain.
    kv_ratio: float = 1.0
    speedup: float | None = None


#: Between a quant's key and its speculator's name, in a variant's key: `Q@rev+mtp ...`.
SPECULATOR_SEP = "+"


def quant_key(key: str) -> str:
    """The quant of a variant's key, its speculator's name left off where it has one."""
    return key.split(SPECULATOR_SEP, 1)[0]


def rebase(base: Base, v: Variant) -> Base | None:
    """The base as if it had measured `v`'s weights, or None if they leave no room. Its
    measures are a card's, and the weights are spread over its cards: a card holds its share
    of the difference. Taken whole on two cards, Muse-Glimmer's 6.00bpw was predicted to
    hold 209,184 tokens from 4.00bpw's start and held 620,448 -- and corrected by that, every
    16-bit prediction was three times too large (the user, 2026-12-20)."""
    v = replace(v, weights_gib=v.weights_gib / base.ranks, dense_gib=v.dense_gib / base.ranks)
    base = replace(base, kv_scale=base.kv_scale * v.kv_ratio)
    if base.experts is None:
        if not v.weights_gib:
            return replace(base, quant=v.key)
        if not base.token_bytes:
            return None
        # Whichever bound is the pessimistic one: a larger quant costs tokens at the
        # cheapest a token could be, a smaller one gains them at the dearest.
        per = (base.token_bytes if v.weights_gib < 0
               else min(base.token_bytes_min or base.token_bytes, base.token_bytes))
        tokens = int(base.tokens - v.weights_gib * GiB / per)
        return replace(base, tokens=tokens, quant=v.key) if tokens > 0 else None
    e = base.experts
    total = e.placement.total * v.expert_ratio
    vram = min(e.placement.vram - v.dense_gib, total)
    if vram <= 0:
        return None
    outside = total - vram
    host = min(outside, e.rows_gib)
    placement = D.Placement(vram, host, outside - host)
    shape = replace(e.shape, expert_bytes=e.shape.expert_bytes * v.expert_ratio)
    est = D.predict(e.estimate, shape, placement, e.link, e.scale)
    return replace(base, quant=v.key, experts=replace(e, shape=shape, placement=placement,
                                                      estimate=est))


def tagged(points: list[Point], v: Variant | None) -> list[Point]:
    if v is None:
        return points
    return [replace(p, quant=v.key, quality=v.quality, quality_band=v.band,
                    quality_higher=v.higher_is_better, cached=v.cached, bits=v.bits,
                    scores=v.scores, speedup=v.speedup if v.speedup else p.speedup)
            for p in points]


#: Why a quant is predicted not to start at all: what a base measured resident -- no expert
#: cache to place the rest apart -- says of a quant larger by more than its KV.
NO_ROOM = "its weights leave no room"


def across(base: Base, variants: Sequence[Variant] | None, fn) -> list[Point]:
    """`fn(base)`'s points for each variant, its base rebased; a variant whose weights
    leave no room is one infeasible point at the floor's place -- `fn` of nothing."""
    if not variants:
        return fn(base)
    out = []
    for v in variants:
        b = rebase(base, v)
        if b is None:
            why = ("cannot be predicted: the start measured no KV bytes a token"
                   if base.experts is None and not base.token_bytes
                   else NO_ROOM)
            out.append(Point("auto", 0, False, why,
                             quant=v.key, quality=v.quality, quality_band=v.band,
                             quality_higher=v.higher_is_better))
            continue
        out += tagged(fn(b), v)
    return out


def _longest(base: Base, ratio: float, limit: int) -> int:
    """The longest context a sliding model's cache holds at the base's reserve, up to
    `limit`: a sequence only grows with context, so the sequences that fit only fall, and
    bisecting finds where they fall below the reserve."""
    if _held(base, ratio, limit) >= limit * base.kv_reserve:
        return limit
    lo, hi = 0, limit
    while hi - lo > 256:
        mid = (lo + hi) // 2
        if _held(base, ratio, mid) >= mid * base.kv_reserve:
            lo = mid
        else:
            hi = mid
    return lo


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


def promised(base: Base, context: int, reserve: float) -> float:
    """The contexts' worth of KV a reserve promises at `context`: with sliding layers, each
    request that may run at once pays its window besides, whatever its length
    (`facts.effective_reserve`)."""
    if not _sliding(base):
        return reserve
    s = base.sliding
    return F.effective_reserve(reserve, base.sequences, F.window_share(
        s.full_bytes, s.sliding_bytes, s.reach, context))


def point(base: Base, dtype: str, context: int, *, max_slowdown: float,
          reserve: float | None = None) -> Point:
    """One point predicted from the base -- at the base's reserve, or another."""
    reserve = base.kv_reserve if reserve is None else reserve
    ratio = F.KV_DTYPE_BYTES[dtype] / F.KV_DTYPE_BYTES[base.kv_cache_dtype] * base.kv_scale
    windows = ""
    if _sliding(base):
        held_to = promised(base, context, reserve)
        if held_to > reserve + 1e-9:
            windows = f", with {max(base.sequences, math.ceil(reserve))} requests' windows"
        reserve = held_to
    # The KV type's backend, against the base's: what it takes before the KV gets any.
    extra = max(base.backend.get(dtype, 0.0) - base.backend.get(base.kv_cache_dtype, 0.0), 0.0)
    if base.scratch is not None:
        # At this context, against what the base's own start reserved at its own.
        extra = max(extra + base.scratch(dtype, context)
                    - base.scratch(base.kv_cache_dtype, base.context), 0.0)
    if base.experts is None:
        capacity = (_held(base, ratio, context) if _sliding(base)
                    else int(base.tokens / ratio))
        if extra and base.token_bytes:
            pool = base.token_bytes * base.tokens
            capacity = int(capacity * max(pool - extra * GiB, 0.0) / pool)
        need = math.ceil(context * reserve)
        ok = need <= capacity
        # The cache's own decode cost, the only one a resident model has (`F.kv_slowdown`).
        lost = F.kv_slowdown(dtype) or None
        if ok and lost is not None and lost > max_slowdown:
            return Point(dtype, context, False,
                         f"decode ~{1 - lost:.0%} of base with {dtype} KV, at least {1 - max_slowdown:.0%} allowed",
                         kv_tokens=capacity, slowdown=lost, slow=True)
        return Point(dtype, context, ok,
                     None if ok else f"{capacity:,} tokens of KV, {need:,} needed{windows}",
                     kv_tokens=capacity, slowdown=lost)
    e = base.experts
    if _sliding(base):
        kv = seq_bytes(base, context) / GiB * ratio * reserve
    else:
        per_token = e.kv_gib / (base.context * base.kv_reserve)    # GiB, in the base dtype
        kv = per_token * ratio * context * reserve
    freed = e.kv_gib - kv - extra
    if e.placement.vram + freed <= 0:
        return Point(dtype, context, False,
                     f"{kv:.2f} GiB of KV leaves no VRAM for expert slots")
    placement = D.moved(e.placement, freed, e.rows_gib)
    est = D.predict(e.estimate, e.shape, placement, e.link, e.scale)
    # And the cache's own decode cost: the base's resident time is at the fastest KV's.
    token = est.token_ms + est.resident_ms * (F.kv_decode_time(dtype) - 1.0)
    slowdown = (token - est.resident_ms) / token if token else 0.0
    ok = slowdown <= max_slowdown
    return Point(dtype, context, ok, None if ok else
                 f"decode ~{1 - slowdown:.0%} of base, at least {1 - max_slowdown:.0%} allowed",
                 token_ms=token, slowdown=slowdown, vram_share=placement.share, slow=not ok)


def concurrency_ladder(sequences: int, reserve: float) -> list[tuple[int, float]]:
    """The concurrencies a list's concurrency item is reached for through: sequences doubling
    up to what it asks, each with one context's KV and with the reserve asked -- what a slot
    that cannot hold all of it may still hold some of (the user, 2026-12-27)."""
    steps, n = [], 1
    while n < sequences:
        steps.append(n)
        n *= 2
    steps.append(sequences)
    out = []
    for s in steps:
        for r in sorted({1.0, min(float(reserve), float(s))}):
            out.append((s, r))
    return out


def predict(base: Base, *, floor: int, max_context: int | None, max_slowdown: float,
            dtypes: Sequence[str], prefer_context: bool,
            variants: Sequence[Variant] | None = None,
            ladder: Sequence[tuple[int, float]] | None = None) -> list[Point]:
    """Every point worth ranking, predicted from the base -- for each variant, if a quant
    is chosen by a rule. Above the floor only when context is preferred: otherwise a longer
    one is never chosen, and is not predicted."""
    if variants:
        return across(base, variants, lambda b: predict(
            b, floor=floor, max_context=max_context, max_slowdown=max_slowdown,
            dtypes=dtypes, prefer_context=prefer_context, ladder=ladder))
    if ladder:
        # Each concurrency of the ladder as its own base: its sequences' windows, its reserve.
        out = []
        for s, r in ladder:
            at = replace(base, sequences=s, kv_reserve=r)
            out += [replace(p, sequences=s, reserve=r) for p in predict(
                at, floor=floor, max_context=max_context, max_slowdown=max_slowdown,
                dtypes=dtypes, prefer_context=prefer_context)]
        return out
    limit = max_context or floor
    caps = {}
    for dtype in dtypes:
        if base.experts is None:
            ratio = F.KV_DTYPE_BYTES[dtype] / F.KV_DTYPE_BYTES[base.kv_cache_dtype] * base.kv_scale
            caps[dtype] = (_longest(base, ratio, limit) if _sliding(base)
                           else min(int(base.tokens / ratio / base.kv_reserve), limit))
        else:
            caps[dtype] = limit
    # One set of contexts for every type: the steps to the longest any holds, and each one's
    # own longest -- every type at each it reaches. Each at its own steps, the longest of one
    # was a context the others, reaching past it, were never predicted at: a grid of gaps
    # where nothing was out of reach (the user, 2026-12-30).
    shared = sorted({c for d, cap in caps.items() if cap > floor for c in contexts(floor, cap)}
                    | {floor})
    points = []
    for dtype in dtypes:
        cap = caps[dtype]
        steps = [c for c in shared if c <= cap] if prefer_context and cap > floor else [floor]
        points += [point(base, dtype, ctx, max_slowdown=max_slowdown) for ctx in steps]
    return points


def compromises(base: Base, *, floor: int, max_slowdown: float, dtypes: Sequence[str],
                excluded: Sequence[str], reserve: float | None = None,
                allowance: float | None = None, ranks: int = 1) -> list[dict]:
    """When nothing meets the bounds: for each bound, the least it would have to give for
    some point to -- the others held where they are. What a guider offers a user. With
    the host allowance measured under (`allowance`, GiB, the engine's), also the least
    allowance that would, where experts on disk are what is slow."""
    if reserve is not None and reserve != base.kv_reserve:
        base = _at_reserve(base, reserve)
    out = []
    if allowance is not None and (more := _more_host(base, floor, max_slowdown, dtypes,
                                                     allowance, ranks)) is not None:
        out.append(more)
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


#: How finely the host rows a compromise needs are searched, GiB a rank.
HOST_STEP_GIB = 0.25


def _more_host(base: Base, floor: int, max_slowdown: float, dtypes: Sequence[str],
               allowance: float, ranks: int) -> dict | None:
    """The least host allowance at which some KV type at the floor decodes within the
    slowdown allowed: experts read from disk moved into host rows instead (Hy4-flash at
    2.00bpw on one 16 GiB card, ~78% slower with 17 GiB of experts on disk, 2026-12-13).
    None where nothing is on disk, or even every expert in host RAM is too slow."""
    e = base.experts
    if e is None or e.placement.disk <= 0:
        return None

    def ok(rows: float) -> Point | None:
        b = replace(base, experts=replace(e, rows_gib=rows))
        good = [p for p in (point(b, d, floor, max_slowdown=max_slowdown) for d in dtypes)
                if p.feasible]
        return min(good, key=lambda p: p.slowdown or 0.0) if good else None
    lo, hi = e.rows_gib, e.placement.total
    if ok(hi) is None:
        return None
    while hi - lo > HOST_STEP_GIB:
        mid = (lo + hi) / 2
        if ok(mid) is not None:
            hi = mid
        else:
            lo = mid
    at = ok(hi)
    need = math.ceil(allowance + (hi - e.rows_gib) * ranks)
    return {"bound": "offload", "from": allowance, "to": need, "with": at.kv_cache_dtype,
            "detail": f"{need} GiB of host RAM for experts, not {allowance:g} -- "
                      f"~{at.slowdown:.0%} slower, with {at.kv_cache_dtype} KV"}


def _at_reserve(base: Base, reserve: float) -> Base:
    """The base as if measured at another reserve: the same KV per token, planned for more
    or fewer of them -- so its slots' VRAM moves the other way."""
    if base.experts is None:
        return replace(base, kv_reserve=reserve)
    e = base.experts
    kv = e.kv_gib * reserve / base.kv_reserve    # a sequence's KV, as many more or fewer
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
             sequences: int | None = None,
             excluded: Sequence[str], failed: dict[str, str], prefer: Sequence[str],
             variants: Sequence[Variant] | None = None,
             variant_dtypes: Sequence[str] | None = None,
             allowance: float | None = None, ranks: int = 1) -> dict:
    """The whole grid a slot offers, against a set of bounds: every point from
    `display_floor` to the model's limit, each feasible or why not -- for each variant, if
    a quant is chosen by a rule; the one the priorities choose; and, if none, what each
    bound would have to give. Arithmetic over a measured base, so it can be asked again
    for every change a person makes. A dtype that failed at the floor failed for the
    base's quant; `variant_dtypes` are those the other quants are predicted with."""
    top = max(max_context or floor, floor)
    steps = columns(min(display_floor, floor), top, floor)

    def grid(b: Base) -> list[Point]:
        at = _at_reserve(b if sequences is None else replace(b, sequences=sequences), reserve)
        own = b.quant == base.quant
        mine = dtypes if own or variant_dtypes is None else [
            d for d in variant_dtypes if d not in excluded]
        points = []
        for d in [*mine, *excluded, *(failed if own else ())]:
            for ctx in steps:
                if d in failed and own:
                    points.append(Point(d, ctx, False, failed[d],
                                        measured=ctx == base.context))
                    continue
                p = point(at, d, ctx, max_slowdown=max_slowdown)
                why = ("excluded" if d in excluded
                       else f"below the {floor:,} context floor" if ctx < floor else p.why)
                points.append(replace(p, feasible=why is None, why=why,
                                      measured=own and (d, ctx) == (base.kv_cache_dtype,
                                                                    base.context)
                                      and reserve == base.kv_reserve))
        return points

    points = across(base, variants, grid)
    choice = best(points, prefer)
    return {
        "points": [p.to_doc() for p in points],
        "choice": choice.to_doc() if choice else None,
        "compromises": [] if choice else compromises(
            base, floor=floor, max_slowdown=max_slowdown, dtypes=list(dtypes),
            excluded=list(excluded), reserve=reserve, allowance=allowance, ranks=ranks),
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
        if dim == "quality":
            # Unscored is unknown, and goes behind every quant whose quality is known.
            scored = [p for p in cand if p.quality is not None]
            if scored:
                top = max(scored, key=_goodness)
                cand = [p for p in scored
                        if _goodness(p) >= _goodness(top) - top.quality_band]
        elif dim == "performance":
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
    # What no priority settled: the better quant, the most precise KV, the preference
    # order, then the longest context if it is preferred and the floor if it is not.
    longer = "context" in prefer
    # Downloaded first, among what the bands left: a better quant within a band of one
    # already here is no gain worth fetching it for -- and slots each confirming their own
    # by such margins filled a cache with quants nothing kept (2026-12-11).
    return min(cand, key=lambda p: (p.quality is None, not p.cached,
                                    -_goodness(p) if p.quality is not None
                                    else 0, -PRECISION[p.kv_cache_dtype],
                                    KV_DTYPES.index(p.kv_cache_dtype),
                                    -p.context if longer else p.context))


#: Bands of the attributes priorities are of (`best_by`), as `best`'s: performance in points
#: of its share, context as a share of the longest; KV precision and concurrency exact.
PRIORITY_BANDS = {"performance": PERFORMANCE_BAND, "context": CONTEXT_BAND}


def performance(p: Point) -> float:
    """Decode at one stream as a share of base -- the model fully resident, no speculator:
    its placement's share, times its speculator's speedup where it has one
    (docs/design/priorities.md, "The attributes")."""
    return (1.0 - (p.slowdown or 0.0)) * (p.speedup or 1.0)


def priority_value(p: Point, item, defaults: dict | None = None) -> float | None:
    """A point's value of an item's attribute, higher better -- None where not known."""
    a = item.attribute
    if a == "context":
        return float(p.context)
    if a == "performance":
        return performance(p)
    if a == "kv_precision":
        return float(PRECISION[p.kv_cache_dtype])
    if a == "concurrency":
        return 0.0            # met as the intent's, until points vary in it
    if a == "quality":
        measure = item.measure or "bpw"
        got = p.bits if measure == "bpw" else (p.scores or {}).get(measure)
        if got is None:
            return None
        return -float(got) if measure in ("kld", "confident_errors") else float(got)
    return None


def priority_cap(item, defaults: dict | None = None) -> float | None:
    """An item's target as a value (`priority_value`), or None for the best possible -- or a
    target not known here (a default or reference not resolved), taken as the best.
    `defaults`: {"quality": the default bit rate, "refs": label -> measure -> figure}."""
    t = item.target
    if t is None:
        return None
    if item.attribute == "context":
        return float(t)
    if item.attribute == "performance":
        return float(t)
    if item.attribute == "kv_precision":
        return float(PRECISION[t])
    if item.attribute == "concurrency":
        return 0.0
    if item.attribute == "quality":
        # The default and a reference, as the fit resolved them: not known, the best.
        from vllm_untwisted import priorities as P
        d = defaults or {}
        t = P.quality_target(item, d.get("quality"), d.get("refs"))
        if t is None:
            return None
        return -t if (item.measure or "bpw") in ("kld", "confident_errors") else t
    return None


def concurrency_value(p: Point, target: dict | None) -> tuple:
    """A point's concurrency against what an item asks: sequences, then reserve, each capped
    at the item's -- the best possible where it asks none. A point not varied in it is the
    intent's own, which meets it."""
    if p.sequences is None:
        return (float("inf"), float("inf"))
    s, r = float(p.sequences), float(p.reserve or 1.0)
    if not target:
        return (s, r)
    return (min(s, float(target["sequences"])), min(r, float(target.get("kv_reserve", 1.0))))


def best_by(points: Iterable[Point], items, *, floor: int = 0,
            defaults: dict | None = None) -> Point | None:
    """The point a list of priorities chooses (`docs/design/priorities.md`): among those that
    hold, at the floor's context or more, each item in turn keeps the points within its band
    of the best value capped at its target -- so a point past the target is as good as one at
    it, and the next item decides between them. Points whose value of an item is not known go
    behind those whose is. What the list leaves even: downloaded first, then longer context,
    then more precise KV."""
    cand = [p for p in points if p.holds and p.context >= floor]
    for item in items:
        if not cand:
            break
        cap = priority_cap(item, defaults)
        if item.attribute == "concurrency":
            # Sequences first, then the reserve: each capped at what is asked, apart.
            t = item.target or {}
            capped = [(p, concurrency_value(p, t)) for p in cand]
            top = max(v for _, v in capped)
            cand = [p for p, v in capped if v == top]
            continue
        valued = [(p, v) for p in cand if (v := priority_value(p, item, defaults)) is not None]
        if not valued:
            continue
        capped = [(p, v if cap is None else min(v, cap)) for p, v in valued]
        top = max(v for _, v in capped)
        band = PRIORITY_BANDS.get(item.attribute, 0.0)
        if item.attribute == "context":
            band *= top
        elif item.attribute == "quality":
            band = max((p.quality_band for p, _ in capped), default=0.0) \
                if (item.measure or "bpw") != "bpw" else 0.0
        cand = [p for p, v in capped if v >= top - band - 1e-9]
    if not cand:
        return None
    return min(cand, key=lambda p: (not p.cached, -p.context, -PRECISION[p.kv_cache_dtype],
                                    KV_DTYPES.index(p.kv_cache_dtype)))


def _goodness(p: Point) -> float:
    """Quality as higher-is-better, whichever way its metric runs."""
    return p.quality if p.quality_higher else -p.quality


def ranked(points: Iterable[Point], prefer: Sequence[str]) -> list[Point]:
    """Every feasible point, best first."""
    rest = [p for p in points if p.feasible]
    out = []
    while rest:
        top = best(rest, prefer)
        out.append(top)
        rest = [p for p in rest if p.key != top.key]
    return out


#: Past this share short of its prediction, what a start held is a miss of room, not of its
#: KV type's bytes: carried to every type (`recalibrated`). Muse-Glimmer's misses were 40-60%.
ROOM_MISS = 0.2


def recalibrated(points: list[Point], at: Point, tokens: int, *, reserve: float,
                 floor: int, max_context: int | None, prefer_context: bool,
                 base: Base | None = None) -> list[Point]:
    """The points again, now that a start of `at` measured what its KV type holds there:
    `tokens`, its cache once started, or the context vLLM said it could hold when it refused
    one. Without an expert cache a KV type's capacity was predicted from the base's by bytes
    an element -- which the real cache, its scales and its paging, need not keep to (nvfp4 on
    Qwen3.8-27B: 7% less than predicted, 2026-12-04) -- so every prediction of that type,
    every quant's, is scaled by what was measured over what was predicted, and judged again.
    Then the longest context the measurement holds is offered, where context is preferred:
    a grid of fixed steps would otherwise try the next step down, which can be short too.
    With sliding layers (`base`), what a context needs is its windows' too (`promised`):
    judged by the reserve alone, Muse-Glimmer at 128K, four requests at once, needing 180K
    tokens of 163K held, was offered 128K and 124K, each short (the user, 2026-12-18)."""
    if not at.kv_tokens or not tokens:
        return points
    factor = tokens / at.kv_tokens

    def needs(context: int, p: Point | None = None) -> int:
        # At the point's own concurrency, where points vary in it.
        r = reserve if p is None or p.reserve is None else p.reserve
        b = base if base is None or p is None or p.sequences is None \
            else replace(base, sequences=p.sequences)
        return math.ceil(context * (promised(b, context, r) if b else r))
    # Short of the prediction, the miss is room too -- activations grown with context, which
    # no start at the base's context saw: every other KV type has as many bytes less, in its
    # own tokens, by how far its context is past the base's. Muse-Glimmer's 4.00bpw with
    # nvfp4 could hold 75,968 at 128K, and SC_4.00bpw_H5 at 16-bit was then predicted to
    # hold 99K -- it held 48,896 (the user, 2026-12-18). On a model whose 100K tokens are
    # 100 MiB, a third of a GiB is everything.
    # Only a miss that large: one of a few per cent is the type's own -- its scales, its
    # paging (nvfp4 on Qwen3.8-27B, 7%) -- and stays with it.
    room_miss = tokens < at.kv_tokens * (1 - ROOM_MISS)
    short_by = (max(at.kv_tokens - tokens, 0) * F.KV_DTYPE_BYTES[at.kv_cache_dtype]
                if room_miss else 0)
    since = base.context if base is not None else floor
    span = at.context - since

    def room_lost(p: Point) -> int:
        if not short_by or span <= 0 or p.context <= since:
            return 0
        return int(short_by * (p.context - since) / span / F.KV_DTYPE_BYTES[p.kv_cache_dtype])
    out = []
    for p in points:
        if p.key == at.key:
            out.append(replace(p, kv_tokens=tokens))
            continue
        judged = p.feasible or (p.why or "").endswith("needed")   # capacity, not a refusal
        if p.measured or p.kv_tokens is None or not judged:
            out.append(p)
            continue
        if p.kv_cache_dtype != at.kv_cache_dtype:
            if not (lost := room_lost(p)):
                out.append(p)
                continue
            held = max(p.kv_tokens - lost, 0)
            need = needs(p.context, p)
            ok = need <= held
            out.append(replace(p, kv_tokens=held, feasible=ok, slow=p.slow and ok,
                               why=None if ok else f"{held:,} tokens of KV, {need:,} needed"))
            continue
        held = int(p.kv_tokens * factor)
        need = needs(p.context, p)
        ok = need <= held
        out.append(replace(p, kv_tokens=held, feasible=ok, slow=p.slow and ok,
                           why=None if ok else f"{held:,} tokens of KV, {need:,} needed"))
    if prefer_context:
        # The longest whose need is within what was held: a need only grows with context.
        lo, hi = 0, int(tokens / reserve) // 1024
        while hi - lo > 0:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if needs(mid * 1024) <= tokens else (lo, mid - 1)
        longest = lo * 1024
        if max_context:
            longest = min(longest, max_context)
        if longest >= floor and not any(p.key == (at.quant, at.kv_cache_dtype, longest)
                                        for p in out):
            out.append(replace(at, context=longest, feasible=True, why=None, measured=False,
                               kv_tokens=tokens))
    return out


def measured(point: Point, *, feasible: bool, why: str | None,
             estimate: D.Estimate | None) -> Point:
    """A point as its own start measured it."""
    return replace(point, feasible=feasible, why=why, measured=True,
                   token_ms=estimate.token_ms if estimate else point.token_ms,
                   slowdown=estimate.slowdown if estimate else point.slowdown)
