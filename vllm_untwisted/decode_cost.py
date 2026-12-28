"""What the expert cache's placement costs decode, estimated: the fit's measure of residency.

With experts offloaded, the plugin keeps the KV cache at its reserve and gives every other
byte of VRAM to expert slots, so the choices a fit makes -- the KV dtype above all -- trade
KV precision for experts in VRAM. Whether a trade is worth it is a question of decode speed,
and the plugin's own residency target (`target_share`) was an artifact of the box it was
tuned on. This answers it from the box instead:

    a token's time = T0 + misses x expert bytes / the rate of the tier each miss comes from

- **misses**: the routed expert reads VRAM does not serve, `1 - hit(share)`. The hit rate
  is the plugin's recorded LRU curve (docs/expert-cache.md, "Routing": lag 2, 6 promotions
  a token, near its default of 8) -- read at a share scaled by a hit rate measured at one
  share when there is one, since content and model move it (`calibrate`).
- **the tiers**: misses on host rows cost the link, as a kernel reads it over UVA; misses
  on disk cost an O_DIRECT read (`bandwidth_probe.py`). Misses split between them as their
  experts do -- pessimistic for disk, which holds the coldest.
- **T0**, the token's time were every expert in VRAM: what no fit can start, so it is
  backed out of one measured decode, less the misses modelled at that placement. Per-token
  overhead dominates it and varies by box (25 ms where bandwidth alone says 11 on the
  3060 data), which is why it is measured rather than computed.

The slowdown is `misses' time / the token's time`: the share of decode spent waiting on
experts outside VRAM. Checked against the plugin's 3060 series (Qwen3.6-35B-A3B 4.00bpw,
45% / 31% / 23% in VRAM): from the 45% measurement it predicts the other two within 2%.

Single-stream: concurrency routes more experts a step but serves more tokens with them,
and the curve was recorded single-stream. A first model, to be calibrated by what fits
measure.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9
GiB = 2**30

#: Hit rate by share of a layer's experts in VRAM: LRU, lag 2, 6 promotions a token.
HIT_CURVE = ((0.0, 0.0), (0.10, 0.45), (0.20, 0.66), (0.30, 0.77), (0.40, 0.85),
             (0.50, 0.90), (0.60, 0.94), (0.75, 0.97), (1.0, 1.0))


def share_for(hit: float) -> float:
    """The share at which the curve hits this often: `hit_rate` inverted."""
    hit = min(max(hit, 0.0), 1.0)
    for (s0, h0), (s1, h1) in zip(HIT_CURVE, HIT_CURVE[1:]):
        if hit <= h1:
            return s0 + (s1 - s0) * (hit - h0) / (h1 - h0)
    return 1.0


def hit_rate(share: float) -> float:
    share = min(max(share, 0.0), 1.0)
    for (s0, h0), (s1, h1) in zip(HIT_CURVE, HIT_CURVE[1:]):
        if share <= s1:
            return h0 + (h1 - h0) * (share - s0) / (s1 - s0)
    return 1.0


@dataclass(frozen=True, slots=True)
class Placement:
    """Where a rank's routed experts are, in GiB."""
    vram: float
    host: float
    disk: float

    @property
    def total(self) -> float:
        return self.vram + self.host + self.disk

    @property
    def share(self) -> float:
        return self.vram / self.total if self.total else 1.0

    @classmethod
    def of(cls, facts: dict[str, str]) -> Placement | None:
        """From the expert cache's placement line, as logscan harvests it."""
        try:
            return cls(float(facts["experts_vram_gib"]), float(facts["experts_host_gib"]),
                       float(facts["experts_disk_gib"]))
        except (KeyError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class Shape:
    """What one token's routing reads: `top_k` experts in each of `layers` MoE layers,
    `expert_bytes` each (its three projections, on this rank)."""
    layers: int
    top_k: int
    expert_bytes: float

    @property
    def routed_bytes(self) -> float:
        return self.layers * self.top_k * self.expert_bytes


@dataclass(frozen=True, slots=True)
class Link:
    """GB/s: host rows read over UVA, and the disk tier's O_DIRECT reads."""
    host_gbps: float
    disk_gbps: float | None = None


def miss_ms(shape: Shape, placement: Placement, link: Link, *, scale: float = 1.0) -> float:
    """Milliseconds a token spends on experts outside VRAM. `scale` corrects the curve by
    one measured hit rate: the share it is read at, scaled (`calibrate`)."""
    outside = placement.host + placement.disk
    if outside <= 0:
        return 0.0
    misses = shape.routed_bytes * (1 - hit_rate(min(placement.share * scale, 1.0)))
    on_disk = placement.disk / outside
    ms = misses * (1 - on_disk) / (link.host_gbps * GB) * 1000
    if on_disk:
        disk = link.disk_gbps or link.host_gbps / 10   # unmeasured: assume it is slow
        ms += misses * on_disk / (disk * GB) * 1000
    return ms


def distinct(experts: int, top_k: int, tokens: int) -> float:
    """Experts a layer reads for `tokens` routed together, each to `top_k` of `experts`:
    every token's own, less those another already read -- routed independently, which
    overcounts, since routing correlates: a pessimistic step."""
    if experts <= 0:
        return float(top_k * tokens)
    return experts * (1 - (1 - top_k / experts) ** tokens)


def step_ratio(shape: Shape, placement: Placement, link: Link, resident_ms: float,
               experts: int, tokens: int, *, scale: float = 1.0) -> float:
    """A step verifying `tokens` against one token's, where experts sit as `placement`
    puts them: the resident time a step pays once -- memory-bound, it reads the dense
    weights once however many tokens -- and the misses of the distinct experts the step
    routes to. What makes a long draft dear on a cached MoE: each token verified reads
    experts of its own, and the misses grow with them."""
    one = miss_ms(shape, placement, link, scale=scale)
    if one <= 0:
        return 1.0
    grown = one * distinct(experts, shape.top_k, tokens) / shape.top_k
    return (resident_ms + grown) / (resident_ms + one)


#: Acceptance a position, optimistic, for the depth a slot could pay for at best.
OPTIMISTIC_ACCEPTANCE = 0.8


def useful_depth(ratio, *, acceptance: float = OPTIMISTIC_ACCEPTANCE,
                 most: int = 16) -> int:
    """The longest draft that could pay at all, verifying it costing `ratio(k + 1)` steps of
    one token: the tokens a step keeps at that acceptance, drafting free, against that cost
    -- past it, no drafter of any acceptance gains. `most` where nothing stops it."""
    for k in range(1, most + 1):
        kept = (1 - acceptance ** (k + 1)) / (1 - acceptance)
        if kept <= ratio(k + 1):
            return k - 1
    return most


#: How far one measurement may move the share the curve is read at.
CALIBRATION_LIMITS = (0.25, 4.0)


def calibrate(placement: Placement, measured_hit: float | None) -> float:
    """What the share is worth on the curve, by one measured hit rate: the share at which
    the curve hits that often, over the share it was measured at -- 1 with nothing measured,
    or nothing outside VRAM to miss.

    A factor on the share, not on the misses. Routing that favours few experts more than the
    curve's moves the whole curve along, and a multiplier on misses carried from one share
    to another does not: Gemma 4 26B missed 0.6% at 71% resident where the curve says 3.8%
    -- a sixth -- and 13.4% at 35% where it says 18.9% -- seven tenths -- so a fit measuring
    the first predicted 12% slower at the second and measured 27% (2026-12-05). The share
    the curve gives those hit rates is 1.34 and 1.23 times the share measured."""
    if measured_hit is None or placement.share <= 0 or placement.host + placement.disk <= 0:
        return 1.0
    low, high = CALIBRATION_LIMITS
    return min(max(share_for(measured_hit) / placement.share, low), high)


@dataclass(frozen=True, slots=True)
class Estimate:
    #: Milliseconds a token, all told, and of that waiting on experts outside VRAM.
    token_ms: float
    miss_ms: float
    #: The token's time were every expert in VRAM.
    resident_ms: float

    @property
    def slowdown(self) -> float:
        """Share of a token's time spent on misses: how much slower than resident."""
        return self.miss_ms / self.token_ms if self.token_ms else 0.0


def from_measurement(shape: Shape, placement: Placement, link: Link, token_ms: float,
                     scale: float = 1.0) -> Estimate:
    """Back T0 out of one measured decode at a known placement."""
    miss = miss_ms(shape, placement, link, scale=scale)
    return Estimate(token_ms, miss, max(token_ms - miss, 0.0))


def predict(base: Estimate, shape: Shape, placement: Placement, link: Link,
            scale: float = 1.0) -> Estimate:
    """Another placement's estimate, from a measured one's T0."""
    miss = miss_ms(shape, placement, link, scale=scale)
    return Estimate(base.resident_ms + miss, miss, base.resident_ms)


def moved(placement: Placement, freed_gib: float, host_rows_gib: float) -> Placement:
    """The placement after `freed_gib` more VRAM goes to expert slots -- what a smaller KV
    cache gives them -- with host rows (`host_rows_gib`, what the allowance holds) taking
    what VRAM does not, and the disk the rest."""
    vram = min(max(placement.vram + freed_gib, 0.0), placement.total)
    outside = placement.total - vram
    host = min(outside, host_rows_gib)
    return Placement(vram, host, outside - host)
