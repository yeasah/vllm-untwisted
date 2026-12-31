"""The smallest card each catalogue model is practical on, worked out rather than recalled:
the catalogue's `min_vram` values were picked long ago, on an earlier plugin, with an idea of
"practical" nobody wrote down (the user, 2026-12-11). This writes one down and applies it.

Practical, by default: text only, at a bit rate set by the model's size -- 4 bpw under 5B
parameters, where low rates cost most, 3 in between, 2 from 100B, where they cost least --
at 32K of context in the smallest KV type, and, with experts offloaded, decoding at most 30%
slower than resident. Each is a parameter (`Params`).

From what the box knows: each model's EXL3 facts nearest the rate, scaled to it; the
render's overhead; and for an MoE, the least VRAM whose predicted slowdown is within the cap
(`decode_cost`), costed from the box's link and from a resident time measured by a fit of
the model on one card, or an assumed one. The link can be derated, to stand for boxes with
slower buses. A draft for a person to judge, not a rule.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from vllm_untwisted import decode_cost as D
from vllm_untwisted import facts as F
from vllm_untwisted import fit
from vllm_untwisted import render
from vllm_untwisted.requirements import PLUGIN_KV

GiB = 2**30

#: Card sizes a model can be said to need, GB.
RUNGS = (4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 80, 96, 128)
#: What a card of N GB leaves an engine, about: the driver and the desktop take the rest.
CARD_KEEPS_GIB = 0.5
#: KV types, smallest first: the smallest allowed is taken.
KV_ORDER = ("manifold_2b2b", "turboquant_4bit_nc", "manifold_4b4b", "nvfp4", "manifold_5b5b_fp16",
            "fp8", "int8_per_token_head", "auto")


@dataclass(frozen=True)
class Params:
    #: Bit rate by size: under `small_b` parameters, from `large_b`, and between.
    bits_small: float = 4.0
    bits: float = 3.0
    bits_large: float = 2.0
    small_b: float = 5e9
    large_b: float = 100e9
    #: With experts offloaded, the most decode may be slower than resident.
    max_slowdown: float = 0.30
    context: int = 32768
    #: The smallest KV type allowed, and those larger. Qwen4-35B-A3B and Qwen3.8-Flash-Next
    #: take bf16 or fp8 only in vLLM as it is -- knowledge the system has not got in general
    #: (the user, 2026-12-11); learned refusals are left out besides (`work_out`).
    min_kv: str = "turboquant_4bit_nc"
    #: A share taken off the link's measured rate: misses cost more by as much.
    derate: float = 0.0
    #: Whether this box's vLLM rebalances Q/K norms for an unprotected turboquant cache
    #: (`probe.QK_BALANCE`): then turboquant is priced as render renders it, with no layer at
    #: 16-bit where the model takes it (`facts.qk_balanceable`).
    qk_balance: bool = False
    #: The packages this box's engines have that bring KV types of their own
    #: (`requirements.PLUGIN_KV`): a type whose package is absent is not priced.
    plugins: tuple[str, ...] = ()
    #: Resident time where no fit measured one, ms; and what an expert cache's start holds
    #: besides weights, KV and experts in VRAM, GiB (`fit.Prior.unplaced_gib`, Qwen4 on half).
    t0_assumed_ms: float = 18.0
    unplaced_gib: float = 2.9


@dataclass
class Row:
    model: str
    current: int | None
    params_b: float | None = None
    size: str | None = None
    bits: float | None = None
    #: The facts it is worked from, and what it needs: resident, and as judged.
    revision: str | None = None
    resident_gib: float | None = None
    needs_gib: float | None = None
    card: int | None = None
    #: The KV type it is priced at: the smallest allowed and not refused.
    kv: str | None = None
    basis: str = ""

    def to_doc(self) -> dict:
        return asdict(self)


def bits_of(revision: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)bpw", revision)
    return float(m[1]) if m else None


def card_for(gib: float) -> int | None:
    return next((r for r in RUNGS if r - CARD_KEEPS_GIB >= gib), None)


#: What a checkpoint holds that is not the language model a bit rate is chosen for: lookup
#: tables, draft heads, a vision tower, the embedding. Qwen4-35B-A3B's headers say 77B with
#: its engram tables; Qwen3.8-Flash-Next's 231B.
ASIDE = ("vision", "engram", "mtp", "embedding")


def parameters(base: dict | None, exl3: dict | None, bits: float | None) -> float | None:
    """A model's language-model parameter count: as its own checkpoint's shapes count it
    (`facts._params`: the engram and vision tower apart) -- else from its bytes, two a
    weight, one where it is FP8, or a quant's at its rate, less what is set aside
    (`ASIDE`). Bytes mislead where the facts could not place every tensor: Qwen4-35B-A3B
    has 60 GiB it does not recognize, and read 55B by its bytes, 35.9B by its shapes --
    its card says 35B (2026-12-11)."""
    counted = F._params(base, F.text_config(base)) if base is not None else None
    if counted:
        return float(counted["total"])
    if base is not None:
        method = (base["config"].get("quantization_config") or {}).get("quant_method", "")
        per = 1.0 if "fp8" in str(method).lower() else 2.0
        b = base["bytes"]
        return (b["total"] - sum(b.get(k, 0) for k in ASIDE)) / per
    if exl3 is not None and bits:
        b = exl3["bytes"]
        return (b["total"] - sum(b.get(k, 0) for k in ASIDE)) * 8 / bits
    return None


def work_out(name: str, current: int | None, quants: list[tuple[str, dict]],
             base: dict | None, measured: tuple[float, float] | None, link: D.Link | None,
             p: Params, refused: set[str] = frozenset()) -> Row:
    """One model's row. `quants` are (revision, facts) of its EXL3 quants; `measured` a
    resident time and hit calibration from a fit on one card; `refused` KV types its
    engines refused (`fit.refusals`)."""
    row = Row(name, current)
    kvs = [d for d in KV_ORDER[KV_ORDER.index(p.min_kv):] if d not in refused
           and PLUGIN_KV.get(d, "") in ("", *p.plugins)]
    if not kvs:
        row.basis = "every KV type allowed was refused"
        return row
    row.kv = kvs[0]
    rated = [(rev, f, bits_of(rev)) for rev, f in quants if bits_of(rev)]
    if not rated and base is not None:
        # No quant's headers read: the model's own, at the rate they are stored at.
        method = (base["config"].get("quantization_config") or {}).get("quant_method", "")
        rated = [("main (the model's own)", base, 8.0 if "fp8" in str(method).lower() else 16.0)]
    if not rated:
        row.basis = "no facts on the box"
        return row
    near = min(rated, key=lambda r: r[2])
    count = parameters(base, near[1], near[2])
    want = p.bits
    if count is not None:
        row.params_b = round(count / 1e9, 1)
        row.size, want = (("small", p.bits_small) if count < p.small_b
                          else ("large", p.bits_large) if count >= p.large_b
                          else ("mid", p.bits))
    row.bits = want
    rev, f, b = min(rated, key=lambda r: (abs(r[2] - want), r[2]))
    row.revision = rev
    scale = want / b
    # The embedding in host RAM, as the plugin keeps an EXL3 checkpoint's (`render`).
    weights = F.weight_bytes(f, vision=False, embedding=False) * scale / GiB
    experts = f["bytes"].get("experts", 0) * scale / GiB
    top_k, routed = F.top_k(f), F.routed_experts(f)
    t0, calibration = measured or (p.t0_assumed_ms, 1.0)

    def priced(kv_type: str) -> tuple[float | None, float, str]:
        """(GiB needed, or None if no VRAM meets the cap; resident GiB; basis) at a KV type,
        its decode cost counted: turboquant ~0.8x fp8's speed (`facts.kv_decode_time`)."""
        balanced = p.qk_balance and kv_type.startswith("turboquant_") and F.qk_balanceable(f)
        kv = F.kv_bytes(f, p.context, kv_type, balanced=balanced) / GiB
        resident = weights + kv + render.OVERHEAD_PER_GPU / GiB
        lost = F.kv_slowdown(kv_type)
        if not (top_k and routed and experts and link is not None):
            if lost > p.max_slowdown:
                return None, resident, f"{kv_type} KV decodes past the slowdown cap"
            return resident, resident, "resident"
        slow_link = D.Link(link.host_gbps * (1 - p.derate), None)
        floor = weights - experts + kv + p.unplaced_gib
        shape = D.Shape(1, top_k, experts * GiB / routed)
        factor = F.kv_decode_time(kv_type)

        def slowdown(vram_gib: float) -> float:
            # The host unbounded: whatever VRAM does not hold is in host rows. The expert
            # cache's spare rows come out of an allowance, not out of the experts -- put on
            # disk, they priced Gemma 4 26B's 0.6 GiB at a tenth of the link (2026-12-13).
            vram = min(max(vram_gib - floor, 0.0), experts)
            placement = D.Placement(vram, experts - vram, 0.0)
            est = D.predict(D.Estimate(t0, 0, t0), shape, placement, slow_link, calibration)
            token = est.token_ms + t0 * (factor - 1.0)
            return (token - t0) / token
        lo, hi = floor, floor + experts
        if slowdown(hi) > p.max_slowdown:
            return None, resident, "experts offloaded: over the slowdown cap however much is resident"
        if slowdown(lo) <= p.max_slowdown:
            hi = lo
        for _ in range(40):
            mid = (lo + hi) / 2
            (hi := mid) if slowdown(mid) <= p.max_slowdown else (lo := mid)
        return (min(hi, resident), resident,
                f"experts offloaded, at least {1 - p.max_slowdown:.0%} of base; resident "
                + (f"{t0:.0f} ms, measured" if measured else f"{t0:.0f} ms, assumed"))
    # Of the KV types allowed, the one needing least: the smallest, unless its decode cost
    # takes more VRAM back than its size saves -- turboquant against nvfp4, offloading.
    tried = [(kv_type, *priced(kv_type)) for kv_type in kvs]
    fitting = [t for t in tried if t[1] is not None]
    kv_type, needs, resident, basis = (min(fitting, key=lambda t: t[1]) if fitting else tried[0])
    row.kv, row.resident_gib, row.basis = kv_type, round(resident, 1), basis
    row.needs_gib = round(needs if needs is not None else resident, 1)
    row.card = card_for(row.needs_gib)
    return row


def table(store, p: Params) -> list[Row]:
    """Every catalogue model's row, from what the store knows."""
    facts = {}
    for repo, revision, doc in store.db.execute(
            "SELECT repo, revision, facts FROM model_facts"):
        f = json.loads(doc)
        # As `facts._still_good`: one read from a cached snapshot before completeness was
        # recorded may be of part of a download.
        if not (f.get("source") == "cache" and not f.get("complete")):
            facts[(repo, revision)] = f
    link_doc = store.observation("link:gpu0")
    link = D.Link(float(link_doc["uva_gbps"]), None) if link_doc else None
    measured = _resident_times(store)
    rows = []
    models = [e for e in store.catalogue("model") if not e.withdrawn]
    for model in sorted(models, key=lambda e: e.name.lower()):
        repos = {e.doc.get("repo") for e in store.catalogue("quant", model.id)
                 if not e.withdrawn}
        quants = [(rev, f) for (repo, rev), f in facts.items() if repo in repos and F.exl3(f)]
        base = facts.get((model.name, "main"))
        known = (store.observation(f"refused:{model.id}") or {}).get("kv", {})
        rows.append(work_out(model.name, model.doc.get("min_vram"), quants, base,
                             measured.get(model.id), link, p, set(known)))
    return rows


def _resident_times(store) -> dict[str, tuple[float, float]]:
    """Per base model: the least resident time a fit measured on one card, and the hit
    calibration of that start -- the least, since a resident time too high predicts too
    little slowdown."""
    out: dict[str, tuple[float, float]] = {}
    models = {i.id: i.model_id for i in store.intents()}
    for f in store.fits():
        slot = f.doc.get("slot") or {}
        if (1 if slot.get("any_of") else len(slot.get("gpus") or ())) != 1:
            continue
        for a in f.doc.get("attempts") or []:
            if not (a.get("resident_ms") and a.get("experts") and a.get("decode")):
                continue
            # Too much of its token misses to tell its resident time, or taken from
            # another's: the least of them all, Gemma 4 26B's 0.5 ms on 8 GiB said it needs
            # a 16 GB card, where it serves on 8 (2026-12-13).
            if a.get("resident_from") or (a.get("slowdown") or 0) > fit.TRUSTED_SLOWDOWN:
                continue
            placement = D.Placement.of(a["experts"])
            if placement is None:
                continue
            hit = a["decode"].get("hit_pct")
            here = (float(a["resident_ms"]),
                    D.calibrate(placement, None if hit is None else hit / 100))
            mid = models.get(f.intent_id)
            if mid and (mid not in out or here[0] < out[mid][0]):
                out[mid] = here
    return out
