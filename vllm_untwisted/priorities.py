"""An intent's priorities: one ordered list of targets, met in order (`docs/design/priorities.md`).

Each item names one attribute and a target -- context at least 32K, quality at least 3.00
bpw, performance at least 70% of base -- or "best possible". The fitter reaches for each in
order: the value it chooses for an item is the best up to its target that still allows a fit
with every later item at any setting -- capped lexicographic. Items may repeat, a later one
raising an attribute's cap; the last is always "best possible", so nothing a slot could give
is left. Nothing in the list is hard: the quant, apart from it, is the one hard requirement,
and an implied context floor (`floor_context`) keeps a fit from being kept that no one could
use.

Pure: documents in, items out; validation, lint, migration from the bounds and order of
before (`Requirements` as it was stored until 2026-12-27).
"""

from __future__ import annotations

from dataclasses import dataclass

from vllm_untwisted.requirements import PRECISION

#: What an item may be of.
ATTRIBUTES = ("context", "quality", "performance", "concurrency", "kv_precision")
#: What quality is measured in, an item at a time; and which run lower-is-better.
QUALITY_MEASURES = ("bpw", "kld", "retention", "confident_errors")
LOWER_IS_BETTER = ("kld", "confident_errors")
#: KV types, most precise first (`requirements.KV_DTYPES`); ties by `requirements.PRECISION`.
KV_LADDER = ("auto", "manifold_5b5b_fp16", "fp8", "int8_per_token_head", "manifold_4b4b",
             "turboquant_4bit_nc", "nvfp4", "manifold_2b2b")
#: A quality target worked out when fitting: without evals, a bit rate that shrinks as the
#: model grows (`practical.Params`); with them, the best KLD there is at that rate.
DEFAULT_QUALITY = "default"
#: The most a performance target may be, as a share of base: past 1, only a speculator.
MAX_PERFORMANCE = 4.0

#: Below this context no fit is kept, by the intent's use: what a conversation needs, and
#: what an agent's harness spends before a session starts -- opencode's system prompt is
#: 8.4K tokens, 5.4K of it tool definitions -- with room past it for a task's own context and
#: tool returns, and the harness's compaction margin (the user, 2026-12-27).
FLOOR = {"chat": 8192, "agentic": 24576}


@dataclass(frozen=True, slots=True)
class Priority:
    attribute: str
    #: What to reach for: a number of tokens, a share of base performance, a quality in its
    #: measure, a KV type, `{"sequences": n, "kv_reserve": x}` -- or None, the best possible.
    target: object = None
    #: Quality's measure, an item at a time.
    measure: str | None = None

    @property
    def best(self) -> bool:
        return self.target is None

    def to_doc(self) -> dict:
        out: dict = {"attribute": self.attribute}
        if self.best:
            out["best"] = True
        else:
            out["target"] = self.target
        if self.measure:
            out["measure"] = self.measure
        return out

    @classmethod
    def from_doc(cls, doc: dict) -> Priority:
        if not isinstance(doc, dict) or "attribute" not in doc:
            raise ValueError(f"a priority names its attribute: {doc!r}")
        target = None if doc.get("best") else doc.get("target")
        if not doc.get("best") and target is None:
            raise ValueError(f"a priority of {doc['attribute']} has a target, or is best: true")
        return cls(doc["attribute"], target, doc.get("measure"))


#: What a new intent starts with: any quant, then 32K, the default quality, 70% of base, four
#: at once, fp8 or better, and as much context as is left (the user, 2026-12-27).
DEFAULT = (
    Priority("context", 32768),
    Priority("quality", DEFAULT_QUALITY, "bpw"),
    Priority("performance", 0.70),
    Priority("concurrency", {"sequences": 4, "kv_reserve": 1.0}),
    Priority("kv_precision", "fp8"),
    Priority("context"),
)


def from_doc(raw) -> tuple[Priority, ...]:
    return tuple(Priority.from_doc(d) for d in raw or ())


def to_doc(items) -> list[dict]:
    return [p.to_doc() for p in items]


def default_bits(parameters: float | None) -> float | None:
    """The default quality, without evals: a bit rate that shrinks as the model grows --
    small models are hurt most by low rates, large ones tolerate them (`practical.Params`:
    4 under 5B parameters, 3 between, 2 from 100B). None where the size is not known."""
    if not parameters:
        return None
    from vllm_untwisted.practical import Params
    p = Params()
    return p.bits_small if parameters < p.small_b else p.bits_large \
        if parameters >= p.large_b else p.bits


def quality_target(item: Priority, default: float | None = None,
                   refs: dict | None = None) -> float | None:
    """A quality item's target as a figure in its measure: itself; the default as it comes
    out for the model (`default_bits`); or a reference's own figure -- "no worse than"
    another quant's label, from the eval set (`refs`: label -> measure -> figure). None
    where it cannot be said: the best possible, a size or a reference not known."""
    t = item.target
    if t == DEFAULT_QUALITY:
        return default
    if isinstance(t, dict):
        got = ((refs or {}).get(t.get("no_worse_than") or "") or {}).get(item.measure or "bpw")
        return None if got is None else float(got)
    return None if t is None else float(t)


def references(items) -> set[str]:
    """The labels a list's quality items are no worse than."""
    return {p.target["no_worse_than"] for p in items
            if p.attribute == "quality" and isinstance(p.target, dict)
            and p.target.get("no_worse_than")}


def floor_context(use: str | None, override: int | None = None) -> int:
    """The least context a fit is kept with: the intent's own, set in Advanced, else its
    use's."""
    return int(override) if override else FLOOR.get(use or "chat", FLOOR["chat"])


def migrate(*, context: int, concurrency: int, kv_reserve: float, max_slowdown: float,
            prefer, select: dict | None, loras: int = 1) -> tuple[Priority, ...]:
    """The list that says what bounds and an order of priorities said: each floor and
    ceiling a target, in the order they bound -- context, quality, performance, concurrency
    -- and what was preferred above them, best possible, in its order. Ended with a best
    item, as every list is."""
    out = [Priority("context", int(context))]
    sel = select or {}
    if sel.get("by") == "bits" and sel.get("min_bits"):
        out.append(Priority("quality", float(sel["min_bits"]), "bpw"))
    for limit in sel.get("limits") or ():
        for relation in ("at_least", "at_most"):
            if relation in limit:
                out.append(Priority("quality", limit[relation], limit.get("metric")))
        if "no_worse_than" in limit:
            out.append(Priority("quality", {"no_worse_than": limit["no_worse_than"]},
                                limit.get("metric")))
    out.append(Priority("performance", round(1.0 - float(max_slowdown), 4)))
    out.append(Priority("concurrency", {"sequences": int(concurrency),
                                        "kv_reserve": float(kv_reserve),
                                        **({"loras": int(loras)} if loras > 1 else {})}))
    rank = sel.get("rank_by") or "bpw"
    for dim in prefer or ():
        out.append(Priority("quality", None, "bpw" if rank == "bits" else rank)
                   if dim == "quality" else Priority(dim))
    if not out[-1].best:
        out.append(Priority("performance"))
    return tuple(out)


def concurrency_target(items) -> dict | None:
    """What the list's first concurrency item asks: sequences, KV reserve, LoRAs in a batch,
    throughput mode -- None without one."""
    return next((dict(p.target) for p in items if p.attribute == "concurrency" and not p.best),
                None)


def check(items) -> None:
    """Raise ValueError with what is wrong: an attribute or measure unknown, a target of the
    wrong kind, a list not ended with a best item."""
    if not items:
        raise ValueError("an intent's priorities are at least one item")
    for p in items:
        if p.attribute not in ATTRIBUTES:
            raise ValueError(f"no attribute {p.attribute!r}; there are {', '.join(ATTRIBUTES)}")
        if p.measure is not None and p.attribute != "quality":
            raise ValueError(f"only quality is measured in something; not {p.attribute}")
        if p.attribute == "quality" and (p.measure or "bpw") not in QUALITY_MEASURES:
            raise ValueError(f"quality is measured in {', '.join(QUALITY_MEASURES)}, not "
                             f"{p.measure!r}")
        if not p.best:
            _check_target(p)
    if not items[-1].best:
        raise ValueError("the last priority is the best possible of something: nothing a slot "
                         "could give is left")


def _check_target(p: Priority) -> None:
    t = p.target
    if p.attribute == "context":
        if isinstance(t, bool) or not isinstance(t, int) or t < 1:
            raise ValueError(f"a context is tokens, not {t!r}")
    elif p.attribute == "performance":
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < t <= MAX_PERFORMANCE:
            raise ValueError(f"performance is a share of base above 0, at most "
                             f"{MAX_PERFORMANCE:g}, not {t!r}")
    elif p.attribute == "kv_precision":
        if t not in KV_LADDER:
            raise ValueError(f"KV precision is one of {', '.join(KV_LADDER)}, not {t!r}")
    elif p.attribute == "concurrency":
        if not isinstance(t, dict) or not isinstance(t.get("sequences"), int) \
                or t["sequences"] < 1:
            raise ValueError(f"concurrency is sequences at once, and a KV reserve: {t!r}")
        reserve = t.get("kv_reserve", 1.0)
        if not 1.0 <= float(reserve) <= t["sequences"]:
            raise ValueError(f"a KV reserve is one context to one a sequence (1 to "
                             f"{t['sequences']}), not {reserve}")
        loras = t.get("loras", 1)
        if isinstance(loras, bool) or not isinstance(loras, int) or not 1 <= loras <= t["sequences"]:
            raise ValueError(f"LoRAs in one batch are 1 to its sequences ({t['sequences']}), "
                             f"not {loras!r}")
        if not isinstance(t.get("throughput", False), bool):
            raise ValueError(f"throughput mode is on or off, not {t['throughput']!r}")
    elif p.attribute == "quality":
        ok = t == DEFAULT_QUALITY or (isinstance(t, (int, float)) and not isinstance(t, bool)
                                      and t >= 0) or (isinstance(t, dict)
                                                      and isinstance(t.get("no_worse_than"), str))
        if not ok:
            raise ValueError(f"a quality target is a figure in its measure, {DEFAULT_QUALITY!r}, "
                             f"or no_worse_than a label -- not {t!r}")


def lint(items) -> list[str]:
    """What in a list is harmless and probably not meant: an item that can change nothing,
    its attribute already reached for as far by an item before it."""
    out = []
    reached: dict[tuple, object] = {}
    for n, p in enumerate(items, 1):
        key = (p.attribute, p.measure if p.attribute == "quality" else None)
        before = reached.get(key, ...)
        if before is None:
            out.append(f"item {n} ({said(p)}) changes nothing: an earlier item already asks "
                       f"for the best {p.attribute} possible")
        elif before is not ... and not p.best and not _beyond(p, before):
            out.append(f"item {n} ({said(p)}) changes nothing: an earlier item already asks "
                       f"for as much")
        if before is not None:
            reached[key] = p.target if before is ... or p.best or _beyond(p, before) else before
    return out


def _beyond(p: Priority, before) -> bool:
    """Whether an item's target asks for more than one before it of the same attribute."""
    t = p.target
    try:
        if p.attribute == "kv_precision":
            return PRECISION[t] > PRECISION[before]
        if p.attribute == "concurrency":
            return (t["sequences"], t.get("kv_reserve", 1.0), t.get("loras", 1),
                    bool(t.get("throughput"))) > \
                (before["sequences"], before.get("kv_reserve", 1.0), before.get("loras", 1),
                 bool(before.get("throughput")))
        if p.attribute == "quality" and (t == DEFAULT_QUALITY or before == DEFAULT_QUALITY
                                         or isinstance(t, dict) or isinstance(before, dict)):
            return True       # not comparable here: taken as meant
        if p.measure in LOWER_IS_BETTER:
            return t < before
        return t > before
    except (TypeError, ValueError, KeyError):
        return True


def said(p: Priority) -> str:
    """An item as the guide says it: "context 32K", "performance 70%", "KV fp8"."""
    name = "KV precision" if p.attribute == "kv_precision" else p.attribute
    if p.best:
        return f"best {name}"
    t = p.target
    if p.attribute == "concurrency":
        return (f"concurrency {t['sequences']} at {t.get('kv_reserve', 1.0):g}x"
                + (f", {t['loras']} LoRAs a batch" if t.get("loras", 1) > 1 else "")
                + (", throughput mode" if t.get("throughput") else ""))
    if p.attribute == "context":
        return f"context {t // 1024}K" if t % 1024 == 0 else f"context {t:,}"
    if p.attribute == "performance":
        return f"performance {t:.0%}"
    if p.attribute == "kv_precision":
        return f"KV {t}"
    if isinstance(t, dict):
        return f"quality no worse than {t.get('no_worse_than')} ({p.measure or 'bpw'})"
    return f"quality {t} {p.measure or 'bpw'}"
