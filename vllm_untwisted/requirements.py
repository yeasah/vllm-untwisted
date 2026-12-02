"""What an intent needs: enough to render configurations from, rather than to be one.

Step 2 of fitting (`docs/design.md`, "Fitting, decomposed"). An intent with requirements
can be rendered and fitted to each slot budget; its hand-linked configuration, if it has
one, stays an explicit override. Validation here is what can be checked against the
catalogue -- that the quant is one of the base model's, that the revision is one its pattern
allows. What the checkpoint can actually do (vision, context, splitting) is the facts' to
say, when it renders.

**Three numbers, not two, say how much it serves.** Context is the longest session;
concurrency is how many sequences run at once; KV reserve is how much cache they need in
total, as a multiple of the context. One or two long sessions beside several much shorter
ones is an ordinary use, and context times concurrency would size it for something it never
does -- the plugin's expert cache asks this same question as `EXL3_KV_RESERVE`. The reserve is
at least one context and at most one per sequence.

**Bounds and an order of priorities, not targets** (`docs/design.md`, "Bounds and
priorities"). Context, sequences and reserve are floors; the decode slowdown is a ceiling;
exclusions rule values out; `prefer` orders what the fit maximizes above the bounds. The
document says so -- `at_least`, `at_most`, `exclude`, `prefer` -- while the fields keep the
names the renderer reads. A document in the earlier flat shape reads as the same bounds.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

#: Parameter families an intent may allow to be offloaded to host RAM.
OFFLOADABLE = ("experts", "vision")

#: KV cache dtypes, most precise first: what the renderer tries, and what may be excluded.
KV_DTYPES = ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")

#: What may be ruled out, and the values each may take.
EXCLUDABLE = {"kv_cache_dtype": KV_DTYPES}

#: What a fit can be asked to maximize above the bounds, in an order of priority:
#: decode speed against fully resident, KV precision, and context beyond its floor.
PRIORITIES = ("performance", "kv_precision", "context")


@dataclass(frozen=True, slots=True)
class Requirements:
    #: A catalogue quant of the intent's base model, by id.
    quant: str
    #: The repository revision to serve: a branch the quant's pattern allows, or "main".
    revision: str = "main"
    #: The longest session, in tokens.
    context: int = 32768
    #: Sequences at once.
    concurrency: int = 1
    #: KV cache needed in total, as a multiple of `context`.
    kv_reserve: float = 1.0
    tools: bool = False
    reasoning: bool = False
    vision: bool = False
    #: The largest image, in pixels, when vision is wanted: a trade of image size against
    #: VRAM (`mm_processor_kwargs` `max_pixels`). None leaves the model's own limit.
    max_pixels: int | None = None
    #: Host RAM that offloaded weights may take, in GiB; 0 for none.
    offload_gib: float = 0.0
    #: Which families may go there.
    offload: tuple[str, ...] = field(default_factory=tuple)
    #: With experts offloaded: how much slower than fully resident decode may be, as a
    #: share of a token's time (`decode_cost.py`) -- what KV precision is traded against.
    max_slowdown: float = 0.10
    #: Values never to use, by what they are values of (`EXCLUDABLE`).
    exclude: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: What to maximize above the bounds, first first (`PRIORITIES`). The default is what
    #: fitting did before priorities: the most precise KV within the bounds.
    prefer: tuple[str, ...] = ("kv_precision",)

    def to_doc(self) -> dict:
        """As stored and as the API states it: bounds, exclusions, priorities."""
        return {
            "quant": self.quant, "revision": self.revision,
            "at_least": {"context": self.context, "sequences": self.concurrency,
                         "kv_reserve": self.kv_reserve},
            "at_most": {"slowdown": self.max_slowdown},
            "exclude": {k: list(v) for k, v in self.exclude.items() if v},
            "prefer": list(self.prefer),
            "features": {"tools": self.tools, "reasoning": self.reasoning,
                         "vision": self.vision, "max_pixels": self.max_pixels},
            "offload": {"gib": self.offload_gib, "families": list(self.offload)},
        }

    @classmethod
    def from_doc(cls, doc: dict) -> Requirements:
        """From `to_doc`'s shape, or the flat one stored before bounds and priorities."""
        if "at_least" not in doc and "features" not in doc:
            flat = {k: v for k, v in doc.items() if k in cls.__dataclass_fields__}
            return cls(**{**flat, "offload": tuple(flat.get("offload", ())),
                          "exclude": _exclusions(flat.get("exclude")),
                          "prefer": tuple(flat.get("prefer", ("kv_precision",)))})
        least, most = doc.get("at_least") or {}, doc.get("at_most") or {}
        features, offload = doc.get("features") or {}, doc.get("offload") or {}
        defaults = cls(quant=doc["quant"])
        return cls(
            quant=doc["quant"], revision=doc.get("revision", "main"),
            context=least.get("context", defaults.context),
            concurrency=least.get("sequences", defaults.concurrency),
            kv_reserve=least.get("kv_reserve", defaults.kv_reserve),
            max_slowdown=most.get("slowdown", defaults.max_slowdown),
            exclude=_exclusions(doc.get("exclude")),
            prefer=tuple(doc.get("prefer", defaults.prefer)),
            tools=features.get("tools", False), reasoning=features.get("reasoning", False),
            vision=features.get("vision", False), max_pixels=features.get("max_pixels"),
            offload_gib=offload.get("gib", 0.0), offload=tuple(offload.get("families", ())))

    def allows(self, what: str, value: str) -> bool:
        return value not in self.exclude.get(what, ())

    def sizing(self) -> dict:
        """What a fit's measurement depends on: everything but preferences, which change
        which candidate is chosen and not whether one holds."""
        doc = self.to_doc()
        doc.pop("prefer")
        doc["at_most"].pop("slowdown")
        return doc


def _exclusions(raw) -> dict[str, tuple[str, ...]]:
    return {k: tuple(v) for k, v in (raw or {}).items() if v}


def check(req: Requirements, store, model_id: str | None) -> Requirements:
    """Validate against the catalogue and return the requirements with the quant as an id.
    Raises ValueError (or KeyError for something that does not exist) with what is wrong."""
    if model_id is None:
        raise ValueError("requirements need a base model to choose a quant from")
    quant = store.get_entry(req.quant) or store.find_entry("quant", req.quant, model_id)
    if quant is None or quant.kind != "quant" or quant.parent != model_id:
        raise KeyError(f"the base model has no quant {req.quant!r}")
    pattern = quant.doc.get("revisions")
    if pattern is not None and not re.fullmatch(pattern, req.revision):
        raise ValueError(f"{req.revision!r} is not a revision of {quant.name} "
                         f"(they match {pattern!r})")
    if pattern is None and req.revision != "main":
        raise ValueError(f"{quant.name} is served from its repository's main branch")
    if req.context < 1 or req.concurrency < 1:
        raise ValueError("context and concurrency are at least one")
    if not 1.0 <= req.kv_reserve <= req.concurrency:
        raise ValueError(f"the KV reserve is between one context and one per sequence "
                         f"(1 to {req.concurrency}), not {req.kv_reserve}")
    unknown = [o for o in req.offload if o not in OFFLOADABLE]
    if unknown:
        raise ValueError(f"cannot offload {', '.join(unknown)}; "
                         f"what can is {', '.join(OFFLOADABLE)}")
    if req.offload and req.offload_gib <= 0:
        raise ValueError("offloading needs host RAM to offload to (offload_gib)")
    for what, values in req.exclude.items():
        if what not in EXCLUDABLE:
            raise ValueError(f"cannot exclude {what}; what can be is "
                             f"{', '.join(EXCLUDABLE)}")
        unknown = [v for v in values if v not in EXCLUDABLE[what]]
        if unknown:
            raise ValueError(f"{what} has no value {unknown[0]!r}; it takes "
                             f"{', '.join(EXCLUDABLE[what])}")
        if set(values) >= set(EXCLUDABLE[what]):
            raise ValueError(f"every {what} is excluded: nothing could be rendered")
    unknown = [p for p in req.prefer if p not in PRIORITIES]
    if unknown:
        raise ValueError(f"cannot prefer {unknown[0]!r}; what can be is "
                         f"{', '.join(PRIORITIES)}")
    if len(set(req.prefer)) != len(req.prefer):
        raise ValueError("each priority at most once")
    if not 0 < req.max_slowdown < 1:
        raise ValueError(f"the decode slowdown allowed is a share between 0 and 1, not "
                         f"{req.max_slowdown}")
    if req.max_pixels is not None and not req.vision:
        raise ValueError("an image size means nothing without vision")
    if "vision" in req.offload and not req.vision:
        raise ValueError("there is no vision tower to offload without vision")
    return Requirements.from_doc({**req.to_doc(), "quant": quant.id})
