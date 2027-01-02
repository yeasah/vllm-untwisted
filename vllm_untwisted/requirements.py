"""What an intent needs: enough to render configurations from, rather than to be one.

Step 2 of fitting (`docs/design/fitting.md`, "Fitting, decomposed"). An intent with requirements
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

**Bounds and an order of priorities, not targets** (`docs/design/intents.md`, "Bounds and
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

#: KV types, most precise first: what the renderer tries, and what may be excluded. Ordered by
#: KL from 16-bit on two models (Qwen3-4B bf16, Ornith-1.5-9B EXL3) beside task scores, which
#: saturate near the top (docs/kv-formats.md, "KL from 16-bit"): GigaKV's 5b5b closest to
#: 16-bit -- about twice the divergence another attention kernel leaves, so not a tie with it;
#: fp8, int8 and GigaKV's 4b4b level (fp8's place on a model with a large K outlier
#: aside); turboquant; nvfp4, worst where K has an outlier channel; GigaKV's 2b2b, the
#: capacity rung. Not its 3-bit or asymmetric presets: too little between rungs to be worth a
#: fit's points, and the asymmetric ones fall apart on Ornith (the user, 2026-12-31).
KV_DTYPES = ("auto", "giga_5b5b", "fp8", "int8_per_token_head", "giga_4b4b",
             "turboquant_4bit_nc", "nvfp4", "giga_2b2b")
#: Precision, which is not size or speed: higher is more precise, and equal is a tie.
PRECISION = {"auto": 5, "giga_5b5b": 4, "fp8": 3, "int8_per_token_head": 3,
             "giga_4b4b": 3, "turboquant_4bit_nc": 2, "nvfp4": 1, "giga_2b2b": 0}
#: KV types an engine has only with a plugin installed, by the package that brings them
#: (`probe`'s `pkg.<name>`): not offered where it is absent.
PLUGIN_KV = {"giga_5b5b": "gigakv", "giga_4b4b": "gigakv",
             "giga_2b2b": "gigakv"}
#: GigaKV was ManifoldKV until its author renamed it (riceharvest/gigakv, 2027-01-01): what
#: was stored under the old names is read under the new (`store.db`), and the plugin still
#: takes the old ones, so a configuration kept with one keeps starting.
LEGACY_KV = {"manifold_5b5b_fp16": "giga_5b5b", "manifold_4b4b": "giga_4b4b",
             "manifold_2b2b": "giga_2b2b"}

#: What may be ruled out, and the values each may take.
EXCLUDABLE = {"kv_cache_dtype": KV_DTYPES}

#: What a fit can be asked to maximize above the bounds, in an order of priority:
#: decode speed against fully resident, KV precision, and context beyond its floor.
PRIORITIES = ("quality", "performance", "kv_precision", "context")

#: How a quant can be chosen other than exactly: by bit rate within one quant, or by evals
#: within one family (docs/design/quality.md, "Choosing a quant by quality").
SELECT_BY = ("bits", "evals")
#: What evals can be ranked and limited by; bits ranks a selection by bit rate.
QUALITY_METRICS = ("kld", "retention", "confident_errors", "bits")
USES = ("agentic", "chat")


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
    #: LoRAs one batch may mix (`max_loras`): with modes of different adapters in use at
    #: once, more than one lets them share a batch rather than wait their turn -- at the
    #: cost of LoRA buffers for each (`adapters.buffer_elements`). Meaningless without LoRA.
    loras: int = 1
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
    #: A bound at the least acceptable, priorities doing the rest from there: 10% was a
    #: preference, not a floor (the user, 2026-12-20).
    max_slowdown: float = 0.30
    #: Values never to use, by what they are values of (`EXCLUDABLE`).
    exclude: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: What to maximize above the bounds, first first (`PRIORITIES`). The default is what
    #: fitting did before priorities: the most precise KV within the bounds.
    prefer: tuple[str, ...] = ("kv_precision",)
    #: A rule choosing the quant, rather than `quant` and `revision` exactly: None for exact.
    #: `{"by": "bits", "min_bits": 4.0}` -- the quant's revisions at that rate or more, any
    #: rate with none -- or
    #: `{"by": "evals", "family": "exl3", "use": "agentic", "limits": [...], "rank_by":
    #: "kld"}` -- every evaluated quant of a family within the limits, each limit a metric
    #: with `at_least`, `at_most` or `no_worse_than` a member's label. `rank_by` is what
    #: "quality" means in `prefer`. Resolved when fitting (`selection.py`).
    select: dict | None = None
    #: How much smaller a slot's budget may become -- a share of what its fit was measured
    #: on -- before the fit is stale rather than degraded: still run, and said to be short
    #: (`fit.assess`). 0, the default, takes any shrink as stale.
    degraded: float = 0.0
    #: The VRAM a slot must offer, GiB, for the intent to be fitted to it or run there --
    #: its budget on every card it spans, one card's for any one of several. 0 takes any.
    #: For slots known too small, or whose compromises are of no interest: not fitted, a
    #: fit made there set aside, its weights no longer kept as its evidence -- Laguna on
    #: half, where nothing fits, could be refit-stable without keeping 2.0bpw (2026-12-11).
    min_slot_gib: float = 0.0
    #: How near the slowdown allowed a decode may be and the fit hold steady, in its share:
    #: a start over by at most this is let pass where passing it over means a download or
    #: leaving the last fit's choice, and a prediction under by less than this does not move
    #: a refit off that choice (`fit.lenient`, `fit.steady`). Stated, not done quietly: 0
    #: does what the bounds say, a larger band spares downloads at the cost of a little
    #: speed (the user, 2026-12-12).
    steady_slowdown: float = 0.02  # STEADY_SLOWDOWN
    #: A catalogue speculator of the base model, by what it is -- `{"method": "mtp"}`, or
    #: `{"method": "dflash", "model": "z-lab/..."}` -- and `tokens`, a draft length other
    #: than the catalogue's. None for none. Chosen by hand, until fitting can be trusted to
    #: choose (the user, 2026-12-23).
    speculator: dict | None = None
    #: Whether the fit chooses the speculator -- none among the options -- from those the
    #: catalogue lists for the model (`docs/design/priorities.md`, "Speculation is inside
    #: performance"). Only beside no `speculator`: one chosen by hand is the one fitted.
    #: Off for every intent stored before it, whose refits try nothing new.
    choose_speculator: bool = False
    #: What to reach for, in order (`priorities.py`, `docs/design/priorities.md`): empty for
    #: what the bounds and order above say, as every intent stored before it is read.
    priorities: tuple = ()
    #: The least context a fit is kept with, set in Advanced: None for its use's.
    floor_context: int | None = None

    def ordered(self) -> tuple:
        """The intent's priorities: its own list, else the one its bounds and order say."""
        from vllm_untwisted import priorities as P
        return self.priorities or P.migrate(
            context=self.context, concurrency=self.concurrency, kv_reserve=self.kv_reserve,
            max_slowdown=self.max_slowdown, prefer=self.prefer, select=self.select,
            loras=self.loras)

    @property
    def batch_loras(self) -> int:
        """LoRAs one batch may mix (`max_loras`): what the list's concurrency item asks,
        where the intent has a list of its own -- else the bounds' figure, as stored."""
        from vllm_untwisted import priorities as P
        target = P.concurrency_target(self.priorities) if self.priorities else None
        return int(target.get("loras", 1)) if target is not None else self.loras

    def to_doc(self) -> dict:
        """As stored and as the API states it: bounds, exclusions, priorities."""
        return {
            "quant": self.quant, "revision": self.revision,
            "at_least": {"context": self.context, "sequences": self.concurrency,
                         "kv_reserve": self.kv_reserve, "loras": self.loras},
            "at_most": {"slowdown": self.max_slowdown},
            "exclude": {k: list(v) for k, v in self.exclude.items() if v},
            "prefer": list(self.prefer),
            "features": {"tools": self.tools, "reasoning": self.reasoning,
                         "vision": self.vision, "max_pixels": self.max_pixels},
            "offload": {"gib": self.offload_gib, "families": list(self.offload)},
            "select": self.select,
            "degraded": self.degraded,
            "min_slot_gib": self.min_slot_gib,
            "steady_slowdown": self.steady_slowdown,
            "speculator": self.speculator,
            # Only when on: an intent stored before it reads and sizes as it did.
            **({"choose_speculator": True} if self.choose_speculator else {}),
            # Its own list only: one its bounds say is worked out as it is read, and follows
            # them if they change (`ordered`).
            "priorities": [p.to_doc() for p in self.priorities] or None,
            "floor_context": self.floor_context,
        }

    @classmethod
    def from_doc(cls, doc: dict) -> Requirements:
        """From `to_doc`'s shape, or the flat one stored before bounds and priorities."""
        if "at_least" not in doc and "features" not in doc:
            flat = {k: v for k, v in doc.items() if k in cls.__dataclass_fields__}
            # Stored when the default ceiling was 10%: what it meant then.
            flat.setdefault("max_slowdown", STORED_SLOWDOWN)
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
            loras=least.get("loras", defaults.loras),
            max_slowdown=most.get("slowdown", STORED_SLOWDOWN),
            exclude=_exclusions(doc.get("exclude")),
            prefer=tuple(doc.get("prefer", defaults.prefer)),
            tools=features.get("tools", False), reasoning=features.get("reasoning", False),
            vision=features.get("vision", False), max_pixels=features.get("max_pixels"),
            offload_gib=offload.get("gib", 0.0), offload=tuple(offload.get("families", ())),
            select=doc.get("select"), degraded=float(doc.get("degraded") or 0.0),
            min_slot_gib=float(doc.get("min_slot_gib") or 0.0),
            steady_slowdown=float(doc["steady_slowdown"]) if doc.get("steady_slowdown")
            is not None else STEADY_SLOWDOWN,
            speculator=_speculator(doc.get("speculator")),
            choose_speculator=bool(doc.get("choose_speculator")),
            priorities=_priorities(doc.get("priorities")),
            floor_context=int(doc["floor_context"]) if doc.get("floor_context") else None)

    def allows(self, what: str, value: str) -> bool:
        return value not in self.exclude.get(what, ())

    def sizing(self) -> dict:
        """What a fit's measurement depends on: everything but preferences, which change
        which candidate is chosen and not whether one holds."""
        doc = self.to_doc()
        doc.pop("prefer")
        doc["at_most"].pop("slowdown")
        doc.pop("select")   # judged against the scores a fit kept (`fit.assess`)
        doc.pop("degraded")  # how a fit is judged, not what it measures
        doc.pop("min_slot_gib")  # where it is fitted, not what a fit measures
        doc.pop("steady_slowdown")  # how a choice is held, not what is measured
        # Not yet what a fit is judged by: until fitting reads the list, the bounds above say
        # what it measures (`docs/design/priorities.md`, "Order of work").
        doc.pop("priorities")
        doc.pop("floor_context")
        return doc


#: The band a fit holds steady within, unless the intent says (`steady_slowdown`).
#: The slowdown ceiling a stored document that names none was written under: the default
#: before it was raised to 30% -- read as it was meant, not as the default is now.
STORED_SLOWDOWN = 0.10
STEADY_SLOWDOWN = 0.02

#: The most a slot may shrink and its fit still run, degraded: past half, it is another
#: slot, and what was measured on it says little.
MAX_DEGRADED = 0.5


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
    if not 0 <= req.degraded <= MAX_DEGRADED:
        raise ValueError(f"a degraded band is a share of the budget from 0 to "
                         f"{MAX_DEGRADED:g}, not {req.degraded:g}")
    if not 0 <= req.steady_slowdown <= 0.25:
        raise ValueError(f"the band held steady is a share of decode from 0 to 0.25, not "
                         f"{req.steady_slowdown:g}")
    if req.min_slot_gib < 0:
        raise ValueError(f"a slot's minimum is GiB, 0 or more, not {req.min_slot_gib:g}")
    if req.select is not None:
        _check_select(req)
    elif pattern is not None and not re.fullmatch(pattern, req.revision):
        raise ValueError(f"{req.revision!r} is not a revision of {quant.name} "
                         f"(they match {pattern!r})")
    if req.select is None and pattern is None and req.revision != "main":
        raise ValueError(f"{quant.name} is served from its repository's main branch")
    if req.context < 1 or req.concurrency < 1:
        raise ValueError("context and concurrency are at least one")
    if not 1 <= req.loras <= req.concurrency:
        raise ValueError(f"LoRAs in one batch are between one and one per sequence "
                         f"(1 to {req.concurrency}), not {req.loras}")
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
    from vllm_untwisted import priorities as P
    P.check(req.ordered())
    if req.floor_context is not None and req.floor_context < 1:
        raise ValueError(f"a context floor is tokens, not {req.floor_context}")
    if req.choose_speculator and req.speculator is not None:
        raise ValueError("a speculator is chosen by hand or by the fit, not both")
    if req.speculator is not None:
        model = store.get_entry(model_id)
        if speculator_entry(req.speculator, (model.doc if model else {}).get("spec_models")) \
                is None:
            raise ValueError(f"the base model has no speculator {speculator_name(req.speculator)}")
        tokens = req.speculator.get("tokens")
        if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int)
                                   or not 1 <= tokens <= MAX_DRAFT_TOKENS):
            raise ValueError(f"a draft is 1 to {MAX_DRAFT_TOKENS} tokens, not {tokens!r}")
    return Requirements.from_doc({**req.to_doc(), "quant": quant.id})


#: The longest draft a speculator may be asked for.
MAX_DRAFT_TOKENS = 32


def _priorities(raw) -> tuple:
    """A list as stored -- or none, for one migrated from the bounds when it is asked for."""
    from vllm_untwisted import priorities as P
    return P.from_doc(raw) if raw else ()


def _speculator(doc) -> dict | None:
    """A speculator as stored: what it is, and a draft length if one was asked for."""
    if not doc:
        return None
    return {k: doc[k] for k in ("method", "model", "tokens") if doc.get(k) is not None}


def speculator_name(spec: dict) -> str:
    """A speculator as said: its method, and its drafter's repo or that it is the model's own."""
    return f"{spec.get('method') or 'draft'} {spec.get('model') or '(its own head)'}"


def speculator_entry(spec: dict | None, entries) -> dict | None:
    """The catalogue entry a requirement names: the same method and drafter -- a drafter
    named alone matches the entry of that drafter whatever its method."""
    if not spec:
        return None
    for entry in entries or ():
        if (entry.get("model") or None) == (spec.get("model") or None) and (
                not spec.get("method") or entry.get("method") == spec["method"]):
            return entry
    return None


def _check_select(req: Requirements) -> None:
    sel = req.select
    by = sel.get("by")
    if by not in SELECT_BY:
        raise ValueError(f"a quant is chosen by {', '.join(SELECT_BY)}, not {by!r}")
    narrowed = sel.get("quants")
    if narrowed is not None and (not isinstance(narrowed, list) or not narrowed
                                 or not all(isinstance(q, str) for q in narrowed)):
        raise ValueError("quants narrows a rule to some of the family's quants: a list of "
                         "them, by name or id")
    if by == "bits":
        floor = sel.get("min_bits", 0)
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or floor < 0:
            raise ValueError("min_bits is a bit rate, or 0 -- or left out -- for any")
        return
    if not sel.get("family"):
        raise ValueError("choosing by evals stays within one family: name it")
    if sel.get("use", "agentic") not in USES:
        raise ValueError(f"the use is {' or '.join(USES)}, not {sel.get('use')!r}")
    if sel.get("rank_by", "kld") not in QUALITY_METRICS:
        raise ValueError(f"quality is ranked by {', '.join(QUALITY_METRICS)}, not "
                         f"{sel.get('rank_by')!r}")
    for limit in sel.get("limits") or []:
        if limit.get("metric") not in QUALITY_METRICS[:3]:
            raise ValueError(f"a limit is on {', '.join(QUALITY_METRICS[:3])}, not "
                             f"{limit.get('metric')!r}")
        bounds = [k for k in ("at_least", "at_most", "no_worse_than") if k in limit]
        if len(bounds) != 1:
            raise ValueError(f"a limit on {limit['metric']} says one of at_least, at_most "
                             f"or no_worse_than")
