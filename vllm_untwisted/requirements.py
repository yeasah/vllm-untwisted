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
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

#: Parameter families an intent may allow to be offloaded to host RAM.
OFFLOADABLE = ("experts", "vision")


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

    def to_doc(self) -> dict:
        doc = asdict(self)
        doc["offload"] = list(self.offload)
        return doc

    @classmethod
    def from_doc(cls, doc: dict) -> Requirements:
        return cls(**{**doc, "offload": tuple(doc.get("offload", ()))})

    def sizing(self) -> dict:
        """What a fit's measurement depends on: everything but preferences, which change
        which candidate is chosen and not whether one holds."""
        doc = self.to_doc()
        for preference in PREFERENCES:
            doc.pop(preference, None)
        return doc


#: Fields that choose between candidates rather than size them.
PREFERENCES = ("max_slowdown",)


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
    if not 0 < req.max_slowdown < 1:
        raise ValueError(f"the decode slowdown allowed is a share between 0 and 1, not "
                         f"{req.max_slowdown}")
    if req.max_pixels is not None and not req.vision:
        raise ValueError("an image size means nothing without vision")
    if "vision" in req.offload and not req.vision:
        raise ValueError("there is no vision tower to offload without vision")
    return Requirements.from_doc({**req.to_doc(), "quant": quant.id})
