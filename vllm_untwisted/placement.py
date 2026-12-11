"""Where an engine can run: pure functions over the box, its slots, and what is running.

Deliberately not a scheduler (`docs/design/engines.md`, "Slots are fixed budgets"). It answers
*which slots could take this configuration, and what would have to stop first* -- the
options, ordered -- and leaves the choice of whether to stop anything to policy. Keeping
the two apart is what lets either be replaced: a runtime scheduler that places engines on
cards itself would replace this module, and nothing above it names a card.

The rule for coexisting is arithmetic on the definitions: on every GPU, the budgets of the
engines using it must fit within the card. So a two-card slot excludes everything on either
card, and two half-card engines can share one -- of one slot or two: a slot is a template of
resource use, placed as many times as its cards hold (`docs/design/engines.md`, "Slots, revisited").
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

from vllm_untwisted.engine.config import EngineConfig
from vllm_untwisted.store import Slot

#: The slot a box with none defined runs in: every GPU, all of each. Not stored, and
#: recorded on a run as no slot at all.
WHOLE_BOX = ""

#: Slack when comparing budgets, so 15.5 + 0.0 GiB against a 15.5 card is not a refusal
#: by rounding.
EPSILON_GIB = 0.05


@dataclass(frozen=True, slots=True)
class Gpu:
    index: int
    total_gib: float
    name: str = ""
    #: What names the card across restarts and re-cablings; an index does not.
    uuid: str = ""
    #: Its compute capability (`devices.Device.arch`).
    arch: str = ""


@dataclass(frozen=True, slots=True)
class Need:
    """What a configuration asks of the cards it runs on."""
    gpus: int
    #: The fraction of each card it asks for, if it says; None leaves it to the slot.
    utilization: float | None


@dataclass(frozen=True, slots=True)
class Option:
    slot: Slot
    #: Slots whose engines would have to stop first. Empty for a free slot.
    displaced: tuple[str, ...] = field(default_factory=tuple)

    @property
    def free(self) -> bool:
        return not self.displaced


def whole_box(gpus: Sequence[Gpu]) -> Slot:
    return Slot(WHOLE_BOX, "whole box", tuple(g.index for g in gpus),
                min((g.total_gib for g in gpus), default=0.0),
                "every GPU, as a store with no slots defined runs")


def need(config: EngineConfig) -> Need:
    cards = 1
    for key in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size"):
        cards *= int(config.option(key) or 1)
    util = config.option("gpu_memory_utilization")
    return Need(cards, None if util is None else float(util))


def fits(need: Need, slot: Slot, gpus: Sequence[Gpu]) -> str | None:
    """Why `slot` cannot take a configuration with `need`, or None if it can."""
    if slot.id == WHOLE_BOX:
        if gpus and need.gpus > len(gpus):
            return f"needs {need.gpus} GPUs; the box has {len(gpus)}"
        return None
    known = {g.index: g for g in gpus}
    missing = [i for i in slot.gpus if i not in known]
    if gpus and missing:
        return f"slot {slot.name!r} names GPU {missing[0]}, which this box does not have"
    if slot.any_of:
        if need.gpus != 1:
            return (f"needs {need.gpus} GPUs; slot {slot.name!r} runs an engine on any one "
                    f"of its cards")
    elif need.gpus != len(slot.gpus):
        # Exact: fewer would leave cards idle in a slot that excludes others from them,
        # more cannot run at all.
        return f"needs {need.gpus} GPU(s); slot {slot.name!r} has {len(slot.gpus)}"
    if need.utilization is not None and gpus:
        asked = need.utilization * min(known[i].total_gib for i in slot.gpus)
        if asked > slot.vram_gib + EPSILON_GIB:
            return (f"asks for {asked:.1f} GiB per card (gpu_memory_utilization "
                    f"{need.utilization}); slot {slot.name!r} allows {slot.vram_gib:.1f}")
    return None


def coexist(slots: Iterable[Slot], gpus: Sequence[Gpu]) -> bool:
    """Whether these slots can all be occupied at once."""
    slots = list(slots)
    if not gpus:
        return len(slots) <= 1  # nothing known about the cards: one engine at a time
    totals = {g.index: g.total_gib for g in gpus}
    used: dict[int, float] = {}
    for slot in slots:
        cards = slot.gpus if slot.id != WHOLE_BOX else tuple(totals)
        per_card = slot.vram_gib if slot.id != WHOLE_BOX else math.inf
        for i in cards:
            used[i] = used.get(i, 0.0) + per_card
    return all(used[i] <= totals.get(i, 0.0) + EPSILON_GIB for i in used)


def options(need: Need, slots: Sequence[Slot], occupied: Sequence[Slot],
            gpus: Sequence[Gpu]) -> list[Option]:
    """Every slot that could take this configuration, with what would have to stop.

    Free slots first, then those displacing fewest; within each, the smallest slot --
    fewest cards, then least VRAM -- so a small model does not take a large slot.
    """
    found = []
    for slot in (inst for s in slots for inst in instances(s)):
        if fits(need, slot, gpus) is not None:
            continue
        keep: list[Slot] = []
        displaced: list[str] = []
        for other in occupied:
            # Another engine in the same slot is an instance like any other: it stays if
            # the cards hold both. By position, not by value -- two engines of one slot
            # are equal slots, and only one of them may have to stop.
            if coexist([*keep, other, slot], gpus):
                keep.append(other)
            else:
                displaced.append(other.id)
        displaced = tuple(displaced)
        found.append(Option(slot, displaced))
    # Of one slot's cards, the least occupied first: engines spread over like cards rather
    # than queueing on the first.
    def load(o: Option) -> float:
        return sum(s.vram_gib for s in occupied if set(s.gpus) & set(o.slot.gpus))
    return sorted(found, key=lambda o: (len(o.displaced), len(o.slot.gpus), o.slot.vram_gib,
                                        load(o)))


def instances(slot: Slot) -> list[Slot]:
    """Where an engine of `slot` can be placed: the slot itself -- or, for one whose engines
    take any one of its cards, the slot on each card. Each keeps the slot's id, so what was
    fitted to the slot holds on every card of it, and an engine running there counts as
    the slot's."""
    if not slot.any_of or len(slot.gpus) <= 1:
        return [slot]
    return [replace(slot, gpus=(i,)) for i in slot.gpus]


def reasons(need: Need, slots: Sequence[Slot], gpus: Sequence[Gpu]) -> list[str]:
    """Why no slot fits, one line per slot."""
    return [r for s in slots if (r := fits(need, s, gpus)) is not None]


def utilization_for(slot: Slot, gpus: Sequence[Gpu],
                    slots: Sequence[Slot] = (), overhead_gib: float = 0.0) -> float | None:
    """The `gpu_memory_utilization` that confines an engine to its slot's budget, for a
    configuration that does not set its own -- or None, to leave vLLM's default.

    Only a slot that **shares a card** with another needs one. Since vLLM 0.34's extensible
    KV cache, the official advice is to leave the default (1.0) and set it only to partition
    VRAM for something else; a slot whose cards no other slot uses is not partitioning
    anything, and is read as having them whole -- from the definitions, so nobody has to
    know their card's size to the hundredth of a GiB. Shared, it is the budget over the
    card's *total*, as vLLM reads it, rounded down, never up: a second engine on a card sees
    the first as missing free memory."""
    if slot.id == WHOLE_BOX or not gpus:
        return None
    totals = {g.index: g.total_gib for g in gpus}
    card = min(totals[i] for i in slot.gpus if i in totals)
    if slot.share is not None:
        # A share of a card's space: the whole card is vLLM's default, anything less a
        # fraction of its total -- less what an engine's own start costs that its budget
        # does not (`overhead_gib`), so that every engine of a shared card, the first as
        # much as the last, is the same size, and what a fit measured holds for each.
        if slot.vram_gib >= card - EPSILON_GIB:
            return None
        return math.floor(min((slot.vram_gib - overhead_gib) / card, 0.99) * 1000) / 1000
    if not any(other.id != slot.id and set(other.gpus) & set(slot.gpus) for other in slots):
        return None
    return math.floor(min(slot.vram_gib / card, 0.99) * 1000) / 1000


def detect() -> list[Gpu]:
    """The box's GPUs, by NVML (`devices.detect`); none if there is no driver."""
    from vllm_untwisted import devices
    return [Gpu(d.index, d.total_gib, d.name, d.uuid, d.arch) for d in devices.detect()]
