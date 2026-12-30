"""Start stored configurations, keep what each start reported, and know what is running.

The join the project exists for. The supervisor knows how to run an engine and nothing
about where configurations come from; the store knows about configurations and nothing
about running them. Keeping them apart matters because the supervisor is the process
boundary and should not acquire a database.

What this adds is the recording, and since 2026-12-01 the engines: one supervisor per
engine, each in a slot (`docs/design/engines.md`, "Engines swap"). An engine's id is its run's,
minted before it is spawned, so the engine and the record of it are one thing from the
first moment. Where an engine may run is `placement`'s question; whether to stop one
engine for another is policy, and belongs to whoever asks (the router, a person).

An engine start costs a whole process launch and cannot be amortized, so anything it
measured is worth keeping -- and a measurement is only worth keeping if it says what it
was taken on, which is why every run carries a fingerprint.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import httpx
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from vllm_untwisted import adapters, efforts, ngram_share, pins, placement, probe, templates, uses
from vllm_untwisted import fingerprint as fp
from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor, orphans
from vllm_untwisted.engine.session import Recorded
from vllm_untwisted.engine.state import EngineRecord, FailureKind
from vllm_untwisted.placement import Gpu
from vllm_untwisted.store import ConfigEntry, Intent, Slot, Store
from vllm_untwisted.store import ids

log = logging.getLogger(__name__)

#: What tells huggingface_hub -- and vLLM through it -- to read only the cache.
OFFLINE_VAR = "HF_HUB_OFFLINE"


def needs(config: EngineConfig) -> list[tuple[str, str, bool]]:
    """What an engine would read from the hub that the cache does not hold: (repo, revision,
    whether it is weights) -- the model's weights at its revision, and a tokenizer or draft
    model named apart. Adapters are given as local paths and templates read by the manager,
    so neither is here. A model given as a local path needs nothing."""
    out = []
    model = config.option("model")
    if isinstance(model, str) and model and not Path(model).is_dir():
        revision = str(config.option("revision") or "main")
        table = config.env.get(ngram_share.ENV)
        if not adapters.weights_cached(model, revision):
            out.append((model, revision, True))
        elif table and ((snap := adapters.snapshot(model, table)) is None
                        or not (snap / ngram_share.NGRAM_FILE).is_file()):
            # Its n-gram tables another revision's, not here (`ngram_share`).
            out.append((model, revision, True))
    tokenizer = config.option("tokenizer")
    if isinstance(tokenizer, str) and tokenizer != model and not Path(tokenizer).is_dir():
        revision = str(config.option("tokenizer_revision") or "main")
        if adapters.snapshot(tokenizer, revision) is None:
            out.append((tokenizer, revision, False))
    spec = config.option("speculative_config")
    draft = spec.get("model") if isinstance(spec, dict) else None
    if isinstance(draft, str) and draft != model and not Path(draft).is_dir():
        revision = str(spec.get("revision") or "main")
        if not adapters.weights_cached(draft, revision):
            out.append((draft, revision, True))
    return out


#: How long an intent stopped by hand is held from starting on demand: long enough for a
#: client's retries of the request it was serving to give up.
HOLD_AFTER_STOP_S = 120.0

#: A start that never became healthy.
FAILED = "failed"
#: Became healthy.
READY = "ready"
#: Became healthy and then the engine went away on its own.
DIED = "died"
#: Became healthy and was stopped deliberately.
STOPPED = "stopped"

#: States in which an engine holds its slot.
LIVE = (EngineState.STARTING, EngineState.READY, EngineState.STOPPING)


#: Kept back from a card whose space nobody has set, past what others hold on it: a share
#: of it, and no less than this much.
ASSUMED_MARGIN_SHARE = 0.05
ASSUMED_MARGIN_GIB = 0.5


def assumed_capacity(total_gib: float, held_gib: float) -> tuple[float, float]:
    """(GiB for engines, the margin kept) of a card nobody has said how much of to use:
    what others hold on it now -- a desktop, under WSL -- and a margin, off its total."""
    margin = round(max(ASSUMED_MARGIN_SHARE * total_gib, ASSUMED_MARGIN_GIB), 2)
    return max(round(total_gib - max(held_gib, 0.0) - margin, 1), 0.5), margin


class Unfitted(Exception):
    """An intent has nothing it can run: no configuration of its own, and no fit that still
    holds. Not retryable -- someone has to fit it first, and the message says so."""


@dataclass(frozen=True, slots=True)
class Runnable:
    """A configuration an intent can run, and where: a fitted slot, or -- for one linked by
    hand -- any slot that takes it."""
    entry: ConfigEntry
    #: The slot it was fitted to; None for anywhere it fits.
    slot_id: str | None


#: What starting an engine costs a card beyond its budget, before any start there has been
#: measured: its CUDA context and the driver's reservation (0.41 GiB on an idle 5060 Ti).
ENGINE_OVERHEAD_GIB = 0.6
#: How far below its share an engine on a shared card may be made to start, to fit what is
#: free now: the larger of a part of its budget and a fixed amount. Past it, there is not a
#: slot's worth there -- something else holds it -- and the start is refused instead.
SHRINK_SHARE = 0.10
SHRINK_GIB = 1.0


#: How long after an engine leaves a card its memory is taken as still ours in transit.
SETTLE_SECONDS = 10.0
#: How long a stop waits for its engine's processes to hold nothing on its cards, and how
#: often it asks (`Manager._released`).
RELEASE_WAIT_S = 30.0
RELEASE_POLL_S = 0.25
#: vLLM's profiling finding a card's free memory grew under it -- something let go -- and
#: how long a start waits before it is tried once more.
PROFILING_MOVED = "Error in memory profiling"
PROFILE_RETRY_S = 2.0


class NoRoom(Exception):
    """No slot can take this configuration without stopping something, or at all."""

    def __init__(self, message: str, options: Sequence[placement.Option] = ()) -> None:
        super().__init__(message)
        #: What would fit if something stopped -- for a caller whose policy allows that.
        self.options = list(options)


@dataclass(eq=False)
class Engine:
    """One running (or starting) engine: what it runs, where, and how busy it is."""
    id: str
    entry: ConfigEntry
    slot: Slot
    supervisor: Supervisor
    intent: Intent | None = None
    session: Recorded | None = None
    #: Requests the router is relaying to it right now.
    in_flight: int = 0
    #: Monotonic time of the last request to finish, or of becoming ready.
    last_active: float = field(default_factory=time.monotonic)
    #: Why the launch failed before anything was spawned, if it did.
    error: str | None = None
    #: The context length in force, as the engine itself reports it -- `auto` resolved.
    max_model_len: int | None = None
    #: The share of its cards it starts with, judged as it was placed (`_headroom`), and
    #: what they had free then, by UUID -- None and empty where the slot sets neither.
    utilization: float | None = None
    free_before: dict[str, float] = field(default_factory=dict)
    #: Under WSL, the plugin's last word on whether Windows is paging this engine's VRAM
    #: to host RAM -- the line itself -- or None if it has said nothing. Slow, not failing.
    paging: str | None = None
    #: The text of each template its modes enforce, by catalogue entry: read at its pinned
    #: revision when the engine started, and fixed for the engine's life.
    templates: dict[str, str] = field(default_factory=dict)
    #: The reasoning efforts its rendering distinguishes, by template ('' for its own, else
    #: a mode's catalogue entry): measured once for what it runs (`efforts.py`), None until.
    efforts: dict | None = None
    #: What it was started with: the configuration as sized for its slot, with the
    #: intent's adapters and templates. Set once launched.
    launched: EngineConfig | None = None
    #: Started by a fit to be measured, not to serve: it holds its slot like any engine,
    #: but no request is routed to it, and nothing stops it to make room or for idling.
    trial: bool = False
    #: The default model, kept hot (`keep_default`) and not yet asked for -- or idle long
    #: enough since: anything that needs its slot takes it at once, as if it were not
    #: running. Its first request ends that.
    standby: bool = False
    #: Stopped by someone, not by idling or a switch: a request it was serving is told so,
    #: and not retried into starting it again (`Manager.hold`).
    stopped_by_hand: bool = False
    #: What it is waiting to have downloaded before it starts, if anything: repo@revision.
    downloading: str | None = None
    #: Its fit is degraded by a shrunk slot, without an expert cache to give up: started
    #: with `max_model_len: auto`, for vLLM to find the context that fits (`fit.assess`).
    auto_context: bool = False
    #: Monotonic time of the last line it wrote -- or of its reservation: a start that has
    #: said nothing for long is waiting on something (`STARTING_QUIET_S`).
    last_output: float = field(default_factory=time.monotonic)

    @property
    def state(self) -> EngineState:
        if self.error is not None:
            return EngineState.FAILED
        # Reserved and not yet launched is starting: it holds its slot from the moment it
        # is registered, which is what makes the reservation a reservation.
        if self.supervisor.record is None:
            return EngineState.STARTING
        return self.supervisor.state

    @property
    def record(self) -> EngineRecord | None:
        return self.supervisor.record

    def idle_for(self) -> float:
        """Seconds with nothing in flight; 0 while anything is."""
        return 0.0 if self.in_flight else time.monotonic() - self.last_active


@dataclass(frozen=True, slots=True)
class Started:
    entry: ConfigEntry
    record: EngineRecord
    run_id: str
    engine: Engine

    @property
    def ok(self) -> bool:
        return self.record.state is EngineState.READY


class Manager:
    def __init__(
        self,
        store: Store,
        supervisor: Callable[[], Supervisor] | None = None,
        fingerprint: dict[str, str] | None = None,
        owner: str | None = None,
        reap_orphans: bool = True,
        gpus: Sequence[Gpu] | None = None,
    ) -> None:
        self.store = store
        #: Makes the supervisor for each engine. One per engine: a supervisor is the
        #: process boundary for exactly one.
        self.make_supervisor = supervisor or Supervisor
        #: A fixed fingerprint, used verbatim in place of collecting one.
        self._fixed_fingerprint = fingerprint
        #: Whether the engines' budget is a hard cap on all they hold, their CUDA context
        #: included (`probe.HARD_BUDGET`): then a share is not shrunk by what a start costs
        #: outside it, for nothing is outside it. Learned from the software at startup and
        #: at every start; False until known, which keeps the older, cautious arithmetic.
        self.hard_budget = bool((fingerprint or {}).get("capability.hard_budget") == "yes")
        #: The engines' software as last read (`learn_software`): what the box can do.
        self.software: dict[str, str] = dict(fingerprint or {})
        #: The box half, collected once: it does not change between starts, and shelling
        #: out to nvidia-smi on every launch would be noise. The software half is probed
        #: per start (see `start`).
        self.box = fp.box() if fingerprint is None else {}
        self.gpus: list[Gpu] = placement.detect() if gpus is None else list(gpus)
        # Every card seen is remembered by UUID, with where it is today: a slot names
        # cards that way, and one not present now is still one it can name.
        known = set(store.devices())
        for g in self.gpus:
            if g.uuid:
                store.saw_device(g.uuid, g.name, round(g.total_gib, 2), g.index)
        new = [g for g in self.gpus if g.uuid and g.uuid not in known]
        if new and gpus is None:
            # Nothing of ours runs yet: what a card holds now is someone else's.
            with contextlib.suppress(Exception):
                from vllm_untwisted import devices
                held = {d.uuid: d.used_gib for d in devices.sample()}
                self.assume_capacities(new, held)

        # Engines carry the store they belong to, so an engine left behind by a manager
        # that died can be recognised later without a record of it surviving anywhere.
        self.owner = owner or str(store.path)

        # Reclaim before anything else. A previous manager that was killed rather than
        # stopped left its engines running and holding the GPUs, and the next start would
        # otherwise fail in a way that reads as a memory regression.
        self.reclaimed_orphans = [] if not reap_orphans else [
            *orphans.reap(self.owner),
            *orphans.reap_recorded(store.sessions(), forget=store.forget_session)]

        # A slot defined by index from before slots named cards: named by the card that
        # index is now, as a share of it -- once, while the indices still mean what they did.
        for s in store.slots():
            by_index = {g.index: g for g in self.gpus if g.uuid}
            if not s.devices and s.gpus and all(i in by_index for i in s.gpus):
                card = min(by_index[i].total_gib for i in s.gpus)
                store.update_slot(s.id, devices=[by_index[i].uuid for i in s.gpus],
                                  share=round(min(s.vram_gib / card, 1.0), 4))
        #: What each card has free now, by UUID -- to check, as an engine is placed, that a
        #: share of a card something else uses is really there. None where it cannot be asked.
        self.free_now: Callable[[], dict[str, float]] | None = None
        #: And the GiB each process holds on each card, by UUID then PID -- to wait, as an
        #: engine stops, until its processes hold nothing there (`_released`). None where
        #: the driver cannot be asked, or does not list processes (WSL).
        self.processes_on: Callable[[], dict[str, dict[int, float]]] | None = None
        #: One engine starting or stopping at a time on each card, by index, and which:
        #: vLLM's profiling measures a card's free memory, and an engine of ours loading or
        #: letting go beside it moves that (`_holding`).
        self._card_locks: dict[int, asyncio.Lock] = {}
        self._card_holder: dict[int, str] = {}

        self.engines: dict[str, Engine] = {}
        #: When an engine last left each card, by UUID: its memory is still being given
        #: back for a moment after (`settling`).
        self._left: dict[str, float] = {}
        #: Called with (engine id, line) for every line any engine writes. Synchronous:
        #: it runs in a supervisor's log pump, which must not wait on a slow reader.
        self.log_sinks: list[Callable[[str, str], None]] = []
        #: Intents stopped by hand, held from starting on demand until then (`hold`).
        self.held: dict[str, float] = {}
        #: Effort probes running, by key, so one configuration is probed once at a time --
        #: and the tasks themselves, which nothing else holds.
        self._probing: dict[str, asyncio.Task] = {}

    # -- where --------------------------------------------------------------------

    def slots(self) -> list[Slot]:
        """The slots engines can run in now: the store's that the cards present resolve,
        or the whole box when it has none."""
        stored = self.store.slots()
        if not stored:
            # Each card's space for the appliance, where set, as a slot's share is of --
            # else what vLLM sees of it. Never NVML's whole card: there is never that much
            # free, and the whole box could not be used (the user, in a container, 2026-12-12).
            known = self.store.devices()
            cards = self.as_vllm_sees()
            box = placement.whole_box(cards)
            space = min(((known.get(g.uuid, {}).get("capacity_gib") if g.uuid else None)
                         or g.total_gib for g in cards), default=0.0)
            return [replace(box, vram_gib=space)]
        return [s for s in map(self.resolve, stored) if s.unusable is None]

    def all_slots(self) -> list[Slot]:
        """Every slot defined, resolved where the cards allow, with why not where not."""
        return [self.resolve(s) for s in self.store.slots()]

    def resolve(self, slot: Slot) -> Slot:
        """A slot as the cards present make it: a share of named cards becomes today's
        indices and a budget -- the share of the least space among them -- or says which
        card is missing. One defined by index is already that."""
        if not slot.devices:
            return slot
        by_uuid = {g.uuid: g for g in self.gpus if g.uuid}
        missing = [u for u in slot.devices if u not in by_uuid]
        # Any one of its cards will do: those here, while one is.
        present = [u for u in slot.devices if u in by_uuid]
        if missing and not (slot.any_of and present):
            known = self.store.devices()
            names = [f"{known.get(u, {}).get('name', 'a GPU')} ({u[:12]}…)" for u in missing]
            return replace(slot, unusable=f"{', '.join(names)} not present")
        known = self.store.devices()
        space = min((known.get(u, {}).get("capacity_gib") or by_uuid[u].total_gib)
                    for u in present)
        return replace(slot, gpus=tuple(by_uuid[u].index for u in present),
                       vram_gib=round(slot.share * space, 2))

    def hold(self, intent_id: str) -> None:
        """Keep an intent from starting on demand for `HOLD_AFTER_STOP_S`: it was stopped by
        hand, and a client retrying the request it was serving would start it straight
        back up. A start by hand lifts it (`release`)."""
        self.held[intent_id] = time.monotonic() + HOLD_AFTER_STOP_S

    def release(self, intent_id: str) -> None:
        self.held.pop(intent_id, None)

    def held_for(self, intent: Intent) -> float:
        """Seconds an intent is still held from starting on demand; 0 if it is not."""
        return max(self.held.get(intent.id, 0.0) - time.monotonic(), 0.0)

    def overhead_gib(self, slot: Slot) -> float:
        """What starting an engine costs a card beyond its budget -- its CUDA context, the
        driver's reservation -- as measured on these cards (`_learn_overhead`), or a
        cautious guess before any has been."""
        found = [o["gib"] for g in self.gpus if g.index in slot.gpus and g.uuid
                 and (o := self.store.observation(f"overhead:{g.uuid}"))]
        return max(found) if found else ENGINE_OVERHEAD_GIB

    def live(self) -> list[Engine]:
        return [e for e in self.engines.values() if e.state in LIVE]

    def options(self, config: EngineConfig) -> list[placement.Option]:
        return placement.options(placement.need(config), self.slots(),
                                 [e.slot for e in self.live()], self.gpus)

    def runnables(self, intent: Intent) -> list[Runnable]:
        """What an intent can run, and where (`docs/design/fitting.md`, "Fitting, decomposed", step
        5). A configuration linked by hand overrides its fits and runs wherever it fits;
        otherwise each slot with a fit that still holds runs what was found there. A link
        to one of the intent's own fits is not an override -- it is what fitting did before
        intents ran their fits."""
        from vllm_untwisted import fit

        fits = self.store.fits(intent.id)
        own = {f.config_id for f in fits if f.config_id}
        if intent.configuration_id is not None and intent.configuration_id not in own:
            entry = self.store.get(intent.configuration_id)
            return [Runnable(entry, None)] if entry is not None else []
        slots = {s.id: s for s in self.slots()}
        rank = self.lora_rank(intent)
        out = []
        for f in fits:
            slot = slots.get(f.slot_id)
            if f.config_id is None or slot is None or fit.stale(
                    f, intent, slot, lora_rank=rank, budget_capped=self.hard_budget) \
                    or fit.too_small(intent.requirements, slot) is not None:
                continue
            entry = self.store.get(f.config_id)
            if entry is not None:
                out.append(Runnable(entry, f.slot_id))
        return out

    def intent_options(self, intent: Intent) -> list[tuple[placement.Option, ConfigEntry]]:
        """Every slot an intent could run in, with what would have to stop -- ordered as
        `placement.options` orders them. Raises `Unfitted` if it can run nothing at all."""
        runnable = self.runnables(intent)
        if not runnable:
            raise Unfitted(self._unfitted(intent))
        occupied = [e.slot for e in self.live()]
        found = []
        for r in runnable:
            slots = self.slots() if r.slot_id is None else \
                [s for s in self.slots() if s.id == r.slot_id]
            for option in placement.options(placement.need(r.entry.config), slots,
                                            occupied, self.gpus):
                found.append((option, r.entry))
        # Fewest engines stopped first, whatever the setting; then the most capable fit --
        # or, set to "smallest", the least resources -- then the smallest slot.
        rank = (self._capability(intent, runnable)
                if self.store.settings()["placement"] == "best" else {})
        return sorted(found, key=lambda p: (len(p[0].displaced),
                                            rank.get(p[0].slot.id, len(rank)),
                                            len(p[0].slot.gpus), p[0].slot.vram_gib))

    def _capability(self, intent: Intent, runnable: list[Runnable]) -> dict[str, int]:
        """An intent's fitted slots, best first by what each fit provides: its own
        priorities, then the longest context, then the fastest decode -- what "the most
        capable" means once its priorities are met. Slot id to its place."""
        from vllm_untwisted import choose
        req = intent.requirements
        points, slot_of = [], {}
        for r in runnable:
            f = self.store.get_fit(intent.id, r.slot_id) if r.slot_id else None
            kept = (f.doc.get("kept") or {}) if f else {}
            if not kept.get("context"):
                continue
            quant = kept.get("quant") or {}
            decode = ((f.doc.get("measured") or {}).get("decode") or {})
            # Keyed by slot -- in the quant's place, which a point's key is made of -- so two
            # slots whose fits provide the same are two points; their quality is the quant's.
            p = choose.Point(kept.get("kv_cache_dtype") or "auto", int(kept["context"]), True,
                             token_ms=decode.get("warm_ms"), slowdown=kept.get("slowdown"),
                             quant=r.slot_id, quality=quant.get("quality"),
                             quality_band=quant.get("band") or 0.0,
                             quality_higher=quant.get("higher_is_better", True))
            points.append(p)
            slot_of[p.key] = r.slot_id
        prefer = [*(req.prefer if req else ()),
                  *(d for d in ("context", "performance") if not req or d not in req.prefer)]
        return {slot_of[p.key]: i for i, p in enumerate(choose.ranked(points, prefer))}

    def reserve_intent(self, intent: Intent, *, slot: str | None = None) -> Engine:
        """Claim a free slot for an intent, with the configuration that runs there. Never
        displaces anything; `NoRoom` carries what would fit if something stopped."""
        opts = self.intent_options(intent)
        if slot is not None:
            chosen = self.store.get_slot(slot)
            if chosen is None:
                raise KeyError(f"no slot {slot!r}")
            # As the cards present make it: its indices and budget, or why it cannot run.
            chosen = self.resolve(chosen)
            if chosen.unusable:
                raise NoRoom(f"slot {chosen.name!r} cannot be used now: {chosen.unusable}")
            opts = [p for p in opts if p[0].slot.id == chosen.id]
            if not opts:
                raise NoRoom(f"{intent.name!r} has no fit for slot {chosen.name!r}")
        free = [p for p in opts if p[0].free]
        if not free:
            if not opts:
                raise NoRoom(f"{intent.name!r} fits no slot this box has")
            busy = sorted({self._name_in(s) for o, _ in opts for s in o.displaced})
            raise NoRoom(f"every slot {intent.name!r} can run in is in use (by "
                         f"{', '.join(busy)})", [o for o, _ in opts])
        option, entry = free[0]
        return self.reserve(entry.id, slot=option.slot.id or None, intent=intent)

    def _unfitted(self, intent: Intent) -> str:
        from vllm_untwisted import fit

        fits = [f for f in self.store.fits(intent.id) if f.config_id]
        slots = {s.id: s for s in self.slots()}
        rank = self.lora_rank(intent)
        why = sorted({r for f in fits
                      for r in (fit.stale(f, intent, slots.get(f.slot_id), lora_rank=rank,
                                          budget_capped=self.hard_budget)
                                if f.slot_id in slots else ["its slot is gone"])})
        if why:
            return (f"{intent.handle!r} has fits, but none holds now ({'; '.join(why)}): "
                    f"refit it (untwisted fit {intent.name!r})")
        tried = [(f.doc.get("slot") or {}).get("name", f.slot_id)
                 for f in self.store.fits(intent.id) if f.config_id is None]
        if tried:
            return (f"nothing {intent.handle!r} needs fits {', '.join(tried)}, as fitted: "
                    f"it needs less, or a larger slot")
        return (f"{intent.handle!r} has no configuration to run yet: fit it first "
                f"(untwisted fit {intent.name!r})")

    def lora_rank(self, intent: Intent):
        """The `max_lora_rank` bucket the intent's modes need now: None for no LoRA, or
        `fit.UNKNOWN` while an adapter is not in the cache to read -- a start finds out."""
        from vllm_untwisted import fit

        loras = self._loras(intent)
        if not loras:
            return None
        ranks = [adapters.cached_rank(l.doc) for l in loras]
        if any(r is None for r in ranks):
            return fit.UNKNOWN
        return adapters.slot_rank(ranks)

    def _loras(self, intent: Intent) -> list:
        loras = []
        for link in intent.modes:
            mode = self.store.get_entry(link.mode_id)
            lora_id = mode.doc.get("lora") if mode is not None else None
            if lora_id and lora_id not in [l.id for l in loras]:
                entry = self.store.get_entry(lora_id)
                loras.append(replace(entry, doc=pins.lora(self.store, entry.doc)))
        return loras

    def _outgrown(self, engine: Engine, config: EngineConfig) -> None:
        """Refuse to start a fitted configuration whose intent's modes now need more LoRA
        than it was fitted with -- found out here when an adapter was not in the cache to
        judge by beforehand. It would run unmeasured."""
        from vllm_untwisted import fit

        found = next((f for f in self.store.fits(engine.intent.id)
                      if f.config_id == engine.entry.id), None)
        if found is None:
            return
        needed = int(config.option("max_lora_rank")) if config.option("enable_lora") else None
        why = fit.lora_outgrown(found.doc, needed, int(config.option("max_loras") or 1))
        if why is not None:
            raise adapters.AdapterError(f"{engine.intent.name!r}'s fit no longer holds: {why}; "
                                        f"refit it (untwisted fit {engine.intent.name!r})")

    def engine_for(self, intent: Intent) -> Engine | None:
        for engine in self.live():
            if (engine.intent is not None and engine.intent.id == intent.id
                    and not engine.trial):
                return engine
        return None

    # -- starting -----------------------------------------------------------------

    def reserve(self, ref: str, *, slot: str | None = None,
                intent: Intent | None = None, trial: bool = False) -> Engine:
        """Claim a free slot for a configuration and register its engine, without
        starting it. Synchronous, so that two starts cannot both find the same slot free:
        nothing else runs between looking and claiming."""
        entry = self.store.get(ref)
        if entry is None:
            raise KeyError(f"no configuration {ref!r}")
        opts = self.options(entry.config)
        if slot is not None:
            chosen = self.store.get_slot(slot)
            if chosen is None:
                raise KeyError(f"no slot {slot!r}")
            # As the cards present make it: its indices and budget, or why it cannot run.
            chosen = self.resolve(chosen)
            if chosen.unusable:
                raise NoRoom(f"slot {chosen.name!r} cannot be used now: {chosen.unusable}")
            why = placement.fits(placement.need(entry.config), chosen, self.gpus)
            if why is not None:
                raise NoRoom(why)
            opts = [o for o in opts if o.slot.id == chosen.id]
        free = [o for o in opts if o.free]
        if not free:
            if not opts:
                raise NoRoom("; ".join(placement.reasons(
                    placement.need(entry.config), self.slots(), self.gpus))
                    or "no slot fits")
            busy = sorted({self._name_in(s) for o in opts for s in o.displaced})
            raise NoRoom(f"every slot that fits is in use (by {', '.join(busy)})", opts)
        utilization, free_before = self._headroom(entry.config, free[0].slot)
        engine = Engine(ids.mint(ids.RUN), entry, free[0].slot,
                        self._supervisor(), intent=intent, trial=trial,
                        utilization=utilization, free_before=free_before)
        if intent is not None and not trial:
            # What was fitted there, if it runs degraded: at the context vLLM finds room for.
            from vllm_untwisted import fit
            found = self.store.get_fit(intent.id, engine.slot.id)
            if found is not None and found.config_id == entry.id:
                template = next((s for s in self.slots() if s.id == engine.slot.id), engine.slot)
                engine.auto_context = fit.assess(found, intent, template,
                                                 lora_rank=self.lora_rank(intent)).auto_context
        self.engines[engine.id] = engine
        engine.supervisor.subscribe(
            lambda line, eid=engine.id: [sink(eid, line) for sink in self.log_sinks])
        engine.supervisor.subscribe(lambda line, e=engine: setattr(e, "last_output", time.monotonic()))
        return engine

    def _headroom(self, config: EngineConfig,
                  slot: Slot) -> tuple[float | None, dict[str, float]]:
        """The `gpu_memory_utilization` an engine starts with in this slot, judged against
        what its cards have free right now; and what they had, to learn from.

        vLLM refuses to start unless its fraction of a card's *total* is *free* once its own
        context exists, so on a card something else holds part of, a share may be a little
        more than is there. Within `SHRINK_SHARE` / `SHRINK_GIB` it starts that much smaller;
        past that, there is no slot's worth free -- `NoRoom`, saying how much there is."""
        if config.option("gpu_memory_utilization") is not None or slot.share is None:
            return None, {}
        # Under a hard cap the context is inside the budget, and comes out of nothing else.
        overhead = 0.0 if self.hard_budget else self.overhead_gib(slot)
        cards = self.as_vllm_sees()
        util = placement.utilization_for(slot, cards, self.slots(), overhead)
        if util is None or self.free_now is None:
            return util, {}
        try:
            free = self.free_now()
        except Exception:
            return util, {}
        cards = [g for g in cards if g.index in slot.gpus and g.uuid in free]
        short = max((util * g.total_gib - (free[g.uuid] - overhead) for g in cards),
                    default=0.0)
        if short > 0:
            card = min(g.total_gib for g in cards)
            need = util * card
            if short > max(SHRINK_SHARE * need, SHRINK_GIB):
                worst = min(cards, key=lambda g: free[g.uuid])
                raise NoRoom(f"{slot.name!r} wants {need:.1f} GiB of GPU {worst.index}, "
                             f"which has {free[worst.uuid]:.1f} GiB free now -- something "
                             f"else holds the rest")
            util = math.floor((need - short) / card * 1000) / 1000
        return util, {g.uuid: free[g.uuid] for g in cards}

    def assume_capacities(self, cards: Sequence[Gpu], held: dict[str, float]) -> None:
        """A first-seen card's space for engines, worked out once and kept: its total less
        what others hold on it now and a margin (`assumed_capacity`). All of a card by
        default was an easy step to skip -- an appliance on a 12 GiB card under WSL took the
        whole of it (the user, 2026-12-20). Kept as set, not worked out again: a budget that
        moved with what was seen since would leave every fit to it stale. Said as assumed
        until a person sets it."""
        for g in cards:
            if g.uuid not in held:
                continue
            gib, margin = assumed_capacity(g.total_gib, held[g.uuid])
            self.store.set_capacity(g.uuid, gib, assumed={
                "held_gib": round(held[g.uuid], 2), "margin_gib": margin})

    def as_vllm_sees(self) -> list[Gpu]:
        """The cards with the total vLLM reads, where a start or the probe has said it
        (`learn_cards`): less than NVML's by the driver's reservation (15.52 GiB against
        15.93 on a 5060 Ti), and what vLLM multiplies `gpu_memory_utilization` by -- so a
        share is a share of that, and a slot's budget no more than it."""
        out = []
        for g in self.gpus:
            seen = self.store.observation(f"card:{g.uuid}") if g.uuid else None
            out.append(replace(g, total_gib=seen["total_gib"]) if seen else g)
        return out

    async def learn_software(self, launcher) -> None:
        """What the engines' software can do, before the first start says: whether their
        budget is a hard cap (`hard_budget`)."""
        try:
            software = await fp.software(launcher)
        except Exception as exc:              # an environment the probe cannot run in
            log.warning("could not read the engines' software: %s", exc)
            return
        self.hard_budget = software.get("capability.hard_budget") == "yes"
        self.software = dict(software)

    async def learn_cards(self, launcher) -> list[str]:
        """Read, for each card here whose total vLLM will see is not yet known, what it is
        (`card_probe.py`) -- without an engine start, which would otherwise be the first
        to say it. The cards learned; none if the probe could not run."""
        from vllm_untwisted import card_probe, engine_env
        unknown = [g.uuid for g in self.gpus
                   if g.uuid and self.store.observation(f"card:{g.uuid}") is None]
        if not unknown:
            return []
        try:
            got = await engine_env.run(card_probe.__file__, {}, launcher, timeout=120.0)
        except engine_env.EngineEnvError as exc:
            log.warning("could not read the cards' totals as vLLM sees them: %s", exc)
            return []
        learned = []
        for uuid, total in (got.get("cards") or {}).items():
            if uuid in unknown and total:
                self.store.observe(f"card:{uuid}", {"total_gib": float(total)})
                learned.append(uuid)
        return learned

    def _learn_overhead(self, engine: Engine, facts: dict[str, str]) -> None:
        """What this start cost its card beyond its budget: the card's free memory before it
        against vLLM's own account of it once its context existed. Kept per card, the larger
        of what has been seen, since an engine that comes up short is worse than one a
        little small."""
        try:
            after = float(facts["memory_free_gib"])
        except (KeyError, ValueError):
            return
        total = facts.get("memory_total_gib")
        for g in self.gpus:
            if g.uuid and total and g.index in engine.slot.gpus:
                self.store.observe(f"card:{g.uuid}", {"total_gib": float(total)})
        for uuid, before in engine.free_before.items():
            cost = round(max(before - after, 0.0), 2)
            known = self.store.observation(f"overhead:{uuid}")
            if known is None or cost > known["gib"]:
                self.store.observe(f"overhead:{uuid}", {"gib": cost})

    async def start(self, ref: str, *, slot: str | None = None,
                    intent: Intent | None = None) -> Started:
        return await self.launch(self.reserve(ref, slot=slot, intent=intent))

    async def prepare(self, engine: Engine, *, preview: bool = False) -> EngineConfig:
        """The configuration an engine starts with: sized for its slot, offline, and with its
        intent's adapters and templates. With `preview`, from the cache alone -- nothing
        fetched, pinned or downloaded, and no check refused: what it would start with."""
        config = self._sized(engine.entry.config, engine.slot, engine.utilization)
        # At the commits it is held to: a branch that moved upstream is not what runs until
        # someone approves it (`pins.py`).
        config = pins.at_held(self.store, config)
        if engine.auto_context:
            config = config.with_options(max_model_len="auto")
        if OFFLINE_VAR not in config.env:
            # An engine never asks the hub: what it reads is downloaded before it starts
            # (`needs`), and when the cache is freshened is the appliance's decision, not
            # every start's. Faster, and loud where something was missed -- where with
            # the hub unreachable (a broken IPv6 route, 2026-12-08) vLLM hung early in
            # its start, saying nothing, for longer than anyone waits.
            config = EngineConfig(name=config.name, options=config.options,
                                  launcher=config.launcher,
                                  env={**config.env, OFFLINE_VAR: "1"})
        if engine.intent is not None:
            config = config.with_options(**await self._base_template(engine, config,
                                                                     preview=preview))
            trust = (self._templates_wanted(engine) if preview
                     else await self._templates(engine, config.launcher))
            # Inside the engine, the model is called by the engine's id: an internal
            # name that cannot collide, and that the router translates to and from
            # whatever the client sent (`docs/design/identity.md`, "Internal names never reach
            # a client").
            config = config.with_options(served_model_name=engine.id,
                                         **await self._adapters(engine.intent, engine.id,
                                                                config, preview=preview),
                                         **trust)
            if not engine.trial and not preview:
                self._outgrown(engine, config)
        return config

    async def preview(self, intent: Intent, slot_id: str) -> EngineConfig:
        """What an intent's fit for a slot would start with, as if the slot were free --
        sized, offline, with its adapters and templates -- without starting anything."""
        from vllm_untwisted import fit
        found = self.store.get_fit(intent.id, slot_id)
        entry = self.store.get(found.config_id) if found and found.config_id else None
        slot = next((s for s in self.slots() if s.id == slot_id), None)
        if entry is None or slot is None:
            raise KeyError(f"{intent.name!r} has no fit for that slot to preview")
        place = placement.instances(slot)[0]
        utilization = None
        if entry.config.option("gpu_memory_utilization") is None:
            overhead = 0.0 if self.hard_budget else self.overhead_gib(place)
            utilization = placement.utilization_for(place, self.as_vllm_sees(), self.slots(),
                                                    overhead)
        engine = Engine("run_preview", entry, place, self._supervisor(), intent=intent,
                        utilization=utilization)
        engine.auto_context = fit.assess(found, intent, slot, lora_rank=self.lora_rank(intent),
                                         budget_capped=self.hard_budget).auto_context
        return await self.prepare(engine, preview=True)

    def _templates_wanted(self, engine: Engine) -> dict:
        """The option templates set, without reading them: a preview's."""
        wanted = any((m := self.store.get_entry(link.mode_id)) is not None
                     and m.doc.get("chat_template") for link in engine.intent.modes)
        return {"trust_request_chat_template": True} if wanted else {}

    async def launch(self, engine: Engine) -> Started:
        """Start a reserved engine and record the run, whatever its outcome."""
        try:
            config = await self.prepare(engine)
        except BaseException as exc:
            # Refused -- or cancelled -- before anything is spawned: say so, and free the
            # slot, since nothing else will.
            engine.error = (str(exc) if isinstance(exc, (adapters.AdapterError,
                                                         templates.TemplateError))
                            else "cancelled before it started")
            self.engines.pop(engine.id, None)
            raise
        try:
            # Asked before the start, of the interpreter this config will launch under,
            # and every time: the forks are editable in development and move under a
            # manager that is still running, without their versions changing.
            fingerprint = self._fixed_fingerprint
            if fingerprint is None:
                fingerprint = self.box | await fp.software(config.launcher)
            self.hard_budget = fingerprint.get("capability.hard_budget") == "yes"
            engine.launched = config
            async with self._holding(engine):
                record = await engine.supervisor.start(config, engine_id=engine.id)
                if record.failure is not None and record.failure.kind is FailureKind.OCCUPIED \
                        and PROFILING_MOVED in (record.failure.summary or ""):
                    # Memory let go on its cards while it profiled -- by nothing of ours,
                    # which waits its turn: once more, the cards settled (2026-12-28).
                    log.info("%s: free memory moved while vLLM profiled; starting again",
                             engine.id)
                    await engine.supervisor.stop()
                    await asyncio.sleep(PROFILE_RETRY_S)
                    record = await engine.supervisor.start(config, engine_id=engine.id)
        except BaseException:
            # Cancelled mid-start -- someone stopped it, or the manager is going -- or the
            # spawn itself failed. Whatever was spawned is reaped before the engine is let
            # go of: dropping it from the table first would leave nothing able to find
            # it, and an engine half way through loading is the hardest kind to stop.
            # Shielded, so a second cancellation cannot cut the reaping short.
            with contextlib.suppress(BaseException):
                await asyncio.shield(engine.supervisor.stop())
            self.engines.pop(engine.id, None)
            self._forget(engine)
            raise
        failure = record.failure
        facts = dict(record.facts)
        self._learn_overhead(engine, facts)
        if record.state is EngineState.READY:
            engine.max_model_len = await self._context(engine)
            if engine.max_model_len is not None:
                facts["max_model_len"] = str(engine.max_model_len)
        self.store.record_run(
            engine.entry.id,
            run_id=engine.id,
            slot_id=engine.slot.id or None,
            outcome=READY if record.state is EngineState.READY else FAILED,
            # A snapshot: the scanner's dict keeps filling, and this is what was true
            # when the start resolved.
            facts=facts,
            fingerprint=fingerprint,
            failure_kind=None if failure is None else str(failure.kind),
            failure_summary=None if failure is None else failure.summary,
            startup_seconds=record.startup_seconds,
            compile_state=engine.supervisor.compile_state,
        )
        if record.state is EngineState.READY:
            engine.last_active = time.monotonic()
            if fingerprint:
                self.software.update({k: v for k, v in fingerprint.items()
                                      if k.startswith("pkg.")})
            self._measure_efforts(engine)
        else:
            # A failed start is reaped before it returns: nothing holds the slot.
            self.engines.pop(engine.id, None)
            self._forget(engine)
        return Started(entry=engine.entry, record=record, run_id=engine.id, engine=engine)

    # -- reasoning efforts -----------------------------------------------------------

    def _mode_templates(self, intent: Intent) -> list[str]:
        """The catalogue ids of the templates an intent's modes enforce."""
        found = (self.store.get_entry(link.mode_id) for link in intent.modes)
        return list(dict.fromkeys(m.doc["chat_template"] for m in found
                                  if m is not None and m.doc.get("chat_template")))

    def _effort_key(self, intent: Intent, entry: ConfigEntry) -> str:
        """What an intent's configuration's efforts are cached by (`efforts.key`): from what
        is stored -- the configuration at its held commits, the templates' pins -- so an
        intent that is not running can be answered for without anything being asked."""
        config = pins.at_held(self.store, entry.config)
        base = uses.base_template_used(self.store, intent, config)
        pinned = {"": base.id if base is not None else None,
                  **{t: t for t in self._mode_templates(intent)}}
        hashes = {k: (pin["sha256"] if t is not None and (pin := self.store.template_pin(t))
                      else None) for k, t in pinned.items()}
        return efforts.key(config.options, config.env, hashes, self.software)

    def efforts_for(self, intent: Intent) -> dict | None:
        """The reasoning efforts an intent's configuration distinguishes, by template ('' for
        its own): its engine's while one runs, else what was measured for what it would run
        (`efforts.py`) -- None where that has not been measured yet."""
        engine = self.engine_for(intent)
        if engine is not None and engine.efforts is not None:
            return engine.efforts
        runnable = self.runnables(intent)
        if not runnable:
            return None
        return efforts.from_stored(
            self.store.effort_probe(self._effort_key(intent, runnable[0].entry)))

    def _measure_efforts(self, engine: Engine) -> None:
        """An engine's efforts: from the cache, or measured in the background now that it
        is up, with everything it reads local -- for what was not measured when it was
        fitted (`measure_fitted_efforts`): a configuration linked by hand, or a cache
        emptied since. Not for a fit's trial, whose measurements a render server loading
        beside it would disturb."""
        if engine.intent is None or engine.trial or engine.launched is None:
            return
        key = self._effort_key(engine.intent, engine.entry)
        engine.efforts = efforts.from_stored(self.store.effort_probe(key))
        if engine.efforts is not None or key in self._probing:
            return
        templates_ = {"": None, **{t: engine.templates[t]
                                   for t in self._mode_templates(engine.intent)
                                   if t in engine.templates}}
        self._probing[key] = asyncio.get_running_loop().create_task(
            self._probe_efforts(key, engine.launched, templates_, engine.intent))

    async def measure_fitted_efforts(self, intent: Intent, slot_id: str) -> None:
        """Measure the efforts of what a fit just kept for a slot, with its trial down -- so
        a harness reading `/model/info` before the intent's first start, as one configured
        for it does, is told them. What it would start with (`preview`), from the cache the
        trials filled, and the templates its modes enforce at their pins. Never raises: a
        fit is not failed by this, and a start measures what this could not."""
        found = self.store.get_fit(intent.id, slot_id)
        entry = self.store.get(found.config_id) if found and found.config_id else None
        if entry is None:
            return
        key = self._effort_key(intent, entry)
        if self.store.effort_probe(key) is not None:
            return
        if key in self._probing:
            await asyncio.shield(self._probing[key])
            return
        try:
            config = await self.preview(intent, slot_id)
            if config.option("chat_template") is None and uses.base_template_used(
                    self.store, intent, pins.at_held(self.store, entry.config)) is not None:
                # Not in the cache: measured with the quant's template, it would be wrong.
                log.warning("not measuring %s's efforts: its base template is not cached",
                            intent.handle)
                return
            templates_: dict[str, str | None] = {"": None}
            for t in self._mode_templates(intent):
                pin = self.store.template_pin(t)
                template = self.store.get_entry(t)
                if pin is None or template is None:
                    continue        # never started with it: its first start measures it
                got = await templates.fetch(template.doc, config.launcher,
                                            revision=pin["revision"])
                if hashlib.sha256(got["text"].encode()).hexdigest() == pin["sha256"]:
                    templates_[t] = got["text"]
        except Exception as exc:
            log.warning("could not prepare to measure %s's efforts: %s", intent.handle, exc)
            return
        task = asyncio.get_running_loop().create_task(
            self._probe_efforts(key, config, templates_, intent))
        self._probing[key] = task
        await asyncio.shield(task)

    async def _probe_efforts(self, key: str, config: EngineConfig,
                             templates_: dict[str, str | None], intent: Intent) -> None:
        """Run the probe, keep what it found, and give it to every engine running this."""
        try:
            result = await efforts.probe(config.render(), config.env, templates_,
                                         config.launcher)
        except Exception as exc:
            log.warning("could not measure %s's reasoning efforts: %s", intent.handle, exc)
            return
        finally:
            self._probing.pop(key, None)
        self.store.put_effort_probe(key, result)
        measured = efforts.from_stored(result)
        for engine in list(self.engines.values()):
            if engine.efforts is None and engine.intent is not None and not engine.trial \
                    and self._effort_key(engine.intent, engine.entry) == key:
                engine.efforts = measured
        refused = (measured or {}).get("")
        if refused is not None and refused.refused:
            log.warning("%s cannot render a chat request: %s", intent.handle, refused.refused)

    # -- stopping -----------------------------------------------------------------

    async def stop(self, engine_id: str | None = None, *, grace: float = 10.0) -> None:
        """Stop one engine, or every engine, and settle each run's outcome.

        A start that succeeded and an engine that later died are one run: recording the
        death as a second run would double-count every start and make "has this ever
        worked" wrong.
        """
        targets = (list(self.engines.values()) if engine_id is None
                   else [self.engines[engine_id]] if engine_id in self.engines else [])
        if engine_id is None:
            # A probe outliving its manager would leave a render server running for nobody;
            # one cut short is simply measured again at the next start.
            for task in list(self._probing.values()):
                task.cancel()
        await asyncio.gather(*(self._stop(e, grace) for e in targets))

    async def _stop(self, engine: Engine, grace: float) -> None:
        state_before = engine.supervisor.state
        record = engine.supervisor.record
        failure = record.failure if record else None
        served = record is not None and record.ready_at is not None
        # Its processes, named before they go: what must hold nothing on its cards before
        # they are the next engine's (`_released`).
        pids = set(engine.session.survivors()) if engine.session is not None else set()
        async with self._holding(engine):
            await engine.supervisor.stop(grace)
            await self._released(engine, pids)
        if state_before is EngineState.READY:
            self.store.close_run(engine.id, outcome=STOPPED)
        elif state_before is EngineState.FAILED and failure is not None and served:
            # Only for an engine that served and then died. A start that never came up
            # already recorded why, and is not a death.
            self.store.close_run(engine.id, outcome=DIED, failure_kind=str(failure.kind),
                                 failure_summary=failure.summary)
        self.engines.pop(engine.id, None)
        self._forget(engine)

    @contextlib.asynccontextmanager
    async def _holding(self, engine: Engine):
        """Its cards, while it starts -- until ready or failed -- or stops, until its
        processes hold nothing there: one engine at a time a card. Not while it serves: a
        running engine's memory is torch's to cache, and moves no free memory a profile
        would see (the user, 2026-12-28). Cards it holds itself are not waited on: stopping
        an engine part way through starting is how its start is cut short."""
        cards = sorted({i for i in engine.slot.gpus if self._card_holder.get(i) != engine.id})
        taken = []
        try:
            for i in cards:        # in order, as every engine takes them: no two wait on each other
                lock = self._card_locks.setdefault(i, asyncio.Lock())
                await lock.acquire()
                taken.append(i)
                self._card_holder[i] = engine.id
            yield
        finally:
            for i in reversed(taken):
                self._card_holder.pop(i, None)
                self._card_locks[i].release()

    async def _released(self, engine: Engine, pids: set[int]) -> None:
        """Until the stopped engine's processes hold nothing on its cards, `RELEASE_WAIT_S`
        at most: the slot's budget is the next engine's, and memory a process is still
        giving back is not yet free -- LFM3-1.7B's next start on dual found free memory rise
        under its profiling, and failed (the user, 2026-12-28). Asked of its own processes,
        not of the card's free memory, which whatever else runs moves as it likes."""
        if not pids or self.processes_on is None:
            return
        cards = {g.uuid for g in self.gpus if g.uuid and g.index in engine.slot.gpus}
        deadline = time.monotonic() + RELEASE_WAIT_S
        while time.monotonic() < deadline:
            try:
                held = await asyncio.to_thread(self.processes_on)
            except Exception:
                return
            if not any(pid in (held.get(u) or {}) for u in cards for pid in pids):
                return
            await asyncio.sleep(RELEASE_POLL_S)
        log.warning("%s: its processes still held memory on its cards %gs after it stopped",
                    engine.id, RELEASE_WAIT_S)

    def kill(self, engine_id: str | None = None) -> None:
        """Escalate: SIGKILL one engine's session, or every engine's. Synchronous, for a
        signal handler; the stops in progress then finish at once."""
        for engine in list(self.engines.values()):
            if engine_id is None or engine.id == engine_id:
                engine.supervisor.kill()

    # -- internals ----------------------------------------------------------------

    def _supervisor(self) -> Supervisor:
        sup = self.make_supervisor()
        if getattr(sup.runtime, "owner", None) is None:
            sup.runtime.owner = self.owner
        sup.on_spawn = lambda handle: self._spawned(sup, handle)
        return sup

    def _spawned(self, sup: Supervisor, handle) -> None:
        # Every engine's session goes into the store as it is spawned, and comes out when
        # it is gone -- so a manager that dies in between leaves the next one a record.
        for engine in self.engines.values():
            if engine.supervisor is sup:
                engine.session = handle.session
        if handle.session is not None:
            self.store.record_session(handle.session)

    def settling(self) -> set[str]:
        """The cards, by UUID, where one of our engines is starting or stopping, or stopped
        within `SETTLE_SECONDS`: what they use there now is ours in transit -- weights
        loading, a profile run, memory not yet given back -- not a measure of anything else."""
        by_index = {g.index: g.uuid for g in self.gpus if g.uuid}
        now = time.monotonic()
        out = {u for u, t in self._left.items() if now - t < SETTLE_SECONDS}
        for e in self.engines.values():
            if e.state is not EngineState.READY:
                out |= {by_index[i] for i in e.slot.gpus if i in by_index}
        return out

    def _forget(self, engine: Engine) -> None:
        for g in self.gpus:
            if g.uuid and g.index in engine.slot.gpus:
                self._left[g.uuid] = time.monotonic()
        if engine.session is not None:
            self.store.forget_session(engine.session)
            engine.session = None

    def _sized(self, config: EngineConfig, slot: Slot,
               utilization: float | None = None) -> EngineConfig:
        """The configuration as this slot runs it: pinned to the slot's cards, and held
        to its budget if the configuration does not set its own."""
        if slot.id == placement.WHOLE_BOX:
            return config
        if config.option("gpu_memory_utilization") is None:
            share = (utilization if utilization is not None
                     else placement.utilization_for(slot, self.gpus, self.slots()))
            if share is not None:
                config = config.with_options(gpu_memory_utilization=share)
        env = dict(config.env)
        # PCI bus order, so the indices a slot names are nvidia-smi's: CUDA's default
        # orders by speed, which differs on any box with unlike cards.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, slot.gpus))
        return EngineConfig(name=config.name, options=config.options,
                            launcher=config.launcher, env=env)

    async def _context(self, engine: Engine) -> int | None:
        """The engine's own account of its context length, from its `/v1/models`. Asked
        once, at ready: it is fixed for the engine's life, and `auto` is only resolved by
        the engine. Recorded with the run, so it is known again while the engine is not."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"http://127.0.0.1:{engine.record.port}/v1/models")
            models = r.json()["data"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        name = engine.id if engine.intent is not None else None
        for model in models:
            if (name is None or model.get("id") == name) and model.get("max_model_len"):
                return int(model["max_model_len"])
        return None

    async def _base_template(self, engine: Engine, config: EngineConfig, *,
                             preview: bool = False) -> dict:
        """The base model's own chat template and generation config, in place of the quant's
        (`docs/design/catalogue.md`, "The base model's template, not the quant's"): pinned
        per model the first time, as a mode's template is, and refused rather than started
        without where it cannot be had. Nothing where the catalogue trusts the quant's own,
        where the configuration names its own, or where vLLM's Mistral tokenizer encodes
        the conversation in code of its own and reads no template."""
        base = uses.base_template_used(self.store, engine.intent, config)
        if base is None:
            return {}
        pin = self.store.template_pin(base.id)
        try:
            got = await templates.fetch_base(
                base.name, config.launcher, revision=pin["revision"] if pin else None,
                path=pin["path"] if pin else base.doc.get("base_template_path"),
                offline=preview)
        except templates.TemplateError:
            if preview:
                return {}  # not in the cache: a start would fetch it
            raise
        digest = hashlib.sha256(got["text"].encode()).hexdigest()
        if preview:
            pass  # nothing pinned, and no check refused
        elif pin is None:
            self.store.pin_template(base.id, got["text"], got.get("revision"), got.get("path"))
        elif pin["sha256"] != digest:
            raise templates.TemplateError(
                f"{base.name}'s chat template at its pinned revision {pin['revision']} is not "
                f"what was pinned: the cache has a different file for the same commit")
        out = {"chat_template": got["file"]}
        if config.option("generation_config") is None:
            # Its own, or none: the quant's is what is being set aside.
            out["generation_config"] = got.get("generation") or "vllm"
        return out

    async def _templates(self, engine: Engine, launcher) -> dict:
        """Read every template the intent's modes enforce, at its pinned revision -- the
        repo's current one, pinned now, the first time -- and hold the text for the
        engine's life; and if there are any, the option that lets the router send them.

        The engine trusts request templates only then. With it on, the router is the only
        thing between a client and that trust -- which holds, since engines listen on
        loopback and the router strips a client's template before setting the mode's.
        """
        needed = []
        for link in engine.intent.modes:
            mode = self.store.get_entry(link.mode_id)
            if mode is not None and mode.doc.get("chat_template"):
                needed.append(mode.doc["chat_template"])
        for entry_id in dict.fromkeys(needed):
            entry = self.store.get_entry(entry_id)
            pin = self.store.template_pin(entry_id)
            got = await templates.fetch(entry.doc, launcher,
                                        revision=pin["revision"] if pin else None)
            digest = hashlib.sha256(got["text"].encode()).hexdigest()
            if pin is None or (pin["revision"] != got.get("revision")
                               and entry.doc.get("type") == "vllm"):
                # First use; or a template from vLLM's own tree after vLLM itself changed,
                # where the stack moving is the change and the pin follows it.
                self.store.pin_template(entry_id, got["text"], got.get("revision"),
                                        got.get("path"))
            elif pin["sha256"] != digest:
                raise templates.TemplateError(
                    f"{entry.name} at its pinned revision {pin['revision']} is not what was "
                    f"pinned: the cache has a different file for the same commit")
            engine.templates[entry_id] = got["text"]
        return {"trust_request_chat_template": True} if needed else {}

    async def _adapters(self, intent: Intent, engine_id: str,
                        config: EngineConfig, *, preview: bool = False) -> dict:
        """The LoRA options for an intent's engine: every adapter its modes use, under
        its catalogue id, which is the name the router sends (`adapters.py`). A preview
        takes them from the cache, naming what is not there, and downloads nothing."""
        loras = self._loras(intent)
        if not loras:
            return {}
        if preview:
            located = []
            for l in loras:
                local = adapters.cached(l.doc)
                found = adapters.cached_config(l.doc) or {}
                located.append(adapters.Located(
                    str(local) if local else f"(not downloaded: {l.doc.get('repo')})",
                    adapters.cached_rank(l.doc) or 1, adapters.adapts_embedding(found),
                    tuple(adapters.saves_whole(found))))
        else:
            located = [await adapters.locate(l.doc, config.launcher) for l in loras]
            for l in loras:  # one fetched by its branch now: held where it was fetched
                pins.held(self.store, l.doc["repo"], l.doc.get("revision") or "main")
        for where in located:
            # Carried whole, a module is not a LoRA: vLLM would not serve it as one.
            if where.whole:
                raise adapters.AdapterError(
                    adapters.WHOLE_REFUSED.format(", ".join(where.whole)))
        # An adapter of the embedding or the head: vLLM 0.35 serves it with this on, and
        # skips those weights with a warning without it (docs/features/lora.md).
        embedding = (any(where.embed for where in located)
                     and self.software.get(probe.LORA_EMBEDDING) == "yes")
        # `max_loras` is how many adapters one batch may mix -- a concurrency floor of the
        # intent's, whose buffers scale with it times the rank. Every adapter is served
        # either way; with one, a batch runs one at a time. Raised to the intent's, never
        # lowered below the configuration's.
        want = intent.requirements.batch_loras if intent.requirements is not None else 1
        batch = max(int(config.option("max_loras") or 1), want)
        return {
            **({"max_loras": batch} if batch > 1 else {}),
            "enable_lora": True,
            # JSON strings, not maps: vLLM's config loader turns list items into strings
            # with str(), and a dict's str() is not JSON.
            "lora_modules": [json.dumps({"name": l.id, "path": where.path,
                                         "base_model_name": engine_id})
                             for l, where in zip(loras, located)],
            # Raised to what the adapters need, never lowered below what the configuration
            # already reserves.
            "max_lora_rank": adapters.slot_rank(
                [where.rank for where in located] + [int(config.option("max_lora_rank") or 1)]),
            **({"enable_lora_embedding_modules": True} if embedding else {}),
        }

    def _name_in(self, slot_id: str) -> str:
        for engine in self.live():
            if engine.slot.id == slot_id:
                who = engine.intent.handle if engine.intent else engine.entry.name
                return f"{who} in {engine.slot.name}"
        return slot_id
