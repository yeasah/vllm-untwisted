"""The box's GPUs as devices -- named by UUID, which outlives an index -- and a watch on
their memory (`docs/design/engines.md`, "Slots, revisited").

A slot is a share of some cards' space, and on a card something else also uses, how much
space is "ours" is the person's judgement: what the watch is for is giving them the evidence
-- each card's least and most free memory since they last reset it, and the most of it used
that our engines' budgets do not account for. "Unexpected" rather than "someone else's": on
WSL the driver does not say whose an allocation is, and an engine of ours over its budget is
as unexpected as anyone's.

NVML is the interface (`nvidia-ml-py`); ROCm, one day, would be another implementation of
`detect` and `sample`. Nothing here holds a handle between calls.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

GiB = 2**30
#: The step the history of unexpected use is kept in.
BIN_GIB = 0.1


@dataclass(frozen=True, slots=True)
class Device:
    index: int
    uuid: str
    name: str
    total_gib: float
    #: CUDA compute capability, "sm_120": what a kernel's support goes by -- a KV type
    #: refused on one architecture may start on another. "" where the driver does not say.
    arch: str = ""


@dataclass(frozen=True, slots=True)
class Sample:
    uuid: str
    used_gib: float
    free_gib: float
    total_gib: float
    #: What the card is doing: compute busy, power drawn, temperature -- None where the
    #: driver does not say.
    util_pct: float | None = None
    power_w: float | None = None
    temp_c: float | None = None
    #: GiB each process holds on it, by PID -- where the driver lists them (not on WSL),
    #: and in the PIDs it sees (a container's own are not those).
    procs: dict[int, float] = field(default_factory=dict)


def _nvml():
    import pynvml
    pynvml.nvmlInit()
    return pynvml


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def detect() -> list[Device]:
    """The box's GPUs, in NVML's order -- none if there is no driver to ask."""
    try:
        nv = _nvml()
    except Exception:
        return []
    try:
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            try:
                major, minor = nv.nvmlDeviceGetCudaComputeCapability(h)
                arch = f"sm_{major}{minor}"
            except Exception:
                arch = ""
            out.append(Device(i, _text(nv.nvmlDeviceGetUUID(h)), _text(nv.nvmlDeviceGetName(h)),
                              round(nv.nvmlDeviceGetMemoryInfo(h).total / GiB, 2), arch))
        return out
    finally:
        nv.nvmlShutdown()


def sample() -> list[Sample]:
    """Each card's memory now."""
    try:
        nv = _nvml()
    except Exception:
        return []
    try:
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            m = nv.nvmlDeviceGetMemoryInfo(h)
            out.append(Sample(_text(nv.nvmlDeviceGetUUID(h)), m.used / GiB, m.free / GiB,
                              m.total / GiB, *_activity(nv, h)))
        return out
    finally:
        nv.nvmlShutdown()


def _activity(nv, h) -> tuple:
    """A card's compute, power, temperature and processes -- each where it can be read."""
    def read(fn):
        try:
            return fn()
        except Exception:
            return None
    util = read(lambda: float(nv.nvmlDeviceGetUtilizationRates(h).gpu))
    power = read(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000)
    temp = read(lambda: float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)))
    procs = {}
    for p in read(lambda: nv.nvmlDeviceGetComputeRunningProcesses(h)) or []:
        if getattr(p, "usedGpuMemory", None):
            procs[int(p.pid)] = p.usedGpuMemory / GiB
    return util, power, temp, procs


def sessions() -> dict[int, list[int]]:
    """Every process, by the session it is in: an engine is started in a session of its
    own, so its processes -- the server, its engine core, any workers -- are its session's."""
    out: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        # The command may hold spaces and parentheses: fields count from the last ")".
        fields = stat[stat.rfind(")") + 2:].split()
        out.setdefault(int(fields[3]), []).append(int(d.name))
    return out


def host_gib(pids) -> float:
    """What these processes hold of host RAM: their proportional share of what is resident
    (`Pss`), so memory two of them share is not counted twice -- pinned rows included."""
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1]) * 1024
                    break
        except OSError:
            continue
    return total / GiB


def wsl() -> bool:
    """Whether this runs under WSL -- a container on it too, which shares its kernel: there,
    VRAM past a card's budget is paged to host RAM by Windows rather than refused."""
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False
    return "microsoft" in release or "wsl" in release


@dataclass
class Seen:
    """One card since the last reset."""
    total_gib: float
    used_gib: float = 0.0
    free_gib: float = 0.0
    min_free_gib: float | None = None
    max_free_gib: float | None = None
    #: Used beyond what our engines' budgets account for: now, at least, and at most.
    unexpected_gib: float = 0.0
    max_unexpected_gib: float = 0.0
    since: float = field(default_factory=time.time)
    samples: int = 0
    min_unexpected_gib: float | None = None
    #: What it is doing now: compute busy, power drawn, temperature.
    util_pct: float | None = None
    power_w: float | None = None
    temp_c: float | None = None
    #: How often each amount of it was seen, in `BIN_GIB` steps: what says how much is
    #: held most of the time, beside the least and the most.
    hist: dict[str, int] = field(default_factory=dict)
    #: The most our own engines used over their budgets while starting or stopping --
    #: loading weights, profiling, an out-of-memory start -- kept apart from what something
    #: else uses, which is what the bands are for, but kept: on a shared card it matters.
    max_settling_over_gib: float = 0.0
    #: Whether `unexpected_gib` was read with ours on the card: a floor, not a measure.
    floor: bool = False

    def percentile(self, p: float) -> float | None:
        """The unexpected use at or under which `p` of the samples fell, to a bin."""
        total = sum(self.hist.values())
        if not total:
            return None
        seen = 0
        for b in sorted(self.hist, key=int):
            seen += self.hist[b]
            if seen >= p * total:
                return (int(b) + 1) * BIN_GIB
        return self.max_unexpected_gib

    def to_doc(self) -> dict:
        d = asdict(self)
        out = {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()}
        p95 = self.percentile(0.95)
        out["p95_unexpected_gib"] = None if p95 is None else round(
            min(max(p95, self.min_unexpected_gib or 0.0), self.max_unexpected_gib), 2)
        return out


class Watch:
    """What each card's memory has done since its last reset. Pure: samples, and what our
    engines are budgeted on each card, come in; nothing is read here."""

    def __init__(self) -> None:
        self.cards: dict[str, Seen] = {}

    def record(self, samples: list[Sample], ours: dict[str, float],
               settling: set[str] = frozenset()) -> None:
        """One sample of every card. On a card in `settling` -- one of ours starting or
        stopping there -- what is used beyond our budgets is ours in transit, not anyone
        else's: kept as such, and out of the card's history of what else uses it.

        With engines of ours running, what else uses a card is known only as what is used
        less their budgets -- and an engine seldom fills its budget, so that is a floor on
        it. The least ever held (unusable) is taken only from a card none of ours is on;
        the most, and how much usually, stand as floors while ours run (the driver says
        whose memory is whose only outside WSL, and in a container by PIDs that are not
        ours to match)."""
        for s in samples:
            seen = self.cards.get(s.uuid)
            if seen is None:
                seen = self.cards[s.uuid] = Seen(s.total_gib)
            seen.total_gib, seen.used_gib, seen.free_gib = s.total_gib, s.used_gib, s.free_gib
            seen.util_pct, seen.power_w, seen.temp_c = s.util_pct, s.power_w, s.temp_c
            if s.uuid in settling:
                over = max(s.used_gib - ours.get(s.uuid, 0.0) - (seen.min_unexpected_gib or 0.0),
                           0.0)
                seen.max_settling_over_gib = max(seen.max_settling_over_gib, over)
                continue
            seen.min_free_gib = s.free_gib if seen.min_free_gib is None \
                else min(seen.min_free_gib, s.free_gib)
            seen.max_free_gib = s.free_gib if seen.max_free_gib is None \
                else max(seen.max_free_gib, s.free_gib)
            # With ours on the card, used less their budgets is a floor -- often near nothing,
            # an engine seldom filling its budget -- and what the card holds besides is at
            # least what it holds always, as last measured with none of ours there.
            seen.floor = bool(ours.get(s.uuid))
            seen.unexpected_gib = max(s.used_gib - ours.get(s.uuid, 0.0),
                                      (seen.min_unexpected_gib or 0.0) if seen.floor else 0.0,
                                      0.0)
            seen.max_unexpected_gib = max(seen.max_unexpected_gib, seen.unexpected_gib)
            if not ours.get(s.uuid):
                seen.min_unexpected_gib = seen.unexpected_gib if seen.min_unexpected_gib is None \
                    else min(seen.min_unexpected_gib, seen.unexpected_gib)
            b = str(int(seen.unexpected_gib / BIN_GIB))
            seen.hist[b] = seen.hist.get(b, 0) + 1
            seen.samples += 1

    def reset(self, uuid: str | None = None) -> None:
        """Start over -- one card, or all -- keeping only what each holds now: and what it
        holds always as it was, if one of ours is on it now, whose budget hides what else
        the card holds. Taken from such a floor, it read 0.1 GiB of a card that holds 0.4
        always -- and kept it, through a survey's starts and stops (2026-12-11)."""
        for key in [uuid] if uuid else list(self.cards):
            seen = self.cards.get(key)
            if seen is not None:
                always = seen.min_unexpected_gib if seen.floor else seen.unexpected_gib
                self.cards[key] = Seen(seen.total_gib, seen.used_gib, seen.free_gib,
                                       seen.free_gib, seen.free_gib, seen.unexpected_gib,
                                       seen.unexpected_gib, samples=1,
                                       min_unexpected_gib=always,
                                       hist={str(int(seen.unexpected_gib / BIN_GIB)): 1},
                                       floor=seen.floor)

    def restore(self, uuid: str, doc: dict) -> None:
        """Carry what was seen across a restart of the manager: more history is better."""
        try:
            self.cards[uuid] = Seen(**{k: doc[k] for k in Seen.__dataclass_fields__ if k in doc})
        except TypeError:
            pass
