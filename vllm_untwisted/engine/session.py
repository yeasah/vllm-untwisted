"""An engine is its session: the one grouping vLLM's processes cannot leave by accident.

Every engine is spawned as the leader of a new session, and everything it starts --
EngineCore, the tensor-parallel workers, compile helpers, resource trackers -- stays in
that session. The other two ways of recognising those processes both fail on real vLLM,
measured 2026-12-01 on a TP=2 engine stopped mid-load:

- **The owner mark in the environment is invisible on the processes that matter.** vLLM
  retitles EngineCore and its workers (`VLLM::Worker_TP0`) with setproctitle, which
  overwrites the memory `/proc/<pid>/environ` reads. The mark is still in their
  environment; nothing outside can see it.
- **The process group is left by data-parallel servers** (`os.setpgrp()`), and outlives a
  dead leader only as long as nobody asks the leader.

A session survives retitling and `setpgrp`, and keeps its id after its leader has died --
which is the case that matters: kill the API server during weight loading and EngineCore
and the workers carry on loading, holding the GPUs, reparented to init. Only an explicit
`setsid` leaves a session, and vLLM does not call it.
"""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Stat:
    pid: int
    ppid: int
    pgid: int
    sid: int
    state: str
    #: Clock ticks after boot. With the boot id, what tells a process from a later one
    #: that was given the same pid.
    start: int


def stat(pid: int) -> Stat | None:
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
    except OSError:
        return None
    # After the last ')': a process name can contain spaces and parentheses.
    f = raw.rpartition(")")[2].split()
    try:
        return Stat(pid, int(f[1]), int(f[2]), int(f[3]), f[0], int(f[19]))
    except (IndexError, ValueError):
        return None


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def members(sid: int, started_since: int | None = None) -> list[int]:
    """Live processes in session `sid`. Zombies are dead already and only await a reap,
    so they are not counted -- waiting on them would wait on nothing. `started_since`
    excludes anything older than the session itself, which a pid reused for a later
    session leader cannot otherwise be told apart from."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        s = stat(int(entry))
        if s is None or s.sid != sid or s.state in ("Z", "X"):
            continue
        if started_since is not None and s.start < started_since:
            continue
        found.append(s.pid)
    return found


def signal_all(sid: int, sig: int, started_since: int | None = None) -> list[int]:
    """Signal every process in the session; return those that were there to signal."""
    hit = []
    for pid in members(sid, started_since):
        try:
            os.kill(pid, sig)
            hit.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return hit


@dataclass(frozen=True, slots=True)
class Recorded:
    """An engine's session as written down when it was spawned, so a later manager can
    find it again even when nothing in it can be recognised any more."""
    sid: int
    leader_start: int
    boot: str

    @classmethod
    def of(cls, leader: int) -> Recorded | None:
        s = stat(leader)
        return None if s is None else cls(leader, s.start, boot_id())

    def survivors(self) -> list[int]:
        """What is left of this session, or nothing if it cannot be this session.

        A different boot means every process in it is gone. A live leader with a
        different start time means the pid was reused and its session is someone else's.
        Otherwise, anything in the session that started no earlier than the leader is
        what the engine left behind.
        """
        if self.boot != boot_id():
            return []
        leader = stat(self.sid)
        if leader is not None and leader.sid == self.sid and leader.start != self.leader_start:
            return []
        return members(self.sid, started_since=self.leader_start)

    def leader_supervised(self) -> bool:
        """The leader is alive and its parent is too: a manager is still looking after
        it, and it is not ours to reap."""
        leader = stat(self.sid)
        if leader is None or leader.start != self.leader_start or leader.state in ("Z", "X"):
            return False
        return leader.ppid != 1 and stat(leader.ppid) is not None


def kill(record: Recorded) -> list[int]:
    return [pid for pid in record.survivors()
            if _sigkill(pid)]


def _sigkill(pid: int) -> bool:
    try:
        os.kill(pid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        return False
