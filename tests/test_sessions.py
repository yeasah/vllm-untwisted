"""An engine is its session, and nothing in it is left behind.

Each case is a shape real vLLM was seen in on 2026-12-01 (`engine/session.py`), played by
the fake engine: a child the owner mark cannot be seen on (retitled EngineCore and
workers), a child that has left the process group (a data-parallel server), and an API
server that died while the rest carried on loading.
"""

import asyncio
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from vllm_untwisted.engine import EngineConfig, Supervisor, session
from vllm_untwisted.engine.config import options_from_args
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")


def cfg(*flags: str) -> EngineConfig:
    return EngineConfig(name="fake", options={"model": "m", **options_from_args(list(flags))},
                        launcher=(sys.executable, FAKE))


def alive(pid: int) -> bool:
    s = session.stat(pid)
    return s is not None and s.state not in ("Z", "X")


async def gone(pid: int, within: float = 3.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


def child_pid(sup: Supervisor, kind: str) -> int:
    for line in sup.log_tail():
        if m := re.search(rf"spawned {kind} child pid (\d+)", line):
            return int(m.group(1))
    raise AssertionError(f"no {kind} child in the log")


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "s.db") as s:
        yield s


@pytest.fixture
def owner(tmp_path):
    return str(tmp_path / "s.db")


@pytest.fixture
async def supervisor(owner):
    """Supervisors that are stopped at teardown whatever the test did -- a test that fails
    with an engine up must not leave it running into the next one."""
    made: list[Supervisor] = []

    def make() -> Supervisor:
        sup = Supervisor(start_timeout=15.0, poll_interval=0.05)
        sup.runtime.owner = owner
        made.append(sup)
        return sup

    yield make
    for sup in made:
        await sup.stop(grace=2.0)


async def test_stop_clears_a_process_that_left_the_group(supervisor):
    sup = supervisor()
    await sup.start(cfg("--spawn-child-own-group"))
    child = child_pid(sup, "own-group")
    # It leaves once it runs, which can be after its pid is printed.
    deadline = time.monotonic() + 3.0
    while os.getpgid(child) == os.getpgid(sup.record.pid):
        assert time.monotonic() < deadline, "the child never left the group"
        await asyncio.sleep(0.02)
    await sup.stop()
    assert await gone(child)


async def test_a_dead_leader_does_not_end_the_stop(supervisor):
    """The API server killed mid-load: EngineCore and the workers carry on, reparented to
    init and holding the GPUs. Stopping has to clear them, not report that the process it
    was watching has already exited."""
    sup = supervisor()
    await sup.start(cfg("--spawn-unmarked-child"))
    child = child_pid(sup, "unmarked")
    os.kill(sup.record.pid, signal.SIGKILL)
    await asyncio.sleep(0.5)
    assert alive(child)  # the shape: leader gone, the rest still running
    await sup.stop()
    assert await gone(child)


async def test_a_crashed_managers_engine_is_found_by_its_recorded_session(
        store, owner, supervisor):
    """Nothing left in the engine carries a visible mark -- the leader is dead and the
    survivor is retitled -- so only the session written down at spawn can find it."""
    first = Manager(store, supervisor, fingerprint={}, owner=owner, reap_orphans=False,
                    gpus=[])
    store.add(cfg("--spawn-unmarked-child"))
    started = await first.start("fake")
    child = child_pid(started.engine.supervisor, "unmarked")
    os.kill(started.record.pid, signal.SIGKILL)  # and `first` never stops it
    await asyncio.sleep(0.5)

    second = Manager(store, supervisor, fingerprint={}, owner=owner, gpus=[])
    assert child in [o.pid for o in second.reclaimed_orphans]
    assert await gone(child)
    assert store.sessions() == []


async def test_a_supervised_engine_is_not_reaped_by_a_second_manager(
        store, owner, supervisor):
    """The CLI's embedded server starting beside a serving manager must not take its
    engine: a leader whose parent is alive is being looked after."""
    first = Manager(store, supervisor, fingerprint={}, owner=owner, reap_orphans=False,
                    gpus=[])
    store.add(cfg())
    started = await first.start("fake")
    second = Manager(store, supervisor, fingerprint={}, owner=owner, gpus=[])
    assert second.reclaimed_orphans == []
    assert alive(started.record.pid)
    await first.stop()
    assert store.sessions() == []


@pytest.fixture
def stranger():
    """A process that is not an engine, in a session of its own."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=True)
    yield proc
    proc.kill()
    proc.wait()


def test_a_record_names_its_session_and_nothing_else(stranger):
    real = session.Recorded.of(stranger.pid)
    assert real.survivors() == [stranger.pid]
    # The pid reused by a later session leader: the record is older than the process now
    # holding it, and the leader's start time is what gives that away -- everything in the
    # new session started after the record, so nothing else would.
    assert session.Recorded(stranger.pid, real.leader_start - 1, real.boot).survivors() == []
    # A record from before a reboot: everything in it is gone, whatever has the pid now.
    assert session.Recorded(stranger.pid, real.leader_start, "another-boot").survivors() == []
