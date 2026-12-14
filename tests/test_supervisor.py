"""Lifecycle tests against a fake engine.

Every failure path here is one that is otherwise only reachable by breaking a real
engine, which is exactly why they are worth having: a classifier nobody has watched fire
is a comment.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest

from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor
from vllm_untwisted.engine.state import FailureKind
from vllm_untwisted.engine.config import options_from_args
from vllm_untwisted.engine.supervisor import EngineStartError, running

FAKE = str(Path(__file__).parent / "fake_engine.py")


def cfg(*extra: str) -> EngineConfig:
    return EngineConfig(
        name="fake", options={"model": "a-model", **options_from_args(list(extra))},
        launcher=(sys.executable, FAKE),
    )


@pytest.fixture
def sup() -> Supervisor:
    return Supervisor(start_timeout=15.0, poll_interval=0.05)


async def test_starts_and_reports_ready(sup):
    async with running(cfg(), supervisor=sup) as s:
        assert s.state is EngineState.READY
        assert s.record.pid is not None
        # What a model change costs, recorded on every start rather than in a special run.
        assert s.record.startup_seconds is not None


async def test_ready_engine_carries_what_the_start_measured(sup):
    async with running(cfg(), supervisor=sup) as s:
        assert s.record.facts["maximum_concurrency"] == "1.00"
        assert s.record.facts["kv_cache_memory_requested"] == "3031561913"
        assert s.record.facts["peak_activation_gib"] == "0.79"


async def test_oom_is_classified_not_just_an_exit_code(sup):
    await sup.start(cfg("--emit-oom", "--exit-before-ready", "1"))
    assert sup.state is EngineState.FAILED
    assert sup.record.failure.kind is FailureKind.OOM
    assert sup.record.failure.exit_code == 1
    assert sup.record.failure.log_tail  # the evidence survives
    await sup.stop()


async def test_unclassified_exit_still_reports_the_code_and_the_tail(sup):
    await sup.start(cfg("--exit-before-ready", "3"))
    assert sup.record.failure.kind is FailureKind.EXIT_BEFORE_READY
    assert sup.record.failure.exit_code == 3
    assert any("Model loading took" in line for line in sup.record.failure.log_tail)
    await sup.stop()


async def test_a_hang_is_a_timeout_not_a_wait_forever():
    sup = Supervisor(start_timeout=1.0, poll_interval=0.05)
    await sup.start(cfg("--hang"))
    assert sup.record.failure.kind is FailureKind.START_TIMEOUT
    await sup.stop()


async def test_a_start_that_times_out_does_not_leave_its_engine_running():
    """A timed-out engine is still alive and holding the GPU. Nothing obliges a caller to
    stop before starting again, and a second start would replace the handle and strand
    the first engine with no way left to stop it."""
    sup = Supervisor(start_timeout=1.0, poll_interval=0.05)
    record = await sup.start(cfg("--hang"))
    assert record.failure.kind is FailureKind.START_TIMEOUT
    with pytest.raises(ProcessLookupError):
        os.kill(record.pid, 0)
    # And starting again is a fresh engine, not one launched beside a survivor.
    await sup.start(cfg())
    assert sup.state is EngineState.READY
    await sup.stop()


async def test_dying_while_ready_is_a_failure_not_a_stop(sup):
    told = []
    sup.on_died = lambda: told.append(sup.state)
    await sup.start(cfg("--die-after-ready", "0.2"))
    assert sup.state is EngineState.READY
    await asyncio.sleep(1.0)
    assert sup.state is EngineState.FAILED
    assert sup.record.failure.kind is FailureKind.DIED_WHILE_READY
    # Said, as it happens: a client otherwise showed it ready (2026-12-14).
    assert told == [EngineState.FAILED]
    await sup.stop()


async def test_stop_kills_the_whole_process_group(sup):
    """The failure this guards: vLLM's children outlive a naive kill and keep holding
    VRAM, so the *next* start looks like a code regression."""
    await sup.start(cfg("--spawn-child"))
    pgid = os.getpgid(sup.record.pid)
    await sup.stop()

    # Nothing left in the engine's group. os.killpg with signal 0 only probes.
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


async def test_will_not_start_a_second_engine_over_a_running_one(sup):
    async with running(cfg(), supervisor=sup):
        with pytest.raises(EngineStartError):
            await sup.start(cfg())


async def test_a_failed_start_leaves_nothing_behind(sup):
    await sup.start(cfg("--exit-before-ready", "1"))
    await sup.stop()
    assert sup.state is EngineState.STOPPED
    assert sup._handle is None and sup._pump is None


async def test_start_reclaims_abandoned_shm_and_records_it(tmp_path):
    """A crashed engine's region is adopted by the next start whose size matches, so the
    sweep runs before the spawn -- and says what it took, because a silent 8 GB
    reclamation is a fact worth having when the next surprise arrives."""
    stale = tmp_path / "vllm_offload_deadbeef.mmap"
    stale.write_bytes(b"\0" * 4096)

    sup = Supervisor(start_timeout=15.0, poll_interval=0.05, shm_root=str(tmp_path))
    async with running(cfg(), supervisor=sup) as s:
        assert not stale.exists()
        assert any("vllm_offload_deadbeef" in entry for entry in s.record.reclaimed_shm)


async def test_sweeping_can_be_turned_off(tmp_path):
    stale = tmp_path / "vllm_offload_deadbeef.mmap"
    stale.write_bytes(b"\0" * 4096)
    sup = Supervisor(start_timeout=15.0, poll_interval=0.05,
                     shm_root=str(tmp_path), sweep_shm=False)
    async with running(cfg(), supervisor=sup) as s:
        assert stale.exists()
        assert s.record.reclaimed_shm == ()


async def test_a_line_past_the_reader_s_limit_is_cut_not_raised():
    """A 64 KiB line from vLLM made readline raise, which ended the log's pump: the engine's
    output unread, its pipe filling, why it failed unsaid."""
    import asyncio
    from vllm_untwisted.engine.runtime import MAX_LINE, read_line
    stream = asyncio.StreamReader(limit=64 * 1024)
    stream.feed_data(b"before\n" + b"x" * 200_000 + b" tail\n" + b"after\n" + b"no newline")
    stream.feed_eof()
    assert await read_line(stream) == "before\n"
    long = await read_line(stream)
    assert long.startswith("x" * 100) and "more bytes of this line cut" in long
    assert len(long) < MAX_LINE + 100
    assert await read_line(stream) == "after\n"
    assert await read_line(stream) == "no newline"
    assert await read_line(stream) is None
