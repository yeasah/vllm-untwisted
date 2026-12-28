"""Starting a stored configuration and keeping what the start reported."""

import sys
from pathlib import Path

import pytest

from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor
from vllm_untwisted.engine.config import options_from_args
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store
from vllm_untwisted.store.db import DRAFT, KNOWN_GOOD, REGRESSED

FAKE = str(Path(__file__).parent / "fake_engine.py")
FINGERPRINT = {"gpu_models": "TestCard", "pkg.vllm": "0.28.0"}


def cfg(name="c", *extra: str) -> EngineConfig:
    return EngineConfig(name=name, options={"model": "a-model", **options_from_args(list(extra))},
                        launcher=(sys.executable, FAKE))


@pytest.fixture
def manager(tmp_path):
    store = Store(tmp_path / "s.db")
    yield Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                            shm_root=str(tmp_path)),
                  fingerprint=FINGERPRINT, gpus=[])
    store.close()


async def test_a_successful_start_is_recorded_with_what_it_measured(manager):
    cid = manager.store.add(cfg())
    started = await manager.start(cid)
    assert started.ok

    run = manager.store.get(cid).last_run
    assert run.became_ready
    assert run.startup_seconds > 0
    assert run.facts["maximum_concurrency"] == "1.00"
    assert run.compile_state in {"hit", "populating", "disabled", "unknown"}
    await manager.stop()


async def test_a_run_says_what_it_was_taken_on(manager):
    """A measurement is of one machine in one state, so it carries that state."""
    cid = manager.store.add(cfg())
    await manager.start(cid)
    assert manager.store.get(cid).last_run.fingerprint == FINGERPRINT
    await manager.stop()


async def test_starting_promotes_a_draft(manager):
    cid = manager.store.add(cfg())
    assert manager.store.get(cid).status == DRAFT
    await manager.start(cid)
    await manager.stop()
    assert manager.store.get(cid).status == KNOWN_GOOD


async def test_a_failed_start_records_why_and_leaves_it_a_draft(manager):
    cid = manager.store.add(cfg("c", "--emit-oom", "--exit-before-ready", "1"))
    started = await manager.start(cid)
    assert not started.ok

    entry = manager.store.get(cid)
    assert entry.status == DRAFT  # it has still never worked
    assert entry.last_run.failure_kind == "oom"
    assert not entry.last_run.became_ready
    await manager.stop()
    # Stopping afterwards does not rewrite it as an engine that served and then died.
    assert manager.store.get(cid).last_run.outcome == "failed"


async def test_a_configuration_that_stops_working_is_regressed(manager):
    cid = manager.store.add(cfg())
    await manager.start(cid)
    await manager.stop()

    manager.store.update(cid, cfg("c", "--exit-before-ready", "1"))
    await manager.start(cid)
    await manager.stop()
    assert manager.store.get(cid).status == REGRESSED


async def test_one_start_is_one_run_even_when_the_engine_dies(manager):
    """Recording the death separately would double-count every start."""
    cid = manager.store.add(cfg("c", "--die-after-ready", "0.2"))
    started = await manager.start(cid)
    import asyncio
    await asyncio.sleep(1.0)
    assert started.engine.state is EngineState.FAILED
    await manager.stop()

    runs = manager.store.runs(cid)
    assert len(runs) == 1
    assert runs[0].outcome == "died"
    assert runs[0].became_ready  # it did serve, which is a different fact


async def test_an_unknown_configuration_is_an_error(manager):
    with pytest.raises(KeyError):
        await manager.start("nope")


async def test_a_stop_waits_until_its_processes_hold_nothing_on_its_cards(manager, monkeypatch):
    """The slot's budget is the next engine's: memory a stopped engine's processes still
    hold is not free yet -- LFM3-1.7B's next start found free memory rise under its
    profiling, and failed (2026-12-28). Its own processes asked after, not the card's
    free memory, which whatever else runs moves as it likes."""
    import time
    from types import SimpleNamespace
    from vllm_untwisted import manager as M
    monkeypatch.setattr(M, "RELEASE_POLL_S", 0.01)
    manager.gpus = [SimpleNamespace(index=0, uuid="GPU-a"), SimpleNamespace(index=1, uuid="GPU-b")]
    engine = SimpleNamespace(id="e1", slot=SimpleNamespace(gpus=[0]))
    asked = []

    def held():
        asked.append(1)
        # Another process on the card, and one of ours on a card the slot does not use:
        # neither is waited on. Ours on its card, for three asks.
        return {"GPU-a": {999: 5.0, **({101: 1.2} if len(asked) <= 3 else {})},
                "GPU-b": {102: 3.0}}
    manager.processes_on = held
    await manager._released(engine, {101, 102})
    assert len(asked) == 4
    # Never let go: given up on after a while, not waited on for ever.
    monkeypatch.setattr(M, "RELEASE_WAIT_S", 0.05)
    manager.processes_on = lambda: {"GPU-a": {101: 1.2}}
    began = time.monotonic()
    await manager._released(engine, {101})
    assert time.monotonic() - began < 1.0
    # Nothing to ask after, or no way to ask: at once.
    manager.processes_on = None
    await manager._released(engine, {101})


async def test_a_start_whose_profiling_found_memory_let_go_is_tried_once_more(manager, tmp_path, monkeypatch):
    """Something on the card let go while vLLM profiled: a moment's state of the card, not
    the configuration's -- started again once, and recorded as the one start it is."""
    from vllm_untwisted import manager as M
    monkeypatch.setattr(M, "PROFILE_RETRY_S", 0.01)
    cid = manager.store.add(cfg("c", "--profiling-moved-once", str(tmp_path / "moved")))
    started = await manager.start(cid)
    assert started.ok and (tmp_path / "moved").exists()
    assert len(manager.store.runs(cid)) == 1
    await manager.stop()


async def test_engines_sharing_a_card_start_and_stop_in_turn(manager):
    """vLLM's profiling measures a card's free memory: another engine of ours loading or
    letting go on it meanwhile moves that. One at a time a card -- not across cards, and
    never a stop waiting on its own engine's start, which it is there to cut short."""
    import asyncio
    from types import SimpleNamespace
    a = SimpleNamespace(id="a", slot=SimpleNamespace(gpus=[0]))
    b = SimpleNamespace(id="b", slot=SimpleNamespace(gpus=[0, 1]))
    c = SimpleNamespace(id="c", slot=SimpleNamespace(gpus=[2]))
    order = []

    async def hold(engine, steps):
        async with manager._holding(engine):
            order.append(f"{engine.id}+")
            await asyncio.sleep(steps)
            order.append(f"{engine.id}-")
    async with manager._holding(a):
        waiting = asyncio.create_task(hold(b, 0.01))
        apart = asyncio.create_task(hold(c, 0.01))
        await asyncio.sleep(0.05)
        assert order == ["c+", "c-"]                 # its own card: not waited on
        async with manager._holding(a):              # a's stop, inside a's start
            order.append("a stops")
    await waiting
    await apart
    assert order == ["c+", "c-", "a stops", "b+", "b-"]
