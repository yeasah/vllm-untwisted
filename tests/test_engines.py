"""Several engines, each in a slot: placed, pinned to their cards, held to their budget,
and stopped one at a time without disturbing the rest.

The box is two fake 16 GiB cards; the engines are the fake engine, which does not care
what CUDA_VISIBLE_DEVICES says but whose environment and config file show what it was
handed.
"""

import asyncio
import sys
from pathlib import Path

import pytest
import yaml

from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor, session
from vllm_untwisted.manager import Manager, NoRoom
from vllm_untwisted.placement import Gpu
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")
TWO_CARDS = [Gpu(0, 16.0), Gpu(1, 16.0)]


def cfg(name: str, **opts) -> EngineConfig:
    return EngineConfig(name=name, options={"model": "m", **opts},
                        launcher=(sys.executable, FAKE))


@pytest.fixture
async def manager(tmp_path):
    store = Store(tmp_path / "s.db")
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, gpus=TWO_CARDS)
    store.add_slot("card0", [0], 15.5)
    store.add_slot("card1", [1], 15.5)
    store.add_slot("pair", [0, 1], 15.5)
    for name in ("a", "b", "c"):
        store.add(cfg(name))
    yield m
    await m.stop()
    store.close()


def environ(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(e.decode().split("=", 1) for e in raw if b"=" in e)


def handed(pid: int) -> dict:
    """The config file the engine was started with."""
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return yaml.safe_load(Path(argv[argv.index(b"--config") + 1].decode()).read_text())


async def test_engines_run_side_by_side_each_pinned_to_its_slot(manager):
    a = await manager.start("a")
    b = await manager.start("b")
    assert a.ok and b.ok
    assert {a.engine.slot.name, b.engine.slot.name} == {"card0", "card1"}
    for started in (a, b):
        env = environ(started.record.pid)
        assert env["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, started.engine.slot.gpus))
        # nvidia-smi's numbering, not CUDA's fastest-first.
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


async def test_an_engine_is_held_to_its_slots_budget(manager):
    """A configuration that does not set its own share gets the slot's -- of the card's
    *total*, as vLLM reads it."""
    started = await manager.start("a")
    assert handed(started.record.pid)["gpu_memory_utilization"] == pytest.approx(0.968)


async def test_a_start_never_stops_anything_to_make_room(manager):
    await manager.start("a")
    await manager.start("b")
    with pytest.raises(NoRoom, match="in use") as caught:
        await manager.start("c")
    # What would fit if something stopped is on the refusal, for a policy that may.
    assert caught.value.options and all(o.displaced for o in caught.value.options)


async def test_a_configuration_that_does_not_fit_says_why(manager):
    manager.store.add(cfg("big", gpu_memory_utilization=0.99))
    with pytest.raises(NoRoom, match="allows 15.5"):
        await manager.start("big", slot="card0")


async def test_stopping_one_engine_leaves_the_others(manager):
    a = await manager.start("a")
    b = await manager.start("b")
    await manager.stop(a.engine.id)
    assert list(manager.engines) == [b.engine.id]
    assert b.engine.state is EngineState.READY
    # And the slot it held is free again.
    c = await manager.start("c")
    assert c.engine.slot.name == a.engine.slot.name


async def test_each_run_records_its_slot(manager):
    started = await manager.start("a")
    assert manager.store.runs("a")[0].slot_id == started.engine.slot.id
    assert manager.store.runs("a")[0].id == started.engine.id


async def test_a_start_cancelled_mid_way_leaves_nothing_running(manager):
    """The engine is spawned and loading when the start is cancelled -- by a stop, or by
    the manager going away. Letting go of it before reaping it would leave nothing able
    to find it."""
    manager.store.add(cfg("slow", ready_delay=10.0))
    task = asyncio.ensure_future(manager.start("slow"))
    for _ in range(100):
        live = [e for e in manager.engines.values() if e.record and e.record.pid]
        if live:
            break
        await asyncio.sleep(0.05)
    sid = live[0].record.pid
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.members(sid) == []
    assert manager.engines == {}
    assert manager.store.sessions() == []


async def test_a_reserved_slot_is_taken_before_its_engine_launches(manager):
    """Two starts in the same instant must not both find a slot free: the first holds it
    from registration, before anything has been spawned."""
    first = manager.reserve("a", slot="card0")
    assert first.state is EngineState.STARTING
    with pytest.raises(NoRoom):
        manager.reserve("b", slot="card0")
    await manager.launch(first)


def test_what_an_engine_would_read_from_the_hub_is_known_before_it_starts(tmp_path, monkeypatch):
    """It starts offline -- never asking the hub, which hangs a start when unreachable -- so
    what it reads is downloaded first: the model's weights, and a tokenizer or draft model
    named apart, where the cache lacks them."""
    import json
    from vllm_untwisted.manager import needs
    from vllm_untwisted.engine import EngineConfig
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    snap = hub / "models--org--m" / "snapshots" / "c1"
    snap.mkdir(parents=True)
    (hub / "models--org--m" / "refs").mkdir()
    (hub / "models--org--m" / "refs" / "4.0bpw").write_text("c1")
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
    (snap / "model-1.safetensors").write_bytes(b"")
    cfg = EngineConfig(name="c", options={"model": "org/m", "revision": "4.0bpw"})
    assert needs(cfg) == [("org/m", "4.0bpw", True)]       # half of it: the rest to fetch
    (snap / "model-2.safetensors").write_bytes(b"")
    assert needs(cfg) == []
    assert needs(cfg.with_options(revision="5.0bpw")) == [("org/m", "5.0bpw", True)]
    assert needs(cfg.with_options(tokenizer="org/tok")) == [("org/tok", "main", False)]
    assert needs(EngineConfig(name="c", options={"model": str(tmp_path)})) == []   # a local path


async def test_an_engine_starts_offline_unless_its_configuration_says(tmp_path):
    from vllm_untwisted.manager import OFFLINE_VAR
    from vllm_untwisted.engine import EngineConfig
    store = Store(tmp_path / "s.db")
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05, shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    store.add(EngineConfig(name="fake", options={"model": "m"}, launcher=(sys.executable, FAKE)))
    store.add(EngineConfig(name="online", options={"model": "m"}, launcher=(sys.executable, FAKE),
                           env={OFFLINE_VAR: "0"}))
    try:
        for name, want in (("fake", "1"), ("online", "0")):
            started = await m.start(name)
            assert started.engine.launched.env[OFFLINE_VAR] == want
            await m.stop()
    finally:
        store.close()
