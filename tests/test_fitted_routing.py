"""Intents run their fits (step 5): a request starts an intent only in a slot it has a fit
for, with the configuration found there -- waiting its turn, retryably, for a fitted slot
in use, and refused for good while it has no fit that holds.

Fits are written straight into the store here: what a fit finds is `test_fit.py`'s
business; where its findings let an intent run is this file's.
"""

import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import fit
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager, NoRoom, Unfitted
from vllm_untwisted.placement import Gpu
from vllm_untwisted.requirements import Requirements
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")
TWO = [Gpu(0, 16.0), Gpu(1, 16.0)]


@pytest.fixture
async def manager(tmp_path):
    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent("""\
        models:
        - model: 'Org/M'
          quants:
          - name: 'EXL3'
            repo: 'org/m-exl3'
            revisions: '.*bpw'
        """))
    load_shipped(store, path)
    store.add_slot("card0", [0], 15.5)
    store.add_slot("card1", [1], 15.5)
    store.add_intent("Coder", "coder", model="Org/M", requirements=Requirements(
        quant="EXL3", revision="4.0bpw", context=8192))
    # Something else, run by hand, to hold a slot.
    store.add(EngineConfig(name="other", launcher=(sys.executable, FAKE),
                           options={"model": "m"}))
    store.add_intent("Other", "other", "other")
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=TWO)
    yield m
    await m.stop()
    store.close()


@pytest.fixture
async def endpoint(manager):
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield client


def fitted(store: Store, slot_name: str, *, found: bool = True, intent: str = "Coder") -> str | None:
    """A fit of the intent to a slot, as `fit.keep` writes one."""
    i = store.get_intent(intent)
    slot = store.get_slot(slot_name)
    cid = None
    if found:
        cid = store.add(EngineConfig(
            name=f"{i.name} @ {slot.name}", launcher=(sys.executable, FAKE),
            options={"model": "m", "max_model_len": i.requirements.context}),
            origin="derived", derived_by="fit")
    store.put_fit(i.id, slot.id, cid, fit.TIER, {
        "requirements": i.requirements.to_doc(), "need_tokens": i.requirements.context,
        "slot": {"name": slot.name, "gpus": list(slot.gpus), "vram_gib": slot.vram_gib},
        "measured": None, "attempts": [], "software": {}})
    return cid


def chat(model: str) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def slot_of(manager, handle: str) -> str:
    [engine] = [e for e in manager.engines.values() if e.intent and e.intent.handle == handle]
    return engine.slot.name


async def test_an_intent_runs_only_where_it_was_fitted(manager, endpoint):
    # card0 is free and comes first; the intent was fitted to card1 only.
    fitted(manager.store, "card1")
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 200, r.text
    assert slot_of(manager, "coder") == "card1"
    [engine] = manager.engines.values()
    assert engine.entry.name == "Coder @ card1"


async def test_each_slot_runs_the_configuration_found_there(manager, endpoint):
    fitted(manager.store, "card0")
    fitted(manager.store, "card1")
    # Something else holds card0, so the intent runs in card1, with card1's fit.
    assert (await endpoint.post("/v1/chat/completions", json=chat("other"))).status_code == 200
    assert slot_of(manager, "other") == "card0"
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 200, r.text
    engine = next(e for e in manager.engines.values() if e.intent.handle == "coder")
    assert (engine.slot.name, engine.entry.name) == ("card1", "Coder @ card1")


async def test_a_fitted_slot_in_use_is_a_wait_not_a_refusal(manager, endpoint):
    """First come: the request is told when the slot can switch, and nothing holds its
    place -- whoever asks once it can, gets it. A free slot it has no fit for is no use."""
    fitted(manager.store, "card0")
    assert (await endpoint.post("/v1/chat/completions", json=chat("other"))).status_code == 200
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 429, r.text
    assert r.json()["error"]["code"] == "engine_busy"
    assert int(r.headers["retry-after"]) > 0
    assert "'other'" in r.json()["error"]["message"]
    assert [e.intent.handle for e in manager.engines.values()] == ["other"]


async def test_a_fitted_slot_held_by_an_idle_engine_is_switched(manager, endpoint):
    fitted(manager.store, "card0")
    assert (await endpoint.post("/v1/chat/completions", json=chat("other"))).status_code == 200
    for engine in manager.engines.values():
        engine.last_active -= 3600
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 200, r.text
    assert [e.intent.handle for e in manager.engines.values()] == ["coder"]


async def test_a_stale_fit_is_refused_until_refitted(manager, endpoint):
    fitted(manager.store, "card0")
    manager.store.update_intent("Coder", requirements=Requirements(
        quant=manager.store.get_intent("Coder").requirements.quant, revision="4.0bpw",
        context=16384))
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "intent_unfitted"
    assert "requirements have changed" in r.json()["error"]["message"]
    assert "untwisted fit 'Coder'" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_a_slot_resized_since_its_fit_no_longer_runs_it(manager):
    fitted(manager.store, "card0")
    slot = manager.store.get_slot("card0")
    manager.store.delete_slot(slot.id)
    manager.store.add_slot("card0", [0], 12.0)
    with pytest.raises(Unfitted, match="slot"):
        manager.intent_options(manager.store.get_intent("Coder"))


async def test_a_fit_that_found_nothing_says_so(manager, endpoint):
    fitted(manager.store, "card0", found=False)
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "intent_unfitted"
    assert "fits card0" in r.json()["error"]["message"]


async def test_never_fitted_says_to_fit_it(manager, endpoint):
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "intent_unfitted"
    assert "fit it first" in r.json()["error"]["message"]


async def test_models_says_a_fitted_context_before_anything_runs(endpoint, manager):
    fitted(manager.store, "card1")
    [coder] = [m for m in (await endpoint.get("/v1/models")).json()["data"]
               if m["id"] == "coder"]
    assert coder["max_model_len"] == 8192


async def test_a_start_by_hand_goes_to_a_fitted_slot_and_never_displaces(manager):
    fitted(manager.store, "card1")
    intent = manager.store.get_intent("Coder")
    with pytest.raises(NoRoom, match="no fit for slot 'card0'"):
        manager.reserve_intent(intent, slot="card0")
    engine = manager.reserve_intent(intent)
    try:
        assert (engine.slot.name, engine.entry.name) == ("card1", "Coder @ card1")
        with pytest.raises(NoRoom, match="in use"):
            manager.reserve_intent(manager.store.get_intent("Coder"))
    finally:
        manager.engines.pop(engine.id, None)
