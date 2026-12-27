"""Intents run their fits (step 5): a request starts an intent only in a slot it has a fit
for, with the configuration found there -- waiting its turn, retryably, for a fitted slot
in use, and refused for good while it has no fit that holds.

Fits are written straight into the store here: what a fit finds is `test_fit.py`'s
business; where its findings let an intent run is this file's.
"""

import json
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


def cache_lora(cache: Path, repo: str, rank: int) -> None:
    root = cache / f"models--{repo.replace('/', '--')}"
    (root / "snapshots" / "abc123").mkdir(parents=True)
    (root / "snapshots" / "abc123" / "adapter_config.json").write_text(json.dumps({"r": rank}))
    (root / "snapshots" / "abc123" / "adapter_model.safetensors").write_bytes(b"")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("abc123")


@pytest.fixture
async def manager(tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cache_lora(cache, "org/r32-lora", 32)
    cache_lora(cache, "org/r20-lora", 20)   # also the 32 bucket
    cache_lora(cache, "org/r8-lora", 8)
    cache_lora(cache, "org/r64-lora", 64)
    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent("""\
        models:
        - model: 'Org/M'
          quants:
          - name: 'EXL3'
            repo: 'org/m-exl3'
            revisions: '.*bpw'
          loras:
          - {name: 'R32', repo: 'org/r32-lora'}
          - {name: 'R20', repo: 'org/r20-lora'}
          - {name: 'R8', repo: 'org/r8-lora'}
          - {name: 'R64', repo: 'org/r64-lora'}
          sampling_configs:
          - {name: 'Cool', temperature: 0.3}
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


def fitted(store: Store, slot_name: str, *, found: bool = True, intent: str = "Coder",
           lora_rank: int | None = None) -> str | None:
    """A fit of the intent to a slot, as `fit.keep` writes one -- measured with LoRA buffers
    of `lora_rank`, or none."""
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
        "measured": None, "attempts": [], "software": {}, "lora_rank": lora_rank})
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


async def test_a_slot_replaced_takes_its_fit_with_it(manager):
    """A fit for a slot that is gone can never be used again: it goes with the slot, and a
    slot of the same name made since is one to fit afresh."""
    fitted(manager.store, "card0")
    slot = manager.store.get_slot("card0")
    manager.store.delete_slot(slot.id)
    assert manager.store.fits() == []
    manager.store.add_slot("card0", [0], 12.0)
    with pytest.raises(Unfitted, match="fit it first"):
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


# -- a change of modes -------------------------------------------------------------------

def modes(store: Store, *names: str) -> None:
    store.update_intent("Coder", model="Org/M", modes=[(n, None) for n in names])


def holds(manager) -> bool:
    return bool(manager.runnables(manager.store.get_intent("Coder")))


@pytest.mark.parametrize("was, needed, outgrown", [
    (32, 32, False), (32, 16, False), (32, None, False), (None, None, False),
    (32, 64, True), (None, 16, True),
    (32, fit.UNKNOWN, False),   # not judged until a start can say
])
def test_only_a_larger_lora_rank_outgrows_a_fit(was, needed, outgrown):
    assert (fit.lora_outgrown({"lora_rank": was}, needed) is not None) is outgrown


def test_a_fit_from_before_ranks_were_recorded_is_not_judged_on_them():
    assert fit.lora_outgrown({}, 512) is None


async def test_changing_modes_within_the_rank_it_was_fitted_with_keeps_the_fit(manager):
    """Which adapters, how many, templates, sampling: none of it changes what the engine
    allocates, so none of it calls for a refit."""
    modes(manager.store, "R32")
    fitted(manager.store, "card0", lora_rank=32)
    for change in (["R32", "R8"], ["R8"], ["R20", "R8", "Cool"], ["Cool"], []):
        modes(manager.store, *change)
        assert holds(manager), change


async def test_a_mode_needing_a_larger_rank_calls_for_a_refit(manager, endpoint):
    modes(manager.store, "R32")
    fitted(manager.store, "card0", lora_rank=32)
    modes(manager.store, "R32", "R64")
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "intent_unfitted"
    assert "LoRA rank 64, and it was fitted with 32" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_lora_where_the_fit_had_none_calls_for_a_refit(manager):
    fitted(manager.store, "card0")
    modes(manager.store, "Cool")
    assert holds(manager)
    modes(manager.store, "R8")
    assert not holds(manager)


async def test_an_adapter_not_yet_cached_is_judged_when_it_starts(manager, endpoint,
                                                                 monkeypatch):
    """Its rank cannot be read without a download, so the fit is offered -- and the start,
    which has the rank, refuses rather than run something nobody measured."""
    from vllm_untwisted import adapters
    modes(manager.store, "R32")
    fitted(manager.store, "card0", lora_rank=32)
    modes(manager.store, "R64")
    real = adapters.cached_rank
    monkeypatch.setattr(adapters, "cached_rank",
                        lambda entry, cache=None: None if "r64" in entry["repo"]
                        else real(entry, cache))
    assert holds(manager)
    r = await endpoint.post("/v1/chat/completions", json=chat("coder"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_failed"
    assert "rank 64" in r.json()["error"]["message"]
    assert "refit" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_more_room_is_a_chance_to_improve_and_less_is_stale(manager):
    """A slot whose budget grew still runs what was kept -- its share is the card's at
    launch -- and says a refit may find more; one that shrank does not run it."""
    from dataclasses import replace
    fitted(manager.store, "card0")
    [f] = manager.store.fits()
    intent = manager.store.get_intent("Coder")
    slot = manager.store.get_slot("card0")
    grown = fit.assess(f, intent, replace(slot, vram_gib=slot.vram_gib + 2))
    assert grown.stale == [] and any("grew" in b for b in grown.improvable)
    shrunk = fit.assess(f, intent, replace(slot, vram_gib=slot.vram_gib - 2))
    assert any("shrank" in s for s in shrunk.stale)
    moved = fit.assess(f, intent, replace(slot, gpus=(1,)))
    assert moved.stale == ["the slot's cards have changed"]


async def test_fits_of_slots_already_gone_are_swept_away(manager):
    """From a store older than slots taking their fits with them."""
    cid = fitted(manager.store, "card0")
    slot = manager.store.get_slot("card0")
    manager.store.db.execute("DELETE FROM slots WHERE id = ?", (slot.id,))   # as before
    assert manager.store.drop_orphan_fits("whole-box") == 1
    assert manager.store.fits() == [] and manager.store.get(cid) is None


async def test_a_model_starts_where_its_fit_is_most_capable_or_where_it_costs_least(manager):
    """A small slot made for small models, where a fit found the big one too at less
    context: started from nothing, it goes where it is most capable by default; set to
    "smallest", where it leaves the most room for others."""
    store = manager.store
    store.add_slot("little", [1], 6.0)
    for name, context in (("card0", 131072), ("little", 32768)):
        fitted(store, name)
        i = store.get_intent("Coder")
        f = store.get_fit(i.id, store.get_slot(name).id)
        store.put_fit(i.id, f.slot_id, f.config_id, f.tier,
                      {**f.doc, "kept": {"context": context, "kv_cache_dtype": "auto"}})
    order = lambda: [o.slot.name for o, _ in manager.intent_options(store.get_intent("Coder"))]
    assert order()[0] == "card0"
    store.set_setting("placement", "smallest")
    assert order()[0] == "little"
    with pytest.raises(ValueError):
        store.set_setting("placement", "largest")


async def test_a_part_card_fit_from_before_the_hard_cap_is_stale_under_it(manager):
    """Before the budget was a hard cap, a start on part of a card could hold more than its
    share and fit by borrowing: under the cap, refit it. A whole card borrowed nothing; a
    fit measured under the cap borrowed nothing."""
    fitted(manager.store, "card0")
    i = manager.store.get_intent("Coder")
    [f] = manager.store.fits()
    slot = manager.store.get_slot("card0")
    part = {**f.doc, "measured": {"config_yaml": "model: m\ngpu_memory_utilization: 0.473\n"}}
    whole = {**f.doc, "measured": {"config_yaml": "model: m\n"}}
    under = {**part, "software": {"capability.hard_budget": "yes"}}
    from vllm_untwisted.store.db import Fit
    judge = lambda doc, capped: fit.assess(Fit(f.intent_id, f.slot_id, f.config_id, f.tier, doc,
                                                   f.fitted_at), i, slot, budget_capped=capped).stale
    assert any("hard cap" in s for s in judge(part, True))
    assert judge(part, False) == [] and judge(whole, True) == [] and judge(under, True) == []


async def test_what_could_be_started_by_hand_is_each_model_and_its_free_slots(manager):
    from vllm_untwisted.api import create_app
    import httpx
    fitted(manager.store, "card0")
    fitted(manager.store, "card1")
    app = create_app(manager.store, manager, require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        [coder] = [s for s in (await c.get("/api/engines/startable")).json() if s["handle"] == "coder"]
        assert sorted(x["slot"] for x in coder["slots"]) == ["card0", "card1"]
        # card0 taken by something else: only card1 is offered.
        other = manager.reserve("other", slot="card0")
        [coder] = [s for s in (await c.get("/api/engines/startable")).json() if s["handle"] == "coder"]
        assert [x["slot"] for x in coder["slots"]] == ["card1"]
        manager.engines.pop(other.id)


async def test_what_a_fit_kept_has_its_efforts_measured_before_any_start(manager, monkeypatch):
    """So a harness reading /model/info before the request that first starts the intent is
    told them; and measured once for a configuration however many slots keep it."""
    from vllm_untwisted import effort_probe, efforts
    from test_efforts import QWEN4_JINJA
    probes = []

    async def probe(config_text, env, templates, launcher, timeout=300.0):
        probes.append(config_text)
        return {"schema": effort_probe.SCHEMA, "renders": {"": QWEN4_JINJA}}
    monkeypatch.setattr(efforts, "probe", probe)
    intent = manager.store.get_intent("Coder")
    assert manager.efforts_for(intent) is None
    fitted(manager.store, "card0")
    await manager.measure_fitted_efforts(intent, manager.store.get_slot("card0").id)
    assert not manager.engines
    assert manager.efforts_for(intent)[""].levels == ("none", "low", "high", "xhigh")
    assert "max_model_len: 8192" in probes[0]
    # The same configuration kept for another slot is not measured again.
    store = manager.store
    i, slot = store.get_intent("Coder"), store.get_slot("card1")
    store.put_fit(i.id, slot.id, store.get_fit(i.id, store.get_slot("card0").id).config_id,
                  fit.TIER, store.get_fit(i.id, store.get_slot("card0").id).doc)
    await manager.measure_fitted_efforts(intent, slot.id)
    assert len(probes) == 1


async def test_a_fit_whose_efforts_cannot_be_measured_is_not_failed(manager, monkeypatch):
    from vllm_untwisted import efforts

    async def probe(config_text, env, templates, launcher, timeout=300.0):
        raise RuntimeError("the render server exited (1): no such model")
    monkeypatch.setattr(efforts, "probe", probe)
    intent = manager.store.get_intent("Coder")
    fitted(manager.store, "card0")
    await manager.measure_fitted_efforts(intent, manager.store.get_slot("card0").id)
    assert manager.efforts_for(intent) is None
