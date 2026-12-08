"""Requests that name an intent: resolved by handle, started on demand, switched only
when the holder is idle, and answered in the client's own name for the model.

Over real sockets, as for the relay itself. The box is one slot (no slots defined, no
cards known), so a second intent's engine can only start by stopping the first -- the
A-then-B pattern this exists for.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from vllm_untwisted.api.serve import running_server
from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")


@pytest.fixture
def events(tmp_path) -> Path:
    return tmp_path / "events"


@pytest.fixture
async def manager(tmp_path, events):
    store = Store(tmp_path / "s.db")
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    for name, extra in (("a", {}), ("b", {}), ("slow", {"ready_delay": 1.5})):
        store.add(EngineConfig(name=name, launcher=(sys.executable, FAKE), options={
            "model": "m", "events_file": str(events), **extra}))
    store.add_intent("Alpha, for testing", "alpha", "a", description="the first")
    store.add_intent("Beta, for testing", "beta", "b")
    store.add_intent("Slow to start", "slow", "slow")
    yield m
    await m.stop()
    store.close()


@pytest.fixture
async def endpoint(manager):
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield client


def chat(model: str, **controls) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **controls}


def bodies(events: Path) -> list[dict]:
    return [json.loads(line.removeprefix("body ")) for line in events.read_text().splitlines()
            if line.startswith("body ")]


async def test_models_lists_every_intent_running_or_not(endpoint):
    data = (await endpoint.get("/v1/models")).json()["data"]
    assert [m["id"] for m in data] == ["alpha", "beta", "slow"]
    assert data[0]["description"] == "the first"


async def test_a_request_starts_its_intent_and_names_nothing_internal(
        manager, endpoint, events):
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert r.status_code == 200
    engine = next(iter(manager.engines.values()))
    assert engine.intent.handle == "alpha"
    # The engine knew the model by its internal name; the client only ever sees its own.
    assert bodies(events)[-1]["model"] == engine.id
    assert r.json()["model"] == "alpha"


async def test_a_stream_comes_back_in_the_clients_name_and_still_streams(endpoint):
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))  # started
    began, seen = time.monotonic(), []
    async with endpoint.stream("POST", "/v1/chat/completions",
                               json=chat("alpha", stream=True, chunks=5, interval=0.2)) as r:
        async for line in r.aiter_lines():
            if line.startswith("data: {"):
                seen.append((time.monotonic() - began, json.loads(line[6:])["model"]))
    assert {model for _, model in seen} == {"alpha"}
    assert seen[0][0] < 0.6 < seen[-1][0]  # re-framed per event, not buffered


async def test_an_alias_is_answered_in_its_own_name(manager, endpoint):
    iid = manager.store.get_intent("Alpha, for testing").id
    manager.store.change_handle(iid, "alpha-2", keep_old="alias")
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert r.status_code == 200 and r.json()["model"] == "alpha"


async def test_a_retired_handle_says_what_replaced_it(manager, endpoint):
    iid = manager.store.get_intent("Alpha, for testing").id
    manager.store.change_handle(iid, "alpha-2")
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    assert "alpha-2" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_an_unknown_model_or_a_name_is_not_found(manager, endpoint):
    for model in ("nonesuch", "Alpha, for testing", "a"):  # a handle only: not a name
        r = await endpoint.post("/v1/chat/completions", json=chat(model))
        assert r.status_code == 404, model
    assert manager.engines == {}


async def test_with_on_demand_off_nothing_starts(manager, endpoint):
    manager.store.set_setting("on_demand", False)
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_unavailable"
    assert manager.engines == {}


async def test_a_busy_engine_is_not_switched_away_from(manager, endpoint):
    """Alpha was used a moment ago; switching to beta must wait until alpha has been idle
    for `switch_idle_minutes`, and the refusal says who is in the way and when to retry."""
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    r = await endpoint.post("/v1/chat/completions", json=chat("beta"))
    # Retryable, so 429: the status harnesses retry with backoff, honouring Retry-After.
    assert r.status_code == 429 and r.json()["error"]["code"] == "engine_busy"
    assert r.json()["error"]["type"] == "rate_limit_error"
    message = r.json()["error"]["message"]
    assert "'alpha'" in message
    wait = int(r.headers["retry-after"])
    assert 200 < wait <= 300
    # The message says the same thing in words, for a harness that does not read headers.
    assert f"it will be in {wait // 60}m {wait % 60:02d}s" in message
    assert [e.intent.handle for e in manager.engines.values()] == ["alpha"]


async def test_an_idle_engine_is_switched_away_from(manager, endpoint):
    manager.store.set_setting("switch_idle_minutes", 0)
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    r = await endpoint.post("/v1/chat/completions", json=chat("beta"))
    assert r.status_code == 200 and r.json()["model"] == "beta"
    assert [e.intent.handle for e in manager.engines.values()] == ["beta"]


async def test_an_engine_serving_a_request_is_never_switched_away_from(manager, endpoint):
    """Idle for long enough means nothing in flight as well: a long request is use."""
    manager.store.set_setting("switch_idle_minutes", 0)
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    long = asyncio.ensure_future(
        endpoint.post("/v1/chat/completions", json=chat("alpha", delay=1.5)))
    await asyncio.sleep(0.4)
    r = await endpoint.post("/v1/chat/completions", json=chat("beta"))
    assert r.status_code == 429 and r.json()["error"]["code"] == "engine_busy"
    # In use, so its idle clock has not started: a floor, said as one.
    assert "at least" in r.json()["error"]["message"]
    assert (await long).status_code == 200


async def test_requests_wait_for_a_starting_engine_and_start_it_once(manager, endpoint,
                                                                      events):
    results = await asyncio.gather(*(endpoint.post("/v1/chat/completions", json=chat("slow"))
                                     for _ in range(3)))
    assert [r.status_code for r in results] == [200, 200, 200]
    assert len(manager.store.runs("slow")) == 1


async def test_in_flight_and_last_activity_are_tracked(manager, endpoint):
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    engine = next(iter(manager.engines.values()))
    pending = asyncio.ensure_future(
        endpoint.post("/v1/chat/completions", json=chat("alpha", delay=0.8)))
    await asyncio.sleep(0.3)
    assert engine.in_flight == 1 and engine.idle_for() == 0
    await pending
    assert engine.in_flight == 0 and engine.idle_for() < 0.5


@pytest.fixture
def app(manager):
    from vllm_untwisted.api import create_app
    return create_app(manager.store, manager, require_login=False)


async def test_an_idle_engine_is_released(app, manager, endpoint):
    from vllm_untwisted.api.app import release_idle
    iid = manager.store.get_intent("Alpha, for testing").id
    manager.store.update_intent(iid, idle_release_minutes=0.005)  # 0.3 s
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert await release_idle(app) == []  # not idle long enough yet
    await asyncio.sleep(0.5)
    released = await release_idle(app)
    assert len(released) == 1 and manager.engines == {}


async def test_an_engine_with_a_request_in_flight_is_not_released(app, manager, endpoint):
    from vllm_untwisted.api.app import release_idle
    manager.store.set_setting("idle_release_minutes", 0.001)
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    pending = asyncio.ensure_future(
        endpoint.post("/v1/chat/completions", json=chat("alpha", delay=1.0)))
    await asyncio.sleep(0.4)
    assert await release_idle(app) == []
    assert (await pending).status_code == 200


async def test_zero_never_releases(app, manager, endpoint):
    from vllm_untwisted.api.app import release_idle
    manager.store.set_setting("idle_release_minutes", 0.001)
    iid = manager.store.get_intent("Alpha, for testing").id
    manager.store.update_intent(iid, idle_release_minutes=0)  # the intent overrides
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    await asyncio.sleep(0.2)
    assert await release_idle(app) == []
    assert len(manager.engines) == 1


def listed(models: dict, model: str) -> dict:
    return {m["id"]: m for m in models["data"]}[model]


async def test_models_says_an_intents_context_running_or_not(manager, endpoint):
    """While running, the engine's own figure -- `auto` resolved; stopped, the last start's,
    since a harness may well read this while nothing is up."""
    a = manager.store.get("a")
    manager.store.update(a.id, a.config.with_options(max_model_len="auto"))
    assert "max_model_len" not in listed((await endpoint.get("/v1/models")).json(), "alpha")
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert listed((await endpoint.get("/v1/models")).json(), "alpha")["max_model_len"] == 172032
    await manager.stop()
    assert listed((await endpoint.get("/v1/models")).json(), "alpha")["max_model_len"] == 172032


async def test_a_pinned_context_is_known_before_anything_has_run(manager, endpoint):
    b = manager.store.get("b")
    manager.store.update(b.id, b.config.with_options(max_model_len=8192))
    assert listed((await endpoint.get("/v1/models")).json(), "beta")["max_model_len"] == 8192


# -- the default model: kept hot, on standby until asked for -------------------------------

async def until(check, within: float = 15.0):
    deadline = time.monotonic() + within
    while not check():
        assert time.monotonic() < deadline, "never happened"
        await asyncio.sleep(0.05)


def running(manager) -> list[tuple[str, bool]]:
    return [(e.intent.handle, e.standby) for e in manager.live()]


async def test_the_default_model_is_kept_running_and_gives_way_at_once(app, manager, endpoint):
    """Alpha, the default, starts with the slot free -- on standby, so a request for beta
    takes the slot now, not after the switch grace (5 min); and with the slot taken, alpha
    waits for it rather than displacing anything."""
    from vllm_untwisted.api.app import keep_default
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    r = await c.patch("/api/settings", json={"default_intent": "alpha"})        # by handle
    assert r.json()["default_intent"] == manager.store.get_intent("Alpha, for testing").id
    await until(lambda: any(e.state is EngineState.READY for e in manager.live()))
    assert running(manager) == [("alpha", True)]
    r = await endpoint.post("/v1/chat/completions", json=chat("beta"))
    assert r.status_code == 200 and running(manager) == [("beta", False)]
    await asyncio.sleep(10.5)                                   # the card has settled
    assert keep_default(app) is None and running(manager) == [("beta", False)]
    assert (await c.get("/api/settings/default")).json()["why"] == \
        "waiting for a free slot that holds it"
    await c.aclose()


async def test_the_default_model_asked_for_is_switched_like_any_other(app, manager, endpoint):
    from vllm_untwisted.api.app import keep_default, release_idle
    # Released after 0.3 s idle -- set before it starts, which reads it then.
    manager.store.update_intent("Alpha, for testing", idle_release_minutes=0.005)
    manager.store.set_setting("default_intent", manager.store.get_intent("Alpha, for testing").id)
    keep_default(app)
    await until(lambda: any(e.state is EngineState.READY for e in manager.live()))
    assert (await endpoint.post("/v1/chat/completions", json=chat("alpha"))).status_code == 200
    assert running(manager) == [("alpha", False)]
    # In use now: beta waits for the grace, as for any engine used a moment ago.
    assert (await endpoint.post("/v1/chat/completions", json=chat("beta"))).status_code == 429
    # Idle past its release: back on standby, not stopped.
    await asyncio.sleep(0.5)
    assert await release_idle(app) == [] and running(manager) == [("alpha", True)]
    assert (await endpoint.post("/v1/chat/completions", json=chat("beta"))).status_code == 200


async def test_a_default_model_that_fails_to_start_is_not_tried_again_at_once(app, manager):
    from vllm_untwisted.api.app import keep_default
    store = manager.store
    cid = store.add(EngineConfig(name="broken", launcher=(sys.executable, "-c", "raise SystemExit(3)"),
                                 options={"model": "m"}))
    store.add_intent("Broken", "broken", cid)
    store.set_setting("default_intent", store.get_intent("Broken").id)
    first = keep_default(app)
    assert first is not None and first.standby
    await until(lambda: first.state is EngineState.FAILED or not manager.live())
    await until(lambda: not manager.settling(), within=12.0)
    assert keep_default(app) is None
    assert "last start failed" in app.state.keeper["why"]


async def test_a_start_by_hand_takes_the_slot_from_the_default_model(app, manager):
    from vllm_untwisted.api.app import keep_default
    manager.store.set_setting("default_intent", manager.store.get_intent("Alpha, for testing").id)
    keep_default(app)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/api/engines", json={"intent": "Beta, for testing"})
        assert r.status_code == 202, r.text
        assert [h for h, _ in running(manager)] == ["beta"]
        manager.store.delete_intent("Beta, for testing")
    assert manager.store.settings()["default_intent"]       # alpha's, untouched
    manager.store.delete_intent("Alpha, for testing")
    assert manager.store.settings()["default_intent"] == ""  # gone with its model


# -- an engine stopped by hand ----------------------------------------------------------

async def test_a_request_cut_off_by_a_stop_by_hand_is_not_retried_into_a_restart(app, manager, endpoint):
    """Stopped from the Dashboard mid-request: the client is told so with a status SDKs do
    not retry, and a retry anyway does not start it straight back up -- until it is started
    by hand."""
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    [engine] = manager.live()
    pending = asyncio.ensure_future(endpoint.post("/v1/chat/completions", json=chat("alpha", delay=3)))
    await until(lambda: engine.in_flight == 1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post(f"/api/engines/{engine.id}/stop")).status_code == 200
        r = await pending
        assert r.status_code == 410 and r.json()["error"]["code"] == "engine_stopped"
        again = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
        assert again.status_code == 410 and "stopped by hand" in again.json()["error"]["message"]
        assert manager.live() == []
        # Started by hand: held no more, and on demand again after it.
        r = await c.post("/api/engines", json={"intent": "Alpha, for testing"})
        assert r.status_code == 202
    assert (await endpoint.post("/v1/chat/completions", json=chat("alpha"))).status_code == 200


async def test_a_stream_cut_off_by_a_stop_by_hand_says_so(app, manager, endpoint):
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    [engine] = manager.live()
    events = []

    async def read():
        async with endpoint.stream("POST", "/v1/chat/completions",
                                   json=chat("alpha", stream=True, chunks=100, interval=0.1)) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    events.append(line)
    reading = asyncio.ensure_future(read())
    await until(lambda: len(events) >= 3)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.post(f"/api/engines/{engine.id}/stop")
    await asyncio.wait_for(reading, 10)
    assert "engine_stopped" in events[-1]


async def test_models_can_say_a_known_engine_owns_them(manager, endpoint):
    """opencode probes /v1/models only from a server whose models vllm or lmstudio own."""
    owners = lambda r: {m["owned_by"] for m in r.json()["data"]}
    assert owners(await endpoint.get("/v1/models")) == {"untwisted"}
    manager.store.set_setting("models_owned_by", "vllm")
    assert owners(await endpoint.get("/v1/models")) == {"vllm"}
    with pytest.raises(ValueError):
        manager.store.set_setting("models_owned_by", " ")
