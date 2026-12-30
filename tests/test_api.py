"""The contract. Everything else is a client of it, including the CLI."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from vllm_untwisted.api import create_app
from vllm_untwisted.api.events import QUEUE_DEPTH, EventBus
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.engine.config import options_from_args
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")
SCRIPT = "# long context\nvllm serve /ckpt/qwen --max-num-seqs 1\n"


@pytest.fixture
def app(tmp_path):
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(
        store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                  shm_root=str(tmp_path)),
        fingerprint={"test": "1"}, gpus=[]), require_login=False)
    yield app
    store.close()


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c
        # The in-process transport never runs the app's lifespan, which is what stops an
        # engine on shutdown -- so a test that fails with a start in flight would leave it
        # for the event loop's own teardown to cancel, and a start cancelled mid-spawn
        # there waits forever on a process exit that loop never delivers. Stop it here,
        # while the loop is still serving, the way the lifespan would.
        await c.post("/api/engines/stop")


def fake_config(*extra: str) -> dict:
    return {"name": "fake", "options": {"model": "a-model", **options_from_args(list(extra))},
            "launcher": [sys.executable, FAKE]}


async def start_and_settle(client: httpx.AsyncClient) -> dict:
    """Start `fake` and return the engine state it settles in, from the event stream.

    Settles on *failed* as well as ready, and fails the test there with the reason. Waiting
    for ready alone turns a start that failed into a test that sits out its whole timeout
    and then a server shutdown around an open stream -- a stall with nothing saying why.
    """
    async def watch() -> dict:
        async with client.stream("GET", "/api/events", timeout=20.0) as stream:
            event = None
            async for line in stream.aiter_lines():
                if line.startswith("event: "):
                    event = line.removeprefix("event: ").strip()
                elif line.startswith("data: ") and event == "engine.state":
                    data = json.loads(line.removeprefix("data: "))
                    if data.get("state") in ("ready", "failed"):
                        return data
        raise AssertionError("stream ended before the engine settled")

    task = asyncio.create_task(watch())
    await asyncio.sleep(0.3)  # subscribe before the start publishes
    await client.post("/api/engines", json={"ref": "fake"})
    data = await asyncio.wait_for(task, timeout=25)
    assert data["state"] == "ready", f"start failed: {data.get('failure_summary')}"
    return data


async def test_health(client):
    assert (await client.get("/api/health")).json() == {"status": "ok"}


async def test_configurations_round_trip_over_http(client):
    r = await client.post("/api/configs", json=fake_config("--max-num-seqs", "1"))
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "draft"
    assert "max_num_seqs: 1\n" in body["rendered"]

    assert (await client.get(f"/api/configs/{body['id']}")).json()["name"] == "fake"
    assert len((await client.get("/api/configs")).json()) == 1


async def test_a_duplicate_name_is_a_conflict(client):
    await client.post("/api/configs", json=fake_config())
    assert (await client.post("/api/configs", json=fake_config())).status_code == 409


async def test_a_missing_configuration_is_a_404(client):
    assert (await client.get("/api/configs/nope")).status_code == 404
    assert (await client.patch("/api/configs/nope", json={"name": "x"})).status_code == 404


async def test_import_takes_content_not_a_path(client):
    """The manager runs in a container and cannot open the caller's files."""
    r = await client.post("/api/configs/import-sh",
                          json={"filename": "/elsewhere/run-x.sh", "content": SCRIPT})
    assert r.json()["added"] == ["long-context"]
    assert (await client.get("/api/configs/long-context")).json()["origin"] == "imported"


async def test_where_a_configuration_came_from_is_recorded(client):
    """A later import has to tell a newer version of the same thing from a collision,
    and the first fact it needs is whether the existing one was imported at all."""
    typed = (await client.post("/api/configs", json=fake_config())).json()
    assert typed["origin"] == "authored"
    added = (await client.post("/api/configs/import-yaml", json={
        "name": "from-file", "content": "model: m\nmax_num_seqs: 1\n"})).json()
    assert added["origin"] == "imported"


async def test_a_dry_run_stores_nothing(client):
    r = await client.post("/api/configs/import-sh",
                          json={"filename": "x.sh", "content": SCRIPT, "dry_run": True})
    assert r.json()["added"] == ["long-context"]
    assert (await client.get("/api/configs")).json() == []


async def test_rename_and_delete(client):
    cid = (await client.post("/api/configs", json=fake_config())).json()["id"]
    assert (await client.patch(f"/api/configs/{cid}",
                               json={"name": "renamed"})).json()["name"] == "renamed"
    assert (await client.delete(f"/api/configs/{cid}")).status_code == 204
    assert (await client.get("/api/configs")).json() == []


async def test_lint_is_served(client):
    await client.post("/api/configs", json={
        "name": "pinned", "options": {"model": "/m", "kv_cache_memory": 123}})
    findings = (await client.get("/api/lint")).json()
    assert findings["pinned"][0]["rule"] == "pinned-kv-cache-memory"


async def test_starting_returns_at_once_rather_than_blocking(client):
    """A cold start is tens of seconds and a fresh container's first is over a minute.
    No caller holds a request open for that."""
    await client.post("/api/configs", json=fake_config("--ready-delay", "1.0"))
    r = await client.post("/api/engines", json={"ref": "fake"})
    assert r.status_code == 202
    assert r.json()["id"].startswith("run_")  # the engine is its run, from the start
    # The engine is demonstrably not up yet.
    engine = (await client.get(f"/api/engines/{r.json()['id']}")).json()
    assert engine["state"] in ("starting", "stopped")
    await client.post("/api/engines/stop")


async def test_the_outcome_arrives_on_the_event_stream(app):
    """Over a real socket, not the in-process transport: httpx's ASGI transport buffers
    a whole response before returning it, so an endpoint that never completes -- which
    is what a stream is -- would hang here forever."""
    from vllm_untwisted.api.serve import running_server

    async with running_server(app) as url, httpx.AsyncClient(base_url=url) as client:
        await client.post("/api/configs", json=fake_config())

        data = await start_and_settle(client)
        assert data["port"] and data["startup_seconds"] > 0
        await client.post("/api/engines/stop")


async def test_the_in_process_transport_cannot_stream(app):
    """Recorded as a test because it is the reason the CLI starts a real server.

    httpx's ASGITransport awaits the application to completion and asserts the response
    is complete before returning. An event stream never completes."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            await asyncio.wait_for(c.get("/api/events"), timeout=2.0)


async def test_a_start_that_needs_a_taken_slot_is_a_conflict(client):
    """A start never stops something to make room: with the box one slot (none
    defined), a second engine has nowhere to go."""
    await client.post("/api/configs", json=fake_config("--ready-delay", "2.0"))
    await client.post("/api/engines", json={"ref": "fake"})
    await asyncio.sleep(0.1)
    r = await client.post("/api/engines", json={"ref": "fake"})
    assert r.status_code == 409 and "in use" in r.json()["detail"]
    await client.post("/api/engines/stop")


async def wait_ready(client) -> dict:
    for _ in range(200):
        ready = [e for e in (await client.get("/api/engines")).json() if e["state"] == "ready"]
        if ready:
            return ready[0]
        await asyncio.sleep(0.05)
    raise AssertionError("no engine became ready")


async def test_a_run_is_recorded_through_the_api(app, client):
    await client.post("/api/configs", json=fake_config())
    await client.post("/api/engines", json={"ref": "fake"})
    engine = await wait_ready(client)
    await client.post("/api/engines/stop")

    runs = (await client.get("/api/configs/fake/runs")).json()
    assert runs[0]["id"] == engine["id"]
    assert len(runs) == 1 and runs[0]["became_ready"]
    assert runs[0]["fingerprint"] == {"test": "1"}
    assert (await client.get("/api/configs/fake")).json()["status"] == "known-good"


async def test_a_slow_subscriber_drops_events_rather_than_growing():
    """A client that stops reading must cost bounded memory. Losing a log line is a
    nuisance; a manager growing until it is killed is an outage."""
    bus = EventBus()
    async with bus.subscribe() as queue:
        for i in range(QUEUE_DEPTH + 50):
            bus.publish("engine.log", line=str(i))
        assert queue.qsize() <= QUEUE_DEPTH
        assert bus.dropped >= 50
        # The newest survived; the oldest went.
        newest = [queue.get_nowait() for _ in range(queue.qsize())][-1]
        assert newest.data["line"] == str(QUEUE_DEPTH + 49)


async def test_unsubscribing_stops_delivery():
    bus = EventBus()
    async with bus.subscribe():
        assert bus.subscribers == 1
    assert bus.subscribers == 0
    bus.publish("engine.log", line="nobody is listening")


async def test_shutting_the_manager_down_stops_the_engine(app):
    """The leak this cost. Engines run in their own session so a stray Ctrl-C at a
    terminal cannot kill a serving engine -- which means nothing but the manager will
    ever stop one, and a manager that exits without doing so leaves a vLLM holding the
    whole GPU."""
    from vllm_untwisted.api.serve import running_server
    from vllm_untwisted.engine import EngineState

    async with running_server(app) as url, httpx.AsyncClient(base_url=url) as client:
        await client.post("/api/configs", json=fake_config())
        await client.post("/api/engines", json={"ref": "fake"})
        engine = await wait_ready(client)
        supervisor = app.state.manager.engines[engine["id"]].supervisor
        assert supervisor.state is EngineState.READY

    # Leaving the context shuts the server down, which runs the lifespan.
    assert supervisor.state is EngineState.STOPPED
    assert app.state.manager.engines == {}


async def test_the_ready_event_carries_what_a_client_would_otherwise_poll_for(app):
    """`docs/design.md`: a client polling for state is the signal that the state belongs
    on the stream. The ready event carries the facts so `run` never asks twice."""
    from vllm_untwisted.api.serve import running_server

    async with running_server(app) as url, httpx.AsyncClient(base_url=url) as client:
        await client.post("/api/configs", json=fake_config())

        data = await start_and_settle(client)

        assert data["facts"]["maximum_concurrency"] == "1.00"
        assert data["compile_state"] is not None
        assert "reclaimed_shm" in data
        await client.post("/api/engines/stop")


async def test_intents_and_slots_over_http(client):
    await client.post("/api/configs", json=fake_config())
    slot = await client.post("/api/slots", json={"name": "card0", "gpus": [0],
                                                 "vram_gib": 15.5})
    assert slot.status_code == 201 and slot.json()["id"].startswith("slot_")

    r = await client.post("/api/intents", json={"name": "Fake, for testing",
                                                "handle": "fake", "configuration": "fake"})
    assert r.status_code == 201
    assert r.json()["configuration"] == "fake" and r.json()["id"].startswith("int_")
    iid = r.json()["id"]
    assert (await client.post("/api/intents", json={
        "name": "other", "handle": "FAKE", "configuration": "fake"})).status_code == 409

    # Administration refers by id or name; a handle is the clients' and only theirs.
    assert (await client.get("/api/intents/fake")).status_code == 404
    r = await client.patch(f"/api/intents/{iid}", json={"handle": "fake2"})
    assert r.json()["former_handles"] == [{"handle": "fake", "kind": "retired"}]
    # The configuration an intent runs cannot be pulled out from under it.
    assert (await client.delete("/api/configs/fake")).status_code == 409


async def test_the_default_priorities_are_the_ones_a_new_intent_starts_with(client):
    from vllm_untwisted import priorities as P
    r = await client.get("/api/priorities/default")
    assert r.status_code == 200
    assert P.from_doc(r.json()) == P.DEFAULT


async def test_settings_over_http(client):
    assert (await client.get("/api/settings")).json()["switch_idle_minutes"] == 5.0
    r = await client.patch("/api/settings", json={"idle_release_minutes": 10})
    assert r.json()["idle_release_minutes"] == 10
    assert (await client.patch("/api/settings", json={"on_demand": "x"})).status_code == 422


async def test_a_stop_is_said_at_once_and_again_when_done(app):
    """An engine takes seconds to go; `stopping` is published as it is asked, so a client
    has something to show in the meantime."""
    from vllm_untwisted.api.serve import running_server

    async with running_server(app) as url, httpx.AsyncClient(base_url=url) as client:
        await client.post("/api/configs", json=fake_config())
        data = await start_and_settle(client)
        async with app.state.events.subscribe() as queue:
            await client.post(f"/api/engines/{data['id']}/stop")
            states = []
            while not queue.empty():
                e = queue.get_nowait()
                if e.type == "engine.state":
                    states.append(e.data["state"])
    assert states == ["stopping", "stopped"]
