"""The client-facing endpoint: stable, honest when empty, and transparent in both directions.

Over real sockets throughout. httpx's in-process transport buffers a whole response, so it
can show neither a stream arriving in pieces nor a client hanging up -- the two failures a
relay has that a smoke test does not catch.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from vllm_untwisted.api.serve import running_server
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.router import Router, scrub
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")


@pytest.fixture
def events(tmp_path) -> Path:
    return tmp_path / "events"


@pytest.fixture
async def manager(tmp_path, events):
    store = Store(tmp_path / "s.db")
    manager = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                                shm_root=str(tmp_path)),
                      fingerprint={"test": "1"}, reap_orphans=False, gpus=[])
    store.add(EngineConfig(name="fake", options={"model": "a-model",
                                                 "events_file": str(events)},
                           launcher=(sys.executable, FAKE)))
    yield manager
    await manager.stop()
    store.close()


@pytest.fixture
async def endpoint(manager):
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=10.0) as client:
            yield client


def chat(**controls) -> dict:
    return {"model": "a-model", "messages": [{"role": "user", "content": "hi"}], **controls}


async def recorded(events: Path, what: str, within: float = 3.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if events.exists() and what in events.read_text().split("\n"):
            return True
        await asyncio.sleep(0.05)
    return False


async def test_nothing_running_is_a_coherent_503(endpoint):
    """Not a refused connection: an answer, in the shape OpenAI clients show to people."""
    r = await endpoint.post("/v1/chat/completions", json=chat())
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "engine_unavailable"
    assert (await endpoint.get("/health")).json()["status"] == "ok"


async def test_requests_pass_through(manager, endpoint):
    await manager.start("fake")
    r = await endpoint.post("/v1/chat/completions", json=chat())
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hi"
    assert (await endpoint.get("/v1/models")).json()["data"][0]["id"] == "a-model"


async def test_a_stream_is_relayed_as_it_arrives(manager, endpoint):
    """Ten chunks a fifth of a second apart: the first must arrive long before the last
    is sent, or the relay is buffering."""
    await manager.start("fake")
    began = time.monotonic()
    arrivals = []
    async with endpoint.stream("POST", "/v1/chat/completions",
                               json=chat(stream=True, chunks=10, interval=0.2)) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                arrivals.append(time.monotonic() - began)
    assert len(arrivals) == 11  # ten chunks and [DONE]
    assert arrivals[0] < 1.0 < arrivals[-1]


async def test_a_client_leaving_mid_stream_stops_the_engine_request(manager, endpoint, events):
    """Leaving during a silence -- five seconds between chunks, as a long prefill or a slow
    tool call produces. A relay that notices only when it next writes would keep the
    engine going until then; this one has to pass the departure on at once."""
    await manager.start("fake")
    async with endpoint.stream("POST", "/v1/chat/completions",
                               json=chat(stream=True, chunks=50, interval=5.0)) as r:
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                break  # leave after the first chunk
    assert await recorded(events, "aborted", within=2.0)


async def test_a_client_leaving_before_any_answer_stops_the_engine_request(
        manager, endpoint, events):
    """A request that is not streamed gets no headers until generation finishes, so a
    relay watching only the response would never see this client go."""
    await manager.start("fake")
    with pytest.raises(httpx.ReadTimeout):
        await endpoint.post("/v1/chat/completions", json=chat(delay=10.0), timeout=0.5)
    assert await recorded(events, "aborted")


@pytest.mark.parametrize("method,path", [
    ("POST", "/v1/load_lora_adapter"),   # LoRA administration
    ("POST", "/sleep"),                  # VLLM_SERVER_DEV_MODE
    ("POST", "/collective_rpc"),         # RPC into the workers
    ("POST", "/reset_prefix_cache"),
    ("GET", "/metrics"),
    ("GET", "/server_info"),
    ("POST", "/tokenize"),
    ("GET", "/v1/responses/resp_123"),   # another client's stored response
    ("PUT", "/v1/chat/completions"),     # an allowed path, the wrong method
])
async def test_only_inference_is_reachable(manager, endpoint, events, method, path):
    """An allowlist: vLLM serves dozens of routes and adds more, and anything not
    named is refused -- in OpenAI's error shape, and without the engine seeing it."""
    await manager.start("fake")
    r = await endpoint.request(method, path, json={} if method != "GET" else None)
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "endpoint_not_allowed"
    assert not await recorded(events, f"request {path}", within=0.3)


def bodies(events: Path) -> list[dict]:
    return [json.loads(line.removeprefix("body ")) for line in events.read_text().splitlines()
            if line.startswith("body ")]


async def test_fields_that_reach_into_the_server_are_scrubbed(manager, endpoint, events):
    await manager.start("fake")
    r = await endpoint.post("/v1/chat/completions", json=chat(
        chat_template="{{ cycler.__init__.__globals__ }}",
        chat_template_kwargs={"chat_template": "{{ evil }}", "tokenize": False,
                              "enable_thinking": False},
        prompt_embeds="gASVAAAA",
        kv_transfer_params={"remote_host": "10.0.0.9"},
        mm_processor_kwargs={"max_pixels": 10**9},
        temperature=0.3))
    assert r.status_code == 200
    seen = bodies(events)[-1]
    for field in ("chat_template", "prompt_embeds", "kv_transfer_params",
                  "mm_processor_kwargs"):
        assert field not in seen
    # What is the client's to choose survives.
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["temperature"] == 0.3 and seen["messages"]
    assert set(r.headers["x-untwisted-scrubbed"].split(",")) == {
        "chat_template", "prompt_embeds", "kv_transfer_params", "mm_processor_kwargs",
        "chat_template_kwargs.chat_template", "chat_template_kwargs.tokenize"}


async def test_a_duplicated_key_cannot_carry_a_field_past_the_scrub(manager, endpoint, events):
    """The body is re-serialized, never forwarded as received, so the engine parses only
    what was checked -- whichever copy of a duplicated key its parser would have kept."""
    await manager.start("fake")
    raw = ('{"model": "a-model", "messages": [], "chat_template": "a", '
           '"chat_template": "b"}')
    r = await endpoint.post("/v1/chat/completions", content=raw,
                            headers={"content-type": "application/json"})
    assert r.status_code == 200
    assert "chat_template" not in bodies(events)[-1]


async def test_a_client_cannot_name_cached_media_by_uuid(manager, endpoint, events):
    """vLLM takes a media part's uuid as its cache identity in place of its content's hash,
    and with one given needs no media at all -- so another request's uuid would be served
    that request's image. Removed wherever it is, media still sent."""
    await manager.start("fake")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"},
             "uuid": "theirs"}
    bare = {"type": "image_url", "image_url": None, "uuid": "theirs"}
    nested = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO",
                                                 "uuid": "theirs"}}
    r = await endpoint.post("/v1/chat/completions", json=chat(messages=[
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, image]},
        {"role": "user", "content": [bare, nested]}]))
    assert r.status_code == 200
    seen = bodies(events)[-1]
    assert "uuid" not in json.dumps(seen["messages"])
    assert seen["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png")
    assert r.headers["x-untwisted-scrubbed"] == "content.uuid"


def test_a_responses_input_loses_its_uuids_too():
    doc, removed = scrub(json.dumps({"model": "a-model", "input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:,",
                                      "uuid": "theirs"}]}]}).encode())
    assert removed == ["content.uuid"]
    assert doc["input"][0]["content"][0] == {"type": "input_image", "image_url": "data:,"}


async def test_content_without_a_uuid_is_not_reported_scrubbed(manager, endpoint, events):
    await manager.start("fake")
    r = await endpoint.post("/v1/chat/completions", json=chat(messages=[
        {"role": "user", "content": [{"type": "text", "text": "hi"}]}]))
    assert r.status_code == 200
    assert "x-untwisted-scrubbed" not in r.headers


@pytest.mark.parametrize("part", [
    {"type": "image_embeds", "image_embeds": "gASVAAAA"},
    {"type": "prompt_embeds", "data": "gASVAAAA"},
    {"audio_embeds": "gASVAAAA"},  # no type: vLLM reads a part by its keys
    {"type": "image_pil", "image_pil": None},
])
async def test_serialized_tensor_parts_are_refused(manager, endpoint, events, part):
    await manager.start("fake")
    r = await endpoint.post("/v1/chat/completions", json=chat(messages=[
        {"role": "user", "content": [part]}]))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_body"
    assert "not accepted" in r.json()["error"]["message"]
    assert not await recorded(events, "request /v1/chat/completions", within=0.3)


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b'"a string"'])
async def test_a_body_that_cannot_be_checked_is_refused(manager, endpoint, events, raw):
    await manager.start("fake")
    r = await endpoint.post("/v1/chat/completions", content=raw,
                            headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_body"
    assert not await recorded(events, "request /v1/chat/completions", within=0.3)


async def test_the_address_survives_an_engine_restart(manager, endpoint):
    """The point of the router: clients keep one address while engines come and go,
    each on a port of its own."""
    first_port = (await manager.start("fake")).record.port
    assert (await endpoint.post("/v1/chat/completions", json=chat())).status_code == 200

    await manager.stop()
    assert (await endpoint.post("/v1/chat/completions", json=chat())).status_code == 503

    assert (await manager.start("fake")).record.port != first_port
    assert (await endpoint.post("/v1/chat/completions", json=chat())).status_code == 200


async def test_a_starting_engine_says_so_and_when_to_retry(manager, endpoint):
    """Distinct from nothing running: a client can wait this one out."""
    manager.store.add(EngineConfig(name="slow", options={"model": "a-model", "ready_delay": 2.0},
                                   launcher=(sys.executable, FAKE)))
    starting = asyncio.ensure_future(manager.start("slow"))
    await asyncio.sleep(0.3)
    r = await endpoint.post("/v1/chat/completions", json=chat())
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "engine_starting"
    assert r.headers["retry-after"] == "5"
    await starting


async def test_one_process_serves_the_management_api_and_the_router_apart(manager):
    """Each connection goes to the app for the socket it arrived on, and the management
    app's lifespan -- which stops the engine -- belongs to the one server."""
    import uvicorn

    from vllm_untwisted.api import create_app
    from vllm_untwisted.api.serve import bind, by_listener
    from vllm_untwisted.engine import EngineState

    app = create_app(manager.store, manager, require_login=False)
    management, routing = bind("127.0.0.1", 0), bind("127.0.0.1", 0)
    mport, rport = management.getsockname()[1], routing.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        by_listener(app, {rport: Router(manager).app}), lifespan="on", log_level="warning"))
    serving = asyncio.ensure_future(server.serve(sockets=[management, routing]))
    while not server.started:
        await asyncio.sleep(0.01)

    async with httpx.AsyncClient(timeout=5.0) as c:
        assert (await c.get(f"http://127.0.0.1:{mport}/api/health")).status_code == 200
        assert (await c.get(f"http://127.0.0.1:{mport}/v1/models")).status_code == 404
        # The management API is not reachable through the router, which refuses it as it
        # refuses anything else that is not inference.
        assert (await c.get(f"http://127.0.0.1:{rport}/api/health")).status_code == 403
        assert (await c.get(f"http://127.0.0.1:{rport}/v1/models")).status_code == 503
        await manager.start("fake")
        assert (await c.get(f"http://127.0.0.1:{rport}/v1/models")).status_code == 200

    server.should_exit = True
    await serving
    assert manager.engines == {}
