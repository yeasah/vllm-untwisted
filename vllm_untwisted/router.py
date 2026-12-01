"""One OpenAI-compatible address that outlives the engines behind it.

Clients are configured once, against this, and never against an engine: an engine's port
changes on every start, and a client pointed at one is rewritten on every model change.
When nothing is serving, this answers a coherent 503 in OpenAI's error shape rather than
leaving the client to interpret a refused connection.

Today it relays to the one engine and rewrites nothing. Where a request goes is decided in
one place, `upstream()`, which is given the request it is routing -- the seam the routing
table lands on, with handles and modes resolved there (`docs/design.md`, "The router
applies modes"). Engines listen on loopback only, so this is also the only way in.

Two ways to get a relay wrong pass every smoke test, and this is built around both
(`docs/design.md`, "One container, engines as child processes, one endpoint"):

- **Buffering a stream.** Tokens must reach the client as the engine produces them, not
  in a clump at the end. Bytes are passed on as they arrive, never re-framed.
- **Swallowing a disconnect.** vLLM stops generating when its client goes away; a relay
  that does not pass the departure on leaves the GPU generating for nobody. So the client
  connection is watched for the whole request -- while waiting for the engine to answer
  as well as while streaming -- and on a disconnect the engine connection is closed at
  once. Starlette's `StreamingResponse` is not used because it notices a departed client
  only when it next writes, and through a long prefill nothing is written.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable
from dataclasses import dataclass

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from vllm_untwisted.engine import EngineState
from vllm_untwisted.manager import Manager

log = logging.getLogger(__name__)

#: What a client may reach: inference, and nothing else. An allowlist because vLLM serves
#: dozens of routes -- LoRA loading, sleep and wake, cache resets, weight updates, profiling,
#: RPC into the workers, most of them switched on by `VLLM_SERVER_DEV_MODE` -- and adds
#: more with each release; a blocklist is wrong the day one appears. Retrieving or
#: cancelling a stored response by id stays out until API keys can say whose it is.
#: The categories in `docs/design.md` ("What a client may reach") are what key
#: permissions will be granted in.
ALLOWED = frozenset({
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    ("POST", "/v1/embeddings"),
})

#: Request fields removed before an engine sees them, and why. The rule: a field that
#: reaches past the request into the server -- code it would run, data it would
#: deserialize, hosts it would contact, memory it would commit -- is the appliance's to
#: set, never a client's.
SCRUBBED = {
    # A Jinja template from a client is code run in the server. Once engines trust
    # request templates so modes can apply theirs, this is the only gate.
    "chat_template": "templates come from the catalogue, never from a request",
    # Decoded with torch deserialization: the route to more than one remote-code CVE.
    "prompt_embeds": "serialized tensors are not accepted from clients",
    # Directs the KV connector, which can name other hosts to fetch from.
    "kv_transfer_params": "KV transfer is configured by the appliance",
    # `max_pixels` and friends size the multimodal working set. A configuration is fitted
    # with these set; a client raising them can push the engine past what it was fitted
    # for, and that failure is a mid-session OOM, not a refused request.
    "mm_processor_kwargs": "multimodal sizing is part of the fitted configuration",
    "media_io_kwargs": "multimodal sizing is part of the fitted configuration",
}

#: Keys inside `chat_template_kwargs` that would reach the template renderer as arguments
#: rather than as template variables -- `chat_template` among them, which HF's
#: `apply_chat_template` accepts, and so a second way to supply a template. vLLM rejects
#: both today; removing them here does not depend on every code path keeping that check.
SCRUBBED_TEMPLATE_KWARGS = frozenset({"chat_template", "tokenize"})

#: Connection-level headers, which describe one hop and are not forwarded across it.
#: Content length is recomputed by whoever frames the next hop.
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailer", "transfer-encoding", "upgrade", "host", "content-length",
})

#: No read timeout: a long prompt's prefill produces nothing for as long as it takes, and
#: that silence is normal. Connecting to a local engine that is up takes milliseconds.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)


@dataclass(frozen=True, slots=True)
class Unavailable:
    message: str
    code: str
    retry_after: int | None = None


def openai_error(status: int, message: str, *, type_: str, code: str,
                 headers: dict[str, str] | None = None) -> JSONResponse:
    """An error in the shape OpenAI clients parse, so they show the message rather than a
    generic failure."""
    return JSONResponse({"error": {"message": message, "type": type_, "param": None,
                                   "code": code}}, status_code=status, headers=headers)


class Router:
    def __init__(self, manager: Manager) -> None:
        self.manager = manager
        self.app = Starlette(routes=[
            Route("/health", self.health, methods=["GET"]),
            # Everything, so every refusal is an OpenAI-shaped answer rather than a bare 404.
            Route("/{path:path}", self.relay,
                  methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]),
        ])

    def upstream(self, request: Request) -> str | Unavailable:
        """Where this request goes. Interim, while nothing resolves a client's model: the
        one engine that is ready."""
        live = self.manager.live()
        ready = [e for e in live if e.state is EngineState.READY and e.record is not None]
        if len(ready) == 1:
            return f"http://127.0.0.1:{ready[0].record.port}"
        if len(ready) > 1:
            return Unavailable("several engines are running and nothing yet says which "
                               "this request is for", "engine_ambiguous")
        if any(e.state is EngineState.STARTING for e in live):
            return Unavailable("an engine is starting", "engine_starting", retry_after=5)
        return Unavailable("no engine is running", "engine_unavailable")

    async def health(self, request: Request) -> Response:
        """The router's own liveness, for a container healthcheck. Up whether or not an
        engine is; the engine's state rides along."""
        return JSONResponse({"status": "ok",
                             "engines": {e.id: str(e.state) for e in self.manager.live()}})

    async def relay(self, request: Request) -> Response:
        if (request.method, request.url.path) not in ALLOWED:
            return openai_error(403, f"{request.method} {request.url.path} is not available "
                                "through this endpoint", type_="invalid_request_error",
                                code="endpoint_not_allowed")
        body = await request.body()
        scrubbed: list[str] = []
        if request.method == "POST":
            try:
                body, scrubbed = scrub(body)
            except ValueError as exc:
                return openai_error(400, str(exc), type_="invalid_request_error",
                                    code="invalid_body")
        target = self.upstream(request)
        if isinstance(target, Unavailable):
            headers = ({"Retry-After": str(target.retry_after)}
                       if target.retry_after is not None else None)
            return openai_error(503, target.message, type_="server_error",
                                code=target.code, headers=headers)

        headers = [(k, v) for k, v in request.headers.items()
                   if k.lower() not in HOP_BY_HOP]
        # One connection per request rather than a pool: closing it is how a departed
        # client is passed on, and loopback connects cost nothing worth pooling for.
        client = httpx.AsyncClient(base_url=target, timeout=UPSTREAM_TIMEOUT)
        upstream_request = client.build_request(
            request.method, request.url.path, params=request.url.query or None,
            headers=headers, content=body)

        # Waiting for the engine's answer can take as long as generation does: a request
        # that is not streamed gets no headers until it is finished. Watch the client
        # through that wait too, or a client that gives up keeps the engine busy.
        sending = asyncio.ensure_future(client.send(upstream_request, stream=True))
        gone = asyncio.ensure_future(_disconnected(request.receive))
        try:
            await asyncio.wait({sending, gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            gone.cancel()
        if not sending.done():
            sending.cancel()
            with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
                await sending
            await client.aclose()
            return Response(status_code=499)  # nobody is listening for it
        try:
            upstream = sending.result()
        except httpx.HTTPError as exc:
            await client.aclose()
            return openai_error(503, f"the engine did not answer: {exc}",
                                type_="server_error", code="engine_unavailable")
        return _Relayed(upstream, client, scrubbed)


def scrub(body: bytes) -> tuple[bytes, list[str]]:
    """Remove what a client may not send, and say what was removed.

    The body is always re-serialized, never forwarded as received, so the engine parses
    exactly what was checked -- a duplicate key or an encoding quirk that one JSON parser
    reads differently from another cannot carry a field past this. A body that is not a
    JSON object is refused rather than passed through unchecked.
    """
    try:
        doc = json.loads(body) if body else {}
    except ValueError as exc:
        raise ValueError(f"the request body is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("the request body must be a JSON object")
    removed = [k for k in SCRUBBED if k in doc]
    for k in removed:
        del doc[k]
    kwargs = doc.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        for k in SCRUBBED_TEMPLATE_KWARGS & kwargs.keys():
            del kwargs[k]
            removed.append(f"chat_template_kwargs.{k}")
    return json.dumps(doc, ensure_ascii=False).encode(), removed


class _Relayed(Response):
    """The engine's response, passed on byte for byte as it arrives."""

    def __init__(self, upstream: httpx.Response, client: httpx.AsyncClient,
                 scrubbed: list[str]) -> None:
        self.upstream = upstream
        self.client = client
        self.status_code = upstream.status_code
        self.background = None
        self.raw_headers = [(k.encode("latin-1"), v.encode("latin-1"))
                            for k, v in upstream.headers.multi_items()
                            if k.lower() not in HOP_BY_HOP]
        if scrubbed:
            # Visible without breaking anything: a client that sent a template learns it
            # was not used, rather than wondering why the output ignores it.
            self.raw_headers.append((b"x-untwisted-scrubbed",
                                     ",".join(scrubbed).encode("latin-1")))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def pump() -> None:
            await send({"type": "http.response.start", "status": self.status_code,
                        "headers": self.raw_headers})
            # Raw, not decoded: the bytes and their encoding pass through untouched,
            # and SSE framing is the engine's.
            async for chunk in self.upstream.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        try:
            await _first(pump(), _disconnected(receive))
        except (OSError, httpx.HTTPError) as exc:
            # The client went away mid-write, or the engine did mid-stream. Either way the
            # status is long sent; all that is left is to stop.
            log.info("relay ended early: %s", exc)
        finally:
            await self.upstream.aclose()
            await self.client.aclose()


async def _disconnected(receive: Receive) -> None:
    """Return when the client has gone. Only called once the request body is read, so the
    next message from the server is the disconnect."""
    while (await receive())["type"] != "http.disconnect":
        pass


async def _first(*aws: Awaitable[None]) -> None:
    """Run all, stop at the first to finish, cancel the rest, and raise what it raised."""
    tasks = [asyncio.ensure_future(a) for a in aws]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for task in done:
        if not task.cancelled() and (exc := task.exception()) is not None:
            raise exc
