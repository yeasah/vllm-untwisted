"""One OpenAI-compatible address that outlives the engines behind it.

Clients are configured once, against this, and never against an engine: an engine's port
changes on every start, and a client pointed at one is rewritten on every model change.
When nothing is serving, this answers a coherent 503 in OpenAI's error shape rather than
leaving the client to interpret a refused connection.

Today it relays to the one engine and rewrites nothing. Where a request goes is decided in
one place, `upstream()`, which is given the request it is routing -- the seam the routing
table lands on, with handles and modes resolved there (`docs/design/router.md`, "The router
applies modes"). Engines listen on loopback only, so this is also the only way in.

Two ways to get a relay wrong pass every smoke test, and this is built around both
(`docs/design/platform.md`, "One container, engines as child processes, one endpoint"):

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
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from vllm_untwisted import efforts, model_info, modes, placement
from vllm_untwisted import facts as F
from vllm_untwisted.engine import EngineState
from vllm_untwisted.manager import Engine, Manager, Unfitted
from vllm_untwisted.store import ApiKey, CatalogueEntry, Intent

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
    # LiteLLM's account of what each model can do (`model_info.py`), answered here: at
    # both paths, as LiteLLM serves it, since harnesses differ in which they ask.
    ("GET", "/model/info"),
    ("GET", "/v1/model/info"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    ("POST", "/v1/embeddings"),
})

MODEL_INFO = frozenset({"/model/info", "/v1/model/info"})

#: Endpoints a request can carry a chat template on in this vLLM. The Responses API renders
#: with the engine's default only, and the Messages API has no field for one.
TEMPLATED = frozenset({"/v1/chat/completions"})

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

#: Where a request's content parts are: chat and Messages `messages`, Responses `input`.
CONTENT = ("messages", "input")

#: Content parts refused outright: serialized tensors, decoded with torch deserialization as
#: `prompt_embeds` is, and a PIL image, which only an in-process caller can mean. vLLM takes
#: them only from an engine started to, and none is; this does not depend on that staying so.
REFUSED_PARTS = frozenset({"image_embeds", "audio_embeds", "video_embeds", "prompt_embeds",
                           "image_pil"})

#: Connection-level headers, which describe one hop and are not forwarded across it.
#: Content length is recomputed by whoever frames the next hop.
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailer", "transfer-encoding", "upgrade", "host", "content-length",
    # The client's key is the router's to check, and goes no further.
    "authorization", "x-api-key",
})

#: No read timeout: a long prompt's prefill produces nothing for as long as it takes, and
#: that silence is normal. Connecting to a local engine that is up takes milliseconds.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)


def openai_error(status: int, message: str, *, type_: str, code: str,
                 headers: dict[str, str] | None = None) -> JSONResponse:
    """An error in the shape OpenAI clients parse, so they show the message rather than a
    generic failure."""
    return JSONResponse({"error": {"message": message, "type": type_, "param": None,
                                   "code": code}}, status_code=status, headers=headers)


@dataclass(frozen=True, slots=True)
class Target:
    url: str
    engine: Engine | None = None
    #: (what the engine calls the model, what the client called it). Requests are
    #: rewritten to the first and responses back to the second, so neither name crosses.
    rename: tuple[str, str] | None = None
    #: The mode the client named, whose defaults apply.
    mode: CatalogueEntry | None = None


def presented_key(request: Request) -> str | None:
    """The key a client sent: as a bearer token, as OpenAI's clients do, or in `x-api-key`,
    as Anthropic's do."""
    bearer = request.headers.get("authorization", "")
    if bearer[:7].lower() == "bearer ":
        return bearer[7:].strip() or None
    return request.headers.get("x-api-key") or None


class Router:
    def __init__(self, manager: Manager, *,
                 start: Callable[[Engine], object] | None = None,
                 stop: Callable[[str], Awaitable[None]] | None = None,
                 keys: Callable[[], bool] | None = None) -> None:
        self.manager = manager
        self.store = manager.store
        #: Whether a request needs a key now (`router_requires_key`); never, without one.
        self._keys = keys or (lambda: False)
        #: How an engine is started and stopped on a request's account. The management
        #: app passes its own, which publish on the event stream as a person's would.
        self._start = start or self._launch
        self._launches: set[asyncio.Task] = set()
        self._stop = stop or (lambda engine_id: manager.stop(engine_id))
        #: Held while deciding what a request starts or stops, so two requests cannot both
        #: find the same slot free, or both stop the same engine.
        self._deciding = asyncio.Lock()
        self.app = Starlette(routes=[
            Route("/health", self.health, methods=["GET"]),
            # Everything, so every refusal is an OpenAI-shaped answer rather than a bare 404.
            Route("/{path:path}", self.relay,
                  methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]),
        ])

    def _launch(self, engine: Engine) -> asyncio.Task:
        # Held, so the task cannot be collected while it runs.
        task = asyncio.ensure_future(self.manager.launch(engine))
        self._launches.add(task)
        task.add_done_callback(self._launches.discard)
        # A failed launch is reported by the engine's state to whoever is waiting on it;
        # retrieved here so it is not also reported as an exception nobody looked at.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return task

    async def health(self, request: Request) -> Response:
        """The router's own liveness, for a container healthcheck. Up whether or not an
        engine is; the engines' states ride along."""
        return JSONResponse({"status": "ok",
                             "engines": {e.id: str(e.state) for e in self.manager.live()}})

    def models(self, key: ApiKey | None = None, user_agent: str | None = None) -> Response:
        """What a client may ask for: every intent's handle, running or not -- of those its
        key may use. Availability is the appliance's to arrange, not something a client
        should have to watch. With what LiteLLM lists inline beside each (`model_info`)."""
        data = []
        owner = str(self.store.settings()["models_owned_by"])
        for intent, mode, name in self._listed(key):
            served = self._served(intent, mode)
            share, cap = self._output_budget(intent)
            described = mode.description if mode is not None else intent.description
            data.append({"id": name, "object": "model", "created": 0, "owned_by": owner,
                         # As vLLM lists a LoRA: under the model it runs on.
                         **({"parent": intent.handle} if mode is not None else {}),
                         **({"max_model_len": served.context} if served.context else {}),
                         **({"description": described} if described else {}),
                         # Said up front, not only when a request is refused: a harness
                         # can usually be pointed at chat completions instead.
                         **({"endpoints": list(served.endpoints)}
                            if served.endpoints != model_info.ENDPOINTS else {}),
                         **model_info.inline(served, share=share, cap=cap,
                                             user_agent=user_agent)})
        return JSONResponse({"object": "list", "data": data})

    def model_info(self, key: ApiKey | None = None, user_agent: str | None = None) -> Response:
        """LiteLLM's `/model/info`: what each model can do, in the shape harnesses that
        configure themselves from it read (`model_info.py`)."""
        data = []
        for intent, mode, name in self._listed(key):
            share, cap = self._output_budget(intent)
            data.append(model_info.entry(name, self._served(intent, mode), share=share,
                                         cap=cap, user_agent=user_agent))
        return JSONResponse({"data": data})

    def _listed(self, key: ApiKey | None):
        """Each model a key may name: an intent, then each of its modes -- as (intent,
        mode entry or None, the name a client sends)."""
        for intent in self.store.intents():
            if key is not None and key.models is not None and intent.id not in key.models:
                continue
            yield intent, None, intent.handle
            for link in intent.modes:
                mode = self.store.get_entry(link.mode_id)
                if mode is not None:
                    yield intent, mode, f"{intent.handle}:{link.as_}"

    def _output_budget(self, intent: Intent) -> tuple[float, int]:
        settings = self.store.settings()
        own = intent.output or {}
        return (float(own.get("share", settings["output_share"])),
                int(own.get("cap", settings["output_cap"])))

    def _served(self, intent: Intent, mode: CatalogueEntry | None) -> model_info.Served:
        """What a model is served with: from its engine's configuration while one runs,
        else from the configuration it would run."""
        engine = self.manager.engine_for(intent)
        config = engine.launched if engine is not None and engine.launched else None
        if config is None:
            runnable = self.manager.runnables(intent)
            config = runnable[0].entry.config if runnable else None
        options = dict(config.options) if config is not None else {}
        facts = None
        if isinstance(options.get("model"), str):
            facts = self.store.model_facts(options["model"],
                                           str(options.get("revision") or "main"))
        template = (mode.doc.get("chat_template") if mode is not None else None) or ""
        found = self.manager.efforts_for(intent)
        return model_info.Served(
            context=self._context_of(intent),
            tools=bool(options.get("enable_auto_tool_choice") and options.get("tool_call_parser")),
            vision=model_info.vision_served(
                options, F.multimodal(facts["facts"]) if facts else None),
            reasoning=bool(options.get("reasoning_parser")),
            efforts=found.get(template) if found else None,
            default_effort=mode.doc.get("default_reasoning") if mode is not None else None,
            endpoints=(tuple(sorted(TEMPLATED))
                       if mode is not None and mode.doc.get("chat_template")
                       else model_info.ENDPOINTS))

    def _context_of(self, intent: Intent) -> int | None:
        """An intent's context length: its engine's, while one runs; otherwise what what it
        would run pins, or failing that -- `auto` -- what the last start resolved it to. A
        harness reading this may well do so while nothing is running. Fitted slots all pin
        the intent's context, so any of them answers."""
        engine = self.manager.engine_for(intent)
        if engine is not None and engine.max_model_len:
            return engine.max_model_len
        runnable = self.manager.runnables(intent)
        if not runnable:
            return None
        entry = runnable[0].entry
        pinned = entry.config.option("max_model_len")
        if isinstance(pinned, int):
            return pinned
        for run in self.store.runs(entry.id, limit=20):
            if run.facts.get("max_model_len"):
                return int(run.facts["max_model_len"])
        return None

    def _key(self, request: Request) -> ApiKey | Response | None:
        """The key the request came with, None where none is needed, or the refusal."""
        if not self._keys():
            return None
        secret = presented_key(request)
        key = self.store.key_for(secret, "serve") if secret else None
        if key is None:
            return openai_error(
                401, "an API key is required: send it as a bearer token" if not secret
                else "that API key is not valid, or is disabled", type_="invalid_request_error",
                code="invalid_api_key", headers={"WWW-Authenticate": "Bearer"})
        return key

    async def relay(self, request: Request) -> Response:
        key = self._key(request)
        if isinstance(key, Response):
            return key
        request.state.key = key
        if (request.method, request.url.path) not in ALLOWED:
            return openai_error(403, f"{request.method} {request.url.path} is not available "
                                "through this endpoint", type_="invalid_request_error",
                                code="endpoint_not_allowed")
        if request.url.path == "/v1/models" and self.store.intents():
            return self.models(key, request.headers.get("user-agent"))
        if request.url.path in MODEL_INFO:
            return self.model_info(key, request.headers.get("user-agent"))
        body = await request.body()
        doc: dict = {}
        scrubbed: list[str] = []
        if request.method == "POST":
            try:
                doc, scrubbed = scrub(body)
            except ValueError as exc:
                return openai_error(400, str(exc), type_="invalid_request_error",
                                    code="invalid_body")
        target = await self.route(request, doc)
        if isinstance(target, Response):
            return target
        applied: list[str] = []
        if request.method == "POST":
            if target.rename is not None:
                doc["model"] = target.rename[0]
            if target.mode is not None:
                applied = self._apply(target.mode, doc, request.url.path, target.engine)
            if target.engine is not None and target.engine.efforts:
                # After the mode's own default effort, which may be one it lacks as well.
                template = (target.mode.doc.get("chat_template")
                            if target.mode is not None else None) or ""
                found = target.engine.efforts.get(template)
                if found is not None:
                    applied += efforts.rewrite_request(doc, request.url.path, found)
            body = json.dumps(doc, ensure_ascii=False).encode()
        engine = target.engine
        if engine is not None:
            engine.in_flight += 1
        try:
            return await self._send(request, target, body, scrubbed, applied)
        except BaseException:
            _finished(engine)
            raise

    async def route(self, request: Request, doc: dict) -> Target | Response:
        """Where this request goes, starting an engine for it if need be."""
        key: ApiKey | None = getattr(request.state, "key", None)
        if not self.store.intents():
            # Nothing resolves by handle yet: relay to the one engine that is ready, which
            # is how a store with only configurations, started by hand, is used -- by a key
            # for every model, since there is none to restrict it to.
            if key is not None and key.models is not None:
                return _not_found("this key may use no model here")
            return self._only_engine()
        model = doc.get("model")
        if not isinstance(model, str) or not model:
            return openai_error(400, "a model is required", type_="invalid_request_error",
                                code="model_required")
        found = self.store.resolve(model)
        # One the key may not use is one that does not exist, as far as it is concerned.
        if found is None or (key is not None and key.models is not None
                             and found.intent.id not in key.models):
            return _not_found(f"the model {model!r} does not exist")
        if found.via == "retired":
            return _not_found(f"the model {model!r} has been renamed to "
                              f"{found.intent.handle!r}")
        mode = None
        if found.mode is not None:
            mode = self.store.get_entry(found.mode.mode_id)
            if mode is None:
                return _not_found(f"the mode in {model!r} no longer exists")
            if mode.doc.get("chat_template") and request.url.path not in TEMPLATED:
                # Refused rather than served under the engine's own template, which would
                # be the mode in name only. Before anything is started for it.
                return openai_error(
                    400, f"{model!r} is applied through its chat template, which only "
                    f"{', '.join(sorted(TEMPLATED))} can carry", type_="invalid_request_error",
                    code="template_unsupported")
        engine = await self._engine_for(found.intent, request)
        if isinstance(engine, Response):
            return engine
        if mode is not None and mode.doc.get("chat_template") and \
                mode.doc["chat_template"] not in engine.templates:
            # Never served without it: that would be the mode in name only.
            return openai_error(503, f"the template {model!r} is applied through is not "
                                "available", type_="server_error", code="template_missing")
        # A mode with a LoRA names the adapter, which the engine was started with under
        # its catalogue id; otherwise the base model, served under the engine's id.
        internal = mode.doc["lora"] if mode is not None and mode.doc.get("lora") else engine.id
        return Target(f"http://127.0.0.1:{engine.record.port}", engine,
                      rename=(internal, model), mode=mode)

    def _apply(self, mode: CatalogueEntry, doc: dict, path: str,
               engine: Engine) -> list[str]:
        sampling = None
        if mode.doc.get("sampling"):
            entry = self.store.get_entry(mode.doc["sampling"])
            sampling = entry.doc if entry is not None else None
        applied = modes.apply(doc, path, sampling=sampling,
                              reasoning=mode.doc.get("default_reasoning"))
        if mode.doc.get("chat_template"):
            # Enforced, not a default: set on a document the client's template has already
            # been scrubbed from, so this is the only template the engine sees.
            text = engine.templates.get(mode.doc["chat_template"])
            if text is not None:
                doc["chat_template"] = text
                applied.append("chat_template")
        return applied

    async def _engine_for(self, intent: Intent, request: Request) -> Engine | Response:
        async with self._deciding:
            engine = self.manager.engine_for(intent)
            if engine is None:
                engine = await self._place(intent)
                if isinstance(engine, Response):
                    return engine
            # Asked for: the default model is in use now, and switched like any other.
            engine.standby = False
        if engine.state is EngineState.STARTING:
            # Hold the request while the engine starts -- watching the client, since a
            # start is tens of seconds and a client that gives up should not be waited
            # for. The engine starts regardless: someone asked for it.
            async def settled() -> None:
                while engine.state is EngineState.STARTING:
                    await asyncio.sleep(0.05)
            waiting = asyncio.ensure_future(settled())
            gone = asyncio.ensure_future(_disconnected(request.receive))
            try:
                await asyncio.wait({waiting, gone}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (waiting, gone):
                    task.cancel()
            if not waiting.done() or waiting.cancelled():
                return Response(status_code=499)
        if engine.state is not EngineState.READY or engine.record is None:
            failure = engine.record.failure if engine.record else None
            why = engine.error or (failure.summary if failure else str(engine.state))
            return openai_error(503, f"{intent.handle!r} did not start: {why}",
                                type_="server_error", code="engine_failed")
        return engine

    async def _place(self, intent: Intent) -> Engine | Response:
        """Start an intent's engine: in a free slot, or in one whose holders have been
        idle long enough to switch (`docs/design/engines.md`, "Engines swap"). Called with the
        decision lock held."""
        settings = self.store.settings()
        if held := self.manager.held_for(intent):
            # Not retryable, so that a client retrying what the stop cut off gives up
            # rather than starting it straight back up.
            return _stopped(f"{intent.handle!r} was stopped by hand; it starts on demand "
                            f"again in {_duration(held)}, or when started from the Dashboard")
        if not settings["on_demand"]:
            return openai_error(503, f"{intent.handle!r} is not running, and starting on "
                                "demand is off", type_="server_error",
                                code="engine_unavailable")
        try:
            # Each slot it can run in, with the configuration that runs there: fitted
            # slots, or anywhere a hand-linked configuration fits.
            pairs = self.manager.intent_options(intent)
        except Unfitted as exc:
            # Not retryable: something has to be done first, and the message says what.
            return openai_error(503, str(exc), type_="server_error", code="intent_unfitted")
        if not pairs:
            runnable = self.manager.runnables(intent)
            why = "; ".join(r for x in runnable for r in placement.reasons(
                placement.need(x.entry.config), self.manager.slots(), self.manager.gpus))
            return openai_error(503, f"{intent.handle!r} fits no slot this box has"
                                + (f": {why}" if why else ""),
                                type_="server_error", code="engine_unfit")
        opts = [o for o, _ in pairs]
        config_in = {o.slot.id: entry for o, entry in pairs}
        chosen = next((o for o in opts if o.free), None)
        if chosen is None:
            threshold = float(settings["switch_idle_minutes"]) * 60
            for option in opts:
                holders = self._holders(option)
                if all(_switchable(e, threshold) for e in holders):
                    chosen = option
                    break
            if chosen is None:
                holders = self._holders(opts[0])
                # Exact for a holder idle now; for one serving or starting, its idle clock
                # has not begun, so the whole window is a floor rather than an answer.
                # A fit's trial is never switched, so no wait is exact while one holds it.
                exact = all(_idle(e) and not e.trial for e in holders)
                wait = max([threshold - e.idle_for() if _idle(e) else threshold
                            for e in holders], default=0.0)
                wait = max(1, math.ceil(wait))
                names = ", ".join(sorted(_name(e) for e in holders))
                when = (f"it will be in {_duration(wait)}" if exact
                        else f"that is at least {_duration(wait)} away, since it is in use")
                return _retry_later(
                    f"{intent.handle!r} needs a slot in use by {names}, which has not been "
                    f"idle long enough to switch; {when}", "engine_busy", wait)
            for holder in self._holders(chosen):
                await self._stop(holder.id)
        engine = self.manager.reserve(config_in[chosen.slot.id].id,
                                      slot=chosen.slot.id or None, intent=intent)
        self._start(engine)
        return engine

    def _holders(self, option: placement.Option) -> list[Engine]:
        return [e for e in self.manager.live() if e.slot.id in option.displaced]

    def _only_engine(self) -> Target | Response:
        live = [e for e in self.manager.live() if not e.trial]
        ready = [e for e in live if e.state is EngineState.READY and e.record is not None]
        if len(ready) == 1:
            return Target(f"http://127.0.0.1:{ready[0].record.port}", ready[0])
        if len(ready) > 1:
            return _unavailable("several engines are running and no intent names which "
                                "this request is for", "engine_ambiguous")
        if any(e.state is EngineState.STARTING for e in live):
            return _retry_later("an engine is starting; retry in a few seconds",
                                "engine_starting", 5)
        return _unavailable("no engine is running", "engine_unavailable")

    async def _send(self, request: Request, target: Target, body: bytes,
                    scrubbed: list[str], applied: list[str]) -> Response:
        engine = target.engine
        headers = [(k, v) for k, v in request.headers.items()
                   if k.lower() not in HOP_BY_HOP]
        # One connection per request rather than a pool: closing it is how a departed
        # client is passed on, and loopback connects cost nothing worth pooling for.
        client = httpx.AsyncClient(base_url=target.url, timeout=UPSTREAM_TIMEOUT)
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
            _finished(engine)
            return Response(status_code=499)  # nobody is listening for it
        try:
            upstream = sending.result()
        except httpx.HTTPError as exc:
            await client.aclose()
            _finished(engine)
            if engine is not None and engine.stopped_by_hand:
                return _stopped("the engine serving this request was stopped by hand")
            return openai_error(503, f"the engine did not answer: {exc}",
                                type_="server_error", code="engine_unavailable")
        return _Relayed(upstream, client, scrubbed, rename=target.rename,
                        applied=applied, done=lambda: _finished(engine),
                        stopped=lambda: engine is not None and engine.stopped_by_hand)


def _finished(engine: Engine | None) -> None:
    if engine is not None:
        engine.in_flight = max(0, engine.in_flight - 1)
        engine.last_active = time.monotonic()


def _idle(engine: Engine) -> bool:
    return engine.state is EngineState.READY and engine.in_flight == 0


def _switchable(engine: Engine, threshold: float) -> bool:
    """Whether a request for something else may stop this engine: serving nothing now,
    and nothing for `threshold` seconds. A starting engine is never switchable -- someone
    is waiting for it. Nor is a fit's trial: it is being measured, and stops by itself.
    The default model on standby always is, starting or not: nobody has asked for it."""
    if engine.standby and engine.in_flight == 0:
        return True
    return not engine.trial and _idle(engine) and engine.idle_for() >= threshold


def _duration(seconds: float) -> str:
    seconds = int(math.ceil(seconds))
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _name(engine: Engine) -> str:
    name = repr(engine.intent.handle) if engine.intent else repr(engine.entry.name)
    return f"a fit of {name}" if engine.trial else name


def _not_found(message: str) -> Response:
    return openai_error(404, message, type_="invalid_request_error", code="model_not_found")


def _stopped(message: str) -> Response:
    """A request cut off -- or refused -- because someone stopped its engine: 410, which
    the OpenAI and Anthropic SDKs do not retry (they retry 408, 409, 429 and 5xx)."""
    return openai_error(410, message, type_="invalid_request_error", code="engine_stopped")


def _retry_later(message: str, code: str, seconds: int) -> Response:
    """A refusal that a retry after `seconds` can succeed past.

    429 rather than 503, though nothing is being rate-limited: what matters to a client is
    whether to try again, and harnesses agree on that for 429 -- the OpenAI SDKs and most
    tools built on them retry it with backoff and honour Retry-After -- where 503 is
    treated as fatal by enough of them to matter. 503 is kept for refusals a retry cannot
    get past without someone acting: starting on demand switched off, no slot that fits, an
    engine that failed, a template that is missing.
    """
    return openai_error(429, message, type_="rate_limit_error", code=code,
                        headers={"Retry-After": str(seconds)})


def _unavailable(message: str, code: str, retry_after: int | None = None) -> Response:
    return openai_error(503, message, type_="server_error", code=code,
                        headers=None if retry_after is None
                        else {"Retry-After": str(retry_after)})


def scrub(body: bytes) -> tuple[dict, list[str]]:
    """Remove what a client may not send, and say what was removed.

    The body is always re-serialized from this document, never forwarded as received, so
    the engine parses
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
    # Every one scrubbed, so not `any` over a generator, which would stop at the first.
    if [k for k in CONTENT if k in doc and _scrub_parts(doc[k])]:
        removed.append("content.uuid")
    return doc, removed


def _scrub_parts(value) -> bool:
    """Remove every `uuid` from a request's content, anywhere in it, and refuse the part
    types no client may send; whether a uuid was removed.

    A media part's `uuid` is its identity in vLLM's processor, encoder and prefix caches *in
    place of* its content's hash, and with one given the part need carry no media at all --
    so a client naming another request's uuid is served that request's image, or overrides
    what it means. Anywhere, not only at a part's top level: nothing in these APIs' content
    is called `uuid` otherwise, and a parser that looks one level further down is then no
    way round this.
    """
    found = False
    if isinstance(value, dict):
        # By type, and by key: vLLM reads a part by its keys alone when it has no type.
        refused = sorted(REFUSED_PARTS & ({value.get("type")} | value.keys()))
        if refused:
            raise ValueError(f"{refused[0]} content parts are not accepted from clients")
        found = "uuid" in value
        value.pop("uuid", None)
        for v in value.values():
            found = _scrub_parts(v) or found
    elif isinstance(value, list):
        for v in value:
            found = _scrub_parts(v) or found
    return found


class _Relayed(Response):
    """The engine's response, passed on as it arrives -- byte for byte, or with the model's
    name put back to what the client sent: an SSE stream one event at a time, so it stays
    a stream; a JSON body whole, since it arrives whole."""

    def __init__(self, upstream: httpx.Response, client: httpx.AsyncClient,
                 scrubbed: list[str], *, rename: tuple[str, str] | None = None,
                 applied: list[str] = (),
                 done: Callable[[], None] = lambda: None,
                 stopped: Callable[[], bool] = lambda: False) -> None:
        self.upstream = upstream
        #: Whether the engine was stopped by hand: a stream it cut off ends with an error
        #: event saying so, rather than just ending.
        self.stopped = stopped
        self.client = client
        self.rename = rename
        self.done = done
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
        if applied:
            # Likewise what the mode filled in, so a surprising temperature has a source.
            self.raw_headers.append((b"x-untwisted-applied",
                                     ",".join(applied).encode("latin-1")))

    async def _say_stopped(self, body) -> bool:
        """End a stream its engine's stop by hand cut off with an error event saying so, as
        an OpenAI stream reports an error. Whether it did."""
        if not (self.stopped()
                and "event-stream" in self.upstream.headers.get("content-type", "")):
            return False
        error = {"error": {"message": "the engine serving this request was stopped by hand",
                           "type": "invalid_request_error", "code": "engine_stopped"}}
        await body(f"data: {json.dumps(error)}\n\n".encode())
        return True

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def body(chunk: bytes) -> None:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})

        async def pump() -> None:
            await send({"type": "http.response.start", "status": self.status_code,
                        "headers": self.raw_headers})
            kind = self.upstream.headers.get("content-type", "")
            # Rewritten only when it can be read: an encoded body passes untouched.
            readable = "content-encoding" not in self.upstream.headers
            if self.rename and readable and kind.startswith("text/event-stream"):
                pending = b""
                async for chunk in self.upstream.aiter_raw():
                    pending += chunk
                    while (end := pending.find(b"\n\n")) >= 0:
                        event, pending = pending[:end + 2], pending[end + 2:]
                        await body(rename_event(event, *self.rename))
                if pending:
                    await body(rename_event(pending, *self.rename))
            elif self.rename and readable and "json" in kind:
                await body(rename_json(await self.upstream.aread(), *self.rename))
            else:
                # Raw, not decoded: the bytes and their encoding pass through untouched.
                async for chunk in self.upstream.aiter_raw():
                    await body(chunk)
            # An engine stopped by hand may close its stream cleanly: ended, not finished.
            await self._say_stopped(body)
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        try:
            await _first(pump(), _disconnected(receive))
        except (OSError, httpx.HTTPError) as exc:
            # The client went away mid-write, or the engine did mid-stream. Either way the
            # status is long sent; all that is left is to stop -- saying why, in the
            # stream's own terms, if the engine was stopped by hand.
            log.info("relay ended early: %s", exc)
            with contextlib.suppress(Exception):
                if await self._say_stopped(body):
                    await send({"type": "http.response.body", "body": b"",
                                "more_body": False})
        finally:
            await self.upstream.aclose()
            await self.client.aclose()
            self.done()


def _renamed(value, internal: str, external: str):
    if isinstance(value, dict):
        return {k: (external if k == "model" and v == internal
                    else _renamed(v, internal, external)) for k, v in value.items()}
    if isinstance(value, list):
        return [_renamed(v, internal, external) for v in value]
    return value


def rename_json(raw: bytes, internal: str, external: str) -> bytes:
    """Every `model` naming the engine's internal name, anywhere in the document, put back
    to the client's -- the Responses and Messages APIs nest theirs."""
    try:
        doc = json.loads(raw)
    except ValueError:
        return raw
    # Compact, as vLLM writes them: the client gets what the engine sent, one name changed.
    return json.dumps(_renamed(doc, internal, external), ensure_ascii=False,
                      separators=(",", ":")).encode()


def rename_event(event: bytes, internal: str, external: str) -> bytes:
    lines = []
    for line in event.split(b"\n"):
        if line.startswith(b"data:"):
            payload = line[5:].lstrip(b" ")
            if payload and payload != b"[DONE]":
                line = b"data: " + rename_json(payload, internal, external)
        lines.append(line)
    return b"\n".join(lines)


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
