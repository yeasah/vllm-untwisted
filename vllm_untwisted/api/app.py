"""The one contract everything else speaks.

The rule this file exists to keep: **the manager has no internal path that bypasses its
own API.** The CLI is a client of these endpoints, not a second implementation, and when
a frontend arrives it gets the same ones. Without that, the UI grows privileged access,
the CLI never catches up, and maintaining both becomes the tax the arrangement was
supposed to avoid.

Starting an engine is a background task rather than a blocking POST. A cold start is
tens of seconds and a fresh container's first start is over a minute; no caller should
hold a request open for that, and a UI certainly cannot. So `POST /api/engine/start`
returns immediately and the outcome arrives on the event stream -- which is also the
reason the stream exists.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path

import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from vllm_untwisted.api.events import CLOSED, EventBus
from vllm_untwisted.api.models import (
    ConfigIn,
    ConfigOut,
    EngineOut,
    FindingOut,
    ImportShIn,
    ImportShOut,
    ImportYamlIn,
    IntentIn,
    IntentOut,
    IntentPatch,
    SlotIn,
    SlotOut,
    RenameIn,
    RunOut,
    StartIn,
)
from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import ConfigEntry, Store
from vllm_untwisted.store.db import RunRecord
from dataclasses import asdict

from vllm_untwisted.store.lint import lint
from vllm_untwisted.store.shell import parse_text


def _config_out(entry: ConfigEntry) -> ConfigOut:
    return ConfigOut(
        id=entry.id, name=entry.name, status=entry.status, origin=entry.origin,
        description=entry.description, run_count=entry.run_count, created_at=entry.created_at,
        rendered=entry.config.render(), doc=entry.config.to_doc(),
    )


def _run_out(run: RunRecord) -> RunOut:
    return RunOut(
        id=run.id, started_at=run.started_at, outcome=run.outcome,
        became_ready=run.became_ready, failure_kind=run.failure_kind,
        startup_seconds=run.startup_seconds, compile_state=run.compile_state,
        facts=run.facts, fingerprint=run.fingerprint,
    )


def _add(app: FastAPI, config: EngineConfig, description: str | None,
         origin: str = "authored") -> ConfigOut:
    try:
        cid = app.state.store.add(config, description=description, origin=origin)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    app.state.events.publish("config.added", id=cid, name=config.name)
    return _config_out(app.state.store.get(cid))


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    """Stop the engine when the manager goes away.

    Not optional, and not something the operating system will do for us: engines are
    spawned with `start_new_session=True` so a stray Ctrl-C at a terminal cannot take
    down a serving engine by accident. The cost of that isolation is that nothing else
    will ever clean up either -- shutting the manager down without this leaves a vLLM
    holding the whole GPU, which is exactly the stray the reap tooling exists for.

    The server normally runs `begin_shutdown` first, before it waits for connections to
    close (`api/serve.py`); this is the backstop, and finds the work done.
    """
    yield
    await begin_shutdown(app)


async def begin_shutdown(app: FastAPI) -> None:
    """Stop the engine and end the event streams. Idempotent.

    In this order, and before the server waits for its connections: a streaming completion
    ends when its engine does, and an event stream ends only when told to -- so a server
    that waited for connections first would wait for ever, with the engine still running.
    """
    app.state.shutting_down = True
    task = app.state.starting
    if task is not None and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    with contextlib.suppress(Exception):
        await app.state.manager.stop()
    app.state.events.publish("engine.state", state="stopped")
    app.state.events.close()


def hurry(app: FastAPI) -> None:
    """A second signal during shutdown: stop waiting for the engine to exit politely.
    Synchronous, because it runs in a signal handler."""
    app.state.manager.supervisor.kill()


def create_app(store: Store | None = None, manager: Manager | None = None) -> FastAPI:
    app = FastAPI(title="vllm-untwisted", version="0.0.1", lifespan=_lifespan)
    app.state.store = store or Store(_default_store())
    app.state.manager = manager or Manager(app.state.store, Supervisor())
    app.state.events = EventBus()
    for orphan in app.state.manager.reclaimed_orphans:
        # Loud on purpose: an engine outliving its manager means the manager died badly,
        # and that is worth knowing about when the next thing goes wrong.
        app.state.events.publish("engine.reclaimed", pid=orphan.pid,
                                 cmdline=orphan.cmdline[:200])
    app.state.starting = None
    app.state.shutting_down = False

    # Engine output goes straight onto the stream. Synchronous by design: this runs in
    # the supervisor's log pump, which must not wait on a slow subscriber.
    app.state.manager.supervisor.subscribe(
        lambda line: app.state.events.publish("engine.log", line=line))

    api = APIRouter(prefix="/api")

    # -- configurations ---------------------------------------------------------

    @api.get("/configs", response_model=list[ConfigOut])
    def list_configs() -> list[ConfigOut]:
        return [_config_out(e) for e in app.state.store.list()]

    @api.post("/configs", response_model=ConfigOut, status_code=201)
    def create_config(body: ConfigIn) -> ConfigOut:
        try:
            config = EngineConfig(name=body.name, options=body.options, env=body.env,
                                  launcher=tuple(body.launcher))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return _add(app, config, body.description, body.origin)

    @api.post("/configs/import-yaml", response_model=ConfigOut, status_code=201)
    def import_yaml(body: ImportYamlIn) -> ConfigOut:
        try:
            config = EngineConfig.from_yaml(body.name, body.content)
        except (ValueError, yaml.YAMLError) as exc:
            raise HTTPException(422, str(exc)) from exc
        # Imported: a later import of the same thing has to know this one did not start
        # here (docs/design.md, "Where a thing came from").
        return _add(app, config, body.description, origin="imported")

    @api.post("/configs/import-sh", response_model=ImportShOut)
    def import_sh(body: ImportShIn) -> ImportShOut:
        result = parse_text(body.content, body.filename)
        added, skipped = [], []
        for item in result.configs:
            if app.state.store.get(item.config.name) is not None:
                skipped.append(item.config.name)
                continue
            if not body.dry_run:
                app.state.store.add(item.config, description=item.description,
                                    origin="imported")
            added.append(item.config.name)
        if added and not body.dry_run:
            app.state.events.publish("config.added", names=added)
        return ImportShOut(added=added, skipped=skipped, warnings=result.warnings)

    @api.get("/configs/{ref}", response_model=ConfigOut)
    def get_config(ref: str) -> ConfigOut:
        return _config_out(_require(app, ref))

    @api.patch("/configs/{ref}", response_model=ConfigOut)
    def rename_config(ref: str, body: RenameIn) -> ConfigOut:
        entry = _require(app, ref)
        try:
            app.state.store.rename(entry.id, body.name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        app.state.events.publish("config.renamed", id=entry.id, name=body.name)
        return _config_out(app.state.store.get(entry.id))

    @api.delete("/configs/{ref}", status_code=204)
    def delete_config(ref: str) -> None:
        entry = _require(app, ref)
        try:
            app.state.store.delete(entry.id)
        except ValueError as exc:  # an intent still runs it
            raise HTTPException(409, str(exc)) from exc
        app.state.events.publish("config.deleted", id=entry.id, name=entry.name)

    @api.get("/configs/{ref}/runs", response_model=list[RunOut])
    def config_runs(ref: str, limit: int = 20) -> list[RunOut]:
        entry = _require(app, ref)
        return [_run_out(r) for r in app.state.store.runs(entry.id, limit=limit)]

    @api.get("/lint", response_model=dict[str, list[FindingOut]])
    def lint_all() -> dict[str, list[FindingOut]]:
        out: dict[str, list[FindingOut]] = {}
        for entry in app.state.store.list():
            findings = lint(entry)
            if findings:
                out[entry.name] = [FindingOut(**asdict(f)) for f in findings]
        return out

    # -- slots, intents, settings ---------------------------------------------------

    def _slot_out(slot) -> SlotOut:
        return SlotOut(id=slot.id, name=slot.name, gpus=list(slot.gpus),
                       vram_gib=slot.vram_gib, description=slot.description)

    def _intent_out(intent) -> IntentOut:
        config = app.state.store.get(intent.configuration_id)
        return IntentOut(
            id=intent.id, name=intent.name, handle=intent.handle,
            configuration_id=intent.configuration_id,
            configuration=config.name if config else None,
            description=intent.description,
            idle_release_minutes=intent.idle_release_minutes, origin=intent.origin,
            former_handles=[{"handle": h, "kind": k}
                            for h, k in app.state.store.former_handles(intent.id)])

    def _or_404(thing, kind: str, ref: str):
        if thing is None:
            raise HTTPException(404, f"no {kind} {ref!r}")
        return thing

    @api.get("/slots", response_model=list[SlotOut])
    def list_slots() -> list[SlotOut]:
        return [_slot_out(s) for s in app.state.store.slots()]

    @api.post("/slots", response_model=SlotOut, status_code=201)
    def create_slot(body: SlotIn) -> SlotOut:
        try:
            sid = app.state.store.add_slot(body.name, body.gpus, body.vram_gib,
                                           body.description)
        except ValueError as exc:
            raise HTTPException(409 if "already exists" in str(exc) else 422,
                                str(exc)) from exc
        return _slot_out(app.state.store.get_slot(sid))

    @api.get("/slots/{ref}", response_model=SlotOut)
    def get_slot(ref: str) -> SlotOut:
        return _slot_out(_or_404(app.state.store.get_slot(ref), "slot", ref))

    @api.delete("/slots/{ref}", status_code=204)
    def delete_slot(ref: str) -> None:
        _or_404(app.state.store.get_slot(ref), "slot", ref)
        app.state.store.delete_slot(ref)

    @api.get("/intents", response_model=list[IntentOut])
    def list_intents() -> list[IntentOut]:
        return [_intent_out(i) for i in app.state.store.intents()]

    @api.post("/intents", response_model=IntentOut, status_code=201)
    def create_intent(body: IntentIn) -> IntentOut:
        try:
            iid = app.state.store.add_intent(
                body.name, body.handle, body.configuration, description=body.description,
                idle_release_minutes=body.idle_release_minutes)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409 if "taken" in str(exc) or "exists" in str(exc)
                                else 422, str(exc)) from exc
        return _intent_out(app.state.store.get_intent(iid))

    @api.get("/intents/{ref}", response_model=IntentOut)
    def get_intent(ref: str) -> IntentOut:
        return _intent_out(_or_404(app.state.store.get_intent(ref), "intent", ref))

    @api.patch("/intents/{ref}", response_model=IntentOut)
    def patch_intent(ref: str, body: IntentPatch) -> IntentOut:
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        try:
            app.state.store.update_intent(
                intent.id, name=body.name, description=body.description,
                configuration=body.configuration,
                idle_release_minutes=body.idle_release_minutes,
                clear_idle_release="idle_release_minutes" in body.model_fields_set
                and body.idle_release_minutes is None)
            if body.handle is not None:
                app.state.store.change_handle(intent.id, body.handle,
                                              keep_old=body.keep_old)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409 if "taken" in str(exc) or "exists" in str(exc)
                                else 422, str(exc)) from exc
        return _intent_out(app.state.store.get_intent(intent.id))

    @api.delete("/intents/{ref}", status_code=204)
    def delete_intent(ref: str) -> None:
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        app.state.store.delete_intent(intent.id)

    @api.delete("/handles/{handle}", status_code=204)
    def forget_handle(handle: str) -> None:
        """Drop a retired handle or an alias."""
        app.state.store.forget_handle(handle)

    @api.get("/settings")
    def get_settings() -> dict:
        return app.state.store.settings()

    @api.patch("/settings")
    def patch_settings(body: dict) -> dict:
        try:
            for key, value in body.items():
                app.state.store.set_setting(key, value)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return app.state.store.settings()

    # -- engine -----------------------------------------------------------------

    @api.get("/engine", response_model=EngineOut)
    def engine_state() -> EngineOut:
        return _engine_out(app)

    @api.post("/engine/start", response_model=EngineOut, status_code=202)
    async def engine_start(body: StartIn) -> EngineOut:
        manager: Manager = app.state.manager
        if app.state.shutting_down:
            # Otherwise a start can land between the shutdown's stop and its exit, and the
            # engine it launches has no one left to stop it.
            raise HTTPException(503, "the manager is shutting down")
        if manager.supervisor.state in (EngineState.STARTING, EngineState.READY):
            raise HTTPException(409, f"engine is {manager.supervisor.state}")
        entry = _require(app, body.ref)

        async def go() -> None:
            app.state.events.publish("engine.state", state="starting", config=entry.name,
                                     config_id=entry.id)
            try:
                started = await manager.start(entry.id)
            except Exception as exc:  # a start that fails to even launch
                app.state.events.publish("engine.state", state="failed", error=str(exc))
                return
            # Everything a client needs about the outcome, on the event itself. A
            # client that has to fetch the details afterwards is polling, and polling is
            # the signal that something belongs on this stream.
            app.state.events.publish(
                "engine.state",
                id=started.record.id,
                state=str(started.record.state),
                config=entry.name,
                config_id=entry.id,
                port=started.record.port,
                startup_seconds=started.record.startup_seconds,
                compile_state=manager.supervisor.compile_state,
                facts=dict(started.record.facts),
                reclaimed_shm=list(started.record.reclaimed_shm),
                failure_kind=None if not started.record.failure
                else str(started.record.failure.kind),
                failure_summary=None if not started.record.failure
                else started.record.failure.summary,
            )

        app.state.starting = asyncio.create_task(go(), name=f"start-{entry.name}")
        return EngineOut(state="starting", config=entry.name, config_id=entry.id)

    @api.post("/engine/stop", response_model=EngineOut)
    async def engine_stop(force: bool = False) -> EngineOut:
        """Stop the engine. `force` does not wait for it to exit politely: its process
        group is killed at once, and a stop already waiting out its grace finishes too.
        For an impatient second interrupt -- which must still never mean leaving the
        engine running."""
        if force:
            app.state.manager.supervisor.kill()
        task = app.state.starting
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await app.state.manager.stop()
        app.state.events.publish("engine.state", state="stopped")
        return _engine_out(app)

    # -- events -----------------------------------------------------------------

    @api.get("/events")
    async def events() -> StreamingResponse:
        """One multiplexed stream. Typed events, SSE framing, and a periodic comment so
        an idle connection is not mistaken for a dead one."""
        bus: EventBus = app.state.events

        async def stream() -> AsyncIterator[bytes]:
            async with bus.subscribe() as queue:
                yield b": connected\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if event is CLOSED:
                        return  # the manager is shutting down
                    payload = json.dumps(event.data)
                    yield f"event: {event.type}\ndata: {payload}\n\n".encode()

        return StreamingResponse(
            stream(), media_type="text/event-stream",
            # Buffering an event stream turns it into a batch delivery.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(api)
    return app


def _require(app: FastAPI, ref: str) -> ConfigEntry:
    entry = app.state.store.get(ref)
    if entry is None:
        raise HTTPException(404, f"no configuration {ref!r}")
    return entry


def _engine_out(app: FastAPI) -> EngineOut:
    manager: Manager = app.state.manager
    record = manager.supervisor.record
    orphaned = [f"pid {o.pid}: {o.cmdline[:120]}" for o in manager.reclaimed_orphans]
    if record is None:
        return EngineOut(state=str(manager.supervisor.state), reclaimed_orphans=orphaned)
    
    failure = record.failure
    return EngineOut(
        id=record.id,
        state=str(record.state), config=record.config_name, port=record.port,
        pid=record.pid, startup_seconds=record.startup_seconds,
        compile_state=manager.supervisor.compile_state,
        failure_kind=None if failure is None else str(failure.kind),
        failure_summary=None if failure is None else failure.summary,
        facts=dict(record.facts), reclaimed_shm=list(record.reclaimed_shm),
        reclaimed_orphans=orphaned,
    )


def _default_store() -> Path:
    from vllm_untwisted.cli import DEFAULT_STORE
    return DEFAULT_STORE
