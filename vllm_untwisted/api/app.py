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
import dataclasses
import contextlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path

import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from vllm_untwisted.api import access
from vllm_untwisted.api.events import CLOSED, EventBus
from vllm_untwisted import ngram_share, pins, uses
from vllm_untwisted import (adapters, choose, decode_cost, devices, engine_env, evals, facts, fit,
                            hub_index, placement, practical, probe, regress, render, selection,
                            speculation,
                            storage, templates)
from vllm_untwisted.store import Intent, ids
from vllm_untwisted.store.db import ModeLink
from vllm_untwisted.requirements import PLUGIN_KV
from vllm_untwisted.adapters import hub_cache, snapshot
from vllm_untwisted import fingerprint as fp
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.engine.config import DEFAULT_LAUNCHER
from vllm_untwisted.api.models import (ListPreviewIn, 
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
    HfTokenIn,
    IncompleteIn,
    SuiteIn,
    YamlIn,
    SlotOut,
    RenameIn,
    DownloadIn,
    HubTemplateIn,
    ApproveIn,
    EvaluateIn,
    SlotPatch,
    DevicePatch,
    WatchResetIn,
    SelectIn,
    FitIn,
    SurveyIn,
    RenderSaveIn,
    RunOut,
    StartIn,
)
from vllm_untwisted.engine import EngineConfig, EngineState, Supervisor
from vllm_untwisted.manager import Engine, Manager, NoRoom, Started, Unfitted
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
        failure_summary=run.failure_summary, startup_seconds=run.startup_seconds, compile_state=run.compile_state,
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


log = logging.getLogger(__name__)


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
    releaser = asyncio.create_task(_release_idle_forever(app), name="idle-release")
    watcher = asyncio.create_task(_watch_devices_forever(app), name="device-watch")
    # What each card gives vLLM, before the first start would say: the budgets rendering
    # sizes against (`Manager.as_vllm_sees`).
    cards = asyncio.create_task(app.state.manager.learn_cards(DEFAULT_LAUNCHER),
                                name="learn-cards")
    async def learn_software() -> None:
        await app.state.manager.learn_software(DEFAULT_LAUNCHER)
        app.state.events.publish("box.measured", measured=["software"])
    software = asyncio.create_task(learn_software(), name="learn-software")
    try:
        yield
    finally:
        for task in (releaser, watcher, cards, software):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await begin_shutdown(app)


#: How often the cards' memory is sampled, and how often what was seen is saved: the
#: history should outlive a restart, and does not need to be saved every sample.
WATCH_EVERY = 2.0
WATCH_SAVE_EVERY = 60.0


async def _watch_devices_forever(app: FastAPI) -> None:
    """Sample every card's memory for as long as the manager runs -- whether or not anyone
    is looking: the more history there is when someone decides a card's space, the better."""
    saved = 0.0
    while True:
        with contextlib.suppress(Exception):
            samples = await asyncio.to_thread(app.state.sampler)
            watch_once(app, samples)
            if time.monotonic() - saved > WATCH_SAVE_EVERY:
                for uuid, seen in app.state.watch.cards.items():
                    app.state.store.observe(f"vram:{uuid}", seen.to_doc())
                saved = time.monotonic()
        await asyncio.sleep(WATCH_EVERY)


def watch_once(app: FastAPI, samples) -> None:
    """Record one sample of every card against what our engines are budgeted there, work
    out what each engine holds of each card and of host RAM, and say so on the stream."""
    manager: Manager = app.state.manager
    app.state.watch.record(samples, ours(manager), manager.settling())
    app.state.usage = engine_usage(manager, samples)
    app.state.events.publish("devices.sample", cards={
        uuid: seen.to_doc() for uuid, seen in app.state.watch.cards.items()},
        engines=app.state.usage, host=host_memory(),
        # Every engine there is: what a view holding one not among them has missed the end of.
        live=list(manager.engines))


def engine_usage(manager: Manager, samples) -> dict[str, dict]:
    """What each engine holds: of each card, by UUID -- measured, where the driver lists
    its processes in PIDs that are ours to match, else its budget -- and of host RAM."""
    try:
        by_session = devices.sessions()
    except OSError:
        by_session = {}
    budgets = {g.index: g for g in manager.as_vllm_sees()}
    free_now = {s.uuid: s.free_gib for s in samples}
    out = {}
    for engine in list(manager.engines.values()):
        root = engine.record.pid if engine.record else None
        pids = set(by_session.get(root, [])) | ({root} if root else set())
        vram = {s.uuid: round(sum(s.procs.get(p, 0.0) for p in pids), 2) for s in samples}
        vram = {u: v for u, v in vram.items() if v}
        source = "measured"
        quiet = None
        if not vram and engine.state is EngineState.STARTING:
            # Starting, and nothing of its own listed: not its budget -- a start waiting on
            # the network holds nothing yet (2026-12-08) -- but what its cards have lost since
            # it was placed, as far as its budget, where that was taken; else nothing yet.
            source = "starting"
            for i in engine.slot.gpus:
                g = budgets.get(i)
                if g is None or not g.uuid:
                    continue
                before, now = engine.free_before.get(g.uuid), free_now.get(g.uuid)
                if before is not None and now is not None:
                    budget = min(engine.slot.vram_gib, g.total_gib)
                    vram[g.uuid] = round(min(max(before - now, 0.0), budget), 2)
        elif not vram:
            source = "budget"
            util = (engine.launched or engine.entry.config).option("gpu_memory_utilization")
            for i in engine.slot.gpus:
                g = budgets.get(i)
                if g is not None and g.uuid:
                    vram[g.uuid] = round(float(util) * g.total_gib if util
                                         else min(engine.slot.vram_gib, g.total_gib), 2)
        if engine.state is EngineState.STARTING and not engine.downloading:
            quiet = round(time.monotonic() - engine.last_output)
        out[engine.id] = {"vram": vram, "vram_source": source,
                          "host_gib": round(devices.host_gib(pids), 2) if pids else 0.0,
                          # A start that has written nothing for this long, in seconds.
                          "quiet_seconds": quiet}
    return out


def ours(manager: Manager) -> dict[str, float]:
    """What our live engines are budgeted on each card, by UUID: their share of it, as
    launched, or their slot's budget."""
    # Against the card as vLLM reads it, which is what it multiplies its utilization by.
    by_index = {g.index: g for g in manager.as_vllm_sees()}
    out: dict[str, float] = {}
    for engine in manager.live():
        launched = engine.launched or engine.entry.config
        util = launched.option("gpu_memory_utilization")
        for i in engine.slot.gpus:
            g = by_index.get(i)
            if g is None or not g.uuid:
                continue
            budget = float(util) * g.total_gib if util else min(engine.slot.vram_gib, g.total_gib)
            out[g.uuid] = out.get(g.uuid, 0.0) + budget
    return out


#: Memory beyond what a card usually holds besides ours, past which something else is
#: taken to hold it -- with less free than a slot is budgeted (`held_elsewhere`); and the
#: slack between the driver's free and what vLLM finds free.
OCCUPIED_MARGIN_GIB = 0.5
FREE_SLACK_GIB = 0.25


def held_elsewhere(app: FastAPI, slot, samples) -> str | None:
    """Why `slot`'s cards lack the memory it is budgeted, held by something outside
    untwisted -- more than the card usually holds besides our engines (`devices.Watch`),
    and too much for the budget to fit in what is free -- or None. A slot of any one of
    like cards is held only when every one of them is."""
    manager = app.state.manager
    budgets = ours(manager)
    by_uuid = {s.uuid: s for s in samples}
    reasons = []
    for g in manager.gpus:
        if g.index not in slot.gpus or (s := by_uuid.get(g.uuid)) is None:
            continue
        if budgets.get(g.uuid):
            # One of ours is on it: what it holds past its budget is ours, not something
            # else's, and whether the slot is free is the reservation's to say ("in use"),
            # not this -- a fit beside a running engine read it as held by an outsider.
            if slot.any_of:
                continue
            return None
        seen = app.state.watch.cards.get(g.uuid)
        usual = (seen.min_unexpected_gib or 0.0) if seen is not None else 0.0
        extra = s.used_gib - budgets.get(g.uuid, 0.0) - usual
        if extra > OCCUPIED_MARGIN_GIB and s.free_gib + FREE_SLACK_GIB < slot.vram_gib:
            reasons.append(f"something outside untwisted holds {extra:.1f} GiB of GPU "
                           f"{g.index}: {s.free_gib:.1f} GiB free, {slot.vram_gib:.1f} "
                           f"budgeted")
        elif slot.any_of:
            return None
    return reasons[0] if reasons else None


#: How often idle engines are looked for. Release is measured in minutes; this only
#: bounds how late past its limit an engine is stopped.
RELEASE_EVERY = 15.0


async def _release_idle_forever(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(RELEASE_EVERY)
        with contextlib.suppress(Exception):
            await release_idle(app)
        with contextlib.suppress(Exception):
            keep_default(app)


#: How long a survey's base start stands for a fit of the same on the same slot: a preview
#: made just before fitting is not measured again (the user, 2026-12-30).
PREVIEW_BASE_S = 2 * 3600.0

#: After a start of the default model failed, how long before another is tried: a start
#: that fails tends to fail again, and each holds a slot for its length.
KEEP_RETRY_S = 300.0


def keep_default(app: FastAPI) -> Engine | None:
    """Start the default model (`default_intent`) if it is not running and a slot that
    holds it is free -- on standby, so that anything needing the slot takes it at once.
    Not while a fit or survey runs, nor while a card settles (an engine just stopped, so
    that another can start where it was: the router's switch stops one, then starts the
    other). Says why not, for the settings page (`app.state.keeper`). The engine started,
    if one was."""
    store, manager = app.state.store, app.state.manager
    ref = store.settings()["default_intent"]

    def say(why: str | None) -> None:
        app.state.keeper = {"intent": ref or None, "why": why}
    if not ref or app.state.shutting_down:
        return say(None)
    intent = store.get_intent(ref)
    if intent is None:
        return say("that model no longer exists")
    last = app.state.keeper_engine
    if last is not None and last.state is EngineState.FAILED:
        app.state.keeper_retry = time.monotonic() + KEEP_RETRY_S
        app.state.keeper_engine = None
    running = manager.engine_for(intent)
    if running is not None:
        return say(None)
    if manager.held_for(intent):
        return say("it was stopped by hand; it is left be for a couple of minutes")
    if time.monotonic() < app.state.keeper_retry:
        return say("its last start failed; trying again in "
                   f"{math.ceil((app.state.keeper_retry - time.monotonic()) / 60)} min")
    if app.state.fitting is not None and not app.state.fitting.done():
        return say("waiting for the fit or survey to finish")
    if manager.settling():
        return None
    try:
        engine = manager.reserve_intent(intent)
    except Unfitted as exc:
        return say(str(exc))
    except NoRoom:
        return say("waiting for a free slot that holds it")
    engine.standby = True
    app.state.keeper_engine = engine
    start_in_background(app, engine)
    say(None)
    return engine


async def clear_standby(app: FastAPI) -> list[str]:
    """Stop the default model where it is on standby: it is there only until something
    else wants the slot, and a fit or a start by hand is something else."""
    gone = [e.id for e in app.state.manager.live() if e.standby and e.in_flight == 0]
    for engine_id in gone:
        await stop_engines(app, engine_id)
    return gone


async def release_idle(app: FastAPI) -> list[str]:
    """Stop engines nobody has used for longer than their limit: the intent's if it sets
    one, the box's otherwise; 0 never. Never one with a request in flight. Returns the
    ids stopped.

    Half of why engines swap at all (`docs/design.md`): an expert-cached MoE holds host RAM
    as well as VRAM, and an engine nobody is using should give it back without someone
    remembering to stop it.
    """
    manager: Manager = app.state.manager
    default = float(app.state.store.settings()["idle_release_minutes"])
    released = []
    keep = app.state.store.settings()["default_intent"]
    for engine in list(manager.live()):
        limit = default
        if engine.intent is not None and engine.intent.idle_release_minutes is not None:
            limit = float(engine.intent.idle_release_minutes)
        if (limit > 0 and not engine.trial and engine.state is EngineState.READY
                and engine.in_flight == 0
                and engine.idle_for() >= limit * 60):
            if engine.intent is not None and engine.intent.id == keep:
                # The default model is kept, not released: back on standby, where
                # anything that wants its slot takes it.
                engine.standby = True
                continue
            app.state.events.publish("engine.released", id=engine.id,
                                     idle_seconds=round(engine.idle_for()))
            await stop_engines(app, engine.id)
            released.append(engine.id)
    return released


def router_for(app: FastAPI):
    """The router, starting and stopping engines the way the API does -- so a start a
    request caused shows on the event stream as one a person asked for does."""
    from vllm_untwisted.router import Router
    return Router(app.state.manager, start=lambda engine: start_in_background(app, engine),
                  stop=lambda engine_id: stop_engines(app, engine_id),
                  keys=lambda: (app.state.require_login
                                and bool(app.state.store.settings()["router_requires_key"])))


async def begin_shutdown(app: FastAPI) -> None:
    """Stop every engine and end the event streams. Idempotent.

    In this order, and before the server waits for its connections: a streaming completion
    ends when its engine does, and an event stream ends only when told to -- so a server
    that waited for connections first would wait for ever, with the engines still running.
    """
    app.state.shutting_down = True
    # A fit first: it would otherwise start its next candidate as the last one stops.
    await cancel_fit(app)
    if app.state.regress is not None and not app.state.regress.done():
        app.state.regress.cancel()
    for job in app.state.downloads.values():
        if job.get("task") is not None and not job["task"].done():
            job["task"].cancel()
    await stop_engines(app)
    app.state.events.close()


async def cancel_fit(app: FastAPI) -> bool:
    """Stop the fit in progress, if there is one, and whatever trial it has running."""
    task = app.state.fitting
    if task is None or task.done():
        return False
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    return True


def hurry(app: FastAPI) -> None:
    """A second signal during shutdown: stop waiting for engines to exit politely.
    Synchronous, because it runs in a signal handler."""
    app.state.manager.kill()


#: The plugin's report that Windows has started, kept on, or stopped paging an engine's
#: VRAM to host RAM (`vllm_exl3_plugin/wddm_budget.py`): WSL only.
PAGING = re.compile(r"WDDM budget (exceeded|still exceeded|recovered)")


def _paging(app: FastAPI, engine_id: str, line: str) -> None:
    """Keep an engine's paging state from its log, and say when it changes -- a warning
    light the engines page shows: under WSL, overcommitting slows instead of failing."""
    m = PAGING.search(line)
    engine = app.state.manager.engines.get(engine_id)
    if m is None or engine is None:
        return
    text = line[m.start():].strip()
    engine.paging = None if m[1] == "recovered" else text
    app.state.events.publish("engine.paging", id=engine_id, paging=engine.paging, line=text)


def _record_fit(app: FastAPI, event) -> None:
    """Keep an intent's fit as it goes: from `fit.started` to `fit.done`, every `fit.*`
    event of that intent. A survey's starts are a stand-in's, never started this way."""
    if event.type == "fit.started":
        app.state.fit_log = {"intent": event.data.get("intent"), "name": event.data.get("name"),
                             "slots": event.data.get("slots"), "state": "running",
                             "started_at": time.time(), "events": []}
    log = app.state.fit_log
    if log is None or not event.type.startswith("fit.") \
            or event.data.get("intent") != log["intent"]:
        return
    log["events"].append({"type": event.type, "data": event.data})
    if event.type == "fit.done":
        log["state"] = ("cancelled" if event.data.get("cancelled")
                        else "failed" if event.data.get("error") else "done")


def engine_event(engine: Engine, **extra) -> dict:
    """Everything a client needs about an engine's state, on the event itself. A client
    that has to fetch the details afterwards is polling, and polling is the signal that
    something belongs on the stream."""
    record = engine.record
    failure = record.failure if record else None
    return {
        "id": engine.id, "state": str(engine.state), "config": engine.entry.name,
        "config_id": engine.entry.id, "slot": engine.slot.name,
        "intent": engine.intent.handle if engine.intent else None,
        "trial": engine.trial,
        "standby": engine.standby,
        "downloading": engine.downloading,
        "port": record.port if record else None,
        "startup_seconds": record.startup_seconds if record else None,
        "compile_state": engine.supervisor.compile_state,
        "facts": dict(record.facts) if record else {},
        "reclaimed_shm": list(record.reclaimed_shm) if record else [],
        "failure_kind": None if failure is None else str(failure.kind),
        "failure_summary": None if failure is None else failure.summary,
        "paging": engine.paging,
        **extra,
    }


async def launch(app: FastAPI, engine: Engine) -> Started | None:
    """Start a reserved engine, publishing as it goes. The one way an engine starts,
    whether a person asked for it or a request did."""
    # Its process gone while it served: said, as its other ends are.
    engine.supervisor.on_died = lambda: app.state.events.publish(
        "engine.state", **engine_event(engine))
    app.state.events.publish("engine.state", **engine_event(engine, state="starting"))
    try:
        # What it reads, downloaded first: it starts offline (`Manager.launch`).
        problem = await app.state.ensure_local(engine)
        if problem is not None:
            engine.error = problem
            app.state.manager.engines.pop(engine.id, None)
            app.state.events.publish("engine.state",
                                     **engine_event(engine, state="failed", error=problem))
            return None
        started = await app.state.manager.launch(engine)
        if started.record.state is not EngineState.READY:
            # Its log, kept a while: a failed start is dropped at once, and why it failed is
            # often only there -- for an API client to read after (`engine_log`), as the
            # speculator sweep does for each drafter that will not load (2026-12-20).
            app.state.ended_logs[engine.id] = list(engine.supervisor.log_tail(ENDED_LOG_LINES))
            while len(app.state.ended_logs) > ENDED_LOGS_KEPT:
                app.state.ended_logs.pop(next(iter(app.state.ended_logs)))
    except asyncio.CancelledError:
        # A start cancelled part way -- a fit or survey stopped -- is reaped by the manager;
        # said here, or the last word a client heard of it is "starting", for ever.
        app.state.events.publish("engine.state", **engine_event(engine, state="stopped"))
        raise
    except Exception as exc:  # a start that fails to even launch
        app.state.events.publish("engine.state",
                                 **engine_event(engine, state="failed", error=str(exc)))
        return None
    app.state.events.publish("engine.state", **engine_event(started.engine))
    return started


def start_in_background(app: FastAPI, engine: Engine) -> asyncio.Task:
    task = asyncio.create_task(launch(app, engine), name=f"start-{engine.id}")
    app.state.starting[engine.id] = task
    task.add_done_callback(lambda _: app.state.starting.pop(engine.id, None))
    return task


async def stop_engines(app: FastAPI, engine_id: str | None = None, *,
                       force: bool = False) -> None:
    """Stop one engine, or all of them. `force` does not wait for them to exit politely:
    their sessions are killed at once, and a stop already waiting out its grace finishes
    too -- for an impatient second interrupt, which must still never mean leaving one
    running."""
    manager: Manager = app.state.manager
    if force:
        manager.kill(engine_id)
    for eid, task in list(app.state.starting.items()):
        if (engine_id is None or eid == engine_id) and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
    stopping = [e for e in manager.engines.values() if engine_id in (None, e.id)]
    for engine in stopping:
        # At once: an engine takes seconds to go, and a client should not be left guessing
        # whether it was asked.
        app.state.events.publish("engine.state", **engine_event(engine, state="stopping"))
    with contextlib.suppress(Exception):
        await manager.stop(engine_id)
    for engine in stopping:
        app.state.events.publish("engine.state", **engine_event(engine, state="stopped"))


#: Of a failed start's log, what is kept after it is dropped, and of how many starts.
ENDED_LOG_LINES = 5000
ENDED_LOGS_KEPT = 32

#: The context a survey measures at, at most (`start_survey`).
SURVEY_CONTEXT = 8192
#: Checkpoints whose facts a plan reads at once: each read afresh is a process.
FACTS_AT_ONCE = 4


def create_app(store: Store | None = None, manager: Manager | None = None, *,
               require_login: bool = True) -> FastAPI:
    """The manager's API and UI. `require_login` False lets every request in, and the router
    every client -- for tests, which are no one's."""
    app = FastAPI(title="vllm-untwisted", version="0.0.1", lifespan=_lifespan)
    app.state.store = store or Store(_default_store())
    # Every start: a new image's catalogue reaches a store that outlived the old one, and
    # loading is idempotent -- ids kept, renames followed, removals withdrawn.
    for warning in load_shipped(app.state.store).warnings:
        log.warning("catalogue: %s", warning)
    # Fits for slots deleted before a slot took its fits with it: never usable again.
    if dropped := app.state.store.drop_orphan_fits(placement.WHOLE_BOX):
        log.info("dropped %d fits of slots that are gone", dropped)
    app.state.manager = manager or Manager(app.state.store)
    app.state.events = EventBus()
    #: The last fit of an intent, as it went: its events, kept so a page opened part way
    #: through -- or reloaded -- shows what has happened, not just what happens next.
    app.state.fit_log = None
    app.state.events.taps.append(lambda event: _record_fit(app, event))
    for orphan in app.state.manager.reclaimed_orphans:
        # Loud on purpose: an engine outliving its manager means the manager died badly,
        # and that is worth knowing about when the next thing goes wrong.
        app.state.events.publish("engine.reclaimed", pid=orphan.pid,
                                 cmdline=orphan.cmdline[:200])
    #: Starts in progress, by engine id.
    app.state.starting = {}
    #: The fit in progress: one at a time, since each takes a slot for minutes. Taken under
    #: the lock, which is held from the check until the task exists -- what lies between
    #: awaits, and a second request (a double click) would otherwise pass the check too.
    app.state.fitting = None
    app.state.fit_lock = asyncio.Lock()
    #: Each catalogue quant's family, from its config: a quant does not change family.
    app.state.quant_families = {}
    #: Surveys by id, with the base each measured: kept for the manager's life.
    app.state.surveys = {}
    #: Fits waiting for the one running to end, first first (`fit_intent`): in memory, so a
    #: restart forgets them -- "fit all" finds them again.
    app.state.fit_queue = []
    #: The slot a fit is measuring now, and what tells it to keep the best so far.
    app.state.fit_accept = None
    app.state.fitting_intent = None
    #: A run of the regression suite, waiting on its refits to judge them.
    app.state.regress = None
    #: The default model's keeper (`keep_default`): why it is not running, if it is not;
    #: the engine it last started, and when it may try again after a failed one.
    app.state.keeper = {"intent": None, "why": None}
    app.state.keeper_engine = None
    app.state.keeper_retry = 0.0
    #: Downloads by repo@revision: in progress, and how each ended.
    app.state.downloads = {}
    # The logs of starts that failed, dropped from the manager at once (`launch`).
    app.state.ended_logs = {}
    # What the last check for updates found (`check_updates`).
    app.state.updates = None
    # Quants a plan passed over, by (intent, slot), and why (`_quant_plan`).
    app.state.passed_over = {}
    #: Eval sets fetched, by base model: when, and where.
    app.state.evalsets = {}
    app.state.hub_index = hub_index.HubIndex()
    #: What a rendered configuration launches with. The same as any configuration's
    #: default; a seam for tests, which launch a stand-in.
    app.state.launcher = DEFAULT_LAUNCHER
    app.state.shutting_down = False
    #: The cards' memory over time (`devices.Watch`), carried over from the last run of the
    #: manager; and what samples it -- a seam for tests, which have no cards.
    app.state.watch = devices.Watch()
    for key, doc in app.state.store.observations().items():
        if key.startswith("vram:"):
            app.state.watch.restore(key.removeprefix("vram:"), doc)
    app.state.sampler = devices.sample
    #: What each engine holds of its cards and of host RAM, as last sampled (`engine_usage`).
    app.state.usage = {}
    # What the cards have free now, for placing an engine on a share of one (`_headroom`):
    # only where the manager knows its cards by UUID -- tests' stand-in cards are not.
    if any(g.uuid for g in app.state.manager.gpus):
        app.state.manager.free_now = lambda: {x.uuid: x.free_gib for x in app.state.sampler()}
        app.state.manager.processes_on = lambda: {x.uuid: x.procs for x in app.state.sampler()}

    # Engine output goes straight onto the stream, with the engine it came from.
    app.state.manager.log_sinks.append(
        lambda eid, line: app.state.events.publish("engine.log", id=eid, line=line))
    app.state.manager.log_sinks.append(lambda eid, line: _paging(app, eid, line))

    api = APIRouter(prefix="/api")
    access.install(app, api, require_login=require_login)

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
        # here (docs/design/identity.md, "Where a thing came from").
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

    @api.get("/configs/{ref}/yaml")
    def config_yaml(ref: str) -> dict:
        """A configuration as the file `vllm serve --config` takes -- its environment in
        header comments -- to be edited and put back (`put_config_yaml`)."""
        entry = _require(app, ref)
        return {"id": entry.id, "name": entry.name, "content": entry.config.render(),
                "fitted": _fits_keep(entry.id)}

    @api.put("/configs/{ref}/yaml", response_model=ConfigOut)
    def put_config_yaml(ref: str, body: YamlIn) -> ConfigOut:
        """Replace what a configuration holds with a file's: a hand-made one, changed in
        place, the intents linked to it running the new from their next start. Not one a
        fit keeps: what it measured would no longer be of what runs -- refit instead."""
        entry = _require(app, ref)
        if _fits_keep(entry.id):
            raise HTTPException(409, f"{entry.name} is what a fit found: edited, its fit "
                                "would no longer say what runs. Refit, or change the bounds")
        try:
            config = EngineConfig.from_yaml(entry.name, body.content)
        except (ValueError, yaml.YAMLError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if not config.option("model"):
            raise HTTPException(422, "a configuration names the model it serves: `model:`")
        app.state.store.update(entry.id, config)
        app.state.events.publish("config.changed", id=entry.id, name=entry.name)
        return _config_out(app.state.store.get(entry.id))

    def _fits_keep(config_id: str) -> bool:
        return any(f.config_id == config_id for f in app.state.store.fits())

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
                       vram_gib=slot.vram_gib, description=slot.description,
                       devices=list(slot.devices), share=slot.share, unusable=slot.unusable,
                       engines=sum(1 for e in app.state.manager.live()
                                   if e.slot.id == slot.id), any_of=slot.any_of)

    def _intent_out(intent) -> IntentOut:
        config = (app.state.store.get(intent.configuration_id)
                  if intent.configuration_id else None)
        return IntentOut(
            id=intent.id, name=intent.name, handle=intent.handle,
            configuration_id=intent.configuration_id,
            configuration=config.name if config else None,
            description=intent.description,
            idle_release_minutes=intent.idle_release_minutes, origin=intent.origin,
            former_handles=[{"handle": h, "kind": k}
                            for h, k in app.state.store.former_handles(intent.id)],
            model=(app.state.store.get_entry(intent.model_id).name
                   if intent.model_id else None),
            modes=[_mode_out(app.state.store.get_entry(link.mode_id), link)
                   for link in intent.modes],
            requirements=_requirements_out(app.state.store, intent.requirements),
            output=intent.output,
            runs=[{"slot": next((s.name for s in app.state.manager.slots()
                                 if s.id == r.slot_id), None),
                   "configuration": r.entry.name, "configuration_id": r.entry.id,
                   "fitted": r.slot_id is not None}
                  for r in app.state.manager.runnables(intent)])

    def _or_404(thing, kind: str, ref: str):
        if thing is None:
            raise HTTPException(404, f"no {kind} {ref!r}")
        return thing

    @api.get("/slots", response_model=list[SlotOut])
    def list_slots() -> list[SlotOut]:
        return [_slot_out(s) for s in app.state.manager.all_slots()]

    def _like_cards(devices: list[str], any_of: bool = False) -> None:
        """The cards a slot shares must be known, and alike: an engine across unlike cards
        is a different problem, here and in the engine. Any one of them, they are the same
        card: what is fitted on one is taken to hold on each."""
        known = app.state.store.devices()
        unknown = [d for d in devices if d not in known]
        if unknown:
            raise HTTPException(404, f"no device {unknown[0]!r}")
        sizes = [known[d].get("total_gib") or 0 for d in devices]
        if max(sizes) > min(sizes) * 1.03:
            raise HTTPException(422, "a slot's cards must be alike in size: "
                                + ", ".join(f"{known[d].get('name')} {known[d].get('total_gib')} GiB"
                                            for d in devices))
        names = {known[d].get("name") for d in devices}
        if any_of and len(names) > 1:
            raise HTTPException(422, "any one of a slot's cards must be the same card, as "
                                "what is fitted on one is run on another: "
                                + ", ".join(sorted(str(n) for n in names)))

    @api.post("/slots", response_model=SlotOut, status_code=201)
    def create_slot(body: SlotIn) -> SlotOut:
        store = app.state.store
        try:
            if body.devices is not None:
                _like_cards(body.devices, body.any_of)
                sid = store.add_share_slot(body.name, body.devices,
                                           body.share if body.share is not None else 1.0,
                                           body.description, any_of=body.any_of)
            elif body.gpus is not None and body.vram_gib is not None:
                sid = store.add_slot(body.name, body.gpus, body.vram_gib, body.description)
            else:
                raise HTTPException(422, "a slot is a share of some cards (devices, share)")
        except ValueError as exc:
            raise HTTPException(409 if "already exists" in str(exc) else 422,
                                str(exc)) from exc
        _slots_changed()
        return _slot_out(app.state.manager.resolve(store.get_slot(sid)))

    @api.get("/slots/{ref}", response_model=SlotOut)
    def get_slot(ref: str) -> SlotOut:
        return _slot_out(app.state.manager.resolve(
            _or_404(app.state.store.get_slot(ref), "slot", ref)))

    @api.patch("/slots/{ref}", response_model=SlotOut)
    def patch_slot(ref: str, body: SlotPatch) -> SlotOut:
        """Rename a slot, describe it, or change what it is a share of. A new share is a
        new budget: what was fitted to the old one is stale, and refitted."""
        store = app.state.store
        slot = _or_404(store.get_slot(ref), "slot", ref)
        if body.devices is not None or body.any_of:
            _like_cards(list(body.devices if body.devices is not None else slot.devices),
                        body.any_of if body.any_of is not None else slot.any_of)
        try:
            store.update_slot(slot.id, name=body.name, devices=body.devices, share=body.share,
                              description=body.description, any_of=body.any_of)
        except ValueError as exc:
            raise HTTPException(409 if "already exists" in str(exc) else 422,
                                str(exc)) from exc
        _slots_changed()
        return _slot_out(app.state.manager.resolve(store.get_slot(slot.id)))

    @api.delete("/slots/{ref}", status_code=204)
    def delete_slot(ref: str) -> None:
        """Not while an engine runs in it: stopping that is a separate decision."""
        slot = _or_404(app.state.store.get_slot(ref), "slot", ref)
        running = [e.id for e in app.state.manager.live() if e.slot.id == slot.id]
        if running:
            raise HTTPException(409, f"{slot.name!r} has an engine running ({running[0]}); "
                                f"stop it first")
        app.state.store.delete_slot(ref)
        _slots_changed()

    def _slots_changed() -> None:
        app.state.events.publish("slots.changed")

    @api.get("/intents", response_model=list[IntentOut])
    def list_intents() -> list[IntentOut]:
        return [_intent_out(i) for i in app.state.store.intents()]

    @api.post("/intents", response_model=IntentOut, status_code=201)
    async def create_intent(body: IntentIn) -> IntentOut:
        refs = await _hub_modes(body.model, [m.mode for m in body.modes])
        try:
            iid = app.state.store.add_intent(
                body.name, body.handle, body.configuration, description=body.description,
                idle_release_minutes=body.idle_release_minutes, model=body.model,
                modes=[(ref, m.as_) for ref, m in zip(refs, body.modes)],
                requirements=_requirements_in(body.requirements),
                output=body.output.model_dump(exclude_none=True) if body.output else None)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409 if "taken" in str(exc) or "exists" in str(exc)
                                else 422, str(exc)) from exc
        _intent_changed(iid, "created")
        return _intent_out(app.state.store.get_intent(iid))

    def _intent_changed(iid: str, change: str) -> None:
        """Say on the stream that an intent was made, changed or removed -- by the guide, the
        CLI or anyone -- so a view listing them follows without being reloaded."""
        app.state.events.publish("intent.changed", intent=iid, change=change)

    @api.get("/intents/{ref}", response_model=IntentOut)
    def get_intent(ref: str) -> IntentOut:
        return _intent_out(_or_404(app.state.store.get_intent(ref), "intent", ref))

    @api.patch("/intents/{ref}", response_model=IntentOut)
    async def patch_intent(ref: str, body: IntentPatch) -> IntentOut:
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        refs = (None if body.modes is None else
                await _hub_modes(body.model or intent.model_id, [m.mode for m in body.modes]))
        try:
            app.state.store.update_intent(
                intent.id, name=body.name, description=body.description,
                configuration=body.configuration,
                idle_release_minutes=body.idle_release_minutes,
                clear_idle_release="idle_release_minutes" in body.model_fields_set
                and body.idle_release_minutes is None,
                model=body.model,
                modes=None if body.modes is None else [(r, m.as_)
                                                       for r, m in zip(refs, body.modes)],
                requirements=_requirements_in(body.requirements),
                clear_requirements="requirements" in body.model_fields_set
                and body.requirements is None,
                output=body.output.model_dump(exclude_none=True) if body.output else None,
                clear_output="output" in body.model_fields_set and body.output is None,
                clear_configuration="configuration" in body.model_fields_set
                and body.configuration is None)
            if body.handle is not None:
                app.state.store.change_handle(intent.id, body.handle,
                                              keep_old=body.keep_old)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409 if "taken" in str(exc) or "exists" in str(exc)
                                else 422, str(exc)) from exc
        _intent_changed(intent.id, "updated")
        return _intent_out(app.state.store.get_intent(intent.id))

    @api.delete("/intents/{ref}", status_code=204)
    def delete_intent(ref: str) -> None:
        """An intent, its fits and what they found. Not while its engine runs: a client is
        using it, and stopping that is a separate decision."""
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        running = [e for e in app.state.manager.live()
                   if e.intent is not None and e.intent.id == intent.id]
        if running:
            raise HTTPException(409, f"{intent.handle!r} is running ({running[0].id}); "
                                f"stop it first")
        app.state.store.delete_intent(intent.id)
        _intent_changed(intent.id, "deleted")

    @api.delete("/handles/{handle}", status_code=204)
    def forget_handle(handle: str) -> None:
        """Drop a retired handle or an alias."""
        app.state.store.forget_handle(handle)

    @api.get("/catalogue/practical")
    def catalogue_practical(bits_small: float = 4.0, bits: float = 3.0, bits_large: float = 2.0,
                            max_slowdown: float = 0.30, context: int = 32768,
                            derate: float = 0.0, min_kv: str = "turboquant_4bit_nc") -> dict:
        """The smallest card each catalogue model is practical on, worked out from what the
        box knows (`practical.py`) -- beside the catalogue's own `min_vram`, to judge it by."""
        if not 0 <= derate < 1 or not 0 < max_slowdown < 1 or context < 1:
            raise HTTPException(422, "derate is a share from 0 to under 1, the slowdown cap "
                                "a share over 0 and under 1, the context a number of tokens")
        if min_kv not in practical.KV_ORDER:
            raise HTTPException(422, f"min_kv is one of {', '.join(practical.KV_ORDER)}")
        params = practical.Params(bits_small=bits_small, bits=bits, bits_large=bits_large,
                                  max_slowdown=max_slowdown, context=context, derate=derate,
                                  min_kv=min_kv, qk_balance=_qk_balance(),
                                  plugins=_plugins())
        return {"params": dataclasses.asdict(params),
                "models": [r.to_doc() for r in practical.table(app.state.store, params)]}

    @api.get("/catalogue")
    def catalogue() -> list[dict]:
        """Base models, each with what is known and recommended for it. Read-only: a
        shipped entry is changed by copying it, never in place."""
        store = app.state.store
        out = []
        for model in store.catalogue(kind="model"):
            children = store.catalogue(parent=model.id)
            out.append({**_entry_out(model), "entries": {
                kind: [_entry_out(e) for e in children if e.kind == kind]
                for kind in ("quant", "lora", "chat_template", "sampling", "mode")}})
        return out

    async def _rendered(intent, slot_ref: str | None):
        """Every slot's candidates for an intent (or one slot's), or why it has none."""
        store, manager = app.state.store, app.state.manager
        req = intent.requirements
        if req is None:
            raise HTTPException(409, f"{intent.name!r} states no requirements to render from")
        model, quant = store.get_entry(intent.model_id), store.get_entry(req.quant)
        found = await _facts(quant.doc["repo"], req.revision)
        slots = manager.slots()
        if slot_ref is not None:
            slots = [s for s in slots if slot_ref in (s.id, s.name)]
            if not slots:
                raise HTTPException(404, f"no slot {slot_ref!r}")
        out = []
        for slot in slots:
            try:
                cands = render.render(intent.name, req, model, quant, found, slot,
                                      manager.as_vllm_sees(),
                                      _ngram_source(quant.doc["repo"], req.revision),
                                      _processor_of(model, found), _parts_offload(),
                                      drafter=await _drafter_facts(req, model),
                                      qk_balance=_qk_balance(), plugins=_plugins())
            except render.Unrenderable as exc:
                out.append((slot, [], str(exc)))
                continue
            far = render.out_of_reach(cands, f"{quant.name}@{req.revision}")
            out.append((slot, [] if far else cands, far))
        return out

    async def _facts(repo: str, revision: str) -> dict:
        manager: Manager = app.state.manager
        software = await fp.software(DEFAULT_LAUNCHER)
        plugin = " ".join(filter(None, (software.get("pkg.vllm-exl3-plugin"),
                                        software.get("pkg.vllm-exl3-plugin.commit"))))
        degrees = [d for d in (1, 2, 4, 8) if d <= max(len(manager.gpus), 1)]
        try:
            return await facts.gather(app.state.store, repo, revision, DEFAULT_LAUNCHER,
                                      degrees, plugin=plugin or None)
        except engine_env.EngineEnvError as exc:
            raise HTTPException(502, str(exc)) from exc

    @api.get("/intents/{ref}/render")
    async def render_intent(ref: str, slot: str | None = None) -> list[dict]:
        """An intent's candidate configurations per slot, ranked, with the estimate behind
        each and the reasons for its choices. Ranking only: tier 2 decides."""
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        return [{"slot": s.name, "unrenderable": why,
                 "candidates": [_candidate_out(c) for c in cands]}
                for s, cands, why in await _rendered(intent, slot)]

    @api.get("/intents/{ref}/quants")
    async def intent_quants(ref: str) -> list[dict]:
        """The quants an intent's rule allows now, best first, with their scores and
        whether each eval is stale (`selection.py`) -- what a fit of it chooses among."""
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        if intent.requirements is None or intent.requirements.select is None:
            raise HTTPException(409, f"{intent.name!r} names its quant exactly")
        return [_choice_out(c) for c in await _choices(intent)]

    @api.post("/intents/{ref}/render", status_code=201)
    async def save_render(ref: str, body: RenderSaveIn) -> dict:
        """Keep a slot's best candidate as a derived configuration -- and, if asked, link
        it to the intent, so it runs until a fitted one replaces it."""
        store = app.state.store
        intent = _or_404(store.get_intent(ref), "intent", ref)
        [(slot, cands, why)] = await _rendered(intent, body.slot)
        if why is not None:
            raise HTTPException(422, f"nothing renders for {slot.name}: {why}")
        best = cands[0]
        if not best.fits and not body.force:
            raise HTTPException(409, f"no candidate fits {slot.name} by the estimate "
                                f"({'; '.join(best.notes)}); force to keep it anyway")
        config = EngineConfig(name=body.name, options=best.config.options,
                              env=best.config.env, launcher=best.config.launcher)
        try:
            cid = store.add(config, origin="derived", derived_by="render",
                            description=f"rendered from {intent.name!r} for "
                                        f"{slot.name}: {'; '.join(best.notes) or 'as stated'}")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if body.link:
            store.update_intent(intent.id, configuration=cid)
        return {"configuration": _config_out(store.get(cid)).model_dump(),
                "candidate": _candidate_out(best), "linked": body.link}

    @api.post("/intents/{ref}/fit", status_code=202)
    async def fit_intent(ref: str, body: FitIn) -> dict:
        """Fit an intent to a slot, or to each: start its candidates there until one holds,
        and keep it (`fit.py`). Takes minutes, so it returns at once; progress and the
        outcome are `fit.*` events. One fit at a time."""
        store = app.state.store
        async with app.state.fit_lock:
            if app.state.shutting_down:
                raise HTTPException(503, "the manager is shutting down")
            intent = _or_404(store.get_intent(ref), "intent", ref)
            # What can be said wrong at once is; planning -- which can read every quant's
            # facts from the hub -- is the fit's own first step, said as it goes and
            # cancelled as the rest of it is.
            if not _covered(body):
                raise HTTPException(422, "every slot is left out: nothing to fit")
            if _busy():
                # Not refused: queued, to start when what is running ends.
                position = _enqueue(intent, body)
                return {"intent": intent.id, "name": intent.name, "queued": position}
            _start_fit(intent, body)
        return {"intent": intent.id, "name": intent.name, "queued": 0}

    def _covered(body: FitIn) -> list:
        """The slots a fit asks for, as they are now."""
        slots = _slots_for(body.slot)
        if body.slots is not None:
            wanted = set(body.slots)
            slots = [s for s in slots if {s.id, s.name} & wanted]
        return [s for s in slots if not {s.id, s.name} & set(body.exclude_slots)]

    def _busy() -> bool:
        return app.state.fitting is not None and not app.state.fitting.done()

    def _start_fit(intent, body: FitIn) -> None:
        """Start a fit now; when it ends, the next queued one starts."""
        _clear_trials()
        task = asyncio.create_task(_fit(intent, body), name=f"fit {intent.name}")
        app.state.fitting = task
        app.state.fitting_intent = intent.id      # known now, before the task says so
        task.add_done_callback(lambda _: _advance())

    def _enqueue(intent, body: FitIn) -> int:
        """Queue a fit -- or widen one of the same intent already queued to these slots too,
        rather than fit it twice. Its place in the queue, from 1."""
        queue = app.state.fit_queue
        for i, job in enumerate(queue):
            if job["intent"] == intent.id:
                was, new = job["body"].slots, body.slots
                merged = None if was is None or new is None else sorted(set(was) | set(new))
                job["body"] = body.model_copy(update={"slots": merged})
                _queue_changed()
                return i + 1
        queue.append({"id": ids.mint("fitq"), "intent": intent.id, "name": intent.name,
                      "body": body, "queued_at": time.time()})
        _queue_changed()
        return len(queue)

    def _advance() -> None:
        """What is running ended: start the next queued fit, if one is and nothing else has
        taken its turn. Called back from a task's end, so it schedules rather than awaits."""
        if app.state.shutting_down or not app.state.fit_queue:
            return
        asyncio.get_running_loop().create_task(_next_fit())

    async def _next_fit() -> None:
        async with app.state.fit_lock:
            while app.state.fit_queue and not _busy() and not app.state.shutting_down:
                job = app.state.fit_queue.pop(0)
                _queue_changed()
                intent = app.state.store.get_intent(job["intent"])
                if intent is None:
                    continue                                    # deleted while it waited
                try:
                    if not _covered(job["body"]):
                        continue                                # its slots are gone
                except HTTPException:
                    continue
                _start_fit(intent, job["body"])

    def _queue_out() -> list[dict]:
        return [{"id": j["id"], "intent": j["intent"], "name": j["name"],
                 "slots": j["body"].slots, "queued_at": j["queued_at"]}
                for j in app.state.fit_queue]

    def _queue_changed() -> None:
        app.state.events.publish("fit.queue", queue=_queue_out())

    @api.get("/fit/queue")
    def fit_queue() -> list[dict]:
        """Fits waiting their turn, first first."""
        return _queue_out()

    @api.delete("/fit/queue/{qid}", status_code=204)
    def unqueue(qid: str) -> None:
        before = len(app.state.fit_queue)
        app.state.fit_queue[:] = [j for j in app.state.fit_queue if j["id"] != qid]
        if len(app.state.fit_queue) == before:
            raise HTTPException(404, f"nothing queued as {qid!r}")
        _queue_changed()

    def _needs() -> list[dict]:
        """What wants fitting: every slot of an intent never fitted, and the slots whose
        fits are stale -- less what is being fitted now or already queued."""
        store, manager = app.state.store, app.state.manager
        slots = manager.slots()
        running = app.state.fitting_intent if _busy() else None
        queued = {j["intent"]: j["body"].slots for j in app.state.fit_queue}
        out = []
        for intent in store.intents():
            if intent.requirements is None:
                continue                          # runs what it was linked to by hand
            if intent.id == running:
                continue                          # being fitted now
            fits = store.fits(intent.id)
            rank = manager.lora_rank(intent)
            mine = [s for s in slots if fit.too_small(intent.requirements, s) is None]
            fits = [f for f in fits if f.slot_id in {s.id for s in mine}]
            if not fits:
                want, why = list(mine), "never fitted"
            else:
                by_slot = {f.slot_id: f for f in fits}
                stale = [s for s in slots if s.id in by_slot
                         and fit.stale(by_slot[s.id], intent, s, lora_rank=rank,
                                       budget_capped=manager.hard_budget)]
                # Kept despite what kept starts from being measured: worth another go.
                hindered = [s for s in slots if s.id in by_slot and s not in stale
                            and by_slot[s.id].doc.get("hindered")]
                want = [s for s in stale + hindered if s in mine]
                why = "stale" if stale else "hindered"
            if intent.id in queued:
                q = queued[intent.id]
                want = [] if q is None else [s for s in want if s.id not in q and s.name not in q]
            if want:
                out.append({"intent": intent.id, "name": intent.name, "handle": intent.handle,
                            "why": why, "slots": [s.name for s in want],
                            "slot_ids": [s.id for s in want]})
        return out

    @api.get("/fits/needed")
    def fits_needed() -> list[dict]:
        """Intents with fits missing or stale, and which slots: what "fit all" would queue."""
        return [{k: v for k, v in n.items() if k != "slot_ids"} for n in _needs()]

    @api.post("/fits/all", status_code=202)
    async def fit_all() -> dict:
        """Queue every fit wanted (`fits_needed`): an intent never fitted, to every slot; one
        with stale fits, to those slots. The first starts now if nothing is running."""
        queued = []
        async with app.state.fit_lock:
            for need in _needs():
                intent = app.state.store.get_intent(need["intent"])
                body = FitIn(slots=None if need["why"] == "never fitted" else need["slot_ids"])
                if _busy():
                    _enqueue(intent, body)
                else:
                    _start_fit(intent, body)
                queued.append({"name": need["name"], "slots": need["slots"]})
        return {"fits": queued}

    # -- the regression suite: refits of a chosen set, judged against what they replace ----

    def _suite() -> list[dict]:
        """The suite: [{intent, slots}], slots names or None for every slot -- less any
        intent since deleted."""
        items = (app.state.store.observation(REGRESS_SUITE) or {}).get("items", [])
        return [i for i in items if app.state.store.get_intent(i["intent"]) is not None]

    def _regress_out(run: dict, full: bool = False) -> dict:
        items = run["items"]
        out = {k: v for k, v in run.items() if k != "items"}
        # Left under way by a manager that stopped: nothing is waiting on it now.
        if run["state"] in ("running", "cancelling") and (
                app.state.regress is None or app.state.regress.done()):
            out["state"] = "interrupted"
        out["counts"] = {v: sum(1 for i in items if i.get("verdict") == v)
                         for v in ("held", "changed", "regressed")}
        if full:
            out["items"] = items
        return out

    def _runs() -> list[dict]:
        ids_ = (app.state.store.observation(REGRESS_RUNS) or {}).get("ids", [])
        return [r for i in ids_ if (r := app.state.store.observation(f"regress:run:{i}"))]

    @api.get("/regress")
    def regress_state() -> dict:
        """The suite, and its runs, latest first."""
        store = app.state.store
        return {"suite": [{**i, "name": store.get_intent(i["intent"]).name,
                           "handle": store.get_intent(i["intent"]).handle} for i in _suite()],
                "runs": [_regress_out(r) for r in reversed(_runs())]}

    @api.put("/regress/suite")
    def put_suite(body: SuiteIn) -> dict:
        store = app.state.store
        slots = {s.name for s in app.state.manager.slots()}
        items = []
        for item in body.items:
            intent = store.get_intent(item.intent) or getattr(store.resolve(item.intent), "intent", None)
            if intent is None:
                raise HTTPException(404, f"no intent {item.intent!r}")
            if intent.requirements is None:
                raise HTTPException(422, f"{intent.name} runs a configuration of its own: "
                                    "nothing to fit")
            unknown = [s for s in item.slots or () if s not in slots]
            if unknown:
                raise HTTPException(404, f"no slot {unknown[0]!r}")
            items.append({"intent": intent.id, "slots": item.slots})
        store.observe(REGRESS_SUITE, {"items": items})
        return regress_state()

    @api.get("/regress/runs/{rid}")
    def regress_run(rid: str) -> dict:
        run = app.state.store.observation(f"regress:run:{rid}")
        if run is None:
            raise HTTPException(404, f"no run {rid!r}")
        return _regress_out(run, full=True)

    @api.post("/regress/runs", status_code=202)
    async def start_regress() -> dict:
        """Refit the suite: each slot's fit recorded as it stands, every intent's refit
        queued, and -- once none of them is queued or fitting -- each new fit judged
        against the one it replaced (`regress.compare`)."""
        store, manager = app.state.store, app.state.manager
        if app.state.regress is not None and not app.state.regress.done():
            raise HTTPException(409, "a run of the suite is under way")
        suite = _suite()
        if not suite:
            raise HTTPException(422, "the suite is empty: put intents in it first")
        rid = ids.mint("reg")
        items = []
        for entry in suite:
            intent = store.get_intent(entry["intent"])
            for slot in manager.slots():
                if entry["slots"] is not None and slot.name not in entry["slots"]:
                    continue
                if fit.too_small(intent.requirements, slot) is not None:
                    continue      # not fitted there, by the intent's own minimum
                items.append({"intent": intent.id, "name": intent.name, "handle": intent.handle,
                              "slot": slot.name, "slot_id": slot.id,
                              "before": regress.summary(store.get_fit(intent.id, slot.id))})
        run = {"id": rid, "started_at": time.time(), "ended_at": None, "state": "running",
               "items": items}
        store.observe(f"regress:run:{rid}", run)
        ids_ = (store.observation(REGRESS_RUNS) or {}).get("ids", [])
        store.observe(REGRESS_RUNS, {"ids": [*ids_, rid][-REGRESS_KEPT:]})
        async with app.state.fit_lock:
            for entry in suite:
                intent = store.get_intent(entry["intent"])
                body = FitIn(slots=entry["slots"])
                if _busy():
                    _enqueue(intent, body)
                else:
                    _start_fit(intent, body)
        app.state.regress = asyncio.create_task(_finish_regress(rid), name=f"regress {rid}")
        app.state.events.publish("regress.started", id=rid)
        return _regress_out(run)

    @api.post("/regress/runs/{rid}/cancel")
    async def cancel_regress(rid: str) -> dict:
        """Stop a run: its refits taken out of the queue, the one fitting cancelled if it is
        the run's, and what was fitted by then judged."""
        run = app.state.store.observation(f"regress:run:{rid}")
        if run is None or run["state"] != "running":
            raise HTTPException(404, f"no run {rid!r} under way")
        mine = {i["intent"] for i in run["items"]}
        app.state.fit_queue[:] = [j for j in app.state.fit_queue if j["intent"] not in mine]
        _queue_changed()
        if _busy() and app.state.fitting_intent in mine:
            app.state.fitting.cancel()
        run["state"] = "cancelling"
        app.state.store.observe(f"regress:run:{rid}", run)
        return _regress_out(run)

    async def _finish_regress(rid: str) -> None:
        store = app.state.store
        run = store.observation(f"regress:run:{rid}")
        mine = {i["intent"] for i in run["items"]}
        while any(j["intent"] in mine for j in app.state.fit_queue) or (
                _busy() and app.state.fitting_intent in mine):
            await asyncio.sleep(REGRESS_POLL_S)
        run = store.observation(f"regress:run:{rid}")
        manager = app.state.manager
        slots = {s.id: s for s in manager.slots()}
        for item in run["items"]:
            intent = store.get_intent(item["intent"])
            fit_now = store.get_fit(item["intent"], item["slot_id"])
            after = regress.summary(fit_now)
            stale = degraded = None
            if fit_now is not None and intent is not None and after["fitted_at"] != \
                    (item["before"] or {}).get("fitted_at"):
                assessed = fit.assess(fit_now, intent, slots.get(item["slot_id"]),
                                      lora_rank=manager.lora_rank(intent),
                                      budget_capped=manager.hard_budget)
                stale, degraded = assessed.stale, assessed.degraded
            found = regress.compare(item["before"], after, stale=stale, degraded=degraded)
            item.update(after=after, findings=[f.to_doc() for f in found],
                        verdict=regress.verdict(found))
        run.update(state="cancelled" if run["state"] == "cancelling" else "done",
                   ended_at=time.time())
        store.observe(f"regress:run:{rid}", run)
        app.state.events.publish("regress.done", **_regress_out(run))

    def _slots_for(slot_ref: str | None):
        """The slots a fit or survey of `slot_ref` covers -- all, for None -- or a 404."""
        slots = app.state.manager.slots()
        if slot_ref is None:
            return slots
        found = [s for s in slots if slot_ref in (s.id, s.name)]
        if not found:
            raise HTTPException(404, f"no slot {slot_ref!r}")
        return found

    def _one_at_a_time() -> None:
        """For a survey: it is asked for to be watched, and is refused rather than queued
        behind fits that may take an hour."""
        if app.state.shutting_down:
            raise HTTPException(503, "the manager is shutting down")
        if app.state.fitting is not None and not app.state.fitting.done():
            raise HTTPException(409, f"a fit is already running "
                                f"({app.state.fitting.get_name()}); one at a time")

    def _clear_trials() -> None:
        """Trials a fit or survey left behind -- a manager stopped mid-fit."""
        for leftover in app.state.store.unfitted_trials():
            with contextlib.suppress(Exception):
                app.state.store.delete(leftover)

    async def _fit(intent, body: FitIn) -> None:
        bus: EventBus = app.state.events
        bus.publish("fit.started", intent=intent.id, name=intent.name, slots=None)
        found = []
        cancelled = False
        store = app.state.store
        try:
            # The default model on standby makes way: a fit measures empty slots.
            await clear_standby(app)
            plan = await _plan(intent, body.slot, say=lambda detail: bus.publish(
                "fit.planning", intent=intent.id, name=intent.name, detail=detail))
            plan = [p for p in plan if not {p[0].id, p[0].name} & set(body.exclude_slots)]
            if body.slots is not None:
                plan = [p for p in plan if {p[0].id, p[0].name} & set(body.slots)]
            bus.publish("fit.planned", intent=intent.id, name=intent.name,
                        slots=[s.name for s, _, _ in plan])
            for slot, cands, why in plan:
                if (small := fit.too_small(intent.requirements, slot)) is not None:
                    # Not this intent's: and what was fitted there before is set aside, with
                    # what it kept -- nothing runs it there, nothing keeps its weights.
                    store.drop_fit(intent.id, slot.id)
                    bus.publish("fit.slot", intent=intent.id, name=intent.name,
                                slot=slot.name, outcome="skipped", detail=small)
                    continue
                if why is not None:
                    # Not a slot it can start in: what an earlier fit kept there goes, and
                    # that is what is kept -- not a stale fit offered for every refit.
                    fit.unreachable(store, intent, slot, why)
                    bus.publish("fit.slot", intent=intent.id, name=intent.name,
                                slot=slot.name, outcome="unrenderable", detail=why)
                    continue
                quants = cands if intent.requirements.select or \
                    _chooses_speculator(intent.requirements) else None
                quant, revision = _measured_first(intent, quants)
                try:
                    checkpoint = await _facts(quant.doc["repo"], revision)
                except HTTPException:
                    checkpoint = None
                max_context, moe = _shape_of(checkpoint)
                # Set by "accept as degraded" (`accept_fit`): this slot keeps the best start
                # so far, and the fit goes on to the next.
                accept = asyncio.Event()
                app.state.fit_accept = (slot.name, accept)
                refused_before, learn_refusal = await _refusals(intent.model_id, slot)
                measured_before = await _measured_before(intent, slot)
                backend_before, backends_before, learn_backend = await _backend_costs(
                    intent.model_id, slot, bool(intent.requirements and intent.requirements.speculator))
                use, quality_default, quality_refs = await _list_context(intent)
                speculation_before, learn_speculation = await _speculation_known(
                    intent.model_id, slot)
                result = await fit.fit_slot(
                    measured_base=await _preview_base(intent, slot),
                    speculation_before=speculation_before, learn_speculation=learn_speculation,
                    use=use, quality_default=quality_default, quality_refs=quality_refs,
                    speedup_before=_speedup_before(
                        intent.model_id, intent.requirements.speculator if intent.requirements
                        else None, slot.id),
                    measured_before=measured_before,
                    backend_before=backend_before, backends_before=backends_before,
                    learn_backend=learn_backend,
                    passed_over=app.state.passed_over.get((intent.id, slot.id), ()),
                    accept=accept, refused_before=refused_before, learn_refusal=learn_refusal,
                    occupied=lambda slot=slot: _occupied(slot),
                    prior=_decode_prior(intent.model_id, slot) or await _assumed_prior(slot),
                    store=app.state.store, manager=app.state.manager, intent=intent,
                    slot=slot, candidates=[] if quants else cands,
                    launcher=app.state.launcher,
                    launch=lambda engine: launch(app, engine),
                    stop=lambda engine_id: stop_engines(app, engine_id),
                    publish=bus.publish, limit=body.limit, moe=moe,
                    max_context=max_context, survey=body.survey, quants=quants,
                    kv_scratch=_kv_scratch(checkpoint),
                    kv_bytes=_kv_bytes(checkpoint, drafting := await _drafting(
                        intent.requirements, store.get_entry(intent.model_id))),
                    kv_shape=_kv_shape(checkpoint, drafting),
                    kv_split=not (checkpoint and facts.kv_replicated(checkpoint)), fetch=_fetch_weights,
                    confirms=fit.CONFIRMS if body.confirms is None else body.confirms,
                    bandwidth=lambda slot=slot, repo=quant.doc["repo"], revision=revision:
                        fit.box_link(store, (slot.gpus or (0,))[0],
                                     snapshot(repo, revision), DEFAULT_LAUNCHER,
                                     measured=lambda what: app.state.events.publish("box.measured", measured=what)))
                if not result.measured:
                    bus.publish("fit.slot", intent=intent.id, name=intent.name,
                                slot=slot.name, outcome="interrupted",
                                detail=result.interrupted)
                    continue
                if result.surveyed:
                    bus.publish("fit.slot", intent=intent.id, name=intent.name,
                                slot=slot.name, outcome="surveyed", points=result.points)
                    continue
                software = _software_of(result)
                if not software:
                    # Nothing kept, so no run to take it from: what is here, as the starts
                    # ran on it -- what a refit's reuse of them is judged by.
                    with contextlib.suppress(Exception):
                        software = await fp.software(DEFAULT_LAUNCHER)
                fit.keep(app.state.store, intent, result, software=software)
                if result.config_id:
                    # Now, with the trial down: a harness configured for this intent reads
                    # its efforts before the request that first starts it.
                    await app.state.manager.measure_fitted_efforts(intent, slot.id)
                # Whether the intent will run what was found, or a configuration of its
                # own that overrides its fits.
                own = app.state.manager.runnables(app.state.store.get_intent(intent.id))
                overridden = next((r.entry.name for r in own if r.slot_id is None), None)
                kept = app.state.store.get(result.config_id) if result.config_id else None
                if kept is not None:
                    found.append(kept.name)
                bus.publish("fit.slot", intent=intent.id, name=intent.name,
                            slot=slot.name, outcome=("degraded" if kept and (result.degraded
                                                                     or result.hindered)
                                                     else fit.FITS if kept else "nothing fits"),
                            degraded=result.degraded or (
                                "hindered: " + "; ".join(result.hindered)
                                if result.hindered else None),
                            config=kept.name if kept else None,
                            config_id=kept.id if kept else None, overridden_by=overridden,
                            compromises=result.compromises,
                            detail="; ".join(f"#{a.n} {a.kv_cache_dtype}: {a.outcome}"
                                             for a in result.attempts))
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            log.exception("fit of %s failed", intent.name)
            bus.publish("fit.done", intent=intent.id, name=intent.name, fitted=found,
                        error=exc.detail if isinstance(exc, HTTPException) else str(exc))
            return
        finally:
            app.state.fit_accept = None
            if cancelled:
                bus.publish("fit.done", intent=intent.id, name=intent.name, fitted=found,
                            cancelled=True)
        bus.publish("fit.done", intent=intent.id, name=intent.name, fitted=found)

    async def _measured_before(intent, slot) -> list[dict]:
        """The starts of the slot's last fit that still stand for a refit (`fit.recall`):
        none unless it was measured on the slot's budget as it is, with the software there
        is now, to the same sizing -- what is measured depends on all three -- context,
        reserve and the slowdown allowed aside, which the fit judges each against."""
        before = app.state.store.get_fit(intent.id, slot.id)
        if before is None or intent.requirements is None:
            return []
        doc = before.doc
        if (doc.get("slot") or {}).get("vram_gib") != slot.vram_gib:
            return []
        from vllm_untwisted.requirements import Requirements
        try:
            then = Requirements.from_doc(doc["requirements"]).sizing()
        except (KeyError, TypeError, ValueError):
            return []
        now = intent.requirements.sizing()
        for side in (then, now):
            side["at_least"] = {k: v for k, v in side["at_least"].items()
                                if k not in ("context", "kv_reserve")}
        if then != now:
            return []
        try:
            software = await fp.software(DEFAULT_LAUNCHER)
        except Exception:
            return []
        keys = ("pkg.vllm", "pkg.vllm-exl3-plugin", "pkg.vllm-exl3-plugin.commit",
                "pkg.exllamav3", "pkg.exllamav3.commit")
        was = doc.get("software") or {}
        if not was or any(was.get(k) != software.get(k) for k in keys):
            return []
        return [a for a in doc.get("attempts") or []
                if a.get("n", 0) > 0 and a.get("run_id")
                and a.get("outcome") in (fit.SLOW, fit.SHORT, fit.FITS)]

    def _decode_prior(model_id: str | None, slot) -> "fit.Prior | None":
        """A decode of this base model measured before (`fit.Prior`): on this slot, the
        latest; else on slots of the same number of like cards, the least resident time.
        With the link's rate as measured (`fit.box_link`), not measured here: none known,
        no prior."""
        if model_id is None:
            return None
        store, manager = app.state.store, app.state.manager
        arch = {g.index: g.arch or g.name for g in manager.gpus}

        def kind(gpus, any_of) -> tuple:
            return (1 if any_of else len(gpus), tuple(sorted({arch.get(i, "") for i in gpus})))
        mine = kind(slot.gpus, slot.any_of)
        same, like = [], []
        for intent in store.intents():
            if intent.model_id != model_id:
                continue
            for f in store.fits(intent.id):
                where = f.doc.get("slot") or {}
                for a in f.doc.get("attempts") or []:
                    if not (a.get("resident_ms") and a.get("experts") and a.get("decode")):
                        continue
                    # Its resident time not its own -- too much of its token misses to tell
                    # (`fit.TRUSTED_SLOWDOWN`), or taken from another's: no source for one.
                    if a.get("resident_from") or (a.get("slowdown") or 0) > fit.TRUSTED_SLOWDOWN:
                        continue
                    hit = a["decode"].get("hit_pct")
                    placement = decode_cost.Placement.of(a["experts"])
                    if placement is None:
                        continue
                    scale = decode_cost.calibrate(placement, None if hit is None else hit / 100)
                    row = (f.fitted_at, float(a["resident_ms"]), scale,
                           f"{a.get('quant') or 'a start'} on {where.get('name', 'a slot')}",
                           (a, where, (f.doc.get("requirements") or {}).get("at_least", {})))
                    if f.slot_id == slot.id:
                        same.append(row)
                    elif kind(where.get("gpus") or (), where.get("any_of")) == mine:
                        like.append(row)
        if same:
            _, t0, scale, source, (a, where, bounds) = max(same, key=lambda r: r[0])
        elif like:
            _, t0, scale, source, (a, where, bounds) = min(like, key=lambda r: r[1])
        else:
            return None
        # What the start held besides weights, KV and experts in VRAM, where the facts of
        # what it started are known.
        rest = None
        name, _, rev = (a.get("quant") or "").partition("@")
        entry = store.find_entry("quant", name, model_id) if rev else None
        known = store.model_facts(entry.doc["repo"], rev) if entry else None
        if known and where.get("vram_gib") and a.get("context"):
            with contextlib.suppress(KeyError, TypeError, ValueError):
                rest = fit.unplaced(
                    float(where["vram_gib"]),
                    1 if where.get("any_of") else max(len(where.get("gpus") or ()), 1),
                    known["facts"], int(a["context"]), a["kv_cache_dtype"],
                    float(bounds.get("kv_reserve", 1.0)),
                    float(a["experts"]["experts_vram_gib"]))
        link = store.observation(f"link:gpu{(slot.gpus or (0,))[0]}")
        if link is None:
            return None
        try:
            disk = store.observation(f"disk:dev{os.stat(hub_cache()).st_dev}")
        except OSError:
            disk = None
        return fit.Prior(t0, scale, decode_cost.Link(float(link["uva_gbps"]),
                                                     float(disk["gbps"]) if disk else None),
                         source, rest)

    async def _assumed_prior(slot) -> "fit.Prior | None":
        """With no decode of the model measured yet -- a fresh box -- one assumed, so the
        first quant measured is the likeliest kept, not the largest the estimate fits: on a
        fresh cache gemma-4-26B started at 6.10bpw, a large download measured ~110% slower,
        and walked down from there (2026-12-12). The link as measured, measured now if it
        never was -- the cards are free before a fit; the disk, unmeasured, assumed slow
        (`decode_cost.miss_ms`)."""
        gpu = (slot.gpus or (0,))[0]
        if app.state.store.observation(f"link:gpu{gpu}") is None:
            with contextlib.suppress(Exception):
                await fit.box_link(app.state.store, gpu, None, DEFAULT_LAUNCHER,
                                   measured=lambda what: app.state.events.publish("box.measured", measured=what))
        link = app.state.store.observation(f"link:gpu{gpu}")
        if link is None:
            return None
        return fit.Prior(practical.Params.t0_assumed_ms, 1.0,
                         decode_cost.Link(float(link["uva_gbps"]), None),
                         "an assumed resident time: no decode of this model measured yet",
                         practical.Params.unplaced_gib, assumed=True)

    async def _occupied(slot) -> str | None:
        try:
            samples = await asyncio.to_thread(app.state.sampler)
        except Exception:
            return None
        return held_elsewhere(app, slot, samples)

    async def _scope(slot) -> tuple[str, str]:
        """What a finding about a model's engines holds for: the software they run -- vLLM,
        the plugin and its commit -- and the slot's kind of card."""
        try:
            software = await fp.software(DEFAULT_LAUNCHER)
        except Exception:
            software = {}
        tag = " ".join(filter(None, (software.get("pkg.vllm"),
                                     software.get("pkg.vllm-exl3-plugin"),
                                     software.get("pkg.vllm-exl3-plugin.commit"))))
        cards = sorted({g.arch or g.name for g in app.state.manager.gpus
                        if g.index in slot.gpus})
        return tag, " ".join(cards)

    async def _backend_costs(model_id: str | None, slot, speculating: bool = False):
        """What each KV type's attention backend cost this base model's engines past the
        profile, as measured before (`fit.backend_costs`) -- on this software and kind of
        card -- and how to keep what a fit measures. With a speculator, its own: a drafter's
        backend has a workspace of its own, not every engine of the model's (the user,
        2026-12-23). Which backend each type gets is the target's, either way."""
        field = "draft_costs" if speculating else "costs"
        if model_id is None:
            return {}, {}, None
        tag, hardware = await _scope(slot)
        key = f"backend:{model_id}"

        def scopes() -> list[dict]:
            return (app.state.store.observation(key) or {}).get("scopes", [])
        mine = lambda s: (s.get("software"), s.get("hardware")) == (tag, hardware)  # noqa: E731
        here = next((s for s in scopes() if mine(s)), {})
        before, backends = here.get(field, {}), here.get("backends", {})
        if not here.get("scratch_apart"):
            # Learned before a backend's scratch was priced apart (`facts.kv_scratch_bytes`):
            # its cost then was the scratch at the context it was measured at -- Laguna-S's
            # 2.03 GiB at 1M -- and believed at every length. Not believed; learned again.
            before = {d: c for d, c in before.items() if not d.startswith(facts.SCRATCH_KV_PREFIXES)}

        def learn(costs: dict[str, float], seen: dict[str, str]) -> None:
            # And which backend each KV type got: what a cost belongs to, observed here --
            # on this software, so a new vLLM learns it again (the user, 2026-12-20).
            now = scopes()
            kept = next((s for s in now if mine(s)), {})
            was = kept.get(field, {}) if kept.get("scratch_apart") else {
                d: c for d, c in kept.get(field, {}).items()
                if not d.startswith(facts.SCRATCH_KV_PREFIXES)}
            app.state.store.observe(key, {"scopes": [s for s in now if not mine(s)][
                -(REFUSAL_SCOPES - 1):] + [{**kept, "software": tag, "hardware": hardware,
                                            field: {**was, **costs}, "scratch_apart": True,
                                            "backends": {**kept.get("backends", {}), **seen}}]})
        return before, backends, learn

    async def _speculation_known(model_id: str | None, slot):
        """What a speculator's backends did on this base model's engines before, on this
        software and kind of card -- Triton refusing the target, and each drafter's backend
        given unforced, and refused -- and how to keep what a fit finds: kept beside the
        backends' costs, and forgotten with them (`fit.fit_slot`)."""
        if model_id is None:
            return {}, None
        tag, hardware = await _scope(slot)
        key = f"backend:{model_id}"

        def scopes() -> list[dict]:
            return (app.state.store.observation(key) or {}).get("scopes", [])
        mine = lambda s: (s.get("software"), s.get("hardware")) == (tag, hardware)  # noqa: E731
        before = next((s for s in scopes() if mine(s)), {}).get("speculation", {})

        def learn(found: dict) -> None:
            now = scopes()
            kept = next((s for s in now if mine(s)), {})
            was = kept.get("speculation", {})
            drafters = {d: {"seen": dict(m.get("seen") or {}), "refused": list(m.get("refused") or [])}
                        for d, m in (was.get("drafters") or {}).items()}
            for d, m in (found.get("drafters") or {}).items():
                got = drafters.setdefault(d, {"seen": {}, "refused": []})
                got["seen"].update(m.get("seen") or {})
                got["refused"] = sorted({*got["refused"], *(m.get("refused") or ())})
            merged = {"triton_refused": sorted({*(was.get("triton_refused") or ()),
                                                *(found.get("triton_refused") or ())}),
                      "drafters": drafters}
            app.state.store.observe(key, {"scopes": [s for s in now if not mine(s)][
                -(REFUSAL_SCOPES - 1):] + [{**kept, "software": tag, "hardware": hardware,
                                            "speculation": merged}]})
        return before, learn

    async def _refusals(model_id: str | None, slot):
        """What this base model's engines refused before, by KV type -- on the software they
        run now and the slot's kind of card, for a change of vLLM or plugin may take what
        was refused, and another architecture has other kernels -- and how to record what
        a fit finds refused (`fit.refusals`)."""
        if model_id is None:
            return {}, None
        tag, hardware = await _scope(slot)
        key = f"refused:{model_id}"

        def known() -> dict[str, list[dict]]:
            kv = (app.state.store.observation(key) or {}).get("kv", {})
            # One scope a type, as first kept (2026-12-11): a list of them now.
            return {d: v if isinstance(v, list) else [v] for d, v in kv.items()}
        before = {d: s["why"] for d, scopes in known().items() for s in scopes
                  if (s.get("software"), s.get("hardware")) == (tag, hardware)}

        def learn(dtype: str, why: str) -> None:
            now = known()
            now[dtype] = [s for s in now.get(dtype, [])
                          if (s.get("software"), s.get("hardware")) != (tag, hardware)
                          and s.get("hardware") is not None
                          ][-(REFUSAL_SCOPES - 1):] + [
                {"why": why, "software": tag, "hardware": hardware}]
            app.state.store.observe(key, {"kv": now})
        return before, learn

    def _learned_model(model: str):
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        return base

    @api.get("/learned")
    def learned(model: str) -> dict:
        """What fits learned of a base model, and believe now: KV types its engines refused
        and quants whose weights would not load (`fit.refusals`), and what each KV type's
        backend cost past the profile (`fit.backend_costs`) -- each on the software and kind
        of card it was learned on, where it is used again."""
        base = _learned_model(model)
        store = app.state.store
        refused = []
        for what, scopes in ((store.observation(f"refused:{base.id}") or {}).get("kv") or {}).items():
            for s in scopes if isinstance(scopes, list) else [scopes]:
                quant = what.startswith(fit.QUANT_KEY)
                refused.append({"what": what.removeprefix(fit.QUANT_KEY) if quant else what,
                                "key": what, "kind": "quant" if quant else "kv",
                                "why": s.get("why"), "software": s.get("software"),
                                "hardware": s.get("hardware")})
        backend = [{"software": s.get("software"), "hardware": s.get("hardware"),
                    "costs": s.get("costs") or {}, "backends": s.get("backends") or {},
                    "draft_costs": s.get("draft_costs") or {},
                    "speculation": s.get("speculation") or {}}
                   for s in (store.observation(f"backend:{base.id}") or {}).get("scopes", [])]
        return {"model": base.name, "refused": refused, "backend": backend}

    @api.get("/calibration")
    def calibration(model: str | None = None, slot: str | None = None, limit: int = 50) -> dict:
        """How well fits predicted what their starts then measured (`calibration.py`): every
        pair kept, most recent first, and by kind how far off they run -- of one base model
        or slot if asked."""
        from vllm_untwisted import calibration as cal
        store = app.state.store
        base = _learned_model(model) if model else None
        docs = []
        for intent in store.intents():
            if base is not None and intent.model_id != base.id:
                continue
            entry = store.get_entry(intent.model_id) if intent.model_id else None
            for f in store.fits(intent.id):
                where = (f.doc.get("slot") or {}).get("name")
                if slot is not None and where != slot:
                    continue
                docs.append({**f.doc, "fitted_at": f.fitted_at, "slot": where,
                             "model": entry.name if entry else None})
        found = cal.pairs(docs)
        return {"summary": cal.summary(found), "pairs": found[:limit]}

    @api.delete("/learned")
    def forget_learned(model: str, key: str | None = None, kind: str | None = None) -> dict:
        """Forget what fits learned of a base model -- one refusal (`key`, as listed), the
        backend costs (`kind=backend`), or, with neither, all of it: an escape hatch for
        something learned wrongly (gemma-4-31B's fp8 and nvfp4, refused where the disk had
        filled, the user, 2026-12-14). The next fit finds out again."""
        base = _learned_model(model)
        store = app.state.store
        rkey, bkey = f"refused:{base.id}", f"backend:{base.id}"
        if key is not None:
            kv = dict((store.observation(rkey) or {}).get("kv") or {})
            if key not in kv:
                raise HTTPException(404, f"nothing learned of {key!r} for {base.name}")
            del kv[key]
            if kv:
                store.observe(rkey, {"kv": kv})
            else:
                store.unobserve(rkey)
        elif kind == "backend":
            store.unobserve(bkey)
        elif kind is None:
            store.unobserve(rkey)
            store.unobserve(bkey)
        else:
            raise HTTPException(422, f"cannot forget {kind!r}: 'backend', or a refusal's key")
        return learned(model)

    async def _plan(intent, slot_ref: str | None, say=lambda detail: None):
        """Each slot's candidates -- or with a quant chosen by a rule, its quants. `say`
        is told each step, for what can take minutes: reading every quant's facts."""
        if intent.requirements is not None and (intent.requirements.select
                                                or _chooses_speculator(intent.requirements)):
            return await _quant_plan(intent, slot_ref, say)
        say("reading the checkpoint")
        return await _rendered(intent, slot_ref)

    async def _preview_base(intent, slot):
        """The latest survey of this model on this slot -- on the software and cards it
        runs on now, within `PREVIEW_BASE_S` -- whose base start a fit may take as its own,
        and its configuration: None for none (`fit.fit_slot`, `measured_base`)."""
        scope = await _scope(slot)
        now = time.monotonic()
        found = [s for s in app.state.surveys.values()
                 if s.get("state") == "done" and s.get("base_attempt") is not None
                 and s.get("model_id") == intent.model_id and s.get("slot_id") == slot.id
                 and s.get("scope") == scope and now - s.get("done_at", 0) < PREVIEW_BASE_S]
        if not found:
            return None
        latest = max(found, key=lambda s: s["done_at"])
        return latest["base_attempt"], latest["base_config"]

    def _chooses_speculator(req) -> bool:
        """Whether the fit chooses the speculator: asked, by a list -- the bounds' fit has no
        attribute it could raise -- and none chosen by hand."""
        return bool(req is not None and req.choose_speculator and req.priorities
                    and not req.speculator)

    def _measured_first(intent, quants):
        """The catalogue quant and revision a fit starts with."""
        store = app.state.store
        if quants:
            c = quants[0].choice
            return store.get_entry(c["quant_id"]), c["revision"]
        return store.get_entry(intent.requirements.quant), intent.requirements.revision

    def _kv_shape(checkpoint, drafting: tuple[bool, dict | None] = (False, None)):
        """How a checkpoint with sliding-window layers grows its KV, by dtype -- None
        without headers; the function says None without sliding layers. With a speculator,
        its layers beside the target's (`facts.drafted_shape`)."""
        if not checkpoint:
            return None
        speculating, drafter = drafting
        if not speculating:
            return lambda dtype: facts.sliding_shape(checkpoint, dtype)
        return lambda dtype: facts.drafted_shape(checkpoint, drafter, dtype,
                                                 own_head=drafter is None)

    def _kv_scratch(checkpoint):
        """What a KV type's backend reserves beside its cache, bytes, by type, context and
        ranks: ManifoldKV's scratch (`facts.kv_scratch_bytes`). None without headers."""
        if not checkpoint:
            return None
        return lambda dtype, context, degree: facts.kv_scratch_bytes(checkpoint, dtype, context, degree)

    def _kv_bytes(checkpoint, drafting: tuple[bool, dict | None] = (False, None)):
        """The headers' KV bytes a token, by dtype -- None without headers. With a
        speculator (`drafting`: whether, and its drafter's facts if it has its own), its
        KV's too: vLLM's tokens of KV are both's, and predicted from the target's alone every
        one was too many."""
        if not checkpoint:
            return None
        speculating, drafter = drafting
        return lambda dtype: facts.kv_bytes(checkpoint, 1, dtype) + (
            facts.draft_token_bytes(checkpoint, drafter, dtype) if speculating else 0.0)

    async def _list_context(intent, items=None) -> tuple[str | None, float | None, dict]:
        """What fitting by a list of priorities needs beside it: the intent's use, whose
        floor it is; its default quality without evals, by the base model's size
        (`priorities.default_bits`) -- None where the list asks for none; and the figures
        of the quants its quality items are no worse than (`_quality_refs`). `items`: the
        list to resolve, else the intent's own."""
        req = intent.requirements
        items = items if items is not None else (req.priorities if req else ())
        if req is None or not items:
            return None, None, {}
        model = app.state.store.get_entry(intent.model_id) if intent.model_id else None
        use = (req.select or {}).get("use") or (model.doc.get("use") if model else None) or "chat"
        return (use, await _default_quality(model, items),
                await _quality_refs(model, items, use))

    def _speedup_before(model_id: str | None, speculator: dict | None,
                        slot_id: str | None = None) -> float | None:
        """What earlier fits measured of a speculator's speedup at one stream on this model
        -- the slot's own fit first, its placement the same, else the latest of any slot --
        for points to count before this fit's own start says: None where none did."""
        if not model_id or not speculator:
            return None
        from vllm_untwisted.requirements import speculator_name
        said = speculator_name(speculator)
        store = app.state.store
        found = []
        for i in store.intents():
            req = i.requirements
            if i.model_id != model_id or req is None:
                continue
            for f in store.fits(i.id):
                kept = f.doc.get("kept") or {}
                # The speculator it kept -- the fit's choice, or the intent's by hand.
                spec = kept.get("speculator") or req.speculator
                if not spec or speculator_name(spec) != said or not kept.get("speedup"):
                    continue
                found.append((f.slot_id == slot_id, f.fitted_at or "", float(kept["speedup"])))
        return max(found)[2] if found else None

    async def _default_quality(model, items) -> float | None:
        """The default quality as it comes out for the model, where the list asks for it."""
        from vllm_untwisted import practical, priorities as P
        if model is None or not any(p.target == P.DEFAULT_QUALITY for p in items):
            return None
        try:
            base = await _facts(model.name, "main")
        except HTTPException:
            return None
        return P.default_bits(practical.parameters(base, None, None))

    async def _quality_refs(model, items, use: str) -> dict:
        """The figures, by measure, of each quant a list's quality items are no worse than,
        from the model's eval set: label -> measure -> figure. Empty without references or
        a set -- an item then reaches for the best, as one not known."""
        from vllm_untwisted import priorities as P
        labels = P.references(items)
        if model is None or not labels:
            return {}
        _, _, members = await _eval_members(model)
        out = {}
        for m in members:
            s = m.scored
            if s.label in labels:
                out[s.label] = {"bpw": s.bits, **{x: s.metric(x, use) for x in
                                                  ("kld", "retention", "confident_errors")}}
        return out

    async def _drafter_facts(req, model) -> dict | None:
        """The facts of an intent's speculator's own checkpoint, where it has one: its
        weights and KV, counted beside the target's. None for a head of the model's own,
        or a drafter whose facts cannot be read -- it is then measured, not predicted."""
        from vllm_untwisted.requirements import speculator_entry
        entry = speculator_entry(req.speculator if req else None,
                                 (model.doc if model else {}).get("spec_models"))
        if entry is None or not entry.get("model"):
            return None
        try:
            return await _facts(entry["model"], str(entry.get("revision") or "main"))
        except HTTPException:
            return None

    async def _drafting(req, model) -> tuple[bool, dict | None]:
        """Whether an intent speculates, and its drafter's facts where it has its own."""
        from vllm_untwisted.requirements import speculator_entry
        entry = speculator_entry(req.speculator if req else None,
                                 (model.doc if model else {}).get("spec_models"))
        return entry is not None, await _drafter_facts(req, model)

    def _shape_of(checkpoint):
        """The longest context a checkpoint takes, and its MoE routing, if any."""
        if not checkpoint:
            return None, None
        moe = None
        if facts.top_k(checkpoint) and facts.routed_experts(checkpoint):
            moe = (facts.top_k(checkpoint), facts.routed_experts(checkpoint))
        return facts.text_config(checkpoint).get("max_position_embeddings"), moe

    def _software_of(result) -> dict:
        """The fingerprint of the run that held: what it was measured on."""
        if result.config_id is None:
            return {}
        runs = app.state.store.runs(result.config_id, limit=1)
        return dict(runs[0].fingerprint) if runs else {}

    # -- surveys: a slot's options, before there is an intent ---------------------------

    @api.post("/surveys", status_code=202)
    async def start_survey(body: SurveyIn) -> dict:
        """One measured start of a model in a slot, kept so the grid it predicts can be
        evaluated against any bounds (`evaluate`) -- a guider's way to show a slot's
        options as someone adjusts what they want, without a start for each change. No
        intent is made: the survey runs as a stand-in for one, which is not stored. Shares
        the fit's one-at-a-time; cancelled as a fit is."""
        async with app.state.fit_lock:
            _one_at_a_time()
            return await _start_survey(body)

    async def _start_survey(body: SurveyIn) -> dict:
        from vllm_untwisted.requirements import check
        store, manager = app.state.store, app.state.manager
        model = store.get_entry(body.model) or store.find_entry("model", body.model)
        if model is None or model.kind != "model":
            raise HTTPException(404, f"no base model {body.model!r} in the catalogue")
        try:
            req = check(_requirements_in(body.requirements), store, model.id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, str(exc).strip("'\"")) from exc
        sid = ids.mint(ids.INTENT)
        # Measured at a modest context, whatever the floor: any start that holds predicts
        # the rest, and the floor is a bound each evaluation applies -- a survey at one no
        # configuration holds would measure nothing.
        links = []
        for ref in await _hub_modes(model.id, body.modes):
            mode = store.get_entry(ref) or store.find_entry("mode", ref, model.id)
            if mode is None or mode.kind != "mode" or mode.parent != model.id:
                raise HTTPException(404, f"{model.name} has no mode {ref!r}")
            links.append(ModeLink(mode.id, mode.name))
        stand_in = Intent(id=sid, name=f"survey of {model.name}", handle="survey",
                          configuration_id=None, description=None,
                          idle_release_minutes=None, origin="survey", model_id=model.id,
                          modes=tuple(links), requirements=dataclasses.replace(
                              req, context=min(req.context, SURVEY_CONTEXT),
                              kv_reserve=1.0))
        slot_ref = body.slot or manager.slots()[0].id or None
        [slot] = _slots_for(slot_ref) if slot_ref else manager.slots()[:1]
        _clear_trials()
        # Returned at once, the survey under way: planning it -- choosing the quants a
        # rule allows, reading each one's facts -- can take minutes, said as it goes, and
        # a cancel stops it like the start that follows.
        app.state.surveys[sid] = {"id": sid, "state": "running", "model": model.name,
                                  "model_id": model.id,
                                  "slot": slot.name, "requirements": req.to_doc(),
                                  "attempts": [], "error": None, "planning": None}
        task = asyncio.create_task(_survey(stand_in, slot_ref), name=f"survey {model.name}")
        app.state.fitting = task
        task.add_done_callback(lambda _: _advance())     # a fit may have queued behind it
        app.state.events.publish("survey.started", id=sid, model=model.name, slot=slot.name)
        return {"id": sid, "slot": slot.name, "model": model.name}

    async def _survey(stand_in, slot_ref: str | None) -> None:
        bus: EventBus = app.state.events
        survey = app.state.surveys[stand_in.id]
        store = app.state.store

        def say(detail: str) -> None:
            survey["planning"] = detail
            bus.publish("survey.planning", id=stand_in.id, detail=detail)
        try:
            await clear_standby(app)
            [(slot, cands, why)] = await _plan(stand_in, slot_ref, say)
            survey["planning"] = None
            quants = cands if stand_in.requirements.select or \
                _chooses_speculator(stand_in.requirements) else None
            if why is not None:
                raise ValueError(f"nothing renders for {slot.name}: {why}")
            quant, revision = _measured_first(stand_in, quants)
            checkpoint = await _facts(quant.doc["repo"], revision)
            max_context, moe = _shape_of(checkpoint)
            refused_before, learn_refusal = await _refusals(stand_in.model_id, slot)
            backend_before, backends_before, learn_backend = await _backend_costs(
                stand_in.model_id, slot, bool(stand_in.requirements and stand_in.requirements.speculator))
            speculation_before, learn_speculation = await _speculation_known(stand_in.model_id, slot)
            result = await fit.fit_slot(
                speculation_before=speculation_before, learn_speculation=learn_speculation,
                backend_before=backend_before, backends_before=backends_before,
                    learn_backend=learn_backend,
                refused_before=refused_before, learn_refusal=learn_refusal,
                occupied=lambda: _occupied(slot),
                prior=_decode_prior(stand_in.model_id, slot) or await _assumed_prior(slot),
                store=store, manager=app.state.manager, intent=stand_in, slot=slot,
                candidates=[] if quants else cands, launcher=app.state.launcher,
                launch=lambda engine: launch(app, engine),
                stop=lambda engine_id: stop_engines(app, engine_id),
                publish=bus.publish, moe=moe, survey=True, quants=quants,
                kv_scratch=_kv_scratch(checkpoint),
                kv_bytes=_kv_bytes(checkpoint, drafting := await _drafting(
                    stand_in.requirements, store.get_entry(stand_in.model_id))),
                kv_shape=_kv_shape(checkpoint, drafting),
                    kv_split=not (checkpoint and facts.kv_replicated(checkpoint)), fetch=_fetch_weights,
                max_context=max_context,
                bandwidth=lambda: fit.box_link(
                    store, (slot.gpus or (0,))[0], snapshot(quant.doc["repo"], revision),
                    DEFAULT_LAUNCHER, measured=lambda what: app.state.events.publish("box.measured", measured=what)))
            survey["attempts"] = [a.to_doc() for a in result.attempts]
            if result.interrupted:
                raise ValueError(result.interrupted)
            if result.base is None:
                survey.update(state="nothing", compromises=result.compromises)
            else:
                survey.update(state="done", base=result.base, dtypes=result.dtypes,
                              failed=result.failed, variants=result.variants,
                              variant_dtypes=result.variant_dtypes,
                              quants=[o.choice for o in quants or ()],
                              max_context=max_context,
                              # Its start, for a fit of the same here to take as its own
                              # (`_preview_base`): where, on what software, and when.
                              base_attempt=result.base_attempt,
                              base_config=result.base_config, slot_id=slot.id,
                              scope=await _scope(slot), done_at=time.monotonic())
        except asyncio.CancelledError:
            survey.update(state="cancelled")
            raise
        except Exception as exc:
            survey.update(state="failed",
                          error=exc.detail if isinstance(exc, HTTPException) else str(exc))
        finally:
            bus.publish("survey.done", id=stand_in.id, state=survey["state"],
                        error=survey["error"])

    # -- downloads: a revision fetched with its progress said ------------------------------

    @api.post("/downloads", status_code=202)
    async def start_download(body: DownloadIn) -> dict:
        """Download a revision whole, publishing `download.progress` as it goes and
        `download.done` at the end -- rather than leaving it to an engine's start, which says
        nothing for minutes. Asking again while it runs is answered with the same one."""
        return _download_out(_download_job(body.repo, body.revision))

    @api.get("/downloads")
    def list_downloads() -> list[dict]:
        return [_download_out(j) for j in app.state.downloads.values()]

    @api.post("/downloads/cancel")
    async def cancel_download(body: DownloadIn) -> dict:
        """Stop a download nothing is waiting on -- a fit or survey about to start on it
        is, and cancelling that is cancelling the fit. What it fetched stays, partly
        written, and a later download of the same revision picks up from it."""
        return await _stop_download(body, "cancelled")

    @api.post("/downloads/pause")
    async def pause_download(body: DownloadIn) -> dict:
        """Stop a download to carry on later: what it fetched stays, and downloading the
        revision again (`POST /downloads`) resumes from it. As cancelling, but said as
        paused, to be resumed."""
        return await _stop_download(body, "paused")

    async def _stop_download(body: DownloadIn, as_: str) -> dict:
        job = app.state.downloads.get(f"{body.repo}@{body.revision}")
        if job is None or job["state"] != "running":
            raise HTTPException(404, f"no download of {body.repo}@{body.revision} under way")
        if job["waiting"]:
            raise HTTPException(409, "a fit or survey is waiting on it: cancel that instead")
        job["stop_as"] = as_
        job["task"].cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await job["task"]
        return _download_out(job)

    async def _download(job: dict) -> None:
        bus: EventBus = app.state.events
        store = app.state.store
        # The commit it is held to, not wherever its branch has moved since (`pins.py`); a
        # branch never downloaded is fetched as it is now, and held there.
        request: dict = {"repo": job["repo"], "revision": job.get("commit") or job["revision"]}
        table = job.get("table")
        if table:
            # Its own files without its tables, then the chosen tables if not here.
            request["ignore"] = [ngram_share.NGRAM_FILE]
            if not _table_here(job["repo"], table):
                request["then"] = [{"revision": pins.held(store, job["repo"], table) or table,
                                    "allow": [ngram_share.NGRAM_FILE]}]
        blobs = hub_cache() / f"models--{job['repo'].replace('/', '--')}" / "blobs"
        try:
            size = await templates.run({"op": "size", **request}, DEFAULT_LAUNCHER,
                                       timeout=120.0)
            job["total"] = size["bytes"]
            # Room for it, before a byte is fetched: a download that fills the disk part
            # way leaves a snapshot of some shards, which reads as the revision until
            # something looks closely (2026-12-11).
            there = _snapshot_bytes(job["repo"], job.get("commit") or job["revision"],
                                    without=ngram_share.NGRAM_FILE if table else None)
            on = hub_cache()
            while not on.exists() and on != on.parent:
                on = on.parent                  # a cache not made yet is on its parent's disk
            free = shutil.disk_usage(on).free if on.exists() else None
            if free is not None and size["bytes"] - there + DISK_MARGIN > free:
                raise RuntimeError(
                    f"not enough disk: {(size['bytes'] - there) / 2**30:.1f} GiB to fetch, "
                    f"{free / 2**30:.1f} GiB free on the cache's disk")
            # What a download writes: the repo's own blobs, and -- huggingface_hub 2.x --
            # the shared store its blobs link into, where the bytes of a Xet file land
            # while the repo's blob is only a link, uncounted (`_tree_bytes`). And Xet's
            # transfer cache, which says it is working while nothing lands yet.
            shared = hub_cache() / "blobs"
            xet = _xet_cache()
            start = _tree_bytes(blobs) + _tree_bytes(shared)
            # Resumed -- or begun on a revision partly here: what is here already counts,
            # rather than starting from nothing and ending short (the user, 2026-12-12).
            # What a stopped file had fetched is not: it is fetched again.
            job["bytes"] = min(there, job["total"])
            began = busy_at = time.monotonic()
            busy = _tree_bytes(xet) if xet else 0
            # The library's own count, where it keeps one (`hub_fetch._progress_class`):
            # bytes received and written as they come, not as they land on disk.
            counted = Path(tempfile.mkdtemp(prefix="untwisted-dl-")) / "progress.json"
            job["counted"] = counted
            seen = (0, 0)
            fetching = asyncio.ensure_future(templates.run(
                {"op": "snapshot", **request, "progress": str(counted)}, DEFAULT_LAUNCHER,
                timeout=24 * 3600.0))
            job["fetching"] = fetching
            while not fetching.done():
                await asyncio.wait({fetching}, timeout=DOWNLOAD_SAMPLE_S)
                now = time.monotonic()
                # Of the whole revision, some of whose files may have been there already.
                # Never backwards: a file renamed from .incomplete between listing and
                # measuring is missed by that sample (seen on a real download).
                told = _read_progress(counted)
                if told is not None:
                    # How far along: what has been received, or written where that is more --
                    # Xet reassembles in bulk, and what is written trails the network by
                    # minutes: 379 MiB written of 34.2 GiB while receiving 107 MiB/s, the
                    # time left reading an hour (the user, 2026-12-12).
                    got = min(there + max(told["written"], told["transfer"]), job["total"])
                    if (told["transfer"], told["written"]) != seen:
                        seen, busy_at = (told["transfer"], told["written"]), now
                    if now > began:
                        job["net_rate"] = told["transfer"] / (now - began)
                    job["bytes"] = max(job["bytes"], got)
                else:
                    got = min(there + _tree_bytes(blobs) + _tree_bytes(shared) - start,
                              job["total"])
                    if got > job["bytes"]:
                        job["bytes"], busy_at = got, now
                    elif xet and (moved := _tree_bytes(xet)) != busy:
                        busy, busy_at = moved, now           # fetching, not yet landed
                # The rate since it began: Xet lands hundreds of MiB at once, minutes apart,
                # and over any window shorter than the whole, the rate and the time left
                # swung from minutes to hours (the user, 2026-12-12). Not said until it has
                # run a while and a first batch has landed: the first minute is a few MiB.
                # Counted as it comes, the rate settles in seconds; measured on disk, in a
                # minute and a first batch.
                settled = job["total"] and (
                    (told is not None and now - began >= DOWNLOAD_COUNTED_SETTLE_S
                     and job["bytes"] > 0)
                    or (now - began >= DOWNLOAD_SETTLE_S
                        and job["bytes"] >= min(job["total"] * 0.02, DOWNLOAD_FIRST_BATCH)))
                # The network's rate where the library counts it; else what lands on disk.
                job["rate"] = (None if not settled
                               else job.get("net_rate") if told is not None
                               else job["bytes"] / (now - began))
                job["eta_s"] = (round((job["total"] - job["bytes"]) / job["rate"])
                                if job["rate"] else None)
                job["stalled_s"] = round(now - busy_at)
                bus.publish("download.progress", **_download_out(job))
            got = (await fetching).get("revision") or job.get("commit")
            if got:
                pins.hold(store, job["repo"], job["revision"], got)
            else:
                pins.held(store, job["repo"], job["revision"])
            if table:
                pins.held(store, job["repo"], table)
            job.update(state="done", bytes=job["total"], commit=got)
        except asyncio.CancelledError:
            # The fetch is a task of its own: cancelled too, or it would go on downloading
            # with nobody to say so (its process is killed with it).
            if job.get("fetching") is not None and not job["fetching"].done():
                job["fetching"].cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await job["fetching"]
            job.update(state=job.get("stop_as", "cancelled"), rate=None, eta_s=None)
            raise
        except Exception as exc:
            job.update(state="failed", error=str(exc))
        finally:
            if job.get("counted") is not None:
                shutil.rmtree(job["counted"].parent, ignore_errors=True)
            bus.publish("download.done", **_download_out(job))

    @api.get("/surveys/{sid}")
    def get_survey(sid: str) -> dict:
        survey = _survey_or_404(sid)
        return {k: v for k, v in survey.items()
                if k not in ("base", "dtypes", "failed", "variants", "variant_dtypes")} | {
            "measured": survey.get("base") is not None}

    @api.post("/surveys/{sid}/evaluate")
    async def evaluate_survey(sid: str, body: EvaluateIn) -> dict:
        """A survey's grid against these bounds and priorities: each point feasible or
        why not, what the priorities choose, and compromises if nothing. Arithmetic only."""
        from vllm_untwisted.requirements import EXCLUDABLE, PRIORITIES
        survey = _survey_or_404(sid)
        if survey["state"] != "done":
            raise HTTPException(409, f"the survey is {survey['state']}, not done")
        unknown = [p for p in body.prefer if p not in PRIORITIES]
        if unknown or any(k not in EXCLUDABLE for k in body.exclude):
            raise HTTPException(422, f"cannot prefer or exclude {unknown or list(body.exclude)}")
        if not 0 < body.at_most.slowdown < 1:
            raise HTTPException(422, "a slowdown is a share between 0 and 1")
        if not 1 <= body.at_least.kv_reserve <= body.at_least.sequences:
            # As an intent's requirements are checked, so a guider never offers bounds an
            # intent could not have.
            raise HTTPException(422, f"the KV reserve is between one context and one per "
                                f"sequence (1 to {body.at_least.sequences})")
        excluded = [d for d in body.exclude.get("kv_cache_dtype", []) if d in survey["dtypes"]]
        floor = body.at_least.context
        variants = survey.get("variants") or None
        if variants and (body.select is not None or body.quants is not None):
            keep = {choose.quant_key(v.key) for v in variants}
            if body.select is not None:
                store = app.state.store
                base = store.find_entry("model", survey["model"])
                quant = survey["requirements"].get("quant")
                found, _, _ = await _resolve(base, quant, body.select)
                keep &= {c.key for c in found}
                # Scored as the rule now ranks them: another use or metric re-ranks the
                # quants surveyed without another start.
                now = {c.key: c for c in found}
                variants = [dataclasses.replace(v, quality=now[v.key].quality,
                                                higher_is_better=now[v.key].higher_is_better,
                                                band=now[v.key].band)
                            if v.key in now else v for v in variants]
            if body.quants is not None:
                keep &= set(body.quants)
            # A quant with a speculator is kept or not as the quant is.
            variants = [v for v in variants if choose.quant_key(v.key) in keep]
            if not variants:
                return {"points": [], "choice": None, "compromises": [],
                        "why": "the quant rule allows none of the quants surveyed"}
        if body.priorities:
            return await _evaluate_by_list(survey, body, variants, excluded)
        return choose.evaluate(
            survey["base"], floor=floor, display_floor=body.display_floor or floor // 4,
            max_context=survey["max_context"], max_slowdown=body.at_most.slowdown,
            reserve=body.at_least.kv_reserve, sequences=body.at_least.sequences,
            dtypes=[d for d in survey["dtypes"] if d not in excluded], excluded=excluded,
            failed=survey["failed"], prefer=body.prefer, variants=variants,
            variant_dtypes=survey.get("variant_dtypes"),
            # The host allowance the survey measured under, and its slot's ranks: what a
            # larger one would give experts read from disk.
            allowance=(offload["gib"] if "experts" in (offload := (survey.get("requirements")
                       or {}).get("offload") or {}).get("families", ()) else None),
            ranks=next((1 if s.any_of else max(len(s.gpus), 1)
                        for s in app.state.manager.slots() if s.name == survey["slot"]), 1))

    async def _evaluate_by_list(survey: dict, body, variants, excluded) -> dict:
        """A survey's grid chosen from by a list of priorities: every context from the floor
        and every concurrency of the ladder predicted from its one start, no bound but the
        floor, the choice capped lexicographic -- and each item said met or short of it, as
        a kept fit's are. The grid shown is the choice's concurrency's."""
        from vllm_untwisted import priorities as P
        try:
            items = P.from_doc(body.priorities)
            P.check(items)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        use = ((survey.get("requirements") or {}).get("select") or {}).get("use")
        floor = P.floor_context(use, body.floor_context)
        asked = [p.target for p in items if p.attribute == "concurrency" and not p.best]
        ladder = choose.concurrency_ladder(
            max([int(t["sequences"]) for t in asked] or [1]),
            max([float(t.get("kv_reserve", 1.0)) for t in asked] or [1.0]))
        model = app.state.store.get_entry(survey["model_id"]) if survey.get("model_id") else None
        default = await _default_quality(model, items)
        # Its speculator's gain, as earlier fits of the model measured it.
        gain = _speedup_before(survey.get("model_id"),
                               (survey.get("requirements") or {}).get("speculator"),
                               next((s.id for s in app.state.manager.slots()
                                     if s.name == survey["slot"]), None))
        refs = await _quality_refs(model, items, use or "chat")
        points = choose.predict(
            survey["base"], floor=floor, max_context=survey["max_context"], max_slowdown=1.0,
            dtypes=[d for d in survey["dtypes"] if d not in excluded], prefer_context=True,
            variants=variants, ladder=ladder)
        if gain:
            points = [dataclasses.replace(p, speedup=gain) for p in points]
        choice = choose.best_by(points, items, floor=floor,
                                defaults={"quality": default, "refs": refs})
        shown = [p for p in points if choice is None
                 or (p.quant, p.sequences, p.reserve) == (choice.quant, choice.sequences,
                                                         choice.reserve)]
        kept = _kept_of(choice)
        return {"points": [p.to_doc() for p in shown],
                "choice": choice.to_doc() if choice else None, "compromises": [],
                "items": fit.items_met(items, kept, default, refs) if kept else [],
                "why": None if choice else f"nothing holds even {floor:,} tokens of context here"}

    def _survey_or_404(sid: str) -> dict:
        survey = app.state.surveys.get(sid)
        if survey is None:
            raise HTTPException(404, f"no survey {sid!r} (surveys last as long as the manager)")
        return survey

    @api.get("/activity")
    def activity() -> dict:
        """What is fitting or surveying now, if anything -- one at a time -- so every page
        can say so and offer to stop it: a survey nothing shows is still holding a card."""
        task = app.state.fitting
        if task is None or task.done():
            return {"running": None}
        log = app.state.fit_log
        if log and log["state"] == "running":
            return {"running": {"kind": "fit", "intent": log["intent"], "name": log["name"]}}
        survey = next((s for s in app.state.surveys.values() if s["state"] == "running"), None)
        if survey:
            return {"running": {"kind": "survey", "id": survey["id"], "name": survey["model"],
                                "slot": survey["slot"]}}
        return {"running": {"kind": "fit", "name": task.get_name()}}

    @api.get("/fit")
    def current_fit() -> dict | None:
        """The fit running now, or the last one: its intent, its state, and every event of
        it so far -- what a page opened part way through starts from."""
        return app.state.fit_log

    @api.post("/fit/accept")
    def accept_fit() -> dict:
        """Stop fitting the slot in hand and keep the best start so far, short of the
        bounds as it is: a degraded fit, which runs and says what it misses. The fit goes
        on to its next slot."""
        held = app.state.fit_accept
        if held is None:
            raise HTTPException(409, "no fit is measuring a slot now")
        slot, accept = held
        accept.set()
        return {"slot": slot}

    @api.post("/fit/cancel")
    async def fit_cancel(queued: bool = False) -> dict:
        """Stop the fit in progress, and the trial it is running. What it already kept
        for a slot stays. With `queued`, every fit waiting its turn goes too -- emptied
        first, so none starts in its place."""
        dropped = len(app.state.fit_queue) if queued else 0
        if queued:
            app.state.fit_queue.clear()
            _queue_changed()
        return {"cancelled": await cancel_fit(app), "unqueued": dropped}

    @api.get("/intents/{ref}/fits/{slot}/preview")
    async def preview_fit(ref: str, slot: str) -> dict:
        """What the intent's fit for a slot would start with -- its configuration file and
        command, sized for the slot as if it were free -- without starting anything."""
        intent = _or_404(app.state.store.get_intent(ref), "intent", ref)
        found = next((s for s in app.state.manager.slots() if slot in (s.id, s.name)), None)
        if found is None:
            raise HTTPException(404, f"no slot {slot!r}")
        try:
            config = await app.state.manager.preview(intent, found.id)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        yaml_, command = fit.runs_as(config)
        return {"slot": found.name, "config_yaml": yaml_, "command": command}

    @api.post("/intents/{ref}/fits/preview")
    async def preview_fits_by_list(ref: str, body: ListPreviewIn) -> list[dict]:
        """Each slot's fit chosen from again by another list -- an edit not yet saved -- with
        no start: its grid as it predicted and measured it, the new choice, each item met or
        short, and what would change from what it kept. A refit makes it real, and measures
        what is here only predicted (the user, 2026-12-30)."""
        from vllm_untwisted import priorities as P
        store = app.state.store
        intent = _or_404(store.get_intent(ref), "intent", ref)
        try:
            items = P.from_doc(body.priorities)
            P.check(items)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        use, default, refs = await _list_context(intent, items)
        floor = P.floor_context(use, body.floor_context)
        asked = P.concurrency_target(items)
        slots = {s.id: s for s in app.state.manager.slots()}
        out = []
        for f in store.fits(intent.id):
            points = [choose.Point.from_doc(d) for d in f.doc.get("points") or ()]
            slot = slots.get(f.slot_id)
            row = {"slot": slot.name if slot else (f.doc.get("slot") or {}).get("name"),
                   "slot_id": f.slot_id or None, "choice": None, "items": [], "changes": [],
                   "why": None, "beyond": None}
            if not points:
                row["why"] = "its fit kept no grid to choose from again: a refit says"
                out.append(row)
                continue
            choice = choose.best_by(points, items, floor=floor,
                                    defaults={"quality": default, "refs": refs})
            kept = f.doc.get("kept")
            new = _kept_of(choice)
            if new is not None and choice.quant is None and kept:
                # One quant, the one measured: the same as kept, not none.
                new = {**new, "quant": kept.get("quant"),
                       **({"speculator": kept["speculator"]} if kept.get("speculator") else {})}
            most = max((p.sequences or 1 for p in points), default=1)
            if asked and int(asked["sequences"]) > most:
                row["beyond"] = (f"its fit predicted no more than {most} at once: past that, a "
                                 f"refit says")
            row.update(choice=choice.to_doc() if choice else None,
                       items=fit.items_met(items, new, default, refs) if new else [],
                       changes=fit.changes(kept, new),
                       why=None if choice else f"nothing it predicted holds even {floor:,} "
                                               f"tokens of context")
            out.append(row)
        return out

    @api.get("/intents/{ref}/fits")
    async def intent_fits(ref: str) -> list[dict]:
        """What fitting the intent found, per slot, and whether it still holds."""
        store = app.state.store
        intent = _or_404(store.get_intent(ref), "intent", ref)
        listed = intent.requirements.ordered() if intent.requirements is not None else ()
        _, quality_default, quality_refs = await _list_context(intent, listed)
        slots = {s.id: s for s in app.state.manager.slots()}
        rank = app.state.manager.lora_rank(intent)
        out = []
        for f in store.fits(intent.id):
            slot = slots.get(f.slot_id)
            config = store.get(f.config_id) if f.config_id else None
            judged = fit.assess(f, intent, slot, lora_rank=rank,
                                budget_capped=app.state.manager.hard_budget)
            # A slot where nothing fit holds nothing to go stale: what still says something
            # is whether a refit might find something now.
            stale = judged.stale if f.config_id else []
            out.append({"slot": slot.name if slot else (f.doc.get("slot") or {}).get("name"),
                        "slot_id": f.slot_id or None, "tier": f.tier,
                        "config": config.name if config else None,
                        "config_id": f.config_id, "fitted_at": f.fitted_at,
                        "stale": stale, "improvable": judged.improvable,
                        "degraded": judged.degraded if f.config_id else [],
                        "auto_context": judged.auto_context,
                        "need_tokens": f.doc.get("need_tokens"),
                        "measured": f.doc.get("measured"),
                        "kept": f.doc.get("kept"),
                        # Each of the intent's priorities against what it kept: met, short,
                        # or nothing to meet (`fit.items_met`).
                        "items": fit.items_met(listed, f.doc.get("kept"), quality_default,
                                               quality_refs)
                        if listed and f.doc.get("kept") else [],
                        # The fit this one replaced, and what changed since: judged by the
                        # list as it is now, so the two say the same things.
                        "previous": _previous_out(f.doc.get("previous"), listed,
                                                  quality_default, quality_refs),
                        "changes": fit.changes((f.doc.get("previous") or {}).get("kept"),
                                               f.doc.get("kept"))
                        if f.doc.get("previous") else [],
                        # What a change of modes is judged against (`fit.lora_outgrown`).
                        "lora_rank": f.doc.get("lora_rank"),
                        "max_loras": f.doc.get("max_loras"),
                        "attempts": f.doc.get("attempts", []),
                        "points": f.doc.get("points", []),
                        "compromises": f.doc.get("compromises", []),
                        # Nothing of it can start there as the slot stands, and why.
                        "unrenderable": f.doc.get("unrenderable")})
        return out

    async def _evalset(base: str) -> tuple[evals.EvalSet | None, str | None]:
        """A base model's eval set, and why not when there is none: from the local tree if
        one is set, else from the repo -- its one model's files, not the traces -- fetched at
        most every `EVALS_TTL` seconds."""
        settings = app.state.store.settings()
        if settings["evals_dir"]:
            place = evals.where(str(settings["evals_dir"]), base)
        elif settings["evals_repo"]:
            cached = app.state.evalsets.get(base)
            if cached and time.monotonic() - cached[0] < EVALS_TTL:
                place = cached[1]
            else:
                try:
                    got = await templates.run(
                        {"op": "snapshot", "repo": settings["evals_repo"],
                         "allow": ["index.json", f"{base}/*.json"]},
                        DEFAULT_LAUNCHER, timeout=120.0)
                except engine_env.EngineEnvError as exc:
                    return None, str(exc)
                place = evals.where(got["path"], base)
                app.state.evalsets[base] = (time.monotonic(), place)
        else:
            return None, "no eval sets are configured"
        if not (place / "eval.json").is_file():
            return None, f"no eval set for {base} yet"
        try:
            return evals.load(place, base), None
        except evals.EvalSetError as exc:
            return None, str(exc)

    @api.get("/evals")
    async def model_evals(model: str) -> dict:
        """What is known of a base model's quants' quality (`evals.py`): every member its
        eval set scored, with the catalogue quant it is and that quant's family -- a choice
        by quality stays within one, since families serve too differently to fit together
        -- or none, for a reference the catalogue does not carry (GGUF); and whether the
        weights scored are still what its revision holds."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        found, why, members = await _eval_members(base)
        if found is None:
            return {"available": False, "model": base.name, "why": why}

        def out(m: selection.Member) -> dict:
            s = m.scored
            return {
                "label": s.label, "repo": s.repo, "revision": s.revision, "commit": s.commit,
                "engine": s.engine, "vram_gib": s.vram_gib,
                "kld": {use: s.kld(use) for use in evals.MIXES},
                "retention": s.retention, "retention_interval": s.interval("retention"),
                "confident_errors": s.confident_errors,
                "confident_errors_interval": s.interval("confident_errors"),
                "recall_n": s.recall_n,
                "quant": {"id": m.quant_id, "name": m.quant_name} if m.quant_id else None,
                "family": m.family, "stale": m.stale,
            }
        return {"available": True, "model": base.name, "version": found.version,
                "base_revision": found.base_revision, "slices": list(found.slices),
                "mixes": evals.MIXES, "better": evals.BETTER,
                "checkpoints": [out(m) for m in members]}

    async def _eval_members(base) -> tuple[evals.EvalSet | None, str | None,
                                           list[selection.Member]]:
        """A base model's eval set, each member with the catalogue quant it is and that
        quant's family, and whether its eval is stale -- or why there is no set."""
        store = app.state.store
        found, why = await _evalset(base.name)
        if found is None:
            return None, why, []
        quants = store.catalogue(kind="quant", parent=base.id)

        def quant_of(s: evals.Scored):
            """The catalogue quant a member is: its repo -- names on the hub ignore case --
            and a revision its pattern matches. Several quants can share one repo."""
            for q in quants:
                if (q.doc.get("repo") or "").lower() != s.repo.lower():
                    continue
                pattern = q.doc.get("revisions")
                if (pattern is None and s.revision in (None, "main")) or (
                        pattern is not None and s.revision and re.fullmatch(pattern, s.revision)):
                    return q
            return None

        families, commits = {}, {}
        for repo in {s.repo for s in found.scored}:
            try:
                listed = await templates.run({"op": "branches", "repo": repo}, DEFAULT_LAUNCHER,
                                             timeout=60.0)
                commits[repo] = listed.get("commits", {})
            except engine_env.EngineEnvError:
                commits[repo] = {}
        for q in quants:
            first = next((s for s in found.scored if quant_of(s) is q), None)
            if first is None:
                continue
            try:
                f = await facts.gather(store, first.repo, first.revision or "main",
                                       DEFAULT_LAUNCHER, (1,))
                families[q.id] = ((f["config"].get("quantization_config") or {})
                                  .get("quant_method") or "unknown")
            except engine_env.EngineEnvError:
                families[q.id] = "unknown"

        async def stale(s: evals.Scored) -> bool | None:
            """Whether the weights scored have since been replaced: the revision's commit,
            and if that moved, the last commit to touch its weights -- a branch that only
            gained a README has not moved. A GGUF quant is its files on main."""
            branch = "main" if s.engine == "llamacpp" else s.revision
            now = commits.get(s.repo, {}).get(branch or "main")
            if now is None or s.commit is None:
                return None
            if now == s.commit:
                return False
            try:
                got = await templates.run({"op": "weights_commit", "repo": s.repo,
                                           "revision": branch, "files": list(s.files)},
                                          DEFAULT_LAUNCHER, timeout=60.0)
            except engine_env.EngineEnvError:
                return None
            return None if got["commit"] is None else got["commit"] != s.weights_commit

        members = []
        for s in found.scored:
            q = quant_of(s)
            members.append(selection.Member(s, q.id if q else None, q.name if q else None,
                                            families.get(q.id) if q else None,
                                            await stale(s)))
        return found, None, members

    async def _choices(intent) -> list[selection.Choice]:
        """The quants an intent's rule allows, best first (`selection.py`) -- or a 422
        saying why none."""
        req = intent.requirements
        base = app.state.store.get_entry(intent.model_id)
        select = req.select
        if req.priorities and select:
            # With a list of its own, a rule names the lines; how good is the list's to reach
            # for, soft (`docs/design/priorities.md`): every quant they allow, no limit.
            select = {**select, "limits": [], **({"min_bits": 0} if "min_bits" in select else {})}
        found, left, why = await _resolve(base, req.quant, select)
        if not found:
            raise HTTPException(422, why + (": " + "; ".join(f"{label}: {w}"
                                                              for label, w in left)
                                            if left else ""))
        return found

    async def _ladders(base) -> list[dict]:
        """Each of a base model's catalogue quants -- a ladder of revisions, for one with a
        pattern -- with its revisions as the hub lists them now, each downloaded or not,
        and its family from its own config (the first revision's, cached for the manager's
        life: a quant does not change family)."""
        store = app.state.store
        families = app.state.quant_families
        listed: dict[str, list[str]] = {}
        out = []
        for q in store.catalogue(kind="quant", parent=base.id):
            repo, pattern = q.doc["repo"], q.doc.get("revisions")
            if pattern is None:
                revisions = ["main"]
            else:
                if repo not in listed:
                    try:
                        listed[repo] = (await templates.run(
                            {"op": "branches", "repo": repo}, DEFAULT_LAUNCHER,
                            timeout=60.0))["branches"]
                    except engine_env.EngineEnvError:
                        listed[repo] = []
                revisions = [b for b in listed[repo] if re.fullmatch(pattern, b)]
            if q.id not in families and revisions:
                try:
                    f = await facts.gather(store, repo, revisions[0], DEFAULT_LAUNCHER, (1,))
                    families[q.id] = ((f["config"].get("quantization_config") or {})
                                      .get("quant_method") or "unknown")
                except engine_env.EngineEnvError:
                    pass
            out.append({"id": q.id, "name": q.name, "repo": repo, "family": families.get(q.id),
                        "revisions": [{"revision": r, "bits": selection.bits_of(r),
                                       "cached": _cached(repo, r)} for r in revisions]})
        return out

    def _parts_offload() -> bool:
        """Whether the engines' plugin takes offload selectors that name a part."""
        return app.state.manager.software.get(probe.PART_SELECTORS) == "yes"

    def _plugins() -> tuple[str, ...]:
        """The packages the engines' environment has that bring KV types of their own
        (`requirements.PLUGIN_KV`), as the software probe found them."""
        sw = app.state.manager.software
        return tuple(pkg for pkg in set(PLUGIN_KV.values()) if sw.get(f"pkg.{pkg}"))

    def _qk_balance() -> bool:
        """Whether the engines' vLLM rebalances Q/K norms for an unprotected turboquant
        cache (`probe.QK_BALANCE`)."""
        return app.state.manager.software.get(probe.QK_BALANCE) == "yes"

    def _processor_of(model, quant_facts: dict) -> dict | None:
        """What a model's processor takes (`inputs.py`): the quant's, as its own configs say,
        else its base model's facts, where they were read -- a quant need not carry the
        processor's configs (turboderp's Muse-Glimmer does not)."""
        own = quant_facts.get("processor") or {}
        if (own.get("image") or {}).get("image_processor_type"):
            return own
        base = app.state.store.model_facts(model.name, "main")
        return ((base or {}).get("facts") or {}).get("processor") or own or None

    def _ngram_source(repo: str, revision: str) -> str | None:
        """The revision whose n-gram tables `revision` loads instead of its own, or None --
        no tables, or its own the ones chosen (`ngram_share.choose`): of the revisions of the
        repo whose facts are known, the most precise tables, downloaded where peers are."""
        rows = app.state.store.db.execute(
            "SELECT revision, facts FROM model_facts WHERE repo = ?", (repo,)).fetchall()
        tables, mine = {}, False
        for rev, doc in rows:
            f = json.loads(doc)
            if not facts.exl3(f) or not ngram_share.has_tables(f.get("config") or {}):
                continue
            # Read without its own tables -- downloaded without them -- its facts say none.
            tables[rev] = (f.get("bytes") or {}).get("engram", 0)
            mine = mine or rev == revision
        if not mine:
            return None
        here = {r for r in tables if _table_here(repo, r)}
        chosen = ngram_share.choose(tables, here)
        return chosen if chosen != revision else None

    def _table_here(repo: str, revision: str) -> bool:
        snap = snapshot(repo, revision)
        return snap is not None and (snap / ngram_share.NGRAM_FILE).is_file()

    def _cached(repo: str, revision: str, table: str | None | type = ...) -> bool:
        """Whether a revision's weights are all here, to start an engine on: every file its
        index names (`weights_cached`), and besides -- that alone passed a download stopped
        part way, 36 MiB of a 27B's 2.20bpw beside 313 MiB of blobs never finished, and the
        engine started on it failed loading its weights (2026-12-12) --
        - as much as the revision's facts say it holds, where they were read whole;
        - with no index to go by, no download of the repo stopped part way."""
        if not adapters.weights_cached(repo, revision):
            return False
        # Its n-gram tables another revision's (`ngram_share`): those here, and its own
        # files without them.
        table = _ngram_source(repo, revision) if table is ... else table
        if table is not None and not _table_here(repo, table):
            return False
        known = app.state.store.model_facts(repo, revision)
        f = known["facts"] if known else None
        if f and (f.get("complete") or f.get("source") == "hub"):
            b = f.get("bytes") or {}
            total = (b.get("total") or 0) - (b.get("engram", 0) if table else 0)
            held = _snapshot_bytes(repo, revision,
                                   without=ngram_share.NGRAM_FILE if table else None)
            if total and held < WHOLE_SHARE * total:
                return False
        snap = snapshot(repo, revision)
        if snap is not None and not (snap / "model.safetensors.index.json").is_file():
            blobs = hub_cache() / f"models--{repo.replace('/', '--')}" / "blobs"
            if blobs.is_dir() and any(b.name.endswith(".incomplete") for b in blobs.iterdir()):
                return False
        return True

    async def _ensure_local(engine: Engine) -> str | None:
        """Download what an engine would read from the hub, before it starts -- offline,
        it cannot fetch for itself. Through the same download as anyone's, with its
        progress said; meanwhile the engine is said to be downloading. Why not, if it could
        not. A configuration launched other than as untwisted launches vLLM brings its own
        environment and its own way of having things, and is left to them."""
        from vllm_untwisted.manager import needs
        if tuple(engine.entry.config.launcher) != tuple(DEFAULT_LAUNCHER):
            return None
        for repo, revision, weights in needs(engine.entry.config):
            engine.downloading = f"{repo}@{revision}"
            app.state.events.publish("engine.state", **engine_event(engine, state="starting"))
            try:
                if weights:
                    # The n-gram tables its configuration names, not as chosen now: the
                    # engine reads those (`ngram_share`).
                    config = engine.entry.config
                    problem = await _fetch_weights(
                        repo, revision, table=config.env.get(ngram_share.ENV)
                        if repo == config.option("model") else None)
                else:
                    job = _download_job(repo, revision)
                    await asyncio.shield(job["task"])
                    problem = None if job["state"] == "done" else f"downloading {job['key']} {job['state']}"
            finally:
                engine.downloading = None
                engine.last_output = time.monotonic()      # quiet from now, not from before
            if problem is not None:
                return f"{repo}@{revision} is not downloaded, and could not be: {problem}"
        return None

    app.state.ensure_local = _ensure_local

    def _download_job(repo: str, revision: str, table: str | None | type = ...,
                      commit: str | None = None) -> dict:
        """The download of a revision in progress, or a new one: one at a time per revision,
        whoever asks -- the guide, or a fit about to start it. Without its n-gram tables
        where it loads another revision's (`table`, as `_ngram_source` says unless given),
        and those after, if they are not here. At the commit it is held to (`pins.py`), or
        `commit`, an update approved -- which it is held to once it is here."""
        key = f"{repo}@{revision}"
        job = app.state.downloads.get(key)
        if job is not None and job["state"] == "running":
            return job
        table = _ngram_source(repo, revision) if table is ... else table
        commit = commit or pins.held(app.state.store, repo, revision)
        job = {"key": key, "repo": repo, "revision": revision, "commit": commit,
               "table": table, "state": "running",
               "bytes": 0, "total": None, "error": None, "waiting": 0,
               "rate": None, "eta_s": None, "stalled_s": 0.0}
        app.state.downloads[key] = job
        job["task"] = asyncio.create_task(_download(job), name=f"download {key}")
        return job

    async def _fetch_weights(repo: str, revision: str,
                             announce=lambda: None, table: str | None | type = ...) -> str | None:
        """Download a revision before an engine is started on it, or say why it could not
        be: left to the engine, a download holds a slot for as long as it takes, and a long
        one ends in the start timing out. Shielded, so a fit cancelled meanwhile leaves the
        download to finish -- it is the same download next time."""
        table = _ngram_source(repo, revision) if table is ... else table
        if _cached(repo, revision, table):
            return None
        announce()
        job = _download_job(repo, revision, table)
        # Counted while it waits: a download something waits on is not one to cancel.
        job["waiting"] += 1
        try:
            await asyncio.shield(job["task"])
        finally:
            job["waiting"] -= 1
        if job["state"] == "done":
            return None
        return f"downloading {job['key']} {job['state']}" + (f": {job['error']}"
                                                              if job.get("error") else "")

    def _choice_out(c: selection.Choice) -> dict:
        repo = app.state.store.get_entry(c.quant_id).doc["repo"]
        return {**c.to_doc(), "cached": _cached(repo, c.revision)}

    @api.get("/readme")
    async def model_readme(repo: str, revision: str = "main") -> dict:
        """A repo's model card, as markdown, and what its front matter says that the hub
        shows as tags -- the hub caches it, so a second read is local."""
        try:
            got = await templates.run({"op": "readme", "repo": repo, "revision": revision},
                                      DEFAULT_LAUNCHER, timeout=60.0)
        except engine_env.EngineEnvError as exc:
            raise HTTPException(502, str(exc)) from exc
        return {"repo": repo, "revision": revision, "text": got["text"],
                "meta": got.get("meta") or {}}

    def _base_model(ref: str):
        store = app.state.store
        base = store.get_entry(ref) or store.find_entry("model", ref)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {ref!r} in the catalogue")
        return base

    def _embedding_ok() -> bool:
        """Whether this vLLM serves LoRA on the embedding and the head (`probe.LORA_EMBEDDING`)."""
        return app.state.manager.software.get(probe.LORA_EMBEDDING) == "yes"

    async def _lora_serving(base) -> tuple[dict | None, bool, bool]:
        """What LoRA costs on a base model, per adapter slot per unit of rank, estimated from
        its config (`adapters.buffer_elements`); whether it is an MoE; and whether the
        plugin declines its routed experts. On an EXL3 MoE model, what the plugin can do
        decides (`probe.CAPABILITIES`): an older build takes no LoRA there at all; a newer
        one declines the routed experts -- so they cost no buffers -- and refuses only
        adapters that adapt them."""
        try:
            found_facts = await _facts(base.name, "main")
            elements = adapters.buffer_elements(facts.text_config(found_facts),
                                                facts.layer_kinds(found_facts))
        except HTTPException:
            elements = None
        software = await fp.software(DEFAULT_LAUNCHER)
        return (elements, bool(elements and elements["experts"]),
                software.get("capability.lora_exl3_moe") == "yes")

    @api.get("/loras")
    async def model_loras(model: str) -> dict:
        """A base model's catalogue LoRAs, each with its rank read ahead from its config --
        a small file, fetched alone -- and whether its weights are downloaded; and what LoRA
        costs in VRAM for it, per adapter slot (`max_loras`) per unit of `max_lora_rank`,
        estimated from the model's config (`adapters.buffer_elements`)."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        loras = store.catalogue(kind="lora", parent=base.id)

        async def one(entry) -> dict:
            doc = pins.lora(store, entry.doc)
            out = {"id": entry.id, "name": entry.name, "repo": entry.doc["repo"],
                   "description": entry.description,
                   "standalone": entry.doc.get("standalone", True),
                   "downloaded": adapters.cached(doc) is not None,
                   "rank": None, "targets": None, "error": None}
            try:
                found = await adapters.config(doc, DEFAULT_LAUNCHER)
            except adapters.AdapterError as exc:
                return {**out, "error": str(exc)}
            targets = found.get("target_modules")
            # The largest rank, `rank_pattern` included: `r` is its base rank alone.
            return {**out, "rank": adapters.max_rank(found),
                    "targets": targets if isinstance(targets, (list, str)) else None,
                    "routed_experts": adapters.routed_experts(found),
                    "embed": adapters.adapts_embedding(found),
                    "head": any("lm_head" in str(t) for t in adapters._targets(found)),
                    "whole": adapters.saves_whole(found)}

        found = await asyncio.gather(*(one(e) for e in loras))
        elements, moe, experts_declined = await _lora_serving(base)
        embedding_ok = _embedding_ok()
        for lora in found:
            lora["refused"] = ({"exl3": adapters.EXL3_ROUTED_REFUSED}
                               if moe and experts_declined and lora.get("routed_experts") else {})
            if lora.get("whole"):
                lora["refused"]["all"] = adapters.WHOLE_REFUSED.format(", ".join(lora["whole"]))
            elif lora.get("embed") and not embedding_ok:
                lora["refused"]["all"] = adapters.EMBEDDING_REFUSED
            if lora.get("head") and embedding_ok:
                lora["note"] = adapters.HEAD_NOTE
        return {"loras": list(found), "ranks": list(adapters.RANKS),
                "refused": {"exl3": adapters.EXL3_MOE_REFUSED}
                if moe and not experts_declined else {},
                # Buffers a family's LoRA never allocates, left out of its cost.
                "declined": {"exl3": ["experts"]} if moe and experts_declined else {},
                # vLLM 0.35 allocates the embedding's and the head's buffers only for an
                # adapter of them (`enable_lora_embedding_modules`); before, always.
                "embedding_on_demand": embedding_ok,
                "bytes_per_rank": None if elements is None
                else {k: v * adapters.BUFFER_BYTES for k, v in elements.items()}}

    @api.get("/hub-loras")
    async def hub_loras(model: str) -> dict:
        """The LoRAs the hub index lists for a base model (`hub_index.py`): each repo's
        popularity, category, dates and best adapter, the mode it would be offered as, the
        mode it already is if it has been chosen, and why it cannot be served here if it
        cannot. Unavailable, with why, when there is no index to be had."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        index = app.state.hub_index
        try:
            models = await index.models(store.settings(), DEFAULT_LAUNCHER)
        except hub_index.HubIndexError as exc:
            return {"available": False, "why": str(exc), "loras": []}
        _, moe, experts_declined = await _lora_serving(base)
        out = []
        for repo, e in (models.get(base.name) or {}).items():
            a = e.get("a") or {}
            chosen = store.hub_mode(base.id, repo)
            refused = {}
            if a.get("whole"):
                refused["all"] = adapters.WHOLE_REFUSED.format("modules")
            elif a.get("embed") and not _embedding_ok():
                refused["all"] = adapters.EMBEDDING_REFUSED
            if moe and not experts_declined:
                refused["exl3"] = adapters.EXL3_MOE_REFUSED
            elif moe and a.get("routed_experts"):
                refused["exl3"] = adapters.EXL3_ROUTED_REFUSED
            out.append({
                "repo": repo, "name": hub_index.mode_name(base.name, repo),
                "category": e.get("cat"), "downloads": e.get("dl"), "likes": e.get("lk"),
                "trending": e.get("tr"), "created": e.get("c"), "modified": e.get("m"),
                "path": a.get("path"), "rank": a.get("max_rank"),
                "template": ("base" if a.get("chat_template_base") else
                             "own" if a.get("chat_template") else None),
                # Whether its mode runs that template: only ever by choice.
                "template_applied": bool(chosen and chosen.doc.get("chat_template")),
                "routed_experts": bool(a.get("routed_experts")), "embed": bool(a.get("embed")),
                "mode": chosen.id if chosen else None, "refused": refused})
        return {"available": True, "stale": index.stale, "loras": out}

    @api.get("/hub-loras/record")
    async def hub_lora_record(model: str, repo: str) -> dict:
        """A repo's own record in the hub index: every adapter found in it, best first, its
        tags, and the commit they were found at."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        try:
            return await app.state.hub_index.record(store.settings(), DEFAULT_LAUNCHER,
                                                    base.name, repo)
        except hub_index.HubIndexError as exc:
            raise HTTPException(404, str(exc)) from exc

    @api.put("/hub-loras/template")
    async def hub_lora_template(body: HubTemplateIn) -> dict:
        """Run a browsed LoRA's own template in its mode, or stop -- a choice apart from
        choosing the adapter, since the template is its publisher's program, run on every
        request. Makes the mode first if it has not been made."""
        store = app.state.store
        base = _base_model(body.model)
        try:
            mode_id = await hub_index.use_template(
                store, app.state.hub_index, store.settings(), DEFAULT_LAUNCHER, base,
                body.repo, body.on, embedding_ok=_embedding_ok())
        except (hub_index.HubIndexError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"mode": mode_id, "template_applied": body.on}

    @api.get("/chat-templates/compare")
    async def compare_templates(model: str, repo: str | None = None,
                                entry: str | None = None) -> dict:
        """A template beside the base model's own, to be told apart: a browsed LoRA's
        (`repo`), or a catalogue template's (`entry`). The base model's is the one its
        engines start with -- at its pin, once pinned. Either side is null, with why, where
        it cannot be read."""
        store = app.state.store
        base = _base_model(model)
        if (repo is None) == (entry is None):
            raise HTTPException(422, "compare with a hub repo or a catalogue template")
        if repo is not None:
            try:
                record = await app.state.hub_index.record(store.settings(), DEFAULT_LAUNCHER,
                                                          base.name, repo)
            except hub_index.HubIndexError as exc:
                raise HTTPException(404, str(exc)) from exc
            other = hub_index.template_of(repo, record)
            if other is None:
                raise HTTPException(404, f"{repo} brings no template of its own")
            pin = None
        else:
            found = store.get_entry(entry)
            if found is None or found.kind != "chat_template" or found.parent != base.id:
                raise HTTPException(404, f"{base.name} has no template {entry!r}")
            other, pin = found.doc, store.template_pin(found.id)

        async def read(fetch) -> dict:
            try:
                got = await fetch
            except templates.TemplateError as exc:
                return {"text": None, "why": str(exc)}
            return {k: got.get(k) for k in ("text", "revision", "path")}

        base_pin = store.template_pin(base.id)
        return {
            "base": {**await read(templates.fetch_base(
                base.name, DEFAULT_LAUNCHER, revision=base_pin and base_pin["revision"],
                path=base_pin["path"] if base_pin else base.doc.get("base_template_path"))),
                     "repo": base.name, "pinned": base_pin is not None},
            "other": {**await read(templates.fetch(other, DEFAULT_LAUNCHER,
                                                   revision=pin and pin["revision"])),
                      "repo": other.get("repo"), "pinned": pin is not None}}

    async def _hub_modes(model_ref: str | None, refs: list[str]) -> list[str]:
        """Mode references with each `hub:<org>/<repo>` made into the mode it is -- made
        now, the first time (`hub_index.choose`). Others pass as they are."""
        if not any(r.startswith(hub_index.PREFIX) for r in refs):
            return refs
        store = app.state.store
        base = (store.get_entry(model_ref) or store.find_entry("model", model_ref)
                if model_ref else None)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model_ref!r} in the catalogue")
        out = []
        for ref in refs:
            try:
                repo = hub_index.repo_of(ref)
                out.append(ref if repo is None else await hub_index.choose(
                    store, app.state.hub_index, store.settings(), DEFAULT_LAUNCHER, base, repo,
                    embedding_ok=_embedding_ok()))
            except hub_index.HubIndexError as exc:
                raise HTTPException(422, str(exc)) from exc
        return out

    @api.get("/quants")
    async def model_quants(model: str) -> list[dict]:
        """A base model's quants: each one's revisions, bit rate and download, and family --
        what a rule chooses among, and what narrowing it can name."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {model!r} in the catalogue")
        return await _ladders(base)

    async def _resolve(base, quant_id: str | None, sel: dict
                       ) -> tuple[list[selection.Choice], list[tuple[str, str]], str | None]:
        """What a rule allows of a base model's quants, best first; what it left out and
        why; and, if it allows none, why. A rule by bits takes the family's quants, or
        without a family the intent's own; either kind can be narrowed to some of them."""
        store = app.state.store
        narrowed = sel.get("quants")

        def keeps(qid: str | None, name: str | None) -> bool:
            return narrowed is None or qid in narrowed or name in narrowed

        if sel["by"] == "bits":
            ladders = await _ladders(base)
            if sel.get("family"):
                ladders = [lad for lad in ladders if lad["family"] == sel["family"]]
                what = f"{sel['family']} quant of {base.name}"
            else:
                quant = store.get_entry(quant_id) if quant_id else None
                if quant is None:
                    raise HTTPException(422, "choosing by bits needs a family, or a quant")
                ladders = [lad for lad in ladders if lad["id"] == quant.id]
                what = f"revision of {quant.name}"
            found, left = [], []
            for lad in ladders:
                if not keeps(lad["id"], lad["name"]):
                    continue
                revisions = [r["revision"] for r in lad["revisions"]]
                chosen = selection.by_bits(lad["id"], lad["name"], revisions,
                                           sel.get("min_bits", 0))
                found += chosen
                left += [(f"{lad['name']}@{r}", f"{selection.bits_of(r):g} bits")
                         for r in revisions if selection.bits_of(r) is not None
                         and r not in {c.revision for c in chosen}]
            found.sort(key=lambda c: -c.quality)
            return found, left, None if found else (
                f"no {what} has {sel.get('min_bits', 0):g} bits or more")
        evalset, why, members = await _eval_members(base)
        if evalset is None:
            raise HTTPException(422, f"choosing by evals needs an eval set: {why}")
        found, left = selection.by_evals(
            [m for m in members if keeps(m.quant_id, m.quant_name)],
            family=sel["family"], use=sel.get("use", "agentic"),
            limits=sel.get("limits") or [], rank_by=sel.get("rank_by", "kld"),
            references={m.scored.label: m.scored for m in members})
        return found, left, None if found else (
            f"no {sel['family']} quant of {base.name} meets the limits")

    @api.post("/quants/select")
    async def select_quants(body: SelectIn) -> dict:
        """What a rule would allow, without an intent: each quant best first with its
        scores, and each eval member it left out with why -- for a guide drawing the rule
        over a chart of what exists."""
        from vllm_untwisted.requirements import Requirements, _check_select
        store = app.state.store
        base = store.get_entry(body.model) or store.find_entry("model", body.model)
        if base is None or base.kind != "model":
            raise HTTPException(404, f"no base model {body.model!r} in the catalogue")
        quant = None
        if body.quant:
            quant = store.get_entry(body.quant) or store.find_entry("quant", body.quant, base.id)
            if quant is None:
                raise HTTPException(404, f"{base.name} has no quant {body.quant!r}")
        try:
            _check_select(Requirements(quant=quant.id if quant else "", select=body.select))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        found, left, why = await _resolve(base, quant.id if quant else None, body.select)
        return {"choices": [_choice_out(c) for c in found],
                "left": [{"label": label, "why": w} for label, w in left], "why": why}

    async def _quant_plan(intent, slot_ref: str | None, say=lambda detail: None):
        """Every slot's quants for an intent whose quant is chosen by a rule: each allowed
        quant rendered there, the one to measure first, and the rest as it differs from
        that one (`choose.rebase`) -- or why none renders."""
        from dataclasses import replace as _replace
        store, manager = app.state.store, app.state.manager
        req = intent.requirements
        model = store.get_entry(intent.model_id)
        if req.select:
            say("choosing the quants the rule allows")
            choices = await _choices(intent)
        else:
            # One quant exactly, its speculators the options (`_chooses_speculator`).
            q = store.get_entry(req.quant)
            choices = [selection.Choice(q.id, q.name, req.revision,
                                        selection.bits_of(req.revision), True,
                                        selection.BITS_BAND,
                                        {"bits": selection.bits_of(req.revision)}
                                        if selection.bits_of(req.revision) else {})]
        # Each one's facts, a few at a time: read afresh -- the first time, or after the
        # plugin changes -- each is a process and a trip to the hub.
        found, done = {}, 0
        unread: dict[str, str] = {}
        gate = asyncio.Semaphore(FACTS_AT_ONCE)

        async def read(c):
            nonlocal done
            async with gate:
                try:
                    found[c.key] = await _facts(store.get_entry(c.quant_id).doc["repo"],
                                                c.revision)
                except HTTPException as exc:
                    unread[c.key] = f"its facts could not be read: {exc.detail}"
            done += 1
            say(f"read the facts of {done} of {len(choices)} quants")
        say(f"reading the facts of {len(choices)} quants")
        await asyncio.gather(*(read(c) for c in choices))
        slots = _slots_for(slot_ref)
        out = []
        for slot in slots:
            rendered = []
            # What the rule allows and the fit will not consider here, and why: said, not
            # dropped -- the best quant the rule ranked had gone from a fit without a word,
            # its next best measured in its place (gemma-4-12B, the user, 2026-12-20).
            passed = app.state.passed_over.setdefault((intent.id, slot.id), [])
            passed.clear()
            for c in choices:
                if c.key not in found:
                    passed.append((c.key, unread.get(c.key, "its facts could not be read")))
                    continue
                one = _replace(req, quant=c.quant_id, revision=c.revision, select=None)
                try:
                    entry = store.get_entry(c.quant_id)
                    cands = render.render(intent.name, one, model, entry, found[c.key], slot,
                                          manager.as_vllm_sees(),
                                          _ngram_source(entry.doc["repo"], c.revision),
                                          _processor_of(model, found[c.key]), _parts_offload(),
                                          drafter=await _drafter_facts(req, model),
                                          qk_balance=_qk_balance(), plugins=_plugins())
                except render.Unrenderable as exc:
                    passed.append((c.key, f"it renders nothing here: {exc}"))
                    continue
                if cands:
                    rendered.append((c, cands))
                else:
                    passed.append((c.key, "it renders no configuration here"))
            if not rendered:
                out.append((slot, [], "no quant the rule allows renders here"))
                continue
            # Every quant the rule allows, out of reach of this slot by its weights alone:
            # not a slot to spend starts on.
            least = min(rendered, key=lambda r: min(c.estimate.resident
                                                    for c in r[1]))
            far = render.out_of_reach(least[1], least[0].key)
            if far is not None:
                out.append((slot, [], far))
                continue
            # Measured first: the best that fits by the estimate and is downloaded -- any
            # predicts the rest, and a survey should not wait on a download -- else the
            # best that fits. Where none fits by the estimate, the smallest, downloaded if
            # one is: the estimate may be pessimistic, and the smallest is the one start
            # that could show it -- never the best, a large download the estimate already
            # rules out (a 27B at 6 bits, fetched for half a 16 GiB card).
            def cached(c) -> bool:
                return _cached(store.get_entry(c.quant_id).doc["repo"], c.revision)
            smallest = sorted(rendered, key=lambda r: (not cached(r[0]),
                                                       r[1][0].estimate.weights))

            def sizes(c):
                f = found[c.key]
                weights = facts.weight_bytes(f, vision=req.vision and facts.multimodal(f),
                                             embedding=not facts.exl3(f))
                experts = f["bytes"].get("experts", 0)
                return weights - experts, experts
            first = next((r for r in rendered if r[1][0].fits and cached(r[0])),
                         next((r for r in rendered if r[1][0].fits), smallest[0]))
            # With a decode of this model measured before on cards like these: the best
            # predicted to decode within the slowdown allowed -- the likeliest kept --
            # downloaded or not: one measured only to be too slow costs a start, and the
            # download of whatever is tried after it anyway (Qwen4 on half started at
            # 4.17bpw, ~60% slower, and walked down to 2.17bpw, 2026-12-11).
            prior = _decode_prior(intent.model_id, slot) or await _assumed_prior(slot)
            some = next(iter(found.values()), None)
            moe = (facts.top_k(some), facts.routed_experts(some)) if some and \
                facts.top_k(some) and facts.routed_experts(some) else None

            def slowdown(r):
                return fit.predicted_slowdown(r[1][0], sizes(r[0])[1] or None, moe, prior)
            likely = [r for r in rendered if r[1][0].fits
                      and (x := slowdown(r)) is not None and x <= req.max_slowdown]
            if prior is not None and prior.assumed and cached(first[0]):
                # An assumption is no reason to fetch: what is here and fits is measured,
                # for a real decode to predict from. Only a cache with nothing that fits --
                # a fresh one, which has to download something -- is chosen for by it.
                likely = []
            if prior is not None and likely and likely[0] is not first:
                was = slowdown(first)
                first = likely[0]
                say(f"measuring {first[0].key} first: predicted ~{1 - slowdown(first):.0%} of "
                    f"base, from {prior.source}"
                    + (f" (the best downloaded, ~{1 - was:.0%})" if was else ""))
            # Fitted before: what that fit rests on, measured, beats any prediction -- and
            # is downloaded, where the person kept what Storage lists as used.
            before = store.get_fit(intent.id, slot.id)
            rests = fit.evidence_in(before.doc if before is not None else None)
            again = next((r for r in rendered if r[0].key == rests and cached(r[0])), None)
            if again is not None and again is not first:
                first = again
                say(f"measuring {first[0].key} first: what the last fit of {slot.name} rests on")
            rendered.remove(first)
            rendered.insert(0, first)

            dense0, experts0 = sizes(first[0])
            options = []
            for c, cands in rendered:
                dense, experts = sizes(c)
                options.append(fit.QuantOption(
                    choose.Variant(c.key, c.quality, c.higher_is_better, c.band,
                                   weights_gib=(dense + experts - dense0 - experts0) / 2**30,
                                   dense_gib=(dense - dense0) / 2**30,
                                   expert_ratio=experts / experts0 if experts0 else 1.0,
                                   # The one measured first is fetched to be measured.
                                   cached=c is first[0] or cached(c),
                                   # For a list's quality items, each in its own measure.
                                   bits=selection.bits_of(c.revision) or c.scores.get("bits"),
                                   scores={k: c.scores.get(k) for k in
                                           ("kld", "retention", "confident_errors")
                                           if c.scores.get(k) is not None} or None),
                    cands, _choice_out(c), experts_bytes=experts or None))
            if _chooses_speculator(req):
                options += await _speculator_options(
                    intent, slot, model, req, rendered, found, options,
                    expert_cache=bool(moe and "experts" in req.offload),
                    room_gib=max(first[1][0].estimate.headroom, 0.0) / 2**30)
            out.append((slot, options, None))
        return out

    async def _speculator_options(intent, slot, model, req, rendered, found, plain,
                                  *, expert_cache: bool, room_gib: float) -> list:
        """Each quant again with each speculator the model lists that can run here without
        a download -- its own MTP head where the checkpoint keeps one, a drafter already in
        the cache -- as an option of its own: its drafter's weights beside the quant's, its
        KV a token beside the target's, and its speedup at one stream as earlier fits
        measured it, or provisioned for the first never measured, in the order a fit tries
        them (`speculation.trial_order`), so that one is probed only where the list could
        gain from it. Turboquant is never rendered with one (`SPECULATOR_BANNED_KV`)."""
        from dataclasses import replace as _replace
        from vllm_untwisted.requirements import speculator_name
        entries = [e for e in (model.doc.get("spec_models") or [])]
        some = found[rendered[0][0].key]
        usable = []
        for e in entries:
            spec = {k: e[k] for k in ("method", "model") if e.get(k)}
            if not e.get("model"):
                head = some["bytes"].get("mtp", 0)
                if not head:
                    continue            # its quant keeps no head of its own to draft with
                usable.append((spec, None, head / 2**30))
                continue
            if not _cached(e["model"], str(e.get("revision") or "main")):
                continue                # never fetched for a choice the fit makes
            try:
                drafter = await _facts(e["model"], str(e.get("revision") or "main"))
            except HTTPException:
                continue
            usable.append((spec, drafter, facts.weight_bytes(drafter, embedding=True) / 2**30))
        if not usable:
            return []
        weighed = [speculation.SpecOption(
            spec, gib, block=speculation.block_verified(spec.get("method")),
            learned=_speedup_before(intent.model_id, spec, slot.id))
            for spec, _, gib in usable]
        order = speculation.trial_order(weighed, expert_cache=expert_cache, room_gib=room_gib)
        provisioned = next((o for o, _ in order if o.learned is None), None)
        out = []
        for o, why in order:
            drafter = next(d for spec, d, _ in usable if spec == o.spec)
            gain = o.learned if o.learned is not None else (
                speculation.PROVISIONAL_SPEEDUP if o is provisioned else None)
            for (c, _), base_opt in zip(rendered, plain):
                one = _replace(req, quant=c.quant_id, revision=c.revision, select=None,
                               speculator=o.spec, choose_speculator=False)
                try:
                    cands = render.render(intent.name, one, model, app.state.store.get_entry(c.quant_id),
                                          found[c.key], slot, app.state.manager.as_vllm_sees(),
                                          _ngram_source(app.state.store.get_entry(c.quant_id).doc["repo"],
                                                        c.revision),
                                          _processor_of(model, found[c.key]), _parts_offload(),
                                          drafter=drafter, qk_balance=_qk_balance(),
                                          plugins=_plugins())
                except render.Unrenderable:
                    continue
                if not cands:
                    continue
                f = found[c.key]
                per_token = facts.kv_bytes(f, 1, "auto")
                kv_ratio = 1.0 + (facts.draft_token_bytes(f, drafter) / per_token
                                  if per_token else 0.0)
                v = base_opt.variant
                out.append(fit.QuantOption(
                    _replace(v, key=f"{v.key}{choose.SPECULATOR_SEP}{speculator_name(o.spec)}",
                             weights_gib=v.weights_gib + o.drafter_gib,
                             dense_gib=v.dense_gib + o.drafter_gib, kv_ratio=kv_ratio,
                             speedup=gain, cached=v.cached),
                    cands, {**base_opt.choice, "speculator": o.spec, "speculator_why": why},
                    experts_bytes=base_opt.experts_bytes,
                    # Its drafter's layers in its KV: the reserve the expert cache is told,
                    # and the promise judged (`facts.drafted_shape`).
                    kv_shape=_kv_shape(f, (True, drafter))))
        return out

    @api.get("/revisions")
    async def revisions(model: str, quant: str) -> dict:
        """The revisions of a catalogue quant that can be chosen: the repository's branches
        as the hub lists them now, filtered by the quant's pattern -- looked up, never
        catalogued -- and which are already in the cache."""
        store = app.state.store
        base = store.get_entry(model) or store.find_entry("model", model)
        entry = (store.get_entry(quant) or
                 (store.find_entry("quant", quant, base.id) if base else None))
        if base is None or entry is None or entry.kind != "quant":
            raise HTTPException(404, f"no quant {quant!r} of {model!r} in the catalogue")
        pattern = entry.doc.get("revisions")
        if pattern is None:
            found = ["main"]
        else:
            try:
                listed = await templates.run({"op": "branches", "repo": entry.doc["repo"]},
                                             DEFAULT_LAUNCHER, timeout=60.0)
            except engine_env.EngineEnvError as exc:
                raise HTTPException(502, str(exc)) from exc
            found = [b for b in listed["branches"] if re.fullmatch(pattern, b)]
        def downloaded(revision: str) -> bool:
            # The weights, not just a ref: reading one file -- a config for the facts, say
            # -- leaves a ref and a snapshot holding only that file.
            snap = snapshot(entry.doc["repo"], revision)
            return snap is not None and any(snap.glob("*.safetensors"))

        return {"quant": entry.name, "repo": entry.doc["repo"], "pattern": pattern,
                "revisions": [{"revision": r, "cached": downloaded(r)} for r in found]}

    @api.get("/facts")
    async def model_facts(repo: str, revision: str, context: int = 32768,
                          refresh: bool = False) -> dict:
        """What a checkpoint's own files say -- read through the plugin's tools in the
        engine's environment, cached by repo and revision -- and a summary of it."""
        manager: Manager = app.state.manager
        launcher = DEFAULT_LAUNCHER
        software = await fp.software(launcher)
        plugin = " ".join(filter(None, (software.get("pkg.vllm-exl3-plugin"),
                                        software.get("pkg.vllm-exl3-plugin.commit"))))
        degrees = [d for d in (1, 2, 4, 8) if d <= max(len(manager.gpus), 1)]
        try:
            found = await facts.gather(app.state.store, repo, revision, launcher, degrees,
                                       plugin=plugin or None, refresh=refresh)
        except engine_env.EngineEnvError as exc:
            raise HTTPException(502, str(exc)) from exc
        return {"summary": facts.summary(found, context), "facts": found}

    @api.get("/settings")
    def get_settings() -> dict:
        return app.state.store.settings()

    def _apply_hf_token() -> None:
        token = app.state.store.secret("hf_token")
        if token:
            engine_env.EXTRA_ENV["HF_TOKEN"] = token
        else:
            engine_env.EXTRA_ENV.pop("HF_TOKEN", None)
    _apply_hf_token()

    def _hf_token_out() -> dict:
        token = app.state.store.secret("hf_token")
        ambient = os.environ.get("HF_TOKEN")
        shown = token or ambient
        return {"set": bool(shown), "from": "settings" if token else "environment" if ambient
                else None, "hint": f"…{shown[-4:]}" if shown else None}

    @api.get("/settings/hf-token")
    def hf_token() -> dict:
        """Whether downloads have a Hugging Face token, and where from -- never the token:
        its last four characters, to tell one from another."""
        return _hf_token_out()

    @api.put("/settings/hf-token")
    async def put_hf_token(body: HfTokenIn) -> dict:
        """Give downloads a Hugging Face token, or take it away (`token` null) -- kept in the
        store, over one the manager was started with: an env file is a poor place for a
        secret, and a container's is worse. Checked with the hub, where it can be."""
        token = (body.token or "").strip() or None
        app.state.store.set_secret("hf_token", token)
        _apply_hf_token()
        out = _hf_token_out()
        if token:
            try:
                out["user"] = (await templates.run({"op": "whoami"}, DEFAULT_LAUNCHER,
                                                   timeout=30.0))["name"]
            except Exception as exc:
                out["check"] = str(exc)
        return out

    @api.get("/priorities/default")
    def default_priorities() -> list[dict]:
        """The list a new intent starts with (`priorities.DEFAULT`): what "restore defaults"
        puts back -- these, as they are now, so an intent made before they changed can take
        them up."""
        from vllm_untwisted import priorities as P
        return [p.to_doc() for p in P.DEFAULT]

    @api.get("/settings/default")
    def default_status() -> dict:
        """The default model's keeper: which model, and why it is not running if not."""
        return app.state.keeper

    @api.patch("/settings")
    async def patch_settings(body: dict) -> dict:
        # On the loop, not a worker thread: setting a default model may start it.
        ref = body.get("default_intent")
        if ref:
            intent = app.state.store.get_intent(ref) or getattr(
                app.state.store.resolve(ref), "intent", None)
            if intent is None:
                raise HTTPException(404, f"no intent {ref!r}")
            body = {**body, "default_intent": intent.id}
        try:
            for key, value in body.items():
                app.state.store.set_setting(key, value)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if "default_intent" in body:
            keep_default(app)            # now, rather than at the next look
        return app.state.store.settings()

    # -- engines ----------------------------------------------------------------

    @api.get("/engines", response_model=list[EngineOut])
    def list_engines() -> list[EngineOut]:
        return [_engine_out(e, app.state.usage.get(e.id))
                for e in app.state.manager.engines.values()]

    @api.get("/engines/startable")
    def startable() -> list[dict]:
        """What could be started by hand now: each intent not running, with every slot it
        has a fit for -- or, linked to a configuration by hand, any that takes it -- free at
        this moment, in the order it would be placed. A default model on standby is as good
        as free (it gives way)."""
        manager: Manager = app.state.manager
        out = []
        standby = {e.slot.id for e in manager.live() if e.standby and e.in_flight == 0}
        for intent in app.state.store.intents():
            running = manager.engine_for(intent)
            if running is not None and not running.standby:
                continue
            try:
                options = manager.intent_options(intent)
            except Unfitted:
                continue
            slots, seen = [], set()
            for option, entry in options:
                held = {d for d in option.displaced}
                if (held and not held <= standby) or option.slot.id in seen:
                    continue
                seen.add(option.slot.id)
                slots.append({"slot": option.slot.name, "slot_id": option.slot.id or None,
                              "config": entry.name})
            if slots:
                out.append({"intent": intent.id, "handle": intent.handle, "name": intent.name,
                            "slots": slots})
        return out

    @api.get("/engines/{engine_id}/log")
    def engine_log(engine_id: str, n: int = 400) -> dict:
        """The last lines an engine wrote, as kept in memory: what a page opened on it starts
        from, before `engine.log` events follow."""
        engine = app.state.manager.engines.get(engine_id)
        if engine is None:
            if engine_id in app.state.ended_logs:      # a start that failed, dropped since
                return {"id": engine_id, "lines": app.state.ended_logs[engine_id][-max(1, n):]}
            raise HTTPException(404, f"no engine {engine_id!r}")
        return {"id": engine_id, "lines": list(engine.supervisor.log_tail(max(1, min(n, 5000))))}

    @api.get("/engines/{engine_id}", response_model=EngineOut)
    def get_engine(engine_id: str) -> EngineOut:
        engine = app.state.manager.engines.get(engine_id)
        if engine is None:
            raise HTTPException(404, f"no engine {engine_id!r}")
        return _engine_out(engine, app.state.usage.get(engine_id))

    @api.post("/engines", response_model=EngineOut, status_code=202)
    async def start_engine(body: StartIn) -> EngineOut:
        """Start a configuration, or an intent's, in a free slot -- the named one, or the
        smallest that fits. Never stops anything to make room: that is a decision about
        what someone else is using, and a start request is not the place to make it.
        Returns at once; the outcome arrives on the event stream."""
        manager: Manager = app.state.manager
        if app.state.shutting_down:
            # Otherwise a start can land between the shutdown's stop and its exit, and the
            # engine it launches has no one left to stop it.
            raise HTTPException(503, "the manager is shutting down")
        intent = None
        ref = body.ref
        if body.intent is not None:
            intent = app.state.store.get_intent(body.intent)
            if intent is None:
                raise HTTPException(404, f"no intent {body.intent!r}")
            manager.release(intent.id)            # started by hand: not held any more
            running = manager.engine_for(intent)
            if running is not None and running.standby:
                running.standby = False          # the default model, asked for by hand
                return _engine_out(running)
            if running is not None:
                raise HTTPException(409, f"{intent.handle!r} is already running")
        elif ref is None:
            raise HTTPException(422, "name a configuration (ref) or an intent")

        def reserve():
            return (manager.reserve_intent(intent, slot=body.slot) if intent is not None
                    else manager.reserve(ref, slot=body.slot))
        try:
            try:
                engine = reserve()
            except NoRoom:
                # The default model on standby is as good as not running: out of the way,
                # and again. Nothing else is stopped for a start.
                if not await clear_standby(app):
                    raise
                engine = reserve()
        except Unfitted as exc:
            raise HTTPException(409, str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except NoRoom as exc:
            raise HTTPException(409, str(exc)) from exc
        start_in_background(app, engine)
        return _engine_out(engine)

    @api.post("/engines/stop", response_model=list[EngineOut])
    async def stop_all(force: bool = False) -> list[EngineOut]:
        stopping = [_engine_out(e) for e in app.state.manager.engines.values()]
        for engine in list(app.state.manager.engines.values()):
            _by_hand(engine)
        await stop_engines(app, force=force)
        return stopping

    def _by_hand(engine: Engine) -> None:
        """A stop someone asked for: what the engine was serving is told so, not retried
        into starting it again, and on-demand leaves its intent be for a while."""
        engine.stopped_by_hand = True
        if engine.intent is not None and not engine.trial:
            app.state.manager.hold(engine.intent.id)

    @api.post("/engines/{engine_id}/stop", response_model=EngineOut)
    async def stop_one(engine_id: str, force: bool = False) -> EngineOut:
        engine = app.state.manager.engines.get(engine_id)
        if engine is None:
            raise HTTPException(404, f"no engine {engine_id!r}")
        _by_hand(engine)
        await stop_engines(app, engine_id, force=force)
        return _engine_out(engine)

    # -- storage: what the hub cache holds ----------------------------------------------------

    def _uses_index():
        """What uses the cache's revisions, read from the store once: `uses(repo, rev)` is
        then each revision's answer from memory. Read again for every revision, with every
        fit's record parsed each time, the Storage page took 44 s and held the server for it
        (the user, 2026-12-30)."""
        store = app.state.store
        run = {i.configuration_id for i in store.intents()} | \
            {f.config_id for f in store.fits() if f.config_id}
        by_repo: dict[str, list] = {}
        for e in store.list():
            by_repo.setdefault(e.config.option("model"), []).append(e)
        live = [(e.id, e.launched or e.entry.config) for e in app.state.manager.live()]
        evidence = _evidence()

        def uses(repo: str, rev) -> tuple[list[str], list[str], list[str]]:
            """The configurations that would run a revision -- an intent's, linked by hand
            or kept by a fit -- the live engines running one, and configurations that name
            it but that nothing runs: kept, but no reason to keep the weights."""
            names = set(rev.names) | {rev.commit}

            def names_it(config) -> bool:
                if config.option("model") != repo:
                    return False
                asked = config.option("revision")
                # Or loads its n-gram tables, from another revision (`ngram_share`).
                return (asked or "main") in names or config.env.get(ngram_share.ENV) in names
            naming = [e for e in by_repo.get(repo, ()) if names_it(e.config)]
            engines = [eid for eid, config in live if names_it(config)]
            used = [e.name for e in naming if e.id in run]
            # What a fit rests on and no configuration names -- nothing fits there, measured
            # on it: a refit with nothing changed measures it again, so it is kept, not litter.
            for where, revision, label in evidence:
                if where == repo and revision in names and label not in used:
                    used.append(label)
            return used, engines, [e.name for e in naming if e.id not in run]
        return uses

    def _uses(repo: str, rev) -> tuple[list[str], list[str], list[str]]:
        """One revision's uses (`_uses_index`)."""
        return _uses_index()(repo, rev)

    def _evidence() -> list[tuple[str, str, str]]:
        """(repo, revision, what to call it) of each fit's evidence that no configuration
        it keeps names (`fit.evidence_of`)."""
        store = app.state.store
        out = []
        slots = {s.id: s.name for s in app.state.manager.slots()}
        for intent in store.intents():
            here = {s.id: s for s in app.state.manager.slots()}
            for f in store.fits(intent.id):
                if fit.too_small(intent.requirements, here.get(f.slot_id)) is not None:
                    continue      # set aside: the intent no longer wants that slot
                key = fit.evidence_in(f.doc)
                if not key or "@" not in key:
                    continue
                name, _, revision = key.partition("@")
                entry = store.find_entry("quant", name, intent.model_id or "")
                kept = store.get(f.config_id) if f.config_id else None
                if entry is None or (kept is not None
                                     and kept.config.option("revision") == revision):
                    continue
                where = slots.get(f.slot_id, (f.doc.get("slot") or {}).get("name", "?"))
                out.append((entry.doc["repo"], revision,
                            f"{intent.handle} @ {where} ({'nothing fits: measured on it' if not f.config_id else 'its fit rests on it'})"))
        return out

    async def _shared(cache: Path, sweep=None) -> dict | None:
        """The shared blob store, by the library in the engine's environment: None where
        the cache has none; what it holds unreferenced; and, with `sweep`, collected."""
        if not (cache / "blobs" / ".huggingface-shared-blobs").is_file():
            return None
        try:
            return await templates.run({"op": "shared", "cache": str(cache), "sweep": sweep},
                                       DEFAULT_LAUNCHER, timeout=600.0)
        except engine_env.EngineEnvError as exc:
            return {"available": False, "error": str(exc)}

    def _broken_out(cache: Path) -> dict:
        found = storage.broken(cache)
        return {"lost": [{"repo": b.repo, "link": b.link} for b in found if b.used],
                "unused": sum(1 for b in found if not b.used)}

    # -- updates: what is in use, against the hub (`cache-freshness`) -----------------------

    def _snapshot_files(repo: str, revision: str) -> tuple[str | None, dict[str, str]]:
        """The cached snapshot's commit, and each file by its blob's name."""
        snap = snapshot(repo, revision)
        if snap is None:
            return None, {}
        out = {}
        for f in snap.rglob("*"):
            if f.is_symlink() or f.is_file():
                out[str(f.relative_to(snap))] = (Path(os.readlink(f)).name if f.is_symlink()
                                                 else "")
        return snap.name, out

    async def _check_component(c: uses.Component) -> dict:
        """One component against the hub: whether its branch has moved from the commit it is
        held to, and which of the files it reads that changed -- added, removed or
        different. Where the hub has dropped the held commit, what the cache holds of it is
        compared instead."""
        row = {"key": c.key, "kind": c.kind, "repo": c.repo, "ref": c.ref, "held": c.commit,
               "hub": None, "used_by": c.used_by, "weights": c.weights, "target": c.target,
               "reads": list(c.files),
               "changed": [], "gone": False, "error": None, "approved": None}
        if c.commit is None:
            return row                      # nothing fetched yet: nothing to be held to
        try:
            head = await templates.run({"op": "files", "repo": c.repo, "revision": c.ref},
                                       DEFAULT_LAUNCHER, timeout=120.0)
            row["hub"] = head["commit"]
            if head["commit"] == c.commit:
                return row
            was = await templates.run({"op": "files", "repo": c.repo, "revision": c.commit},
                                      DEFAULT_LAUNCHER, timeout=120.0)
        except engine_env.EngineEnvError as exc:
            row["error"] = str(exc)
            return row
        old, old_sizes = was.get("files") or {}, was.get("sizes") or {}
        if was.get("gone"):
            row["gone"] = True
            _, old = _snapshot_files(c.repo, c.commit)
        new, new_sizes = head.get("files") or {}, head.get("sizes") or {}
        for path in sorted(set(old) | set(new)):
            if not c.reads(path) or old.get(path) == new.get(path):
                continue
            row["changed"].append({
                "path": path, "change": ("added" if path not in old else "removed"
                                         if path not in new else "modified"),
                "old_size": old_sizes.get(path), "new_size": new_sizes.get(path)})
        return row

    async def _check_buckets() -> list[dict]:
        settings = app.state.store.settings()
        out = []
        if settings.get("loras_bucket") and not settings.get("loras_dir"):
            row = {"name": "LoRA index", "source": settings["loras_bucket"], "changed": False,
                   "error": None, "approved": None}
            try:
                got = await templates.run({"op": "bucket_hash", "bucket": settings["loras_bucket"],
                                           "path": "lora_index.json.gz"}, DEFAULT_LAUNCHER,
                                          timeout=120.0)
                row["changed"] = got["hub"] != got["here"]
            except engine_env.EngineEnvError as exc:
                row["error"] = str(exc)
            out.append(row)
        if settings.get("evals_repo") and not settings.get("evals_dir"):
            repo = settings["evals_repo"]
            row = {"name": "eval sets", "source": repo, "changed": False, "error": None,
                   "approved": None}
            try:
                got = await templates.run({"op": "files", "repo": repo}, DEFAULT_LAUNCHER,
                                          timeout=120.0)
                ref = hub_cache() / f"models--{repo.replace('/', '--')}" / "refs" / "main"
                row["changed"] = not ref.is_file() or ref.read_text().strip() != got["commit"]
            except engine_env.EngineEnvError as exc:
                row["error"] = str(exc)
            out.append(row)
        return out

    def _updates_out() -> dict:
        found = app.state.updates or {"state": "never", "components": [], "buckets": []}
        return {k: v for k, v in found.items() if k != "uses"}

    def _update_row(key: str) -> tuple[dict, uses.Component]:
        found = app.state.updates or {}
        if found.get("state") != "done":
            raise HTTPException(409, "check for updates first")
        row = next((r for r in found["components"] if r["key"] == key), None)
        if row is None:
            raise HTTPException(404, f"the last check found nothing for {key!r}")
        return row, found["uses"][key]

    def _mark_refit(repo: str, revision: str) -> None:
        """The fits resting on `repo@revision` want a refit: new weights may not measure as
        the old did."""
        store = app.state.store
        mark = f"{repo}@{revision} changed upstream: refit it"
        for f in store.fits():
            config = store.get(f.config_id) if f.config_id else None
            names = config is not None and config.config.option("model") == repo and (
                str(config.config.option("revision") or "main") == revision
                or config.config.env.get(ngram_share.ENV) == revision)
            spec = config.config.option("speculative_config") if config is not None else None
            drafts = isinstance(spec, dict) and spec.get("model") == repo and \
                str(spec.get("revision") or "main") == revision
            # Or what it rests on, measured and keeping nothing (`fit.evidence_in`):
            # a catalogue quant's name and revision.
            quant, _, rev = (fit.evidence_in(f.doc) or "").partition("@")
            intent = store.get_intent(f.intent_id)
            entry = store.find_entry("quant", quant, intent.model_id or "") \
                if rev == revision and intent is not None else None
            rests = entry is not None and entry.doc.get("repo") == repo
            if names or drafts or rests:
                store.mark_fit(f.intent_id, f.slot_id, upstream=mark)

    @api.get("/updates")
    def get_updates() -> dict:
        """What the last check for updates found of what is in use."""
        return _updates_out()

    @api.post("/updates/check", status_code=202)
    async def check_updates() -> dict:
        """Check everything in use against the hub, component by component (`uses.py`):
        each branch against the commit it is held to, and of what moved, which files that
        are read changed; and the LoRA index and eval sets. Nothing is fetched or moved --
        each update is reviewed and approved on its own. Each is said as it is checked."""
        if (app.state.updates or {}).get("state") == "checking":
            raise HTTPException(409, "a check is under way")
        found = uses.in_use(app.state.store)
        app.state.updates = {"state": "checking", "started_at": time.time(), "components": [],
                             "buckets": [], "of": len(found),
                             "uses": {c.key: c for c in found}}

        async def run() -> None:
            done = app.state.updates

            async def one(c):
                done["components"].append(await _check_component(c))
                app.state.events.publish("updates.changed", **_updates_out())
            await asyncio.gather(*(one(c) for c in found))
            done["components"].sort(key=lambda r: (r["kind"], r["repo"], r["ref"]))
            done["buckets"] = await _check_buckets()
            done.update(state="done", checked_at=time.time())
            app.state.events.publish("updates.changed", **_updates_out())
        app.state.updates_task = asyncio.create_task(run(), name="check for updates")
        return _updates_out()

    @api.get("/updates/review")
    async def review_update(key: str) -> dict:
        """What an update would take, to be read before it is approved: the branch's commits
        since the one held to -- each with its message, authors and date -- and the files
        read that changed. `found` false where the held commit is not in the branch's
        history: rewritten under it, or further back than is read."""
        row, c = _update_row(key)
        try:
            got = await templates.run({"op": "commits", "repo": c.repo, "revision": c.ref,
                                       "since": c.commit}, DEFAULT_LAUNCHER, timeout=120.0)
        except engine_env.EngineEnvError as exc:
            raise HTTPException(502, str(exc)) from exc
        return {**row, "commits": got["commits"], "found": got["found"]}

    @api.get("/updates/text")
    async def update_text(key: str, path: str, side: str) -> dict:
        """A changed file's text before (`old`, the held commit) or after (`new`, the hub's)
        -- only of what the update changes, and only small text files. Before, where the hub
        has dropped the held commit, is what the cache holds of it."""
        row, c = _update_row(key)
        if side not in ("old", "new"):
            raise HTTPException(422, "side is old or new")
        if path not in [f["path"] for f in row["changed"]]:
            raise HTTPException(404, f"{path} is not among what {key} changes")
        if side == "old" and row["gone"]:
            snap = snapshot(c.repo, c.commit)
            local = snap / path if snap is not None else None
            if local is None or not local.is_file():
                return {"text": None, "why": "the hub no longer has it, nor the cache"}
            try:
                return {"text": local.read_text()}
            except UnicodeDecodeError:
                return {"text": None, "why": "not text"}
        try:
            return await templates.run({"op": "text", "repo": c.repo, "path": path,
                                        "revision": c.commit if side == "old" else row["hub"]},
                                       DEFAULT_LAUNCHER, timeout=120.0)
        except engine_env.EngineEnvError as exc:
            raise HTTPException(502, str(exc)) from exc

    @api.post("/updates/approve", status_code=202)
    async def approve_update(body: ApproveIn) -> dict:
        """Take one update, as reviewed: `commit` is the one the check found, and if the
        branch has moved again since, it is refused -- what is approved is what was read.
        Weights are downloaded at that commit and held to it once here, and the fits on them
        marked for refit; a template is read and pinned there; a tokenizer or a LoRA held
        there, fetched at its next start. An engine running is not touched: what it starts
        with next is."""
        store = app.state.store
        if body.key.startswith("bucket:"):
            return _approve_bucket(body.key.removeprefix("bucket:"))
        row, c = _update_row(body.key)
        if not row["hub"] or row["hub"] == c.commit:
            raise HTTPException(409, f"{body.key} has no update to approve")
        if body.commit != row["hub"]:
            raise HTTPException(409, f"the check found {row['hub'][:12]}, not "
                                f"{body.commit[:12]}: check again")
        out: dict = {"key": body.key, "commit": body.commit}
        if c.target == "fixed":
            raise HTTPException(422, f"{c.repo} is held at {c.commit[:12]} by the catalogue")
        if c.target == "template":
            entry = store.get_entry(c.entry)
            try:
                if c.kind == "base_template":
                    got = await templates.fetch_base(entry.name, DEFAULT_LAUNCHER,
                                                     revision=body.commit, path=c.files[0])
                else:
                    got = await templates.fetch(entry.doc, DEFAULT_LAUNCHER, revision=body.commit)
            except templates.TemplateError as exc:
                raise HTTPException(422, str(exc)) from exc
            store.pin_template(entry.id, got["text"], got.get("revision"), got.get("path"))
        elif c.target == "hub_lora":
            store.set_hub_revision(c.entry, body.commit)
        elif c.kind in ("weights", "draft"):
            running = app.state.downloads.get(f"{c.repo}@{c.ref}")
            if running is not None and running["state"] == "running" \
                    and running.get("commit") != body.commit:
                raise HTTPException(409, f"{c.repo}@{c.ref} is downloading at the commit it is "
                                    f"held to: approve this when that is done")
            job = _download_job(c.repo, c.ref, commit=body.commit)
            out["downloading"] = job["key"]
        else:
            # Small, or (tables) fetched with the revision that loads them: at the next start.
            pins.hold(store, c.repo, c.ref, body.commit)
        if c.weights:
            _mark_refit(c.repo, c.ref)
        row["approved"] = {"commit": body.commit, "at": time.time(),
                           "downloading": out.get("downloading")}
        app.state.events.publish("updates.changed", **_updates_out())
        return out

    def _approve_bucket(name: str) -> dict:
        found = app.state.updates or {}
        row = next((b for b in found.get("buckets", []) if b["name"] == name), None)
        if found.get("state") != "done" or row is None or not row["changed"]:
            raise HTTPException(409, f"the last check found no update to {name}")
        if name == "LoRA index":
            app.state.hub_index = hub_index.HubIndex()
        elif name == "eval sets":
            app.state.evalsets.clear()
        row["approved"] = {"at": time.time()}
        app.state.events.publish("updates.changed", **_updates_out())
        return {"key": f"bucket:{name}"}

    @api.get("/storage")
    async def list_storage() -> dict:
        """What the hub cache holds: every repo with a revision of weights downloaded --
        each revision's size, what only it holds (what removing it frees), when it came,
        and what names or runs it -- and the downloads under way."""
        cache = hub_cache()
        uses = _uses_index()

        def read() -> tuple[list, dict | None, dict]:
            # The disk's, in a worker: a slow walk holds nothing else up.
            repos = []
            for r in storage.scan(cache):
                doc = r.to_doc()
                for rev, out in zip(r.revisions, doc["revisions"]):
                    out["used_by"], out["running"], out["unlinked"] = uses(r.repo, rev)
                repos.append(doc)
            try:
                disk = shutil.disk_usage(cache)
                free = {"total": disk.total, "free": disk.free}
            except OSError:
                free = None
            return repos, free, _broken_out(cache)
        repos, free, broken = await asyncio.to_thread(read)
        return {"cache": str(cache), "disk": free, "repos": repos,
                "downloads": [_download_out(j) for j in app.state.downloads.values()],
                "shared": await _shared(cache), "broken": broken}

    @api.post("/storage/clean")
    async def clean_storage() -> dict:
        """What the cache holds that nothing uses: shared payloads no repo links -- collected
        by the library's sweep -- and links to payloads gone that no snapshot names."""
        cache = hub_cache()
        shared = await _shared(cache, sweep="all")
        cleared = storage.clear_broken(cache)
        app.state.events.publish("storage.changed", freed=(shared or {}).get("freed", 0))
        return {"shared": shared, "links_removed": cleared, "broken": _broken_out(cache)}

    @api.post("/storage/incomplete")
    async def clear_incomplete(body: IncompleteIn) -> dict:
        """Take out what downloads of a repo stopped part way left: its `.incomplete` blobs.
        Not while a download of it runs, which is writing them. Resuming one later fetches
        again what they held -- which a resume mostly does anyway. With a cache inside a
        container, the Storage page is the one way to reach them."""
        if any(j["repo"] == body.repo and j["state"] == "running"
               for j in app.state.downloads.values()):
            raise HTTPException(409, f"a download of {body.repo} is under way: pause or "
                                "cancel it first")
        kind = body.kind or "model"
        blobs = hub_cache() / f"{kind}s--{body.repo.replace('/', '--')}" / "blobs"
        freed = 0
        for b in list(blobs.iterdir()) if blobs.is_dir() else []:
            if b.name.endswith(".incomplete") and b.is_file():
                with contextlib.suppress(OSError):
                    size = b.stat().st_size
                    b.unlink()
                    freed += size
        app.state.events.publish("storage.changed", repo=body.repo, freed=freed)
        return {"freed": freed}

    @api.delete("/storage")
    async def remove_storage(kind: str, repo: str, commit: str) -> dict:
        """Take a revision out of the cache. Not while an engine runs it; a configuration
        that names it would download it again when started."""
        cache = hub_cache()
        found = next((rev for r in storage.scan(cache) if r.kind == kind and r.repo == repo
                      for rev in r.revisions if rev.commit == commit), None)
        if found is None:
            raise HTTPException(404, f"no revision {commit[:12]} of {repo} in the cache")
        _, running, _ = _uses(repo, found)
        if running:
            raise HTTPException(409, f"{repo} at {', '.join(found.names) or commit[:12]} is "
                                f"running ({running[0]}); stop it first")
        removed = storage.remove(cache, kind, repo, commit)
        freed, note = removed.freed, None
        if removed.shared:
            # The payloads it left unreferenced, collected by the library -- or left, said.
            swept = await _shared(cache, sweep=removed.shared)
            if swept and swept.get("available"):
                freed += swept.get("freed", 0)
                left = removed.shared_bytes - swept.get("freed", 0)
                if left > 2**20:
                    note = (f"{left / 2**30:.1f} GiB of shared payloads it used were not "
                            f"collected: \"clean up\" on this page tries again")
            else:
                note = (f"{removed.shared_bytes / 2**30:.1f} GiB of shared payloads were left "
                        f"in place: the engine's huggingface_hub cannot collect them")
        app.state.events.publish("storage.changed", repo=repo, freed=freed)
        return {"freed": freed, "note": note}

    # -- devices: the cards, and what their memory has done --------------------------------

    @api.get("/devices")
    def list_devices() -> dict:
        """Every card ever seen, by UUID: what it is, whether it is here now and where, the
        space the appliance counts as its own to share out, and what its memory has done
        since the watch was last reset -- least and most free, and the most used that our
        engines' budgets do not account for. With whether this is WSL, which decides what
        overcommitting a card does."""
        manager: Manager = app.state.manager
        here = {g.uuid: g.index for g in manager.gpus if g.uuid}
        seen = app.state.watch.cards
        out = []
        for uuid, doc in app.state.store.devices().items():
            out.append({"uuid": uuid, "name": doc.get("name"), "total_gib": doc.get("total_gib"),
                        "capacity_gib": doc.get("capacity_gib"),
                        # What a default space was worked out from, until a person sets one.
                        "capacity_assumed": doc.get("capacity_assumed"), "present": uuid in here,
                        "index": here.get(uuid), "watch": seen[uuid].to_doc()
                        if uuid in seen else None})
        return {"wsl": devices.wsl(), "devices": out}

    @api.patch("/devices/{uuid}")
    def patch_device(uuid: str, body: DevicePatch) -> dict:
        """Set how much of a card the appliance counts as its own to share out: all of it
        on a dedicated card, less on one something else uses -- chosen against what its
        memory has been seen to do. Slots are shares of it, so their budgets move with it."""
        try:
            app.state.store.set_capacity(uuid, body.capacity_gib)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # Every slot on it a new budget: its fits judged again, now -- as a share changed is.
        _slots_changed()
        return next(d for d in list_devices()["devices"] if d["uuid"] == uuid)

    @api.post("/devices/watch/reset")
    def reset_watch(body: WatchResetIn) -> dict:
        """Start the memory history over -- one card's or every card's -- from what each
        holds now."""
        app.state.watch.reset(body.uuid)
        for uuid, seen in app.state.watch.cards.items():
            app.state.store.observe(f"vram:{uuid}", seen.to_doc())
        return {"reset": body.uuid or "all"}

    @api.post("/box/measure")
    async def measure_box() -> dict:
        """Measure again what fits are predicted from: the model cache's disk -- read from
        the largest checkpoint on it -- and the link to each card no engine is on (one in
        use would read slow). Asked for when the disk changed, or is quiet now. The figures
        before are kept if a measurement fails."""
        manager: Manager = app.state.manager
        busy = {i for e in manager.live() for i in e.slot.gpus}
        cache = hub_cache()
        repos = storage.scan(cache) if cache.is_dir() else []
        snap = next((snapshot(r.repo, r.revisions[0].commit, cache) for r in repos
                     if r.kind == "model" and r.revisions), None)
        measured, skipped = [], [g.index for g in manager.gpus if g.index in busy]
        if snap is not None:
            await fit.box_link(app.state.store, None, snap, DEFAULT_LAUNCHER, fresh=True)
            measured.append("disk")
        for g in manager.gpus:
            if g.index not in busy:
                await fit.box_link(app.state.store, g.index, None, DEFAULT_LAUNCHER, fresh=True)
                measured.append(f"gpu{g.index}")
        app.state.events.publish("box.measured", measured=measured)
        return {"measured": measured, "skipped_busy_gpus": skipped,
                "no_checkpoint_to_read": snap is None, **box()}

    @api.get("/box")
    def box() -> dict:
        """The cards, the slots engines run in, host memory, what has been measured of the
        box (`observations`: the link to each card, the disk each checkpoint is on), and
        anything reclaimed at startup. Shown so a person can see what decisions are made
        from -- and notice when something reads wrong."""
        manager: Manager = app.state.manager
        # The disk the model cache is on now -- one measured before, of a cache since moved
        # (a bind mount, then a volume), is another device's, and not this one's speed.
        where = hub_cache()
        while not where.exists() and where != where.parent:
            where = where.parent
        try:
            cache_disk = f"disk:dev{os.stat(where).st_dev}"
        except OSError:
            cache_disk = None
        return {
            "gpus": [{"index": g.index, "total_gib": g.total_gib, "name": g.name}
                     for g in manager.gpus],
            "memory": host_memory(),
            "observations": app.state.store.observations(),
            "cache_disk": cache_disk,
            # What the engines are built on, as capability levels (`base_version`).
            "software": {"vllm": base_version(manager.software.get("pkg.vllm")),
                         "exllamav3": manager.software.get("pkg.exllamav3")},
            "slots": [{"id": s.id or None, "name": s.name, "gpus": list(s.gpus),
                       "vram_gib": s.vram_gib, "any_of": s.any_of} for s in manager.slots()],
            "reclaimed_orphans": [f"pid {o.pid}: {o.cmdline[:120]}"
                                  for o in manager.reclaimed_orphans],
        }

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
    ui_routes(app)
    return app


#: How long a fetched eval set is used before the repo is asked again.
EVALS_TTL = 600.0

#: Where the UI is built to (`frontend/vite.config.ts`), inside the package so it ships in
#: the wheel and is served by this process, on this port.
UI = Path(__file__).resolve().parent.parent / "ui"

NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>untwisted</title>
<p>The UI is not built. In <code>frontend/</code>: <code>npm install && npm run build</code>,
or <code>npm run dev</code> for a development server against this manager.
The API is at <a href="/docs">/docs</a>.</p>"""


def ui_routes(app: FastAPI, root: Path | None = None) -> None:
    """The UI: its files as they are, and `index.html` for any other path, since its
    routes are its own. Registered last, so nothing it answers can shadow the API -- and
    an unknown path under `/api` is still the API's 404, not a page."""
    root = (root or UI).resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def ui(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, f"no endpoint /{path}")
        if path == "v1" or path.startswith("v1/"):
            # A client pointed at the management port: say where inference is.
            raise HTTPException(404, "inference is served by the router, on its own port "
                                "(untwisted serve --router-port)")
        index = root / "index.html"
        if not index.is_file():
            return HTMLResponse(NOT_BUILT)
        wanted = (root / path).resolve()
        if path and wanted.is_file() and root in wanted.parents:
            # Hashed bundle names change with their content: those can be kept for ever.
            cache = ("public, max-age=31536000, immutable" if "assets" in wanted.parts
                     else "no-cache")
            return FileResponse(wanted, headers={"Cache-Control": cache})
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def host_memory() -> dict | None:
    """Host RAM, GiB: the machine's, what is available now, and a container's limit if one
    is set -- the least of which is what offloaded weights can have at most. Host RAM is
    shared with everything else on the box and no slot holds any of it; this is what can be
    said of it."""
    info = {}
    with contextlib.suppress(OSError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                info[key] = int(rest.split()[0]) * 1024
    if "MemTotal" not in info:
        return None
    limit = None
    with contextlib.suppress(OSError, ValueError):
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        limit = None if raw == "max" else int(raw)
    gib = 2**30
    return {"total_gib": round(info["MemTotal"] / gib, 1),
            "available_gib": round(info.get("MemAvailable", 0) / gib, 1),
            "limit_gib": round(limit / gib, 1) if limit and limit < info["MemTotal"] else None}


#: A version past a release: a development build's, or one with a local part.
_PAST_RELEASE = re.compile(r"(\.dev\d*|\+|rc\d|a\d|b\d)")


def base_version(version: str | None) -> str | None:
    """A version as the capability level it stands for. vLLM built from a fork of its
    0.35 tag says 0.35.1.dev25+g6089ff6ee.precompiled -- its build guessing at the next
    release from the commits past the tag -- so a version past a release is taken to its
    major and minor, which is what the build is of. A release is said as it is. Not
    reversing the guess: its scheme may change, and the level is all that is wanted
    (the user, 2026-12-12)."""
    if not version:
        return None
    if not _PAST_RELEASE.search(version):
        return version
    return ".".join(version.split(".")[:2])


def _download_out(job: dict) -> dict:
    return {k: job.get(k) for k in ("key", "repo", "revision", "commit", "state", "bytes",
                                    "total", "error", "waiting", "rate", "eta_s", "stalled_s",
                                    "net_rate")}


def _read_progress(path: Path) -> dict | None:
    """The library's count of a download (`hub_fetch._progress_class`), if it keeps one."""
    try:
        doc = json.loads(path.read_text())
        return {"transfer": int(doc["transfer"]), "written": int(doc["written"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


#: Of what a revision's facts say it holds, what its snapshot must hold to be called
#: downloaded: a share short of all, for files the facts count and a snapshot may not hold.
WHOLE_SHARE = 0.9
#: How often a download's progress is sampled; how long it runs, and how much lands, before
#: its rate and time left are said.
DOWNLOAD_SAMPLE_S = 1.0
DOWNLOAD_SETTLE_S = 60.0
#: With the library's own count, how long it runs before its rate is said.
DOWNLOAD_COUNTED_SETTLE_S = 10.0
DOWNLOAD_FIRST_BATCH = 256 * 2**20


def _xet_cache() -> Path | None:
    """Where Xet keeps what it is fetching, before files land in the hub cache."""
    if where := os.environ.get("HF_XET_CACHE"):
        return Path(where)
    home = os.environ.get("HF_HOME")
    path = (Path(home) if home else Path.home() / ".cache" / "huggingface") / "xet"
    return path if path.exists() else None


#: Kept free beyond what a download needs: the disk is the system's as well as the cache's.
#: Of a base model's refusals of a KV type, the scopes -- software and card -- kept: an
#: upgrade or another card adds one, and the oldest go.
REFUSAL_SCOPES = 4
#: Where the regression suite and its runs are kept, how many runs, and how often a run
#: looks whether its refits have ended.
REGRESS_SUITE = "regress:suite"
REGRESS_RUNS = "regress:runs"
REGRESS_KEPT = 20
REGRESS_POLL_S = 5.0
DISK_MARGIN = 2 * 2**30


def _snapshot_bytes(repo: str, revision: str, without: str | None = None) -> int:
    """What a revision's snapshot already holds, its links followed: what a download of it
    need not fetch again -- less the file `without` names, where it is not to be fetched."""
    snap = snapshot(repo, revision)
    if snap is None:
        return 0
    total = 0
    for f in snap.rglob("*"):
        try:
            if f.is_file() and f.name != without:
                total += f.stat().st_size
        except OSError:
            continue
    return total


def _tree_bytes(root: Path) -> int:
    """Bytes under a directory, partly written files included."""
    total = 0
    with contextlib.suppress(OSError):
        for p in root.rglob("*"):
            with contextlib.suppress(OSError):
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
    return total


def _require(app: FastAPI, ref: str) -> ConfigEntry:
    entry = app.state.store.get(ref)
    if entry is None:
        raise HTTPException(404, f"no configuration {ref!r}")
    return entry


def _engine_out(engine: Engine, usage: dict | None = None) -> EngineOut:
    event = engine_event(engine)
    return EngineOut(
        id=engine.id, state=event["state"], config=event["config"],
        config_id=event["config_id"], slot=engine.slot.name, intent=event["intent"],
        port=event["port"], pid=engine.record.pid if engine.record else None,
        startup_seconds=event["startup_seconds"], compile_state=event["compile_state"],
        failure_kind=event["failure_kind"], failure_summary=event["failure_summary"],
        facts=event["facts"], reclaimed_shm=event["reclaimed_shm"],
        in_flight=engine.in_flight, idle_seconds=round(engine.idle_for(), 1),
        trial=engine.trial, standby=engine.standby, downloading=engine.downloading,
        paging=engine.paging, resources=usage or {},
        config_yaml=fit.launched_as(engine)[0] if engine.launched else None,
        command=fit.launched_as(engine)[1] if engine.launched else None,
        launched={k: (engine.launched or engine.entry.config).option(k) for k in (
            "model", "revision", "kv_cache_dtype", "max_model_len", "max_num_seqs",
            "gpu_memory_utilization", "cpu_offload_gb", "max_lora_rank", "max_loras")
            if (engine.launched or engine.entry.config).option(k) is not None},
        intent_modes=[m.as_ for m in engine.intent.modes] if engine.intent else [],
    )


def _candidate_out(c) -> dict:
    e = c.estimate
    return {"fits": c.fits, "notes": c.notes, "rendered": c.config.render(),
            "options": c.config.options, "env": c.config.env,
            "estimate_gib": {k: round(v / 2**30, 2) for k, v in (
                ("weights", e.weights), ("kv", e.kv), ("overhead", e.overhead),
                ("offloaded", e.offloaded), ("on_disk", e.on_disk), ("needed", e.needed), ("budget", e.budget),
                ("headroom", e.headroom))}}


def _kept_of(choice) -> dict | None:
    """A chosen point as a fit's kept summary says one (`fit._provides`): what a list's items
    are judged against, and what `fit.changes` compares -- for a choice not yet made."""
    if choice is None:
        return None
    quant, _, revision = (choice.quant or "").partition("@")
    revision, _, spec = revision.partition(choose.SPECULATOR_SEP)
    return {"context": choice.context, "sequences": choice.sequences,
            "kv_reserve": choice.reserve, "kv_cache_dtype": choice.kv_cache_dtype,
            "slowdown": choice.slowdown,
            **({"speedup": choice.speedup} if choice.speedup else {}),
            **({"speculator": {"name": spec}} if spec else {}),
            "quant": {"quant": quant or None, "revision": revision or None,
                      "scores": {**(choice.scores or {}),
                                 **({"bits": choice.bits} if choice.bits else {})}}}


def _previous_out(prev: dict | None, listed, quality_default, quality_refs) -> dict | None:
    """A fit's previous, as the fits view shows it: when, what it ran, what it kept, each
    priority met or short by the list now, and its starts."""
    if not prev:
        return None
    kept = prev.get("kept")
    return {"fitted_at": prev.get("fitted_at"), "config": (prev.get("config") or {}).get("name"),
            "kept": kept, "attempts": prev.get("attempts") or [],
            "items": fit.items_met(listed, kept, quality_default, quality_refs)
            if listed and kept else []}


def _requirements_out(store, req) -> dict | None:
    if req is None:
        return None
    from vllm_untwisted import priorities as P
    quant = store.get_entry(req.quant)
    return {**req.to_doc(), "quant": quant.name if quant else req.quant, "quant_id": req.quant,
            # Its list -- its own, or as its bounds say it -- and what in it is harmless and
            # probably not meant.
            "priorities": P.to_doc(req.ordered()), "priority_warnings": P.lint(req.ordered())}


def _mode_out(mode, link) -> dict:
    templated = bool(mode and mode.doc.get("chat_template"))
    return {"id": link.mode_id, "mode": mode.name if mode else None, "as": link.as_,
            "implicit": mode.doc.get("implicit") if mode else None,
            # Only chat completions can carry a request template in this vLLM.
            "endpoints": ["/v1/chat/completions"] if templated else None}


def _requirements_in(body):
    from vllm_untwisted.requirements import Requirements
    if body is None:
        return None
    return Requirements.from_doc(body.model_dump())


def _entry_out(entry) -> dict:
    return {"id": entry.id, "name": entry.name, "description": entry.description,
            "origin": entry.origin, **entry.doc}


def _default_store() -> Path:
    from vllm_untwisted.cli import DEFAULT_STORE
    return DEFAULT_STORE
