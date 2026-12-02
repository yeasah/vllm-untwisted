"""Fitting an intent by starting its candidates (tier 2): what decides, what is kept, and
what is cleaned up -- against the fake engine, whose KV cache scales with its dtype the way
a real one's does, and which refuses a context it cannot hold the way vLLM 0.34 does."""

import asyncio
import contextlib
import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import facts as F
from vllm_untwisted import fit
from vllm_untwisted.engine.state import FailureKind
from vllm_untwisted.requirements import Requirements
from test_render import TWO, facts

FAKE = str(Path(__file__).parent / "fake_engine.py")
#: What the fake's `auto` cache holds; fp8 holds twice that.
AUTO = 172032


def req(**kw) -> Requirements:
    return Requirements(**{"quant": "q", "context": 100_000, **kw})


# -- what decides ------------------------------------------------------------------------

def judge(r=None, *, tokens=None, ready=True, compile_state="populating", kind=None,
          failure=None, **facts_):
    f = dict(facts_)
    if tokens is not None:
        f["kv_cache_size_tokens"] = f"{tokens:,}"
    return fit.judge(r or req(), ready=ready, facts=f, compile_state=compile_state,
                     failure_kind=kind, failure=failure)


def test_the_engines_own_count_decides():
    assert judge(tokens=100_000)[0] == fit.FITS
    assert judge(tokens=99_999)[0] == fit.SHORT


def test_the_reserve_is_what_is_needed_not_one_context():
    # One context fits, which vLLM checks itself; the reserve asks for one and a half.
    outcome, why = judge(req(concurrency=2, kv_reserve=1.5), tokens=120_000)
    assert outcome == fit.SHORT and "150,000 needed" in why


def test_a_measurement_on_a_cache_hit_needs_the_cold_margin():
    # 0.34: a cold start of a compiled model gets up to 1% less than a warm one.
    assert judge(tokens=100_500, compile_state="hit")[0] == fit.SHORT
    assert judge(tokens=101_000, compile_state="hit")[0] == fit.FITS
    # Cold, or nothing compiled: the measurement is already the worse case.
    assert judge(tokens=100_000, compile_state="populating")[0] == fit.FITS
    assert judge(tokens=100_000, compile_state="off")[0] == fit.FITS


def test_a_refused_context_is_a_shortfall_and_says_what_would_fit():
    outcome, why = judge(ready=False, kind=FailureKind.NO_KV_CACHE,
                         estimated_max_model_len="172032")
    assert outcome == fit.SHORT and "172,032" in why
    assert judge(ready=False, kind=FailureKind.OOM)[0] == fit.SHORT


def test_any_other_failure_says_nothing_about_room():
    outcome, why = judge(ready=False, kind=FailureKind.UNKNOWN, failure="no backend")
    assert (outcome, why) == (fit.FAILED, "no backend")
    assert judge(ready=True)[0] == fit.FAILED  # started, but nothing to judge by


# -- over the API --------------------------------------------------------------------------

@pytest.fixture
async def box(tmp_path, monkeypatch):
    from vllm_untwisted.api import create_app
    from vllm_untwisted.catalogue import load_shipped
    from vllm_untwisted.engine import Supervisor
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store

    # Few layers, so the estimate thinks full-precision KV fits: the fake decides.
    async def fake_gather(store, repo, revision, launcher, degrees=(), plugin=None,
                          refresh=False):
        return facts(weights=6.0, layers=4, max_pos=262144)
    monkeypatch.setattr(F, "gather", fake_gather)

    async def no_probe(launcher, **kw):
        return {}
    from vllm_untwisted import fingerprint
    monkeypatch.setattr(fingerprint, "software", no_probe)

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
          - {name: 'Wide', repo: 'org/wide-lora'}
        """))
    load_shipped(store, path)
    hub = tmp_path / "hub" / "models--org--wide-lora"
    (hub / "snapshots" / "abc123").mkdir(parents=True)
    (hub / "snapshots" / "abc123" / "adapter_config.json").write_text('{"r": 24}')
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text("abc123")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    store.add_slot("card0", [0], 15.5)
    store.add_slot("card1", [1], 15.5)
    store.add_intent("Coder", "coder", model="Org/M",
                     requirements=Requirements(quant="EXL3", revision="4.0bpw",
                                               context=200_000))
    app = create_app(store, Manager(store, lambda: Supervisor(start_timeout=30),
                                    fingerprint={"vllm": "0.34"}, reap_orphans=False,
                                    gpus=TWO))
    app.state.launcher = (sys.executable, FAKE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        try:
            yield c, store, app
        finally:
            from vllm_untwisted.api.app import begin_shutdown
            await begin_shutdown(app)
            store.close()


async def run_fit(c, app, **body):
    events = []
    async with app.state.events.subscribe() as queue:
        r = await c.post("/api/intents/Coder/fit", json=body)
        assert r.status_code == 202, r.text
        await app.state.fitting
        while not queue.empty():
            e = queue.get_nowait()
            if e.type.startswith("fit."):
                events.append(e)
    return events


def runs(app, store):
    """What the intent runs, and in which slot -- None for wherever it fits."""
    slots = {s.id: s.name for s in store.slots()}
    return sorted((r.entry.name, slots.get(r.slot_id) if r.slot_id else None)
                  for r in app.state.manager.runnables(store.get_intent("Coder")))


def attempts(events):
    return [(e.data["kv_cache_dtype"], e.data["outcome"]) for e in events
            if e.type == "fit.attempt" and e.data["outcome"] != "starting"]


async def test_the_first_candidate_that_holds_is_kept_and_run(box):
    c, store, app = box
    events = await run_fit(c, app, slot="card0")

    # Full precision holds 172K of the 200K asked for, and vLLM refuses it; fp8 holds.
    assert attempts(events) == [("auto", "short"), ("fp8", "fits")]
    kept = store.get("Coder @ card0")
    assert (kept.origin, kept.derived_by) == ("derived", "fit")
    assert kept.config.option("kv_cache_dtype") == "fp8"
    assert kept.config.launcher == (sys.executable, FAKE)
    # The intent runs it, there and only there; nothing is linked to do so.
    assert runs(app, store) == [("Coder @ card0", "card0")]
    assert store.get_intent("Coder").configuration_id is None
    # The losers' configurations are not kept; their attempts are.
    assert [e.name for e in store.list()] == ["Coder @ card0"]
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] == "Coder @ card0" and f["stale"] == []
    assert f["measured"]["tokens"] == 2 * AUTO and f["need_tokens"] == 200_000
    assert [a["outcome"] for a in f["attempts"]] == ["short", "fits"]
    assert "could hold 172,032" in f["attempts"][0]["detail"]
    # Nothing is left running.
    assert app.state.manager.engines == {}
    done = events[-1]
    assert done.type == "fit.done" and done.data["fitted"] == ["Coder @ card0"]


async def test_a_backend_that_refuses_a_dtype_moves_on(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "fp8")
    events = await run_fit(c, app, slot="card0")
    assert attempts(events) == [("auto", "short"), ("fp8", "failed"), ("nvfp4", "fits")]


async def test_nothing_fitting_is_kept_as_a_finding(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "10000")
    events = await run_fit(c, app, slot="card0")
    assert [o for _, o in attempts(events)] == ["short"] * 4
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] is None and f["measured"] is None and len(f["attempts"]) == 4
    assert store.list() == [] and runs(app, store) == []
    assert events[-1].data["fitted"] == []


async def test_a_refit_replaces_what_the_last_one_found(box, monkeypatch):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    first = store.get("Coder @ card0").id
    # A newer engine whose full-precision cache is enough.
    monkeypatch.setenv("FAKE_KV_TOKENS", "250000")
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0")
    assert kept.id != first and store.get(first) is None
    assert kept.config.option("kv_cache_dtype") is None
    assert runs(app, store) == [("Coder @ card0", "card0")]


async def test_a_configuration_linked_by_hand_overrides_the_fits(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    mine = store.add(EngineConfig(name="mine", options={"model": "x"}))
    store.update_intent("Coder", configuration=mine)
    events = await run_fit(c, app, slot="card0")
    assert store.get_intent("Coder").configuration_id == mine
    assert runs(app, store) == [("mine", None)]
    assert [e.data["overridden_by"] for e in events if e.type == "fit.slot"] == ["mine"]
    store.update_intent("Coder", clear_configuration=True)
    assert runs(app, store) == [("Coder @ card0", "card0")]


async def test_a_link_fitting_made_before_intents_ran_their_fits_is_not_an_override(box):
    """Before step 5 a fit linked what it found; a store from then still has the link.
    It reads as running the fits, and the next fit clears it."""
    c, store, app = box
    await run_fit(c, app, slot="card0")
    store.update_intent("Coder", configuration=store.get("Coder @ card0").id)
    await run_fit(c, app, slot="card1")
    assert runs(app, store) == [("Coder @ card0", "card0"), ("Coder @ card1", "card1")]
    assert store.get_intent("Coder").configuration_id is None


async def test_every_slot_is_fitted_when_none_is_named(box):
    c, store, app = box
    events = await run_fit(c, app)
    slots = [(e.data["slot"], e.data["outcome"]) for e in events if e.type == "fit.slot"]
    assert slots == [("card0", "fits"), ("card1", "fits")]
    assert {f["slot"] for f in (await c.get("/api/intents/Coder/fits")).json()} == \
        {"card0", "card1"}


async def test_a_busy_slot_is_not_a_finding(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    other = store.add(EngineConfig(name="other", options={"model": "x"},
                                   launcher=(sys.executable, FAKE)))
    engine = app.state.manager.reserve(other, slot="card0")
    try:
        events = await run_fit(c, app, slot="card0")
    finally:
        app.state.manager.engines.pop(engine.id, None)
    [slot] = [e for e in events if e.type == "fit.slot"]
    assert slot.data["outcome"] == "interrupted" and "in use" in slot.data["detail"]
    # Not kept: nothing was learned about the slot. And the trial left nothing behind.
    assert (await c.get("/api/intents/Coder/fits")).json() == []
    assert [e.name for e in store.list()] == ["other"]


async def test_a_trial_is_never_what_a_request_reaches(box):
    c, store, app = box
    manager = app.state.manager
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted.router import _switchable
    store.update_intent("Coder", configuration=store.add(
        EngineConfig(name="c", options={"model": "x"}, launcher=(sys.executable, FAKE))))
    intent = store.get_intent("Coder")
    engine = manager.reserve("c", slot="card0", intent=intent, trial=True)
    started = await manager.launch(engine)
    assert started.ok
    assert manager.engine_for(intent) is None
    # Ready and idle for an hour: anything else would be switched for another request.
    engine.last_active -= 3600
    assert not _switchable(engine, 60)
    engine.trial = False
    assert _switchable(engine, 60)  # the same engine, not a trial


async def test_cancelling_stops_the_trial_and_keeps_nothing_half_done(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_READY_DELAY", "30")
    async with app.state.events.subscribe() as queue:
        r = await c.post("/api/intents/Coder/fit", json={"slot": "card0"})
        assert r.status_code == 202
        while True:  # until the first trial is starting
            e = await asyncio.wait_for(queue.get(), 10)
            if e.type == "fit.attempt":
                break
        assert (await c.post("/api/intents/Coder/fit", json={})).status_code == 409
        assert (await c.post("/api/fit/cancel")).json() == {"cancelled": True}
        seen = []
        with contextlib.suppress(asyncio.QueueEmpty):
            while True:
                seen.append(queue.get_nowait())
    assert any(e.type == "fit.done" and e.data.get("cancelled") for e in seen)
    assert app.state.manager.engines == {}
    assert store.list() == [] and store.fits() == []


async def test_a_fit_goes_stale_when_what_it_was_measured_against_changes(box):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    store.update_intent("Coder", requirements=Requirements(
        quant=store.get_intent("Coder").requirements.quant, revision="4.0bpw",
        context=150_000))
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == ["the intent's requirements have changed"]


async def test_trials_left_by_a_manager_that_stopped_mid_fit_are_cleared(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    store.add(EngineConfig(name="Coder @ card0 (fit trial 1)", options={"model": "x"}),
              origin="derived", derived_by="fit")
    await run_fit(c, app, slot="card0")
    assert [e.name for e in store.list()] == ["Coder @ card0"]


async def test_shutting_down_ends_a_fit_rather_than_letting_it_start_the_next(box,
                                                                               monkeypatch):
    from vllm_untwisted.api.app import begin_shutdown
    c, store, app = box
    monkeypatch.setenv("FAKE_READY_DELAY", "30")
    async with app.state.events.subscribe() as queue:
        assert (await c.post("/api/intents/Coder/fit", json={"slot": "card0"})
                ).status_code == 202
        while (await asyncio.wait_for(queue.get(), 10)).type != "fit.attempt":
            pass
    await begin_shutdown(app)
    await asyncio.sleep(0.5)  # long enough for a next candidate to have been started
    assert app.state.fitting.done()
    assert app.state.manager.engines == {} and store.list() == []


async def test_a_fit_records_the_lora_rank_its_trial_ran_with(box):
    """Its trial runs the intent's adapters, as its engine will; the rank it was measured
    with is what a later change of modes is judged against."""
    c, store, app = box
    store.update_intent("Coder", model="Org/M", modes=[("Wide", None)])
    await run_fit(c, app, slot="card0")
    [f] = store.fits(store.get_intent("Coder").id)
    assert f.doc["lora_rank"] == 32          # rank 24, in vLLM's 32 bucket
    assert f.doc["measured"]["lora_rank"] == 32
    [shown] = (await c.get("/api/intents/Coder/fits")).json()
    assert shown["stale"] == []


# -- the host allowance --------------------------------------------------------------------

def experts(vram_pct, disk_gib="0.00", idle="0.00", offloaded="8.00"):
    return {"experts_vram_pct": str(vram_pct), "experts_disk_gib": disk_gib,
            "experts_idle_gib": idle, "offloaded_gib": offloaded}


def test_the_allowance_used_is_what_was_offloaded_less_what_sat_idle():
    from vllm_untwisted.engine import EngineConfig
    config = EngineConfig(name="c", options={"model": "m", "cpu_offload_gb": 10})
    # 9.90 offloaded, 5.04 idle: 4.86 used, so 5 GiB -- the 4.00bpw capture.
    assert fit.trimmed_allowance(config, experts(74, idle="5.04", offloaded="9.90")) == 5
    # An allowance larger than every expert: what was used is what was offloaded.
    roomy = EngineConfig(name="c", options={"model": "m", "cpu_offload_gb": 20})
    assert fit.trimmed_allowance(roomy, experts(60, idle="6.00", offloaded="15.00")) == 9
    # Too little idle to be worth a start; nothing idle; no expert cache; no allowance.
    assert fit.trimmed_allowance(config, experts(74, idle="0.60")) is None
    assert fit.trimmed_allowance(config, experts(46, idle="0.00")) is None
    assert fit.trimmed_allowance(config, None) is None
    assert fit.trimmed_allowance(EngineConfig(name="c", options={"model": "m"}),
                                 experts(74, idle="5.04")) is None


def test_a_trimmed_start_must_be_no_worse():
    held = fit.Attempt(1, "fp8", 8, outcome=fit.FITS, experts=experts(74))
    def trimmed(**kw):
        return fit.Attempt(2, "fp8", 5, outcome=kw.pop("outcome", fit.FITS),
                           detail="x", experts=experts(**kw))
    assert fit.no_worse(held, trimmed(vram_pct=74)) is None
    assert fit.no_worse(held, trimmed(vram_pct=73)) is None        # a slot's rounding
    assert "in VRAM" in fit.no_worse(held, trimmed(vram_pct=70))
    assert "on disk" in fit.no_worse(held, trimmed(vram_pct=74, disk_gib="1.20"))
    assert "did not hold" in fit.no_worse(held, trimmed(vram_pct=74, outcome=fit.SHORT))


@pytest.fixture
def offloading(box, monkeypatch):
    """The intent offloads experts: 15 GiB of them, 11 of which the expert cache keeps in
    VRAM -- so the host needs 4, and a spare GiB, whatever it is allowed."""
    c, store, app = box

    async def moe(*a, **kw):
        return facts(weights=20.0, experts=15.0, layers=4, max_pos=262144)
    monkeypatch.setattr(F, "gather", moe)
    monkeypatch.setenv("FAKE_EXPERTS_GIB", "15")
    monkeypatch.setenv("FAKE_EXPERTS_VRAM_GIB", "11")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=Requirements(
        quant=req.quant, revision="4.0bpw", context=200_000, offload_gib=12.0,
        offload=("experts",)))
    return box


async def test_host_ram_pinned_and_never_used_is_given_back(offloading):
    c, store, app = offloading
    events = await run_fit(c, app, slot="card0")
    # fp8 held with the whole 12 GiB allowed, 7 of it idle; again with 5, no worse, kept.
    assert attempts(events) == [("auto", "short"), ("fp8", "fits"), ("fp8", "fits")]
    kept = store.get("Coder @ card0")
    assert kept.config.option("cpu_offload_gb") == 5
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["measured"]["trim"] is True and f["measured"]["offload_gib"] == 5
    assert f["measured"]["experts"]["experts_idle_gib"] == "0.00"
    assert "7.00 GiB of the 12 GiB host allowance pinned and idle" in f["attempts"][1]["detail"]
    assert [e.name for e in store.list()] == ["Coder @ card0"]


async def test_a_trim_that_costs_anything_is_not_kept(offloading, monkeypatch):
    c, store, app = offloading
    monkeypatch.setenv("FAKE_NO_SPILL", "6")   # below 6 GiB, the KV cache pays for it
    events = await run_fit(c, app, slot="card0")
    assert attempts(events) == [("auto", "short"), ("fp8", "fits"), ("fp8", "untrimmed")]
    kept = store.get("Coder @ card0")
    assert kept.config.option("cpu_offload_gb") == 12
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["measured"]["trim"] is False
    assert "kept 12 GiB allowed: with 5, it did not hold" in f["attempts"][2]["detail"]
    assert [e.name for e in store.list()] == ["Coder @ card0"]


async def test_a_fit_cancelled_while_trimming_keeps_nothing(offloading, monkeypatch):
    c, store, app = offloading
    monkeypatch.setenv("FAKE_SLOW_BELOW_GB", "6")   # the trimmed start takes its time
    async with app.state.events.subscribe() as queue:
        assert (await c.post("/api/intents/Coder/fit", json={"slot": "card0"})
                ).status_code == 202
        while True:
            e = await asyncio.wait_for(queue.get(), 15)
            if e.type == "fit.attempt" and e.data.get("trim"):
                break
        assert (await c.post("/api/fit/cancel")).json() == {"cancelled": True}
    assert app.state.manager.engines == {}
    assert store.list() == [] and store.fits() == []
