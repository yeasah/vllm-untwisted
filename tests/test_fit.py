"""Fitting an intent by starting its candidates (tier 2): what decides, what is kept, and
what is cleaned up -- against the fake engine, whose KV cache scales with its dtype the way
a real one's does, and which refuses a context it cannot hold the way vLLM 0.34 does."""

import asyncio
import os
import dataclasses
import contextlib
import json
import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import facts as F
from vllm_untwisted import decode_cost as D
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
def kv_free(monkeypatch):
    """Every KV type decoding as fast as fp8 -- for tests of a fit's mechanics, set up when
    turboquant was priced so; what its real cost changes is tested apart."""
    from vllm_untwisted import facts as F
    monkeypatch.setattr(F, "KV_DECODE_TIME", {})
    monkeypatch.setenv("FAKE_KV_TIME_NEUTRAL", "1")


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
          spec_models:
          - {method: 'mtp', num_speculative_tokens: 3}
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
    (hub / "snapshots" / "abc123" / "adapter_model.safetensors").write_bytes(b"")
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text("abc123")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    # The checkpoint's weights downloaded, as on a box that has served it: a fit downloads
    # what is missing before it starts an engine on it.
    for revision in ("3.0bpw", "4.0bpw", "6.0bpw"):
        downloaded(tmp_path / "hub", "org/m-exl3", revision)
    store.add_slot("card0", [0], 15.5)
    store.add_slot("card1", [1], 15.5)
    store.add_intent("Coder", "coder", model="Org/M",
                     requirements=Requirements(quant="EXL3", revision="4.0bpw",
                                               context=200_000))
    app = create_app(store, Manager(store, lambda: Supervisor(start_timeout=30),
                                    fingerprint={"vllm": "0.34"}, reap_orphans=False,
                                    gpus=TWO), require_login=False)
    app.state.launcher = (sys.executable, FAKE)
    # After the app, whose start reloads the shipped catalogue and withdraws what it lacks.
    load_shipped(store, path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        try:
            yield c, store, app
        finally:
            from vllm_untwisted.api.app import begin_shutdown
            await begin_shutdown(app)
            store.close()


def downloaded(cache: Path, repo: str, revision: str) -> Path:
    """A revision in the cache: its snapshot named `c-<branch>`, the branch's commit -- and
    asked for by that commit, as a download of a branch held to it is, only the snapshot."""
    root = cache / f"models--{repo.replace('/', '--')}"
    commit = revision if revision.startswith("c-") else f"c-{revision}"
    snap = root / "snapshots" / commit
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.safetensors").write_bytes(b"")
    (root / "refs").mkdir(exist_ok=True)
    if commit != revision:
        (root / "refs" / revision).write_text(commit)
    return snap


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
    # And then again at the longest context its KV holds: one sequence, nothing preferred
    # above it -- and a longer context costs nothing here (`fitting_priorities`).
    assert attempts(events) == [("auto", "short"), ("fp8", "fits"), ("fp8", "fits")]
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
    assert [a["outcome"] for a in f["attempts"]] == ["short", "unchosen", "fits"]
    assert kept.config.option("max_model_len") == 262144        # the model's longest
    assert "could hold 172,032" in f["attempts"][0]["detail"]
    # Nothing is left running.
    assert app.state.manager.engines == {}
    done = events[-1]
    assert done.type == "fit.done" and done.data["fitted"] == ["Coder @ card0"]


async def test_a_backend_that_refuses_a_dtype_moves_on(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "fp8")
    events = await run_fit(c, app, slot="card0")
    # The next most precise: int8, fp8's equal (docs/kv-formats.md).
    assert attempts(events)[:3] == [("auto", "short"), ("fp8", "failed"),
                                    ("int8_per_token_head", "fits")]


async def test_nothing_fitting_is_kept_as_a_finding(box, monkeypatch, kv_free):
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "10000")
    events = await run_fit(c, app, slot="card0")
    # turboquant short, nvfp4 -- wider -- is short too, not started.
    assert [o for _, o in attempts(events)] == ["short"] * 3
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] is None and f["measured"] is None and len(f["attempts"]) == 3
    assert store.list() == [] and runs(app, store) == []
    # Nothing started: vLLM's could-hold is the basis -- turboquant held the most.
    [shown] = (await c.get("/api/intents/Coder/fits")).json()
    assert shown["compromises"][0]["detail"] == \
        "at least 35,840 context, with turboquant_4bit_nc KV"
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
        # Asked for again while it runs: queued, not refused -- and taken out of the queue.
        r = await c.post("/api/intents/Coder/fit", json={})
        assert r.status_code == 202 and r.json()["queued"] == 1
        [job] = (await c.get("/api/fit/queue")).json()
        assert (await c.delete(f"/api/fit/queue/{job['id']}")).status_code == 204
        assert (await c.post("/api/fit/cancel")).json()["cancelled"] is True
        seen = []
        with contextlib.suppress(asyncio.QueueEmpty):
            while True:
                seen.append(queue.get_nowait())
    assert any(e.type == "fit.done" and e.data.get("cancelled") for e in seen)
    assert app.state.manager.engines == {}
    assert store.list() == [] and store.fits() == []


async def judged(c, store, **changes):
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, **changes))
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    store.update_intent("Coder", requirements=req)
    return f["stale"], f["improvable"]


async def test_a_fit_is_judged_against_what_it_kept(box):
    """Kept: fp8 KV, 200K of context, 344K tokens measured. A bound it still meets leaves
    it standing -- a refit might use the room; one past what it provides makes it stale."""
    c, store, app = box
    await run_fit(c, app, slot="card0")
    assert await judged(c, store) == ([], [])
    stale, better = await judged(c, store, context=150_000)
    assert stale == [] and better == ["context needed fell from 200,000 to 150,000"]
    stale, _ = await judged(c, store, context=300_000)
    assert stale == ["it needs at least 300,000 context now; the fit provides 262,144"]
    stale, _ = await judged(c, store, concurrency=2, kv_reserve=2)
    assert "it needs 400,000 tokens of KV now; the fit measured 344,064" in stale
    stale, _ = await judged(c, store, exclude={"kv_cache_dtype": ("fp8",)})
    assert stale == ["fp8 KV is excluded now"]
    stale, better = await judged(c, store, exclude={"kv_cache_dtype": ("nvfp4",)})
    assert (stale, better) == ([], [])          # ruling out what was not kept: nothing
    stale, better = await judged(c, store, prefer=("performance", "kv_precision"))
    assert stale == [] and better[0].startswith("the priorities changed")
    stale, _ = await judged(c, store, tools=True)
    assert stale == ["the intent's features have changed"]
    stale, _ = await judged(c, store, speculator={"method": "mtp"})
    assert stale == ["the intent's speculator has changed"]
    # The fit choosing one now: what it kept holds, and a refit may do better.
    stale, better = await judged(c, store, choose_speculator=True)
    assert stale == [] and "the fit may now choose a speculator" in better


async def test_a_fit_from_before_it_recorded_what_it_kept_is_judged_strictly(box):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    [f] = store.fits(store.get_intent("Coder").id)
    doc = {k: v for k, v in f.doc.items() if k != "kept"}
    doc["requirements"] = {k: v for k, v in {   # the flat shape it was stored in
        "quant": f.doc["requirements"]["quant"], "revision": "4.0bpw",
        "context": 200_000, "concurrency": 1, "kv_reserve": 1.0}.items()}
    store.put_fit(f.intent_id, f.slot_id, f.config_id, f.tier, doc)
    assert await judged(c, store) == ([], [])
    stale, _ = await judged(c, store, context=150_000)
    assert stale == ["the intent's requirements have changed"]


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
        f = facts(weights=20.0, experts=15.0, layers=4, max_pos=262144)
        f["config"]["num_experts_per_tok"] = 8
        f["config"]["num_experts"] = 256
        return f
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
    assert "7.00 GiB of the 12 GiB host allowance pinned and idle" in f["attempts"][2]["detail"]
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
        assert (await c.post("/api/fit/cancel")).json()["cancelled"] is True
    assert app.state.manager.engines == {}
    assert store.list() == [] and store.fits() == []


# -- decode speed against KV precision -----------------------------------------------------

@pytest.fixture
def trading(offloading, monkeypatch):
    """An expert cache where KV precision costs residency: 6 GiB of the 15 GiB of experts in
    VRAM with `auto` KV planned at 4 GiB, and every GiB a smaller KV frees going to slots.
    The fake decodes as the cost model has it, over a 20 GB/s link, 10 ms a token resident."""
    from vllm_untwisted import fit as fit_module
    c, store, app = offloading
    monkeypatch.setattr(fit_module, "DECODE_TOKENS", 64)
    monkeypatch.setenv("FAKE_EXPERTS_VRAM_GIB", "6")
    monkeypatch.setenv("FAKE_KV_GIB", "4")
    monkeypatch.setenv("FAKE_T0_MS", "10")
    monkeypatch.setenv("FAKE_LINK_GBPS", "20")
    store.observe("link:gpu0", {"uva_gbps": 20.0})   # as the probe would have found
    hub = Path(os.environ["HF_HUB_CACHE"])
    store.observe(f"disk:dev{os.stat(hub).st_dev}", {"gbps": 2.0, "direct": True})
    return offloading


def slowdown_allowed(store, share):
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, max_slowdown=share))


async def test_decode_within_the_allowance_keeps_the_most_precise_kv(trading):
    c, store, app = trading
    slowdown_allowed(store, 0.20)
    events = await run_fit(c, app, slot="card0")
    held = [e.data for e in events if e.type == "fit.attempt" and e.data["outcome"] == "fits"]
    # fp8 held (auto is short of KV) at ~18% slower than resident: within 20%.
    assert held[0]["kv_cache_dtype"] == "fp8"
    assert held[0]["slowdown"] == pytest.approx(0.18, abs=0.01)
    assert held[0]["decode"]["hit_pct"] is not None
    assert not any(e.data.get("choice") for e in events if e.type == "fit.attempt")
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") == "fp8"


async def test_a_ceiling_missed_trades_kv_precision_for_experts_in_vram(trading, kv_free):
    c, store, app = trading
    slowdown_allowed(store, 0.15)
    events = await run_fit(c, app, slot="card0")
    tried = [(e.data["kv_cache_dtype"], e.data["outcome"], e.data.get("choice"))
             for e in events if e.type == "fit.attempt" and e.data["outcome"] != "starting"]
    # fp8 holds at ~18%, over the 15% allowed; of the rest, only turboquant is predicted
    # within it (~14%) -- confirmed, kept; and then trimmed, its slots leaving rows idle.
    assert tried[:3] == [("auto", "short", False), ("fp8", "slow", False),
                         ("turboquant_4bit_nc", "fits", True)]
    kept = store.get("Coder @ card0")
    assert kept.config.option("kv_cache_dtype") == "turboquant_4bit_nc"
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["measured"]["kv_cache_dtype"] == "turboquant_4bit_nc"
    assert f["measured"]["slowdown"] == pytest.approx(0.14, abs=0.01)
    assert "the priorities choose turboquant_4bit_nc" in f["attempts"][1]["detail"]
    # The stats switch was for the trials; the kept configuration does not carry it.
    assert "EXL3_CACHE_STATS" not in kept.config.env


async def test_a_ceiling_nothing_meets_is_nothing_fitting(trading, kv_free):
    """The slowdown allowed is a bound: nothing is kept past it, however close."""
    c, store, app = trading
    slowdown_allowed(store, 0.10)
    events = await run_fit(c, app, slot="card0")
    assert not any(e.data.get("choice") for e in events if e.type == "fit.attempt")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] is None
    predicted = {p["kv_cache_dtype"]: p for p in f["points"] if not p["measured"]}
    assert not any(p["feasible"] for p in predicted.values())
    assert predicted["turboquant_4bit_nc"]["why"].startswith("decode ~87% of base")
    offered = {x["bound"]: x for x in f["compromises"]}
    assert offered["slowdown"]["with"] == "turboquant_4bit_nc"
    assert offered["slowdown"]["to"] > 0.10


async def test_a_prediction_the_measurement_contradicts_is_not_kept(trading, monkeypatch, kv_free):
    """Performance first: the 4-bit caches are predicted fastest, from fp8's resident time.
    Their kernels here are slower; started, they measure so, and fp8 is kept."""
    c, store, app = trading
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, max_slowdown=0.30, prefer=("performance", "kv_precision")))
    monkeypatch.setenv("FAKE_DTYPE_MS", "nvfp4=5,turboquant_4bit_nc=5")
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    confirmed = [(a["kv_cache_dtype"], a["outcome"]) for a in f["attempts"] if a["choice"]]
    assert confirmed and confirmed[0] == ("turboquant_4bit_nc", "unchosen")
    assert all(o == "unchosen" for _, o in confirmed)
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") == "fp8"


async def test_preferring_context_takes_what_the_slot_holds_up_to_the_models_limit(box):
    """No expert cache: fp8 holds 344K tokens, so more context costs nothing but the start
    that confirms it -- up to the model's own 256K."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, prefer=("kv_precision", "context")))
    events = await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0")
    assert (kept.config.option("kv_cache_dtype"), kept.config.option("max_model_len")) == \
        ("fp8", 262144)
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["measured"]["context"] == 262144 and f["stale"] == []


async def test_a_survey_predicts_every_point_and_keeps_nothing(box):
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, prefer=("kv_precision", "context")))
    events = await run_fit(c, app, slot="card0", survey=True)
    [slot] = [e.data for e in events if e.type == "fit.slot"]
    assert slot["outcome"] == "surveyed"
    fp8 = [p for p in slot["points"] if p["kv_cache_dtype"] == "fp8"]
    assert fp8[0]["measured"] and max(p["context"] for p in fp8) == 262144
    assert not any(e.data.get("choice") for e in events if e.type == "fit.attempt")
    assert store.list() == [] and store.fits() == []


async def test_a_change_of_preference_does_not_stale_a_fit(trading):
    c, store, app = trading
    await run_fit(c, app, slot="card0")
    slowdown_allowed(store, 0.30)
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == []


async def test_an_allowance_holding_every_expert_is_estimated_too(trading):
    """The plugin says how many experts it hosts only when the allowance limits it; the
    estimate reads its shape from the placement line and the checkpoint, which are always
    there."""
    c, store, app = trading
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, offload_gib=20.0, max_slowdown=0.20))
    events = await run_fit(c, app, slot="card0")
    held = [e.data for e in events if e.type == "fit.attempt" and e.data["outcome"] == "fits"]
    assert held[0]["offload_gib"] == 15        # every expert
    assert "experts_offloadable_gib" not in held[0]["experts"]
    assert held[0]["slowdown"] == pytest.approx(0.18, abs=0.01)


async def test_a_fit_with_an_expert_cache_is_judged_on_slowdown_and_offload(trading):
    c, store, app = trading
    slowdown_allowed(store, 0.20)
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    kept_slowdown = f["measured"]["slowdown"]          # ~18%
    stale, _ = await judged(c, store, max_slowdown=0.10)
    assert stale == [f"decode was estimated {fit.of_base(kept_slowdown, 0.10)} of base; at least "
                     f"90% is allowed now"]
    stale, better = await judged(c, store, max_slowdown=0.30)
    assert stale == [] and better == ["the slowdown allowed rose from 20% to 30%"]
    stale, _ = await judged(c, store, offload_gib=2.0)
    assert stale and stale[0].startswith("it offloads")
    stale, better = await judged(c, store, offload_gib=14.0)
    assert stale == [] and better == ["more may be offloaded now"]


async def test_a_dtype_refused_at_the_floor_is_not_tried_longer(box, monkeypatch, kv_free):
    c, store, app = box
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "fp8")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, prefer=("kv_precision", "context")))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert [a["kv_cache_dtype"] for a in f["attempts"] if a["choice"]] == ["int8_per_token_head"]
    assert not any(p["feasible"] for p in f["points"] if p["kv_cache_dtype"] == "fp8")


# -- surveys: a slot's options before there is an intent -----------------------------------

async def survey(c, app, modes=(), **req):
    body = {"model": "Org/M", "slot": "card0", "modes": list(modes), "requirements": {
        "quant": "EXL3", "revision": "4.0bpw", **req}}
    r = await c.post("/api/surveys", json=body)
    assert r.status_code == 202, r.text
    await app.state.fitting
    return r.json()["id"]


async def test_a_survey_is_evaluated_against_any_bounds_without_another_start(box):
    c, store, app = box
    sid = await survey(c, app, at_least={"context": 200_000})
    assert (await c.get(f"/api/surveys/{sid}")).json()["state"] == "done"
    starts = len(store.db.execute("SELECT id FROM runs").fetchall())

    async def evaluate(**bounds):
        r = await c.post(f"/api/surveys/{sid}/evaluate", json=bounds)
        assert r.status_code == 200, r.text
        return r.json()

    plain = await evaluate(at_least={"context": 200_000})
    assert (plain["choice"]["kv_cache_dtype"], plain["choice"]["context"]) == ("fp8", 200_000)
    # More context preferred: fp8 holds 344K, the model takes 256K.
    longer = await evaluate(at_least={"context": 200_000}, prefer=["kv_precision", "context"])
    assert longer["choice"]["context"] == 262144
    # A floor nothing holds: compromises, not a choice.
    none = await evaluate(at_least={"context": 262144, "sequences": 3, "kv_reserve": 3.0})
    assert none["choice"] is None and none["compromises"]
    bad = await c.post(f"/api/surveys/{sid}/evaluate", json={"at_least": {"kv_reserve": 2}})
    assert bad.status_code == 422 and "one per sequence" in bad.json()["detail"]
    # auto failed at the survey's floor, and says why in the grid.
    auto = [p for p in plain["points"] if p["kv_cache_dtype"] == "auto"]
    assert auto and all(not p["feasible"] for p in auto)
    # Not one more start for any of it -- and the survey kept no intent or configuration.
    assert len(store.db.execute("SELECT id FROM runs").fetchall()) == starts
    assert store.intents() == [store.get_intent("Coder")] and store.list() == []


async def test_a_survey_is_previewed_by_a_list_each_item_met_or_short(box):
    """No bound but the floor: the grid chosen from by the list, capped lexicographic, and
    each item said met or short -- still not one more start."""
    c, store, app = box
    sid = await survey(c, app, at_least={"context": 200_000})
    starts = len(store.db.execute("SELECT id FROM runs").fetchall())

    async def evaluate(items, **more):
        r = await c.post(f"/api/surveys/{sid}/evaluate", json={"priorities": items, **more})
        assert r.status_code == 200, r.text
        return r.json()

    got = await evaluate([{"attribute": "context", "target": 65536},
                          {"attribute": "kv_precision", "target": "auto"},
                          {"attribute": "context", "best": True}])
    assert got["choice"] and got["compromises"] == []
    assert [i["item"]["attribute"] for i in got["items"]] == ["context", "kv_precision", "context"]
    # 16-bit KV holds 64K and more: both met, and the rest of the context it holds.
    assert got["choice"]["kv_cache_dtype"] == "auto" and got["choice"]["context"] > 65536
    assert [i["met"] for i in got["items"]] == [True, True, None]
    # Context first past what 16-bit holds: fp8 taken, and KV precision short.
    longer = await evaluate([{"attribute": "context", "target": 200_000},
                             {"attribute": "kv_precision", "target": "auto"},
                             {"attribute": "context", "best": True}])
    assert longer["choice"]["kv_cache_dtype"] == "fp8"
    assert [i["met"] for i in longer["items"]] == [True, False, None]
    # The grid shown is the choice's concurrency's.
    assert {(p["sequences"], p["kv_reserve"]) for p in got["points"]} == {(1, 1.0)}
    # Concurrency reached for: more at once, as far as the slot holds.
    many = await evaluate([{"attribute": "concurrency", "target": {"sequences": 4, "kv_reserve": 1}},
                           {"attribute": "context", "best": True}])
    assert many["choice"]["sequences"] == 4
    # A floor nothing holds: no choice, and why.
    none = await evaluate([{"attribute": "context", "best": True}], floor_context=10**7)
    assert none["choice"] is None and "nothing holds" in none["why"]
    bad = await c.post(f"/api/surveys/{sid}/evaluate",
                       json={"priorities": [{"attribute": "context", "target": 8192}]})
    assert bad.status_code == 422 and "best possible" in bad.json()["detail"]
    assert len(store.db.execute("SELECT id FROM runs").fetchall()) == starts


async def test_a_survey_of_an_expert_cache_moves_with_the_ceiling(trading, kv_free):
    c, store, app = trading
    sid = await survey(c, app, at_least={"context": 200_000},
                       offload={"gib": 12, "families": ["experts"]})
    r = await c.post(f"/api/surveys/{sid}/evaluate",
                     json={"at_least": {"context": 200_000}, "at_most": {"slowdown": 0.15}})
    assert r.json()["choice"]["kv_cache_dtype"] == "turboquant_4bit_nc"
    r = await c.post(f"/api/surveys/{sid}/evaluate",
                     json={"at_least": {"context": 200_000}, "at_most": {"slowdown": 0.25},
                           "exclude": {"kv_cache_dtype": ["fp8", "int8_per_token_head"]}})
    assert r.json()["choice"]["kv_cache_dtype"] == "turboquant_4bit_nc"    # the more precise


async def test_an_unknown_survey_or_model_says_so(box):
    c, store, app = box
    assert (await c.post("/api/surveys/int_nope/evaluate", json={})).status_code == 404
    r = await c.post("/api/surveys", json={"model": "Nope/M", "requirements": {"quant": "x"}})
    assert r.status_code == 404


async def test_deleting_an_intent_takes_what_its_fits_found_with_it(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    await run_fit(c, app, slot="card0")
    found = store.get("Coder @ card0").id
    req = store.get_intent("Coder").requirements
    # Another intent, linked to it by hand, keeps it.
    store.add_intent("Other", "other", found)
    assert (await c.delete("/api/intents/Coder")).status_code == 204
    assert store.get(found) is not None and store.fits() == []
    # Alone, it goes with its intent.
    store.delete_intent("Other")
    store.add_intent("Again", "again", model="Org/M", requirements=req)
    await c.post("/api/intents/Again/fit", json={"slot": "card0"})
    await app.state.fitting
    again = store.get("Again @ card0").id
    assert (await c.delete("/api/intents/Again")).status_code == 204
    assert store.get(again) is None


async def test_an_intent_whose_engine_runs_is_not_deleted(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    store.update_intent("Coder", configuration=store.add(EngineConfig(
        name="c", options={"model": "x"}, launcher=(sys.executable, FAKE))))
    engine = app.state.manager.reserve_intent(store.get_intent("Coder"))
    try:
        r = await c.delete("/api/intents/Coder")
        assert r.status_code == 409 and "stop it first" in r.json()["detail"]
    finally:
        app.state.manager.engines.pop(engine.id, None)


# -- a quant chosen by a rule --------------------------------------------------------------

@pytest.fixture
def choosing(box, monkeypatch):
    """EXL3 at 3, 4 and 6 bits on the hub. 6.0bpw's weights take half a GiB more than
    4.0bpw's, and the fake engine's KV cache shrinks to match."""
    c, store, app = box
    from vllm_untwisted import templates
    sizes = {"3.0bpw": 5.5, "4.0bpw": 6.0, "6.0bpw": 6.5}

    async def by_revision(store_, repo, revision, launcher, degrees=(), plugin=None,
                          refresh=False):
        return facts(weights=sizes[revision], layers=4, max_pos=262144)

    async def hub(request, launcher, timeout=0):
        assert request["op"] == "branches", request
        return {"branches": [*sizes, "main"], "commits": {}}
    monkeypatch.setattr(F, "gather", by_revision)
    monkeypatch.setattr(templates, "run", hub)
    monkeypatch.setenv("FAKE_EXTRA_GIB", "6.0bpw=0.5,3.0bpw=-0.5")
    return box


def by_bits(store, *, context, prefer, min_bits=4.0):
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=context, prefer=prefer, select={"by": "bits", "min_bits": min_bits}))


async def test_quality_first_keeps_the_best_quant_that_holds(choosing):
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0")
    assert (kept.config.option("revision"), kept.config.option("kv_cache_dtype")) == \
        ("6.0bpw", "fp8")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert (f["kept"]["quant"]["revision"], f["kept"]["quant"]["quality"]) == ("6.0bpw", 6.0)
    # Every quant the rule allows was on the grid; 3 bits was not allowed.
    quants = {p["quant"] for e in events if e.type == "fit.points" for p in e.data["points"]}
    assert quants == {"EXL3@6.0bpw", "EXL3@4.0bpw"}
    assert f["stale"] == []


async def test_precision_first_takes_a_smaller_quant_predicted_then_confirmed(choosing):
    """6.0bpw's auto cache holds 143K of the 160K needed; 4.0bpw's, predicted from the
    6.0bpw start, 167K -- and started, 172K."""
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("kv_precision", "quality"))
    events = await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0")
    assert (kept.config.option("revision"), kept.config.option("kv_cache_dtype")) == \
        ("4.0bpw", None)                                        # auto: vLLM's default
    tried = [(e.data["quant"], e.data["kv_cache_dtype"], e.data["outcome"])
             for e in events if e.type == "fit.attempt" and e.data["outcome"] != "starting"]
    assert tried[0] == ("EXL3@6.0bpw", "auto", "short")
    assert tried[-1] == ("EXL3@4.0bpw", "auto", "fits")


async def test_a_rule_raised_past_what_was_kept_stales_the_fit(choosing):
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("kv_precision", "quality"))
    await run_fit(c, app, slot="card0")
    by_bits(store, context=160_000, prefer=("kv_precision", "quality"), min_bits=5.0)
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == ["EXL3@4.0bpw has fewer than 5 bits"]
    by_bits(store, context=160_000, prefer=("kv_precision", "quality"), min_bits=3.0)
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == [] and any("bits needed fell" in b for b in f["improvable"])


async def test_a_survey_of_a_rule_is_evaluated_for_quality_too(choosing):
    c, store, app = choosing
    sid = await survey(c, app, at_least={"context": 160_000},
                       select={"by": "bits", "min_bits": 4.0})

    async def evaluate(prefer):
        r = await c.post(f"/api/surveys/{sid}/evaluate",
                         json={"at_least": {"context": 160_000}, "prefer": prefer})
        assert r.status_code == 200, r.text
        return r.json()["choice"]

    assert (await evaluate(["quality"]))["quant"] == "EXL3@6.0bpw"
    first = await evaluate(["kv_precision", "quality"])
    assert (first["quant"], first["kv_cache_dtype"]) == ("EXL3@4.0bpw", "auto")


async def test_what_a_rule_allows_can_be_asked(choosing):
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality",), min_bits=3.5)
    r = await c.get("/api/intents/Coder/quants")
    assert [q["revision"] for q in r.json()] == ["6.0bpw", "4.0bpw"]
    by_bits(store, context=160_000, prefer=("quality",), min_bits=7.0)
    r = await c.get("/api/intents/Coder/quants")
    assert r.status_code == 422 and "7 bits or more" in r.json()["detail"]


async def test_a_survey_of_the_broadest_rule_is_evaluated_under_narrower_ones(choosing):
    c, store, app = choosing
    sid = await survey(c, app, at_least={"context": 160_000},
                       select={"by": "bits", "min_bits": 3.0})

    async def evaluate(**body):
        r = await c.post(f"/api/surveys/{sid}/evaluate",
                         json={"at_least": {"context": 160_000}, **body})
        assert r.status_code == 200, r.text
        return r.json()

    broad = await evaluate(prefer=["kv_precision"])
    assert {p["quant"] for p in broad["points"]} == {"EXL3@3.0bpw", "EXL3@4.0bpw", "EXL3@6.0bpw"}
    narrow = await evaluate(prefer=["kv_precision"], select={"by": "bits", "min_bits": 5.0})
    assert {p["quant"] for p in narrow["points"]} == {"EXL3@6.0bpw"}
    pinned = await evaluate(prefer=["quality"], quants=["EXL3@4.0bpw"])
    assert pinned["choice"]["quant"] == "EXL3@4.0bpw"
    none = await evaluate(select={"by": "bits", "min_bits": 9.0})
    assert none["choice"] is None and "allows none" in none["why"]


async def test_a_rule_is_resolved_without_an_intent(choosing):
    c, store, app = choosing
    r = await c.post("/api/quants/select", json={"model": "Org/M", "quant": "EXL3",
                                                 "select": {"by": "bits", "min_bits": 4.0}})
    assert r.status_code == 200, r.text
    assert [q["revision"] for q in r.json()["choices"]] == ["6.0bpw", "4.0bpw"]
    bad = await c.post("/api/quants/select", json={"model": "Org/M", "quant": "EXL3",
                                                   "select": {"by": "vibes"}})
    assert bad.status_code == 422


async def test_a_survey_asked_for_twice_at_once_starts_once(box, monkeypatch):
    """A double click: the second request arrives while the first reads the checkpoint."""
    c, store, app = box
    fast = F.gather

    async def slow(*a, **kw):
        await asyncio.sleep(0.05)
        return await fast(*a, **kw)
    monkeypatch.setattr(F, "gather", slow)
    body = {"model": "Org/M", "slot": "card0", "requirements": {
        "quant": "EXL3", "revision": "4.0bpw", "at_least": {"context": 200_000}}}
    first, second = await asyncio.gather(c.post("/api/surveys", json=body),
                                         c.post("/api/surveys", json=body))
    assert sorted([first.status_code, second.status_code]) == [202, 409]
    await app.state.fitting


async def test_a_survey_measures_whatever_the_floor_says(box):
    """A floor no configuration holds is a bound to evaluate against, not one to measure
    at: the survey measures at a modest context, and the evaluation says what to give."""
    c, store, app = box
    sid = await survey(c, app, at_least={"context": 262144, "sequences": 4, "kv_reserve": 4.0})
    assert (await c.get(f"/api/surveys/{sid}")).json()["state"] == "done"
    r = await c.post(f"/api/surveys/{sid}/evaluate",
                     json={"at_least": {"context": 262144, "sequences": 4, "kv_reserve": 4.0}})
    assert r.json()["choice"] is None and r.json()["compromises"]


async def test_short_of_memory_rules_out_wider_kv_but_a_refusal_does_not(box, monkeypatch, kv_free):
    """The narrowest KV first, as the estimate orders candidates when only it fits: short
    there, a wider one is short too -- refused there, a wider one may start."""
    c, store, app = box
    from vllm_untwisted import render
    real = render.render
    from vllm_untwisted import facts as F
    monkeypatch.setattr(render, "render", lambda *a, **kw: sorted(
        real(*a, **kw), key=lambda c: F.KV_DTYPE_BYTES[c.config.option("kv_cache_dtype") or "auto"]))
    monkeypatch.setenv("FAKE_KV_TOKENS", "50000")
    await run_fit(c, app, slot="card0")
    tried = [a["kv_cache_dtype"] for a in (await c.get("/api/intents/Coder/fits")).json()[0]["attempts"]]
    assert tried == ["turboquant_4bit_nc"]
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "turboquant_4bit_nc")
    await run_fit(c, app, slot="card0")
    tried = [a["kv_cache_dtype"] for a in (await c.get("/api/intents/Coder/fits")).json()[0]["attempts"]]
    assert tried == ["turboquant_4bit_nc", "nvfp4"]


async def test_a_rule_by_bits_takes_a_whole_family_and_can_be_narrowed(choosing):
    c, store, app = choosing

    async def select(**rule):
        r = await c.post("/api/quants/select", json={"model": "Org/M", "select": {
            "by": "bits", "min_bits": 4.0, **rule}})
        assert r.status_code == 200, r.text
        return r.json()

    every = await select(family="exl3")
    assert [q["revision"] for q in every["choices"]] == ["6.0bpw", "4.0bpw"]
    assert every["choices"][0]["cached"] is True             # the fixture's box has them
    assert [x["label"] for x in every["left"]] == ["EXL3@3.0bpw"]
    assert len((await select(family="exl3", quants=["EXL3"]))["choices"]) == 2
    none = await select(family="exl3", quants=["Other"])
    assert none["choices"] == [] and "no exl3 quant" in none["why"]
    [ladder] = (await c.get("/api/quants", params={"model": "Org/M"})).json()
    assert ladder["family"] == "exl3"
    assert {r["revision"]: r["bits"] for r in ladder["revisions"]} == \
        {"3.0bpw": 3.0, "4.0bpw": 4.0, "6.0bpw": 6.0}


def test_more_loras_in_a_batch_than_measured_outgrows_a_fit():
    doc = {"lora_rank": 32, "max_loras": 1}
    assert fit.lora_outgrown(doc, 32, 1) is None
    assert "2 LoRAs in a batch" in fit.lora_outgrown(doc, 32, 2)
    assert fit.lora_outgrown({"lora_rank": 32, "max_loras": 2}, 16, 2) is None


async def test_a_models_loras_say_their_rank_before_one_is_chosen(box):
    c, store, app = box
    r = (await c.get("/api/loras", params={"model": "Org/M"})).json()
    [wide] = r["loras"]
    assert (wide["name"], wide["rank"], wide["downloaded"]) == ("Wide", 24, True)
    assert r["ranks"][:3] == [1, 8, 16] and set(r["bytes_per_rank"]) >= {"attention", "experts"}
    assert r["refused"] == {}                                # dense: LoRA is fine on EXL3


async def test_a_survey_with_a_lora_mode_measures_with_its_adapter(box):
    c, store, app = box
    sid = await survey(c, app, at_least={"context": 100_000}, modes=["Wide"])
    s = app.state.surveys[sid]
    assert s["state"] == "done", s
    assert [a["lora_rank"] for a in s["attempts"]] == [32]


async def test_a_model_card_is_read_through_the_hub(box, monkeypatch):
    c, store, app = box
    from vllm_untwisted import templates

    async def hub(request, launcher, timeout=0):
        assert request == {"op": "readme", "repo": "Org/M", "revision": "main"}
        return {"text": "# M\n\nA model."}
    monkeypatch.setattr(templates, "run", hub)
    r = (await c.get("/api/readme", params={"repo": "Org/M"})).json()
    assert r["text"].startswith("# M")


async def test_an_exl3_moe_takes_loras_as_the_plugin_built_allows(box, monkeypatch):
    """An older plugin takes no LoRA on an EXL3 MoE model; a newer one declines the routed
    experts -- they cost nothing -- and refuses only an adapter that adapts them."""
    c, store, app = box
    from vllm_untwisted import fingerprint

    async def moe(*a, **kw):
        f = facts(weights=20.0, experts=15.0, layers=4, max_pos=262144)
        f["config"].update(num_experts=8, num_experts_per_tok=2, hidden_size=64,
                           num_attention_heads=4, moe_intermediate_size=32, vocab_size=100)
        return f
    monkeypatch.setattr(F, "gather", moe)
    cfg = Path(os.environ["HF_HUB_CACHE"]) / "models--org--wide-lora/snapshots/abc123/adapter_config.json"

    async def plugin(has):
        async def software(launcher, **kw):
            return {"capability.lora_exl3_moe": has} if has else {}
        monkeypatch.setattr(fingerprint, "software", software)
        return (await c.get("/api/loras", params={"model": "Org/M"})).json()

    old = await plugin(None)
    assert "refused on EXL3 MoE" in old["refused"]["exl3"] and old["declined"] == {}
    new = await plugin("yes")
    assert new["refused"] == {} and new["declined"] == {"exl3": ["experts"]}
    assert new["loras"][0]["refused"] == {}                        # attention only: served
    cfg.write_text('{"r": 24, "target_modules": ["q_proj", "experts.0.up_proj"]}')
    routed = await plugin("yes")
    assert "routed experts" in routed["loras"][0]["refused"]["exl3"]


@pytest.fixture
def indexed(box, tmp_path):
    """A LoRA index in a local tree, as the scanner lays one out: one adapter worth having,
    one that adapts the head."""
    import gzip
    c, store, app = box
    root = tmp_path / "index"
    (root / "Org" / "M").mkdir(parents=True)
    index = {"Org/M": {
        "org/M-Terse-LoRA": {"cat": "work", "dl": 50, "lk": 3, "tr": 1.5, "c": 20700,
                             "m": 20710, "a": {"path": "adapter_config.json", "max_rank": 16,
                                               "chat_template": "chat_template.jinja"}},
        "org/M-Head": {"cat": "other", "dl": 1, "lk": 0, "tr": 0, "c": 20700, "m": 20700,
                       "a": {"path": "adapter_config.json", "max_rank": 8, "embed": True}}}}
    (root / "lora_index.json.gz").write_bytes(gzip.compress(json.dumps(index).encode()))
    (root / "Org" / "M" / "org--M-Terse-LoRA.json").write_text(json.dumps({
        "sha": "feed01", "repo": "org/M-Terse-LoRA",
        "adapters": [{"path": "adapter_config.json", "max_rank": 16,
                      "chat_template": "chat_template.jinja"}]}))
    store.set_setting("loras_dir", str(root))
    return box


async def test_the_hub_index_offers_a_models_loras_as_modes(indexed):
    c, store, app = indexed
    r = (await c.get("/api/hub-loras", params={"model": "Org/M"})).json()
    assert r["available"] is True
    by = {l["repo"]: l for l in r["loras"]}
    terse = by["org/M-Terse-LoRA"]
    assert (terse["name"], terse["rank"], terse["template"], terse["mode"]) == \
        ("Terse", 16, "own", None)
    assert terse["refused"] == {}
    assert "embeddings or the head" in by["org/M-Head"]["refused"]["all"]


async def test_an_intent_naming_a_hub_lora_makes_its_mode_once(indexed):
    c, store, app = indexed
    body = {"name": "Terse", "handle": "terse", "model": "Org/M",
            "requirements": {"quant": "EXL3", "revision": "4.0bpw"},
            "modes": [{"mode": "hub:org/M-Terse-LoRA"}]}
    r = await c.post("/api/intents", json=body)
    assert r.status_code == 201, r.text
    [mode] = r.json()["modes"]
    assert (mode["mode"], mode["as"]) == ("Terse", "Terse")
    made = store.get_entry(mode["id"])
    lora = store.get_entry(made.doc["lora"])
    assert (made.origin, lora.doc["repo"], lora.doc["revision"]) == \
        ("hub", "org/M-Terse-LoRA", "feed01")
    # Its adapter's template is not run for naming the adapter: that is a choice of its own.
    assert "chat_template" not in made.doc
    r = await c.post("/api/intents", json={**body, "name": "Terse 2", "handle": "terse2"})
    assert r.json()["modes"][0]["id"] == mode["id"]
    listed = (await c.get("/api/hub-loras", params={"model": "Org/M"})).json()["loras"]
    terse = next(l for l in listed if l["repo"] == "org/M-Terse-LoRA")
    assert (terse["mode"], terse["template"], terse["template_applied"]) == \
        (mode["id"], "own", False)


async def test_a_hub_loras_template_is_run_by_choice_and_shown_beside_the_base_models(
        indexed, monkeypatch):
    c, store, app = indexed
    from vllm_untwisted import templates

    async def fetch(entry, launcher, revision=None):
        return {"text": "{{ 'the adapter template' }}", "revision": entry.get("revision"),
                "path": entry.get("path")}
    monkeypatch.setattr(templates, "fetch", fetch)
    compared = (await c.get("/api/chat-templates/compare",
                            params={"model": "Org/M", "repo": "org/M-Terse-LoRA"})).json()
    assert compared["base"]["text"] == "{{ 'the base model template' }}"
    assert compared["other"] == {"text": "{{ 'the adapter template' }}", "revision": "feed01",
                                 "path": "chat_template.jinja", "repo": "org/M-Terse-LoRA",
                                 "pinned": False}
    r = await c.put("/api/hub-loras/template",
                    json={"model": "Org/M", "repo": "org/M-Terse-LoRA", "on": True})
    assert r.status_code == 200, r.text
    made = store.get_entry(r.json()["mode"])
    assert store.get_entry(made.doc["chat_template"]).doc["path"] == "chat_template.jinja"
    listed = (await c.get("/api/hub-loras", params={"model": "Org/M"})).json()["loras"]
    assert next(l for l in listed if l["repo"] == "org/M-Terse-LoRA")["template_applied"]
    await c.put("/api/hub-loras/template",
                json={"model": "Org/M", "repo": "org/M-Terse-LoRA", "on": False})
    assert "chat_template" not in store.get_entry(made.id).doc


async def test_a_hub_lora_that_cannot_be_served_is_refused_when_named(indexed):
    c, store, app = indexed
    (Path(store.settings()["loras_dir"]) / "Org" / "M" / "org--M-Head.json").write_text(
        json.dumps({"sha": "1", "adapters": [{"path": "adapter_config.json", "embed": True}]}))
    r = await c.post("/api/intents", json={
        "name": "Head", "handle": "head", "model": "Org/M",
        "requirements": {"quant": "EXL3", "revision": "4.0bpw"},
        "modes": [{"mode": "hub:org/M-Head"}]})
    assert r.status_code == 422 and "embeddings or the head" in r.text


async def test_without_an_index_the_hub_has_nothing_to_offer(box):
    c, store, app = box
    store.set_setting("loras_bucket", "")
    r = (await c.get("/api/hub-loras", params={"model": "Org/M"})).json()
    assert r == {"available": False, "why": "no LoRA index is configured", "loras": []}


async def test_making_changing_and_removing_an_intent_is_said_on_the_stream(box):
    c, store, app = box
    async with app.state.events.subscribe() as queue:
        r = await c.post("/api/intents", json={
            "name": "Writer", "handle": "writer", "model": "Org/M",
            "requirements": {"quant": "EXL3", "revision": "4.0bpw"}})
        assert r.status_code == 201, r.text
        iid = r.json()["id"]
        p = await c.patch(f"/api/intents/{iid}", json={"description": "prose"})
        assert p.status_code == 200, p.text
        d = await c.delete(f"/api/intents/{iid}")
        assert d.status_code == 204, d.text
        seen = []
        while not queue.empty():
            e = queue.get_nowait()
            if e.type == "intent.changed":
                seen.append((e.data["intent"], e.data["change"]))
    assert seen == [(iid, "created"), (iid, "updated"), (iid, "deleted")]


@pytest.fixture
def undownloaded(choosing, monkeypatch, tmp_path):
    """6.0bpw on the hub but not on the box; downloading it is the hub's to do, or fail."""
    import shutil
    from vllm_untwisted import templates
    c, store, app = choosing
    shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / "c-6.0bpw")
    asked = []
    hub = {"fail": None}
    branches = templates.run

    async def run(request, launcher, timeout=0):
        asked.append(request["op"])
        if request["op"] == "size":
            return {"bytes": 1024}
        if request["op"] == "snapshot":
            if hub["fail"]:
                raise templates.HubError(hub["fail"])
            downloaded(tmp_path / "hub", request["repo"], request["revision"])
            return {}
        return await branches(request, launcher, timeout)
    monkeypatch.setattr(templates, "run", run)
    return c, store, app, asked, hub


def tried(events):
    return [(e.data["quant"], e.data["kv_cache_dtype"], e.data["outcome"]) for e in events
            if e.type == "fit.attempt" and e.data["outcome"] != "starting"]


async def test_a_quant_not_downloaded_is_downloaded_before_its_engine_starts(undownloaded):
    """Left to the engine, a download holds the slot and can time the start out."""
    c, store, app, asked, hub = undownloaded
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="card0")
    steps = tried(events)
    # 4.0bpw is on the box, so measured first; 6.0bpw, chosen, is fetched, then started.
    assert steps[0][0] == "EXL3@4.0bpw"
    fetch = steps.index(("EXL3@6.0bpw", "fp8", "downloading"))
    assert steps[fetch + 1] == ("EXL3@6.0bpw", "fp8", "fits")
    assert asked.count("snapshot") == 1
    assert store.get("Coder @ card0").config.option("revision") == "6.0bpw"


async def test_a_download_that_fails_hinders_the_attempt_without_an_engine(undownloaded):
    """Not a finding about 6.0bpw: hindered, nothing started -- and what is kept from the
    rest says it was, degraded until a refit, which "fit all" offers."""
    c, store, app, asked, hub = undownloaded
    hub["fail"] = "the hub is unreachable"
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    runs_before = len(store.db.execute("SELECT id FROM runs").fetchall())
    events = await run_fit(c, app, slot="card0")
    six = [s for s in tried(events) if s[0] == "EXL3@6.0bpw"]
    assert six[-1][2] == fit.HINDERED
    detail = [e.data["detail"] for e in events if e.type == "fit.attempt"
              and e.data["quant"] == "EXL3@6.0bpw" and e.data["outcome"] == fit.HINDERED][0]
    assert "the hub is unreachable" in detail
    # 6.0bpw never started: downloading, then hindered, no engine between.
    assert [e.data["outcome"] for e in events if e.type == "fit.attempt"
            and e.data["quant"] == "EXL3@6.0bpw"] == ["downloading", fit.HINDERED]
    assert len(store.db.execute("SELECT id FROM runs").fetchall()) > runs_before
    assert store.get("Coder @ card0").config.option("revision") == "4.0bpw"
    [slot] = [e.data for e in events if e.type == "fit.slot"]
    assert slot["outcome"] == "degraded" and "the hub is unreachable" in slot["degraded"]
    intent = store.get_intent("Coder")
    kept = next(f for f in store.fits(intent.id) if f.config_id)
    card0 = next(s for s in app.state.manager.slots() if s.id == kept.slot_id)
    assessed = fit.assess(kept, intent, card0)
    assert not assessed.stale and any("a download failed" in d for d in assessed.degraded)
    needed = (await c.get("/api/fits/needed")).json()
    assert [(n["why"], n["slots"]) for n in needed if n["intent"] == intent.id] == \
        [("hindered", ["card0"])]


async def test_a_refused_start_corrects_the_next_rather_than_trying_the_next_step(box, monkeypatch):
    """nvfp4 is predicted to hold 356K tokens (3.56x 16-bit's 100K) and holds 230K: refused at
    the longest step, the model's 262,144, the next start is at the longest the refusal says
    holds -- not the next step down."""
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "100000")
    monkeypatch.setenv("FAKE_KV_SCALE", "nvfp4=2.3")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=100_000, prefer=("context", "kv_precision"),
        exclude={"kv_cache_dtype": ("turboquant_4bit_nc",)}))
    events = await run_fit(c, app, slot="card0")
    starts = [(e.data["kv_cache_dtype"], e.data["context"], e.data["outcome"]) for e in events
              if e.type == "fit.attempt" and e.data["outcome"] not in ("starting",)]
    assert starts[0] == ("auto", 100_000, "fits")
    assert starts[1][:2] == ("nvfp4", 262144) and starts[1][2] == "short"
    assert starts[2] == ("nvfp4", 229376, "fits")
    kept = store.get("Coder @ card0")
    assert (kept.config.option("kv_cache_dtype"), kept.config.option("max_model_len")) == \
        ("nvfp4", 229376)


async def test_where_no_quant_fits_by_the_estimate_the_smallest_downloaded_is_measured(undownloaded):
    """Never the best -- 6.0bpw, not on the box -- downloaded for a slot the estimate says
    it cannot fit: the smallest is the one start that could show the estimate wrong."""
    c, store, app, asked, hub = undownloaded
    # Room for 4.0bpw's weights, not for its cache too: not out of reach, but no fit.
    store.add_slot("tiny", [1], 6.2)
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="tiny")
    first = next(e.data for e in events if e.type == "fit.attempt")
    assert first["quant"] == "EXL3@4.0bpw"          # the smallest the rule allows, on the box
    # (Not downloaded first. The fake engine fits it in any slot, so what is predicted from
    # it after is the fake's business, and may well be confirmed.)



async def test_a_slot_too_small_for_the_weights_alone_is_skipped_without_a_start(box):
    """6 GiB of weights, nothing allowed off the card, a 3 GiB slot: no start could hold."""
    c, store, app = box
    store.add_slot("tiny", [1], 3.0)
    events = await run_fit(c, app)
    tiny = next(e.data for e in events if e.type == "fit.slot" and e.data["slot"] == "tiny")
    assert tiny["outcome"] == "unrenderable"
    assert "weights alone need 6.0 GiB" in tiny["detail"] and "3.0 GiB" in tiny["detail"]
    assert not [e for e in events if e.type == "fit.attempt" and e.data.get("slot") == "tiny"]
    # The slots that can hold it are fitted as before.
    assert any(e.data["outcome"] == "fits" for e in events if e.type == "fit.slot")


async def test_a_rule_whose_smallest_quant_cannot_fit_skips_the_slot(choosing):
    c, store, app = choosing
    store.add_slot("tiny", [1], 3.0)
    by_bits(store, context=160_000, prefer=("quality",))
    events = await run_fit(c, app, slot="tiny")
    [tiny] = [e.data for e in events if e.type == "fit.slot"]
    assert tiny["outcome"] == "unrenderable" and "(EXL3@4.0bpw)" in tiny["detail"]
    assert not [e for e in events if e.type == "fit.attempt"]


async def test_a_fit_in_progress_or_done_can_be_read_back_whole(box):
    """A page opened part way through a fit -- or reloaded -- starts from what happened."""
    c, store, app = box
    assert (await c.get("/api/fit")).json() is None
    await run_fit(c, app, slot="card0")
    log = (await c.get("/api/fit")).json()
    assert (log["name"], log["state"]) == ("Coder", "done")
    types = [e["type"] for e in log["events"]]
    assert types[0] == "fit.started" and types[-1] == "fit.done" and "fit.attempt" in types
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert "lora_rank" in f and "max_loras" in f


async def test_a_fit_leaves_out_the_slots_it_is_told_to_and_spends_no_more_than_allowed(box):
    c, store, app = box
    events = await run_fit(c, app, exclude_slots=["card1"], confirms=0)
    slots = {e.data["slot"] for e in events if e.type == "fit.slot"}
    assert slots == {"card0"}
    assert not any(e.data.get("choice") for e in events if e.type == "fit.attempt")
    r = await c.post("/api/intents/Coder/fit", json={"exclude_slots": ["card0", "card1"]})
    assert r.status_code == 422


async def test_a_slot_where_nothing_fit_is_not_called_stale(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "1000")
    await run_fit(c, app, slot="card0")
    store.update_intent("Coder", model="Org/M", modes=[("Wide", None)])   # LoRA, since
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] is None and f["stale"] == []


async def test_what_is_fitting_or_surveying_is_said_for_any_page(box):
    c, store, app = box
    assert (await c.get("/api/activity")).json() == {"running": None}
    async with app.state.events.subscribe() as queue:
        sid = await survey(c, app, at_least={"context": 100_000})
        types = []
        while not queue.empty():
            types.append(queue.get_nowait().type)
    assert "survey.started" in types
    assert (await c.get("/api/activity")).json() == {"running": None}   # done by now


async def test_a_rule_whose_measured_quant_holds_nothing_tries_smaller_ones(choosing, monkeypatch):
    """6.0bpw, measured first, holds 120K at most of the 160K needed; the shortfall in
    weights points at a smaller quant, and on to 3.0bpw, which holds -- not "nothing fits".
    (At turboquant's 0.525 bytes the shortfall points past 4.0bpw, short when it was tried.)"""
    c, store, app = choosing
    monkeypatch.setenv("FAKE_KV_TOKENS", "40000")
    by_bits(store, context=160_000, prefer=("quality",), min_bits=3.0)
    events = await run_fit(c, app, slot="card0")
    tried = [(e.data["quant"], e.data["kv_cache_dtype"], e.data["outcome"]) for e in events
             if e.type == "fit.attempt" and e.data["outcome"] not in ("starting",)]
    quants = list(dict.fromkeys(q for q, _, _ in tried))
    assert quants[0] == "EXL3@6.0bpw" and quants[-1] == "EXL3@3.0bpw"
    kept = store.get("Coder @ card0")
    assert kept is not None and kept.config.option("revision") == "3.0bpw"


async def test_each_start_keeps_its_engines_last_lines(box):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert any("KV cache" in line for a in f["attempts"] for line in a["log"])


async def test_an_engine_whose_start_is_cancelled_is_said_to_stop(box, monkeypatch):
    """A survey cancelled while its engine starts: the stream's last word on the engine is
    that it stopped, not that it was starting -- or a page shows it starting for ever."""
    c, store, app = box
    monkeypatch.setenv("FAKE_READY_DELAY", "5")
    async with app.state.events.subscribe() as queue:
        body = {"model": "Org/M", "slot": "card0", "requirements": {
            "quant": "EXL3", "revision": "4.0bpw", "at_least": {"context": 100_000}}}
        assert (await c.post("/api/surveys", json=body)).status_code == 202
        for _ in range(100):
            if any(e.type == "engine.state" for e in list(queue._queue)):
                break
            await asyncio.sleep(0.05)
        await c.post("/api/fit/cancel")
        with contextlib.suppress(BaseException):
            await app.state.fitting
        states = {}
        while not queue.empty():
            e = queue.get_nowait()
            if e.type == "engine.state":
                states[e.data["id"]] = e.data["state"]
    assert states and all(s in ("stopped", "failed") for s in states.values()), states


async def test_each_start_keeps_the_file_and_command_it_was_started_with(box):
    """To start it again by hand, exactly."""
    c, store, app = box
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    a = f["attempts"][0]
    assert "max_model_len: 200000" in a["config_yaml"] and "CUDA_VISIBLE_DEVICES" in a["config_yaml"]
    assert "--config config.yaml" in a["command"] and "--host 127.0.0.1" in a["command"]
    assert a["command"].startswith("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ")


async def test_a_survey_planning_for_ever_is_said_and_can_be_cancelled(box, monkeypatch):
    """Reading every quant's facts can take minutes: the survey exists from the first, says
    what it is reading, and a cancel stops it there -- not a start that never answers."""
    c, store, app = box

    async def hung(*a, **kw):
        await asyncio.sleep(3600)
    monkeypatch.setattr(F, "gather", hung)
    async with app.state.events.subscribe() as queue:
        body = {"model": "Org/M", "slot": "card0", "requirements": {
            "quant": "EXL3", "revision": "4.0bpw", "at_least": {"context": 100_000}}}
        r = await asyncio.wait_for(c.post("/api/surveys", json=body), 5)
        assert r.status_code == 202, r.text
        sid = r.json()["id"]
        await asyncio.sleep(0.1)
        assert (await c.get(f"/api/surveys/{sid}")).json()["planning"] == "reading the checkpoint"
        assert (await c.get("/api/activity")).json()["running"]["kind"] == "survey"
        assert (await c.post("/api/fit/cancel")).json()["cancelled"] is True
        types = []
        while not queue.empty():
            types.append(queue.get_nowait().type)
    assert (await c.get(f"/api/surveys/{sid}")).json()["state"] == "cancelled"
    assert types.index("survey.started") < types.index("survey.planning") < types.index("survey.done")


async def test_a_fit_whose_plan_fails_says_so_when_it_ends(box, monkeypatch):
    c, store, app = box

    async def broken(*a, **kw):
        raise HTTPException(502, "the hub is down")
    from fastapi import HTTPException
    monkeypatch.setattr(F, "gather", broken)
    events = await run_fit(c, app, slot="card0")
    done = [e.data for e in events if e.type == "fit.done"]
    assert done and "the hub is down" in done[-1]["error"]


async def test_a_slot_of_any_one_card_is_fitted_once_and_runs_on_either(box):
    """Two like cards, one slot over either: one fit, not one a card -- and what it found
    runs on both at once."""
    from vllm_untwisted.placement import Gpu
    c, store, app = box
    m = app.state.manager
    m.gpus = [Gpu(0, 16.0, "RTX", "GPU-a"), Gpu(1, 16.0, "RTX", "GPU-b")]
    store.delete_slot("card0")
    store.delete_slot("card1")
    store.add_share_slot("either", ["GPU-a", "GPU-b"], 1.0, any_of=True)
    events = await run_fit(c, app)
    assert {e.data["slot"] for e in events if e.type == "fit.slot"} == {"either"}
    assert next(e for e in events if e.type == "fit.planned").data["slots"] == ["either"]
    kept = store.get("Coder @ either")
    assert kept is not None and (kept.config.option("tensor_parallel_size") or 1) == 1
    intent = store.get_intent("Coder")
    first = m.reserve_intent(intent)
    second = m.reserve_intent(intent)
    assert sorted([first.slot.gpus, second.slot.gpus]) == [(0,), (1,)]
    assert (await c.get("/api/intents/Coder/fits")).json()[0]["stale"] == []


def test_a_base_knows_its_sliding_layers_and_their_reach():
    """The tokens in flight as the configuration or engine said them, else vLLM's default
    for the card -- twice over for async scheduling, and a block of slack."""
    from vllm_untwisted.fit import SLIDING_BLOCK_SLACK, Attempt, _base, default_batched_tokens
    assert default_batched_tokens(15.9) == 2048
    assert default_batched_tokens(79.6, "NVIDIA H100") == 8192
    assert default_batched_tokens(79.6, "NVIDIA A100-SXM4-80GB") == 2048
    assert default_batched_tokens(178.0) == 16384
    attempt = Attempt(1, "auto", 0.0, kv_gib=2.0, tokens=4 * 8192)
    req = Requirements(quant="EXL3", revision="4.0bpw", context=8192)
    shape = (20480.0, 204800.0, 1024)
    base = _base(attempt, None, None, None, req, sliding_shape=shape)
    assert base.sliding.reach == 1023 + 2 * 2048 + SLIDING_BLOCK_SLACK
    attempt.batched_tokens = 8192
    assert _base(attempt, None, None, None, req,
                 sliding_shape=shape).sliding.reach == 1023 + 16384 + SLIDING_BLOCK_SLACK
    assert _base(attempt, None, None, None, req).sliding is None



async def test_fits_queue_and_run_one_after_another(box):
    """A second intent asked for while the first fits waits its turn, and starts when the
    first ends -- and asked for again meanwhile, it is widened, not queued twice."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.add_intent("Other", "other", model="Org/M", requirements=req)
    async with app.state.events.subscribe() as queue:
        assert (await c.post("/api/intents/Coder/fit", json={"slot": "card0"})).json()["queued"] == 0
        assert (await c.post("/api/intents/Other/fit", json={"slots": ["card0"]})).json()["queued"] == 1
        assert (await c.post("/api/intents/Other/fit", json={"slots": ["card1"]})).json()["queued"] == 1
        [job] = (await c.get("/api/fit/queue")).json()
        assert job["slots"] == ["card0", "card1"]
        done = []
        while len(done) < 2:
            e = await asyncio.wait_for(queue.get(), 120)
            if e.type == "fit.done":
                done.append(e.data["name"])
    assert done == ["Coder", "Other"]
    await app.state.fitting
    assert {(store.get_intent(f.intent_id).name, f.slot_id) for f in store.fits()} >= {
        ("Coder", store.get_slot("card0").id), ("Other", store.get_slot("card0").id),
        ("Other", store.get_slot("card1").id)}
    assert (await c.get("/api/fit/queue")).json() == []


async def test_fit_all_queues_what_was_never_fitted_and_what_went_stale(box):
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.add_intent("Other", "other", model="Org/M", requirements=req)
    needed = (await c.get("/api/fits/needed")).json()
    assert {(n["name"], n["why"], tuple(n["slots"])) for n in needed} == {
        ("Coder", "never fitted", ("card0", "card1")), ("Other", "never fitted", ("card0", "card1"))}
    await run_fit(c, app, slot="card0")                   # Coder fitted to card0 only
    needed = (await c.get("/api/fits/needed")).json()
    assert [n["name"] for n in needed] == ["Other"]       # card1 alone is not "never fitted"
    # Coder's fit made stale: more context than it kept, though the model takes it.
    store.update_intent("Coder", requirements=dataclasses.replace(req, context=300_000))
    needed = {n["name"]: n for n in (await c.get("/api/fits/needed")).json()}
    assert needed["Coder"]["why"] == "stale" and needed["Coder"]["slots"] == ["card0"]
    r = await c.post("/api/fits/all")
    assert {f["name"] for f in r.json()["fits"]} == {"Coder", "Other"}
    # Running or queued, none is wanted again.
    assert (await c.get("/api/fits/needed")).json() == []
    await c.post("/api/fit/cancel")


# -- degraded: a slot shrunk within the band, or a fit accepted short ---------------------

async def test_a_slot_shrunk_within_the_band_runs_degraded_at_the_context_that_fits(box):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    req = store.get_intent("Coder").requirements
    [f] = store.fits()
    slot = store.get_slot("card0")
    smaller = dataclasses.replace(slot, vram_gib=slot.vram_gib * 0.92)
    # No band: any shrink is stale, as before.
    assert fit.assess(f, store.get_intent("Coder"), smaller).stale
    store.update_intent("Coder", requirements=dataclasses.replace(req, degraded=0.1))
    judged = fit.assess(f, store.get_intent("Coder"), smaller)
    assert judged.stale == [] and "within its 10% band" in judged.degraded[0]
    assert judged.auto_context                       # no expert cache to give slots up
    # Past the band: stale again.
    assert fit.assess(f, store.get_intent("Coder"),
                      dataclasses.replace(slot, vram_gib=slot.vram_gib * 0.8)).stale
    # An engine started from it in the shrunk slot is started at the context that fits.
    m = app.state.manager
    real = m.slots
    m.slots = lambda: [smaller if s.id == slot.id else s for s in real()]
    engine = m.reserve_intent(store.get_intent("Coder"), slot="card0")
    assert engine.auto_context
    m.engines.pop(engine.id)


async def test_a_fit_accepted_short_keeps_its_best_start_at_what_it_held(box, monkeypatch):
    """Nothing holds the 200K asked -- each start holds 120K -- and the fit is told to keep
    the best so far: the start that came closest, kept at what vLLM said it could hold,
    runs, degraded by what it misses."""
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "120000")
    async with app.state.events.subscribe() as queue:
        assert (await c.post("/api/intents/Coder/fit", json={"slot": "card0"})).status_code == 202
        while True:
            e = await asyncio.wait_for(queue.get(), 30)
            if e.type == "fit.attempt" and e.data["outcome"] == "short":
                break
        assert (await c.post("/api/fit/accept")).json() == {"slot": "card0"}
        await app.state.fitting
        slots = []
        while not queue.empty():
            e = queue.get_nowait()
            if e.type == "fit.slot":
                slots.append(e.data)
    [done] = slots
    assert done["outcome"] == "degraded"
    assert "of the 200,000 asked" in done["degraded"]
    kept = store.get(done["config_id"])
    held = kept.config.option("max_model_len")
    assert held <= 120000 and held % 1024 == 0
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == [] and f["degraded"] and "accepted short" in f["degraded"][0]
    # It runs: what the intent runs in card0 is what was accepted.
    assert [r.entry.id for r in app.state.manager.runnables(store.get_intent("Coder"))] == [kept.id]
    assert (await c.post("/api/fit/accept")).status_code == 409      # nothing fitting now


def test_a_fit_where_nothing_held_is_judged_by_the_lora_its_starts_ran_with():
    """Nothing won, so nothing recorded the rank -- read as "fitted without LoRA", and
    every failed fit of a model with LoRA modes was stale for no change at all."""
    doc = {"lora_rank": None, "measured": None, "attempts": [
        {"outcome": "short", "lora_rank": 32, "config_yaml": "model: m"},
        {"outcome": "short", "lora_rank": 32, "config_yaml": "model: m"}]}
    assert fit.lora_outgrown(doc, 32) is None
    assert "rank 64" in fit.lora_outgrown(doc, 64)
    # Nothing launched at all: nothing to judge by.
    assert fit.lora_outgrown({"lora_rank": None, "measured": None,
                              "attempts": [{"outcome": "failed", "lora_rank": None}]}, 32) is None


async def test_a_fit_is_previewed_as_it_would_start_without_starting(box):
    """Its file and command, sized for its slot, offline -- and no engine."""
    c, store, app = box
    await run_fit(c, app, slot="card0")
    r = await c.get("/api/intents/Coder/fits/card0/preview")
    assert r.status_code == 200, r.text
    got = r.json()
    assert "max_model_len: 262144" in got["config_yaml"] and "HF_HUB_OFFLINE=1" in got["command"]
    assert "served_model_name: run_preview" in got["config_yaml"]
    assert app.state.manager.engines == {}
    assert (await c.get("/api/intents/Coder/fits/card1/preview")).status_code == 404



async def test_cancelling_everything_empties_the_queue_first(box, monkeypatch):
    """Asked for all: the running fit stops and nothing queued starts in its place."""
    c, store, app = box
    monkeypatch.setenv("FAKE_READY_DELAY", "30")
    req = store.get_intent("Coder").requirements
    store.add_intent("Other", "other", model="Org/M", requirements=req)
    await c.post("/api/intents/Coder/fit", json={"slot": "card0"})
    assert (await c.post("/api/intents/Other/fit", json={})).json()["queued"] == 1
    r = (await c.post("/api/fit/cancel", params={"queued": "true"})).json()
    assert r == {"cancelled": True, "unqueued": 1}
    await asyncio.sleep(0.2)
    assert app.state.fit_queue == [] and (app.state.fitting is None or app.state.fitting.done())


def test_a_trim_counts_the_dense_weights_the_allowance_hosts_first():
    """Qwen3.6-35B-A3B on two cards: 8.48 GiB of experts offloaded a rank, 5.71 idle, after
    0.83 GiB of its vision tower -- 4 GiB needed, where leaving the tower out said 3 and
    spilled experts to disk."""
    from vllm_untwisted.engine import EngineConfig
    cfg = EngineConfig(name="c", options={"model": "m", "cpu_offload_gb": 16})
    experts = {"experts_idle_gib": "5.71", "offloaded_gib": "8.48"}
    assert fit.trimmed_allowance(cfg, experts) == 3
    assert fit.trimmed_allowance(cfg, {**experts, "offloaded_dense_gib": "0.83"}) == 4
    from vllm_untwisted.engine.logscan import LogScanner
    s = LogScanner()
    s.feed("(Worker_TP0 pid=1) INFO [cpu_offload.py:1662] cpu-offload: 8.48 GiB of EXL3 weights in 23160 "
           "tensors across 40 layers offloaded to host memory, after 0.83 GiB of non-EXL3 weights")
    assert (s.facts["offloaded_gib"], s.facts["offloaded_dense_gib"]) == ("8.48", "0.83")


async def test_a_kv_type_the_engine_refuses_is_not_tried_again_in_another_slot(box, monkeypatch):
    """Refused where another KV type loaded on the same quant: the type is what failed. The
    next slot -- and the next fit -- leaves it out, saying so, until the software changes."""
    from vllm_untwisted import fingerprint
    c, store, app = box

    def software(version):
        async def probe(*a, **k):
            return {"pkg.vllm": version}
        return probe
    monkeypatch.setattr(fingerprint, "software", software("0.35"))
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "auto")
    first = await run_fit(c, app, slot="card0")
    assert ("auto", "failed") in attempts(first)
    model = store.get_intent("Coder").model_id
    assert "auto" in store.observation(f"refused:{model}")["kv"]

    def started(events):
        return [e.data["kv_cache_dtype"] for e in events
                if e.type == "fit.attempt" and e.data["outcome"] == "starting"]
    second = await run_fit(c, app, slot="card1")
    assert "auto" not in started(second)
    assert any(e.data["kv_cache_dtype"] == "auto" and "refused before" in e.data["detail"]
               for e in second if e.type == "fit.attempt")
    # Another vLLM: tried again.
    monkeypatch.setattr(fingerprint, "software", software("0.36"))
    third = await run_fit(c, app, slot="card1")
    assert "auto" in started(third)


async def test_once_a_download_fails_a_fit_chooses_from_what_is_here(choosing, tmp_path):
    """The priorities choose 6.0bpw, which is not downloaded, and its download fails (a full
    disk, say): not the next quant to fetch, nor the next context of the same one -- what is
    kept comes from what is here."""
    import shutil
    c, store, app = choosing
    shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / "c-6.0bpw")
    (tmp_path / "hub" / "models--org--m-exl3" / "refs" / "6.0bpw").unlink()
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="card0")
    fetched = [e.data for e in events if e.type == "fit.attempt"
               and e.data["outcome"] == fit.HINDERED and "download" in e.data["detail"]]
    assert len(fetched) == 1 and fetched[0]["quant"].endswith("6.0bpw")
    kept = store.get("Coder @ card0")
    assert kept is not None and kept.config.option("revision") == "4.0bpw"


# -- what passes: hindered, not a finding ---------------------------------------------------

async def test_a_start_refused_for_memory_something_else_holds_teaches_nothing(box, monkeypatch):
    """vLLM found the cards' free memory short of the budget: not the KV type's fault, so
    nothing is learned or ruled out by it -- and what is kept says it was hindered."""
    c, store, app = box
    monkeypatch.setenv("FAKE_OCCUPIED_DTYPE", "auto")
    events = await run_fit(c, app, slot="card0")
    assert ("auto", fit.HINDERED) in attempts(events)
    assert ("auto", "failed") not in attempts(events)
    model = store.get_intent("Coder").model_id
    assert "auto" not in (store.observation(f"refused:{model}") or {}).get("kv", {})
    intent = store.get_intent("Coder")
    kept = next(f for f in store.fits(intent.id) if f.config_id)
    assert any("too little of the cards free" in h for h in kept.doc["hindered"])


async def test_a_full_disk_teaches_nothing_of_the_kv_type(box, monkeypatch):
    """gemma-4-31B's fp8 and nvfp4 starts exited "with code 1" where another KV type of the
    quant had loaded, and both were learned refused -- the disk had filled, and vLLM could
    not write its compile cache (the user, 2026-12-14). A full disk is the box's state: the
    start is hindered, and nothing is learned or ruled out by it."""
    c, store, app = box
    monkeypatch.setenv("FAKE_DISK_FULL_DTYPE", "auto")
    events = await run_fit(c, app, slot="card0")
    assert ("auto", fit.HINDERED) in attempts(events)
    model = store.get_intent("Coder").model_id
    assert "auto" not in (store.observation(f"refused:{model}") or {}).get("kv", {})
    kept = next(f for f in store.fits(store.get_intent("Coder").id) if f.config_id)
    assert any("disk it writes to is full" in h for h in kept.doc["hindered"])


async def test_cards_held_by_something_else_stop_the_fit_without_a_finding(box, monkeypatch):
    """Held, and still held after the wait: nothing is started, and the slot is not a
    finding -- no fit kept, "nothing fits" not said."""
    from vllm_untwisted.api import app as app_module
    c, store, app = box
    monkeypatch.setattr(fit, "OCCUPIED_WAIT_S", 0.0)
    monkeypatch.setattr(app_module, "held_elsewhere",
                        lambda app_, slot, samples: "something outside untwisted holds 6.0 GiB")
    events = await run_fit(c, app, slot="card0")
    assert not [e for e in events if e.type == "fit.attempt"
                and e.data["outcome"] == "starting"]
    [slot] = [e.data for e in events if e.type == "fit.slot"]
    assert slot["outcome"] == "interrupted" and "holds 6.0 GiB" in slot["detail"]
    assert not [f for f in store.fits(store.get_intent("Coder").id)]


async def test_cards_let_go_of_within_the_wait_hinder_nothing(box, monkeypatch):
    """A trial just stopped often holds its memory a moment longer: waited out, not
    counted against anything."""
    from vllm_untwisted.api import app as app_module
    c, store, app = box
    monkeypatch.setattr(fit, "OCCUPIED_POLL_S", 0.01)
    held = iter(["held", "held"])
    monkeypatch.setattr(app_module, "held_elsewhere",
                        lambda app_, slot, samples: next(held, None))
    events = await run_fit(c, app, slot="card0")
    assert fit.HINDERED not in [o for _, o in attempts(events)]
    kept = next(f for f in store.fits(store.get_intent("Coder").id) if f.config_id)
    assert "hindered" not in kept.doc


def test_memory_held_elsewhere_is_more_than_the_card_usually_holds_and_too_much_to_fit():
    from types import SimpleNamespace

    from vllm_untwisted import devices
    from vllm_untwisted.api.app import held_elsewhere
    from vllm_untwisted.placement import Gpu
    from vllm_untwisted.store import Slot
    gpus = [Gpu(0, 15.9, "RTX", "GPU-a"), Gpu(1, 15.9, "RTX", "GPU-b")]
    manager = SimpleNamespace(gpus=gpus, live=lambda: [], as_vllm_sees=lambda: gpus)
    watch = devices.Watch()
    # A desktop's half GiB, as usual on card 0.
    watch.record([devices.Sample("GPU-a", 0.5, 15.4, 15.9)], {})
    app = SimpleNamespace(state=SimpleNamespace(manager=manager, watch=watch))
    whole = Slot(id="s0", name="card0", gpus=(0,), vram_gib=15.0)

    def held(slot, a_used, b_used=0.2):
        return held_elsewhere(app, slot, [devices.Sample("GPU-a", a_used, 15.9 - a_used, 15.9),
                                          devices.Sample("GPU-b", b_used, 15.9 - b_used, 15.9)])
    assert held(whole, 0.5) is None                        # what it usually holds
    why = held(whole, 6.5)
    assert why is not None and "6.0 GiB of GPU 0" in why
    # Held, but what is free still takes the budget: a quarter of the card.
    assert held(Slot(id="s1", name="quarter", gpus=(0,), vram_gib=3.9), 6.5) is None
    # Any one of like cards: held only when every one is.
    either = Slot(id="s2", name="either", gpus=(0, 1), vram_gib=15.0, any_of=True)
    assert held(either, 6.5) is None
    assert held(either, 6.5, 6.5) is not None
    # One of ours on the card, a little over its budget: not an outsider's -- the slot is
    # in use, which the reservation says.
    quarter = Slot(id="q", name="quarter", gpus=(0,), vram_gib=3.9)
    running = SimpleNamespace(launched=None, slot=quarter,
                              entry=SimpleNamespace(config=SimpleNamespace(option=lambda k: None)))
    manager.live = lambda: [running]
    assert held(whole, 6.5) is None


async def test_a_refusal_learned_on_one_architecture_is_tried_on_another(box, monkeypatch):
    """Kernels are per architecture: what one card refused, another may take."""
    from vllm_untwisted.placement import Gpu
    c, store, app = box
    app.state.manager.gpus = [Gpu(0, 16.0, "RTX 5060 Ti", "", "sm_120"),
                              Gpu(1, 16.0, "RTX 3090", "", "sm_86")]
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "auto")

    def started(events):
        return [e.data["kv_cache_dtype"] for e in events
                if e.type == "fit.attempt" and e.data["outcome"] == "starting"]
    first = await run_fit(c, app, slot="card0")
    assert "auto" in started(first)
    assert "auto" in started(await run_fit(c, app, slot="card1"))
    assert "auto" not in started(await run_fit(c, app, slot="card0"))


async def test_when_the_quant_to_measure_first_cannot_be_downloaded_one_that_is_here_is(
        undownloaded, tmp_path):
    """3.0bpw fits by the estimate and is not on the box; 6.0bpw is, and does not by the
    estimate. The download fails: 6.0bpw is measured -- the estimate may be wrong -- rather
    than nothing."""
    import shutil
    c, store, app, asked, hub = undownloaded
    for gone in ("3.0bpw", "4.0bpw"):
        shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / f"c-{gone}")
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    hub["fail"] = "No space left on device"
    store.add_slot("small", [1], 6.9)
    by_bits(store, context=16_000, prefer=("quality", "kv_precision"), min_bits=3.0)
    events = await run_fit(c, app, slot="small")
    seen = list(dict.fromkeys(s for s in tried(events) if s[2] != fit.DOWNLOADING))
    assert [(q, o) for q, _, o in seen][:2] == [("EXL3@3.0bpw", fit.HINDERED),
                                                ("EXL3@6.0bpw", fit.FITS)]
    assert any("6.0bpw is downloaded: measuring it instead" in e.data["detail"]
               for e in events if e.type == "fit.attempt")
    intent = store.get_intent("Coder")
    kept = next(f for f in store.fits(intent.id) if f.config_id)
    assert any("No space left on device" in h for h in kept.doc["hindered"])


async def test_when_nothing_allowed_can_be_downloaded_the_slot_is_not_a_finding(
        undownloaded, tmp_path):
    import shutil
    c, store, app, asked, hub = undownloaded
    shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / "c-4.0bpw")
    hub["fail"] = "No space left on device"
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="card0")
    [slot] = [e.data for e in events if e.type == "fit.slot"]
    assert slot["outcome"] == "interrupted" and "No space left" in slot["detail"]
    assert not store.fits(store.get_intent("Coder").id)


def test_a_percentage_is_shown_to_the_places_that_tell_it_from_its_bound():
    # Qwen4 on half: 40.21% slower, 40% allowed -- "40%, 40% allowed" read as no reason.
    assert fit.pct(0.4021, 0.40) == "40.2%"
    assert fit.pct(0.4002, 0.40) == "40.02%"
    assert fit.pct(0.5639, 0.40) == "56%"
    assert fit.pct(0.40, 0.40) == "40%"


@pytest.fixture
def outgrowing(undownloaded, monkeypatch):
    """A MoE where 4.0bpw is resident on a card and 6.0bpw is not: its experts need the
    host -- and it is not downloaded, so 4.0bpw is measured first. Quality first, then
    context, speed last -- Qwen4 on dual (2026-12-11)."""
    from vllm_untwisted import fit as fit_module
    c, store, app, asked, hub = undownloaded
    sizes = {"3.0bpw": (7.0, 5.0), "4.0bpw": (9.0, 7.0), "6.0bpw": (19.0, 16.0)}

    async def moe(store_, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        weights, experts = sizes[revision]
        f = facts(weights=weights, experts=experts, layers=4, max_pos=262144)
        f["config"]["num_experts_per_tok"] = 8
        f["config"]["num_experts"] = 256
        return f
    monkeypatch.setattr(F, "gather", moe)
    monkeypatch.setattr(fit_module, "DECODE_TOKENS", 64)
    monkeypatch.setenv("FAKE_EXPERTS_GIB", "16")
    monkeypatch.setenv("FAKE_EXPERTS_VRAM_GIB", "11")
    monkeypatch.setenv("FAKE_T0_MS", "10")
    monkeypatch.setenv("FAKE_LINK_GBPS", "20")
    store.observe("link:gpu0", {"uva_gbps": 20.0})
    hub = Path(os.environ["HF_HUB_CACHE"])
    store.observe(f"disk:dev{os.stat(hub).st_dev}", {"gbps": 2.0, "direct": True})
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=32_000, offload_gib=16.0, offload=("experts",), max_slowdown=0.5,
        prefer=("quality", "context", "performance"),
        select={"by": "bits", "family": "exl3", "min_bits": 3.0}))
    return c, store, app


async def test_a_better_quant_that_starts_only_offloading_is_measured_offloading(outgrowing):
    c, store, app = outgrowing
    """Measured resident, 4.0bpw predicts nothing of 6.0bpw but "no room". Quality comes
    first: 6.0bpw is measured offloading, and kept."""
    events = await run_fit(c, app, slot="card0")
    done = {e.data["n"]: e.data for e in events if e.type == "fit.attempt"
            and e.data["outcome"] not in ("starting", fit.DOWNLOADING)}
    assert (done[1]["quant"], done[1]["offload_gib"]) == ("EXL3@4.0bpw", 0.0)
    assert "6.0bpw would be better, and starts only offloading" in done[1]["detail"]
    assert done[2]["quant"] == "EXL3@6.0bpw" and done[2]["offload_gib"] > 0
    assert done[2]["outcome"] == fit.FITS and done[2]["slowdown"] is not None
    assert store.get("Coder @ card0").config.option("revision") == "6.0bpw"


async def test_with_speed_before_quality_a_quant_that_must_offload_is_not_measured(outgrowing):
    c, store, app = outgrowing
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, prefer=("performance", "quality", "context")))
    events = await run_fit(c, app, slot="card0")
    assert not [e for e in events if e.type == "fit.attempt" and e.data["quant"] == "EXL3@6.0bpw"
                and e.data["outcome"] not in ("starting", fit.DOWNLOADING)]
    assert store.get("Coder @ card0").config.option("revision") == "4.0bpw"


# -- a hair over the slowdown allowed ------------------------------------------------------

def done(events):
    return {e.data["n"]: e.data for e in events if e.type == "fit.attempt"
            and e.data["outcome"] not in ("starting", fit.DOWNLOADING)}


async def test_a_refit_a_hair_over_keeps_what_the_last_fit_kept(trading):
    """fp8 decodes ~17.7% slower: kept at 20% allowed. At 17%, a first fit would move on
    -- a refit lets it pass, rather than change its mind on a decode's noise, and the fit
    it keeps is not stale for it."""
    c, store, app = trading
    slowdown_allowed(store, 0.20)
    await run_fit(c, app, slot="card0")
    slowdown_allowed(store, 0.17)
    second = done(await run_fit(c, app, slot="card0"))
    assert second[2]["kv_cache_dtype"] == "fp8" and second[2]["outcome"] == fit.FITS
    assert "let pass: it is what the last fit kept" in second[2]["detail"]
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") == "fp8"
    intent = store.get_intent("Coder")
    [kept] = [f for f in store.fits(intent.id) if f.config_id]
    card0 = next(s for s in app.state.manager.slots() if s.id == kept.slot_id)
    assert fit.assess(kept, intent, card0).stale == []


async def test_a_first_fit_a_hair_over_with_nothing_to_download_moves_on(trading):
    c, store, app = trading
    slowdown_allowed(store, 0.17)
    first = done(await run_fit(c, app, slot="card0"))
    assert first[2]["kv_cache_dtype"] == "fp8" and first[2]["outcome"] == fit.SLOW
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") != "fp8"


async def test_a_start_a_hair_over_is_let_pass_rather_than_download_the_next(outgrowing, tmp_path):
    """6.0bpw is here and decodes ~9.9% slower, 9% allowed; 4.0bpw would do, and is not
    here: 6.0bpw is kept, nothing downloaded."""
    import shutil
    c, store, app = outgrowing
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    for gone in ("3.0bpw", "4.0bpw"):
        shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / f"c-{gone}")
    slowdown_allowed(store, 0.09)
    first = done(await run_fit(c, app, slot="card0"))
    assert first[1]["quant"] == "EXL3@6.0bpw" and first[1]["outcome"] == fit.FITS
    assert "let pass: EXL3@4.0bpw would have to be downloaded instead" in first[1]["detail"]
    assert store.get("Coder @ card0").config.option("revision") == "6.0bpw"
    assert not (tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / "c-4.0bpw").exists()


async def test_a_fit_let_pass_moves_no_anchor_and_a_refit_without_the_reason_moves_on(
        outgrowing, tmp_path):
    """Let pass because 4.0bpw would have to be downloaded: what is kept anchors nothing.
    With 4.0bpw here, the refit judges 6.0bpw by the bound itself -- it does not keep
    6.0bpw as what the last fit kept, and the ladder does not creep by leniency."""
    import shutil
    c, store, app = outgrowing
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    for gone in ("3.0bpw", "4.0bpw"):
        shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / f"c-{gone}")
    slowdown_allowed(store, 0.09)
    await run_fit(c, app, slot="card0")
    intent = store.get_intent("Coder")
    [first] = store.fits(intent.id)
    assert first.doc["kept"]["lenient"] and first.doc["anchor"] is None
    downloaded(tmp_path / "hub", "org/m-exl3", "4.0bpw")
    again = done(await run_fit(c, app, slot="card0"))
    assert not any("what the last fit kept" in a["detail"] for a in again.values())
    assert store.get("Coder @ card0").config.option("revision") == "4.0bpw"
    [second] = store.fits(intent.id)
    assert second.doc["anchor"] == {"quant": "EXL3@4.0bpw",
                                   "kv_cache_dtype": second.doc["kept"]["kv_cache_dtype"]}


def test_an_anchor_is_what_was_kept_within_the_bounds():
    kept = {"quant": {"quant": "EXL3", "revision": "4.0bpw"}, "kv_cache_dtype": "fp8"}
    assert fit.anchor_of({"kept": kept}) == {"quant": "EXL3@4.0bpw", "kv_cache_dtype": "fp8"}
    assert fit.anchor_of({"kept": {**kept, "lenient": "x"}}) is None
    assert fit.anchor_of({"kept": {**kept, "lenient": "x"}, "anchor": {"quant": "q"}}) == \
        {"quant": "q"}
    assert fit.anchor_of(None) is None


def test_a_slowdown_is_predicted_from_where_the_experts_would_be_placed():
    from vllm_untwisted.render import Candidate, Estimate
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted.store import Slot
    slot = Slot(id="s", name="card0", gpus=(0,), vram_gib=15.5)
    prior = fit.Prior(10.0, 1.0, D.Link(20.0, 2.0), "a start on card0")
    G = 2**30

    def cand(experts_room_gib, offloaded=16):
        # 15.5 GiB budget, 1 GiB overhead, 2 GiB KV, 3 GiB dense: 9.5 GiB for experts,
        # less what `experts_room_gib` takes away.
        e = Estimate(weights=(3 + 16) * G, kv=(2 + 9.5 - experts_room_gib) * G, overhead=1 * G,
                     offloaded=offloaded * G, budget=15.5 * G)
        return Candidate(slot, EngineConfig(name="c", options={"model": "m"}), e)
    moe = (8, 256)
    assert fit.predicted_slowdown(cand(9.5, offloaded=0), 16 * G, moe, prior) == 0.0
    assert fit.predicted_slowdown(cand(9.5), 16 * G, moe, None) is None
    more, less = (fit.predicted_slowdown(cand(r), 16 * G, moe, prior) for r in (9.5, 4.0))
    assert 0 < more < less < 1


async def test_with_a_decode_measured_before_the_likeliest_kept_is_measured_first(
        outgrowing, tmp_path):
    """6.0bpw is the best downloaded and fits by the estimate, but a decode measured on
    the slot before says it would be far over the slowdown allowed: 4.0bpw, predicted
    resident, is measured first -- not 6.0bpw only to step down from it."""
    c, store, app = outgrowing
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    slowdown_allowed(store, 0.05)
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    store.put_fit(intent.id, card0.id, None, fit.TIER, {
        "slot": {"name": "card0", "gpus": [0]},
        "attempts": [{"quant": "EXL3@6.0bpw", "resident_ms": 10.0,
                      "experts": {"experts_vram_gib": "5", "experts_host_gib": "11",
                                  "experts_disk_gib": "0"},
                      "decode": {"hit_pct": 70.0, "warm_ms": 14.0}}]})
    events = await run_fit(c, app, slot="card0")
    said = [e.data["detail"] for e in events if e.type == "fit.planning"]
    assert any("measuring EXL3@4.0bpw first" in s and "from EXL3@6.0bpw on card0" in s
               for s in said), said
    assert done(events)[1]["quant"] == "EXL3@4.0bpw"


async def test_a_decode_too_much_misses_to_tell_its_resident_time_lends_none(
        outgrowing, tmp_path):
    """The same start, but most of its token misses: the resident time left from it is no
    one's to predict from -- the 0.72 ms of a Gemma start on 8 GiB was the least of its like
    slots', and would have been taken for all of them (2026-12-13)."""
    c, store, app = outgrowing
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    slowdown_allowed(store, 0.05)
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    store.put_fit(intent.id, card0.id, None, fit.TIER, {
        "slot": {"name": "card0", "gpus": [0]},
        "attempts": [{"quant": "EXL3@6.0bpw", "resident_ms": 10.0, "slowdown": 0.9,
                      "experts": {"experts_vram_gib": "5", "experts_host_gib": "11",
                                  "experts_disk_gib": "0"},
                      "decode": {"hit_pct": 70.0, "warm_ms": 14.0}}]})
    events = await run_fit(c, app, slot="card0")
    said = [e.data["detail"] for e in events if e.type == "fit.planning"]
    assert not any("from EXL3@6.0bpw on card0" in s for s in said), said


def test_a_step_down_skips_what_is_predicted_too_slow():
    """Short of KV at 4.17bpw: 3.65bpw frees enough, but is predicted far over the slowdown
    allowed; 2.65bpw is predicted within it -- the step is to 2.65bpw (Qwen4 on half)."""
    from vllm_untwisted import choose as C
    opts = {k: fit.QuantOption(C.Variant(k, q, weights_gib=w), [], {})
            for k, q, w in (("4.17", 4.17, 0.0), ("3.65", 3.65, -1.0), ("2.65", 2.65, -2.5))}
    short = [fit.Attempt(1, "fp8", 0.0, outcome=fit.SHORT, could_hold=249_216, quant="4.17")]
    req = Requirements(quant="q", context=262_144)
    assert fit.smaller_quant(opts, "4.17", short, req, None).variant.key == "3.65"
    assert fit.smaller_quant(opts, "4.17", short, req, None,
                             lambda o: o.variant.key == "2.65").variant.key == "2.65"
    # Nothing predicted within: the first small enough, as before.
    assert fit.smaller_quant(opts, "4.17", short, req, None,
                             lambda o: False).variant.key == "3.65"


def test_what_a_start_held_besides_its_weights_kv_and_experts_is_learned_and_used():
    """Qwen4 on half held ~2.9 GiB a rank the render's overhead does not count: learned
    from one start, it places the next quant's experts where the expert cache did."""
    from vllm_untwisted.render import Candidate, Estimate
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted.store import Slot
    G = 2**30
    f = facts(weights=12.0, experts=9.0, layers=4, max_pos=262144)
    dense = (F.weight_bytes(f, vision=False, embedding=not F.exl3(f)) - 9.0 * G) / G
    kv = F.kv_bytes(f, 32_000, "fp8") / G
    assert fit.unplaced(7.75, 1, f, 32_000, "fp8", 1.0, 0.5) == pytest.approx(
        7.75 - dense - kv - 0.5)
    slot = Slot(id="s", name="half", gpus=(0,), vram_gib=7.75)
    e = Estimate(weights=(dense + 9.0) * G, kv=kv * G, overhead=1.0 * G, offloaded=16 * G,
                 budget=7.75 * G)
    c = Candidate(slot, EngineConfig(name="c", options={"model": "m"}), e)
    link = D.Link(20.0, 2.0)
    told = fit.Prior(10.0, 1.0, link, "x", unplaced_gib=3.0)
    guessed = fit.Prior(10.0, 1.0, link, "x")
    # Less of the card for experts than the render's overhead alone leaves: slower.
    assert fit.predicted_slowdown(c, 9.0 * G, (8, 256), told) > \
        fit.predicted_slowdown(c, 9.0 * G, (8, 256), guessed)


async def test_deleting_an_intent_takes_the_configuration_it_was_linked_to_unless_shared(box):
    """Pasted on the Models page for one intent, a configuration nothing shows or runs
    once that intent is gone -- it went on naming its weights on the Storage page."""
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    pasted = store.add(EngineConfig(name="test", options={"model": "org/m-exl3"}),
                       origin="imported")
    store.add_intent("Test", "test", pasted)
    assert (await c.delete("/api/intents/Test")).status_code == 204
    assert store.get(pasted) is None
    # Linked to two: the one left keeps it.
    shared = store.add(EngineConfig(name="shared", options={"model": "org/m-exl3"}))
    store.add_intent("One", "one", shared)
    store.add_intent("Two", "two", shared)
    assert (await c.delete("/api/intents/One")).status_code == 204
    assert store.get(shared) is not None
    # What another intent's fit found, linked to by hand: that intent still runs it.
    await run_fit(c, app, slot="card0")
    found = store.get("Coder @ card0").id
    store.add_intent("Borrower", "borrower", found)
    assert (await c.delete("/api/intents/Borrower")).status_code == 204
    assert store.get(found) is not None


async def test_a_refit_measures_first_what_the_last_fit_rests_on(choosing):
    """Laguna on dual: measured 3.00bpw first, kept 3.5bpw; refitted, it measured 3.00bpw
    first again -- pruned as unused, so fetched again. What the last fit rests on is
    measured first instead: here 4.0bpw, where 6.0bpw would otherwise be."""
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    store.put_fit(intent.id, card0.id, None, fit.TIER, {"evidence": "EXL3@4.0bpw"})
    events = await run_fit(c, app, slot="card0")
    said = [e.data["detail"] for e in events if e.type == "fit.planning"]
    assert any("measuring EXL3@4.0bpw first: what the last fit of card0 rests on" in s
               for s in said), said
    first = next(e.data for e in events if e.type == "fit.attempt")
    assert first["quant"] == "EXL3@4.0bpw"
    # And what it rests on now is recorded.
    [kept] = store.fits(intent.id)
    assert kept.doc["evidence"] == f"EXL3@{store.get(kept.config_id).config.option('revision')}"


def test_what_a_fit_rests_on_is_its_kept_quant_or_its_last_measured():
    assert fit.evidence_in({"kept": {"quant": {"quant": "EXL3", "revision": "3.5bpw"}}}) == \
        "EXL3@3.5bpw"
    nothing = {"kept": None, "attempts": [
        {"n": 1, "quant": "EXL3@3.0bpw", "run_id": "a", "outcome": "short"},
        {"n": 2, "quant": "EXL3@2.0bpw", "run_id": "b", "outcome": "short"},
        {"n": 3, "quant": "EXL3@1.5bpw", "run_id": None, "outcome": "hindered"}]}
    assert fit.evidence_in(nothing) == "EXL3@2.0bpw"
    assert fit.evidence_in({"evidence": "x"}) == "x" and fit.evidence_in(None) is None


async def test_what_nothing_fits_on_is_kept_as_used_on_the_storage_page(box):
    """Half: nothing fits at 2.0bpw, which no configuration names -- pruned as unused, the
    refit would fetch it to find that again."""
    c, store, app = box
    intent = store.get_intent("Coder")
    card1 = next(s for s in app.state.manager.slots() if s.name == "card1")
    store.put_fit(intent.id, card1.id, None, fit.TIER, {"evidence": "EXL3@3.0bpw"})
    repo = (await c.get("/api/storage")).json()["repos"][0]
    by = {r["names"][0]: r for r in repo["revisions"]}
    assert by["3.0bpw"]["used_by"] == ["coder @ card1 (nothing fits: measured on it)"]


async def test_slots_smaller_than_an_intent_asks_are_not_fitted_and_their_fits_set_aside(box):
    """Laguna on half: nothing fits, and nothing of interest would. With a minimum slot it
    is not fitted there, the fit made there goes, and its evidence is no longer kept."""
    c, store, app = box
    store.add_slot("small", [1], 6.0)
    intent = store.get_intent("Coder")
    small = next(s for s in app.state.manager.slots() if s.name == "small")
    store.put_fit(intent.id, small.id, None, fit.TIER, {"evidence": "EXL3@3.0bpw"})
    listed = lambda d: {r["names"][0]: r["used_by"] for r in d["repos"][0]["revisions"]}  # noqa: E731
    assert listed((await c.get("/api/storage")).json())["3.0bpw"]
    store.update_intent("Coder", requirements=dataclasses.replace(
        intent.requirements, min_slot_gib=10.0))
    # Set aside at once: not wanted, nothing kept for it.
    assert listed((await c.get("/api/storage")).json())["3.0bpw"] == []
    needed = (await c.get("/api/fits/needed")).json()
    assert all("small" not in n["slots"] for n in needed)
    events = await run_fit(c, app)
    [skipped] = [e.data for e in events if e.type == "fit.slot" and e.data["slot"] == "small"]
    assert skipped["outcome"] == "skipped" and "small offers 6.0 GiB" in skipped["detail"]
    assert not [e for e in events if e.type == "fit.attempt" and e.data.get("slot") == "small"]
    assert store.get_fit(intent.id, small.id) is None
    assert {f.slot_id for f in store.fits(intent.id)} == {
        s.id for s in app.state.manager.slots() if s.name in ("card0", "card1")}


def test_a_minimum_slot_is_kept_with_the_requirements_and_judged():
    from vllm_untwisted.store import Slot
    r = Requirements(quant="q", context=1000, min_slot_gib=12.0)
    assert Requirements.from_doc(r.to_doc()).min_slot_gib == 12.0
    assert "min_slot_gib" not in r.sizing()                  # where, not what is measured
    half = Slot(id="h", name="half", gpus=(0, 1), vram_gib=7.75, any_of=True)
    dual = Slot(id="d", name="dual", gpus=(0, 1), vram_gib=7.75)
    assert "half offers 7.8 GiB" in fit.too_small(r, half)
    assert fit.too_small(r, dual) is None                     # 15.5 across two cards
    assert fit.too_small(Requirements(quant="q", context=1000), half) is None
    # Nominal: the card as sold, or the slot's budget as it was, still takes it.
    single = Slot(id="s", name="single", gpus=(0,), vram_gib=15.5)
    assert fit.too_small(dataclasses.replace(r, min_slot_gib=16.0), single) is None
    assert fit.too_small(dataclasses.replace(r, min_slot_gib=7.75),
                         dataclasses.replace(half, vram_gib=7.4)) is None
    assert fit.too_small(dataclasses.replace(r, min_slot_gib=16.0), half) is not None


async def test_a_minimum_slot_is_taken_over_the_api_and_a_negative_one_refused(box):
    c, store, app = box
    got = (await c.get("/api/intents/Coder")).json()["requirements"]
    req = {k: got[k] for k in ("quant", "revision", "at_least", "features")}
    r = await c.patch("/api/intents/Coder", json={"requirements": {**req, "min_slot_gib": 12}})
    assert r.status_code == 200 and r.json()["requirements"]["min_slot_gib"] == 12
    r = await c.patch("/api/intents/Coder", json={"requirements": {**req, "min_slot_gib": -1}})
    assert r.status_code == 422


def test_a_refit_leaves_its_last_choice_only_for_a_prediction_clear_of_the_bound():
    """Laguna on dual: 4.0bpw predicted 49.99% slower, 50% allowed, fetched -- leaving the
    3.5bpw the last fit chose. Within two points of the bound, a prediction does not move
    a refit off its anchor; clear of it, it does; and if the anchor fails, anything goes."""
    from vllm_untwisted import choose as C
    anchor = {"quant": "q@3.5", "kv_cache_dtype": "fp8"}
    mine = C.Point("fp8", 262144, True, None, quant="q@3.5", slowdown=0.45, measured=True)
    edge = C.Point("fp8", 262144, True, None, quant="q@4.0", slowdown=0.4999)
    clear = C.Point("fp8", 262144, True, None, quant="q@4.0b", slowdown=0.40)
    out = {p.quant: p for p in fit.steady([mine, edge, clear], anchor, 0.50)}
    assert not out["q@4.0"].feasible and "within 2 points of the 50% allowed" in out["q@4.0"].why
    assert out["q@4.0b"].feasible and out["q@3.5"].feasible
    failed = dataclasses.replace(mine, feasible=False)
    assert fit.steady([failed, edge], anchor, 0.50)[1].feasible
    assert fit.steady([edge], None, 0.50) == [edge]                     # a first fit


async def test_a_refit_that_confirms_a_prediction_completes(trading, kv_free):
    """Once a confirming start measured its KV, the anchor's name was reused for it -- a
    refit confirming anything crashed choosing the next point."""
    c, store, app = trading
    slowdown_allowed(store, 0.15)
    await run_fit(c, app, slot="card0")
    again = done(await run_fit(c, app, slot="card0"))
    assert any(a.get("choice") for a in again.values())
    assert store.get("Coder @ card0") is not None


async def test_a_refit_does_not_start_again_what_the_last_fit_measured_too_slow(trading, monkeypatch, kv_free):
    """Qwen3.8-Flash-Next on single: 2.18bpw predicted ~40% slower, fetched, measured 56%,
    every refit. What the last fit measured wanting, on this slot, software and sizing,
    is not started again -- and with the software changed, it is."""
    from vllm_untwisted import fingerprint
    c, store, app = trading
    slowdown_allowed(store, 0.15)
    version = {"pkg.vllm": "0.35"}

    async def probe(*a, **k):
        return dict(version)
    monkeypatch.setattr(fingerprint, "software", probe)
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    store.put_fit(intent.id, card0.id, None, fit.TIER, {
        "requirements": intent.requirements.to_doc(), "software": {"pkg.vllm": "0.35"},
        "slot": {"name": "card0", "gpus": [0], "vram_gib": card0.vram_gib},
        "attempts": [{"n": 2, "run_id": "r", "quant": None, "kv_cache_dtype": "turboquant_4bit_nc",
                      "context": intent.requirements.context, "outcome": fit.SLOW,
                      "slowdown": 0.30}]})
    events = await run_fit(c, app, slot="card0")
    started = {e.data["kv_cache_dtype"] for e in events if e.type == "fit.attempt"
               and e.data["outcome"] == "starting"}
    assert "turboquant_4bit_nc" not in started
    points = [e.data["points"] for e in events if e.type == "fit.points"][-1]
    assert any("measured ~70% of base by the last fit" in (p["why"] or "") for p in points)
    # Another vLLM: what was measured on the last says nothing of this one.
    store.put_fit(intent.id, card0.id, None, fit.TIER, {
        "requirements": intent.requirements.to_doc(), "software": {"pkg.vllm": "0.34"},
        "slot": {"name": "card0", "gpus": [0], "vram_gib": card0.vram_gib},
        "attempts": [{"n": 2, "run_id": "r", "quant": None, "kv_cache_dtype": "turboquant_4bit_nc",
                      "context": intent.requirements.context, "outcome": fit.SLOW,
                      "slowdown": 0.30}]})
    events = await run_fit(c, app, slot="card0")
    assert "turboquant_4bit_nc" in {e.data["kv_cache_dtype"] for e in events
                                    if e.type == "fit.attempt" and e.data["outcome"] == "starting"}


async def test_a_refit_measures_again_what_the_last_fit_held_within_the_bounds(trading, monkeypatch):
    """Gemma 4 26B on 8 GiB: 3.10bpw with nvfp4 predicted ~29.8% slower against 30%, tried,
    measured 27%, kept -- and with nvfp4's backend cost learned from that start, predicted
    over and never tried again (the user, 2026-12-14). What held within the bounds on this
    slot, software and sizing is measured again, not predicted away."""
    from vllm_untwisted import fingerprint
    c, store, app = trading
    # Under nvfp4's prediction here (~14% at its 0.5625 bytes), so only a last fit's
    # measurement can bring it back.
    slowdown_allowed(store, 0.13)

    async def probe(*a, **k):
        return {"pkg.vllm": "0.35"}
    monkeypatch.setattr(fingerprint, "software", probe)
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    def last_fit(slowdown):
        store.put_fit(intent.id, card0.id, None, fit.TIER, {
            "requirements": intent.requirements.to_doc(), "software": {"pkg.vllm": "0.35"},
            "slot": {"name": "card0", "gpus": [0], "vram_gib": card0.vram_gib},
            "attempts": [{"n": 2, "run_id": "r", "quant": None, "kv_cache_dtype": "nvfp4",
                          "context": intent.requirements.context, "outcome": fit.FITS,
                          "slowdown": slowdown, "tokens": 250_000}]})

    def started(events):
        return {e.data["kv_cache_dtype"] for e in events if e.type == "fit.attempt"
                and e.data["outcome"] == "starting"}
    last_fit(0.12)
    assert "nvfp4" in started(await run_fit(c, app, slot="card0"))     # predicted ~14%
    # Held, but over the bounds as they stand: nothing to restore.
    last_fit(0.2)
    assert "nvfp4" not in started(await run_fit(c, app, slot="card0"))


async def test_a_kv_type_refused_while_confirming_is_out_for_every_point(trading, monkeypatch, kv_free):
    """gemma-4-26B: turboquant predicted best, refused at 99K -- "kv_cache_dtype not
    supported" -- then tried again at 79K, refused again, the confirms spent and nothing
    kept. A refusal rules the type out, does not spend a confirm, and is learned."""
    c, store, app = trading
    slowdown_allowed(store, 0.15)
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=32_000, prefer=("context", "kv_precision")))   # gemma: steps of context
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "turboquant_4bit_nc")
    events = await run_fit(c, app, slot="card0")
    tq = [e.data for e in events if e.type == "fit.attempt" and e.data["outcome"] != "starting"
          and e.data["kv_cache_dtype"] == "turboquant_4bit_nc"]
    assert len(tq) == 1 and "no attention backend here takes this KV type" in tq[0]["detail"]
    [kept] = [f for f in store.fits(store.get_intent("Coder").id) if f.config_id]
    tq = [p for p in kept.doc["points"] if p["kv_cache_dtype"] == "turboquant_4bit_nc"]
    assert len(tq) > 1 and not any(p["feasible"] for p in tq)
    # Whatever is kept, it is not the refused type (what is, is the search's: nvfp4 measured
    # over the slowdown allowed at the contexts its confirms spent, so 16-bit at the floor).
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") != "turboquant_4bit_nc"
    model = store.get_intent("Coder").model_id
    assert "turboquant_4bit_nc" in (store.observation(f"refused:{model}") or {}).get("kv", {})


async def test_a_trim_says_what_it_is_for_while_it_runs(offloading):
    """The same configuration again, started: without a word it looks redundant, and a
    person might cancel it."""
    c, store, app = offloading
    events = await run_fit(c, app, slot="card0")
    [running] = [e.data for e in events if e.type == "fit.attempt" and e.data.get("trim")
                 and e.data["outcome"] == "starting"]
    assert running["detail"].startswith("trimming: the start kept 7.00 GiB of the 12 GiB host "
                                        "allowance pinned and idle; the same again with 5 GiB")


async def test_on_a_fresh_cache_the_first_quant_is_the_likeliest_by_an_assumed_decode(
        outgrowing, tmp_path):
    """gemma-4-26B on a fresh cache: nothing downloaded, nothing of it decoded -- it fetched
    and measured the largest that fits, 6.10bpw, ~110% slower, and walked down. With a
    resident time assumed and the box's link, the first is the best predicted within the
    slowdown allowed."""
    import shutil
    c, store, app = outgrowing
    for gone in ("3.0bpw", "4.0bpw"):
        shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / f"c-{gone}")
    slowdown_allowed(store, 0.03)
    events = await run_fit(c, app, slot="card0")
    said = [e.data["detail"] for e in events if e.type == "fit.planning"]
    assert any("an assumed resident time" in s for s in said), said
    first = next(e.data for e in events if e.type == "fit.attempt")
    assert first["quant"] != "EXL3@6.0bpw"
    # Nor fetched after it to be measured offloading: predicted over the bound already.
    assert not [e for e in events if e.type == "fit.attempt" and e.data["quant"] == "EXL3@6.0bpw"]


async def test_a_hand_made_configuration_is_edited_as_its_file_but_not_a_fit_s(box):
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    cid = store.add(EngineConfig(name="test", options={"model": "org/m-exl3", "max_model_len": 8192},
                                 env={"VLLM_X": "1"}), origin="imported")
    got = (await c.get(f"/api/configs/{cid}/yaml")).json()
    assert "max_model_len: 8192" in got["content"] and "VLLM_X=1" in got["content"]
    assert got["fitted"] is False
    r = await c.put(f"/api/configs/{cid}/yaml",
                    json={"content": got["content"].replace("8192", "16384")})
    assert r.status_code == 200
    kept = store.get(cid).config
    assert kept.option("max_model_len") == 16384 and kept.env == {"VLLM_X": "1"}
    assert (await c.put(f"/api/configs/{cid}/yaml", json={"content": "- not a map"})).status_code == 422
    assert (await c.put(f"/api/configs/{cid}/yaml", json={"content": "max_model_len: 1\n"})).status_code == 422
    # What a fit found: its measurement is of it as it is.
    await run_fit(c, app, slot="card0")
    fitted = store.get("Coder @ card0").id
    r = await c.put(f"/api/configs/{fitted}/yaml", json={"content": "model: org/m-exl3\n"})
    assert r.status_code == 409 and "Refit" in r.json()["detail"]


async def test_a_snapshot_a_stopped_download_left_is_downloaded_again_before_a_start(
        undownloaded, tmp_path):
    """Qwen3.8-27B 2.20bpw: 36 MiB in its snapshot, 313 MiB of blobs never finished -- and a
    fit started an engine on it, which failed loading its weights. With no index to go by
    and a download of the repo stopped part way, it is fetched again first."""
    c, store, app, asked, hub = undownloaded
    blobs = tmp_path / "hub" / "models--org--m-exl3" / "blobs"
    blobs.mkdir(exist_ok=True)
    (blobs / "a1b2.incomplete").write_bytes(b"x" * 100)
    await run_fit(c, app, slot="card0")
    assert "snapshot" in asked                            # 4.0bpw, fetched before its start


async def test_a_snapshot_short_of_what_its_facts_say_is_downloaded_again(undownloaded):
    c, store, app, asked, hub = undownloaded
    from test_render import facts as made
    store.put_model_facts("org/m-exl3", "4.0bpw",
                          {**made(weights=6.0), "source": "hub", "complete": True}, None)
    await run_fit(c, app, slot="card0")
    assert "snapshot" in asked                            # 0 bytes here of 6 GiB


async def test_a_quant_whose_weights_will_not_load_is_left_and_learned(choosing, monkeypatch):
    """Qwen3.8-27B SCP_2.20bpw: the plugin cannot load SCP quants at all, and vLLM said so on
    one line listing every parameter of the model. The quant, not its KV type, is out:
    another measured instead, and in the next fit it is not started."""
    from vllm_untwisted import fingerprint
    c, store, app = choosing

    async def probe(*a, **k):
        return {"pkg.vllm": "0.35"}
    monkeypatch.setattr(fingerprint, "software", probe)
    monkeypatch.setenv("FAKE_UNLOADABLE", "6.0bpw")
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    first = await run_fit(c, app, slot="card0")
    six = [e.data for e in first if e.type == "fit.attempt" and e.data["quant"] == "EXL3@6.0bpw"
           and e.data["outcome"] not in ("starting", fit.DOWNLOADING)]
    assert six and all(len(a["detail"]) < 1000 for a in six)
    assert any("its weights did not load" in a["detail"] for a in six)
    assert len({a["n"] for a in six if a["n"] > 0}) == 1          # not every KV type of it
    assert store.get("Coder @ card0").config.option("revision") != "6.0bpw"
    model = store.get_intent("Coder").model_id
    assert "quant:EXL3@6.0bpw" in (store.observation(f"refused:{model}") or {}).get("kv", {})
    again = await run_fit(c, app, slot="card1")
    started = [e.data for e in again if e.type == "fit.attempt" and e.data["outcome"] == "starting"
               and e.data["quant"] == "EXL3@6.0bpw"]
    assert not started
    assert any("would not load before" in e.data["detail"] for e in again
               if e.type == "fit.attempt" and e.data["quant"] == "EXL3@6.0bpw")


def test_the_band_held_steady_is_the_intent_s_own():
    r = Requirements(quant="q", context=1000, steady_slowdown=0.05)
    assert Requirements.from_doc(r.to_doc()).steady_slowdown == 0.05
    doc = r.to_doc()
    del doc["steady_slowdown"]                                # an intent from before
    assert Requirements.from_doc(doc).steady_slowdown == 0.02
    assert Requirements.from_doc({**doc, "steady_slowdown": 0}).steady_slowdown == 0
    assert "steady_slowdown" not in r.sizing()


async def test_with_no_band_a_start_a_hair_over_is_passed_over_whatever_it_costs(
        outgrowing, tmp_path):
    """6.0bpw here, ~9.9% slower against 9%; 4.0bpw would have to be downloaded. With the
    band at 0 the bounds are what they say: 6.0bpw is slow, and 4.0bpw is fetched."""
    import shutil
    c, store, app = outgrowing
    downloaded(tmp_path / "hub", "org/m-exl3", "6.0bpw")
    for gone in ("3.0bpw", "4.0bpw"):
        shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / f"c-{gone}")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, max_slowdown=0.09, steady_slowdown=0.0))
    first = done(await run_fit(c, app, slot="card0"))
    six = [a for a in first.values() if a["quant"] == "EXL3@6.0bpw"]
    assert six and all(a["outcome"] != fit.FITS for a in six)
    assert store.get("Coder @ card0").config.option("revision") == "4.0bpw"


async def test_an_adapter_of_the_head_is_offered_where_vllm_can_serve_it(indexed):
    """vLLM 0.35 serves LoRA on the embedding and the head: offered there, refused before."""
    from vllm_untwisted import probe
    c, store, app = indexed
    app.state.manager.software = {probe.LORA_EMBEDDING: "yes"}
    r = (await c.get("/api/hub-loras", params={"model": "Org/M"})).json()
    head = next(l for l in r["loras"] if l["repo"] == "org/M-Head")
    assert "all" not in head["refused"] and head["embed"] is True


def test_the_scanner_reads_an_adapter_s_largest_rank_and_what_it_carries_whole():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scan_hub", Path(__file__).parent.parent / "hub" / "scan_hub.py")
    scan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scan)
    adapter = {}
    scan.parse_adapter_config({"r": 32, "rank_pattern": {"down_proj": 96},
                               "target_modules": ["q_proj"], "modules_to_save": ["embed_tokens"]},
                              adapter)
    assert (adapter["max_rank"], adapter["embed"], adapter["whole"]) == (96, False, True)


async def test_a_quant_whose_weights_do_not_fit_is_left_at_once(choosing, monkeypatch):
    """gemma-4-12B on 6 GiB: out of memory at every KV type of 4.0bpw, of 3.5, of 3.0 --
    nine starts, each before the weights had loaded. Out of memory there, the quant is
    what does not fit: the next smaller, not the next KV type."""
    c, store, app = choosing
    monkeypatch.setenv("FAKE_WEIGHTS_OOM", "6.0bpw")
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    events = await run_fit(c, app, slot="card0")
    six = {e.data["n"] for e in events if e.type == "fit.attempt"
           and e.data["quant"] == "EXL3@6.0bpw" and e.data["outcome"] not in ("starting",)}
    assert len(six) == 1
    assert any("before its weights had loaded" in e.data["detail"] for e in events
               if e.type == "fit.attempt" and e.data["quant"] == "EXL3@6.0bpw")
    assert store.get("Coder @ card0").config.option("revision") != "6.0bpw"


def test_a_sliding_model_s_shortfall_is_priced_past_the_window_by_its_full_layers():
    """gemma-4-12B on 10 GiB: 5.00bpw held 12,800 of 32,768. Priced as if every layer held
    every token, the 20K short came to more than any smaller quant saves, and the fit
    stopped. Past the window only the full layers grow: 4.0bpw is small enough."""
    from vllm_untwisted import choose as C
    G = fit.GiB
    opts = {k: fit.QuantOption(C.Variant(k, q, weights_gib=w), [], {})
            for k, q, w in (("5.0", 5.0, 0.0), ("4.0", 4.0, -1.5), ("3.0", 3.0, -3.0))}
    short = [fit.Attempt(1, "fp8", 0.0, outcome=fit.SHORT, could_hold=12_800, quant="5.0")]
    req = Requirements(quant="q", context=32_768)
    every_layer = lambda d: 48 * 4096                  # 48 layers' bytes a token  # noqa: E731
    assert fit.smaller_quant(opts, "5.0", short, req, every_layer) is None

    def shortfall(dtype, held, need):                  # 8 full layers, 40 sliding to 5K
        reach = 1023 + 2 * 2048 + 128
        return 8 * 4096 * (need - held) + 40 * 4096 * max(min(need, reach) - min(held, reach), 0)
    nxt = fit.smaller_quant(opts, "5.0", short, req, every_layer, shortfall=shortfall)
    assert nxt is not None and nxt.variant.key == "4.0"


def test_a_kv_type_s_backend_cost_is_measured_against_16_bit_on_any_quant():
    """What the profile accounts for and what is free after warmup come to one total on a
    slot, whatever the weights, but for what the profile misses: Muse-Glimmer on 16 GiB,
    15.96-15.97 GiB at 16-bit on three quants, 15.20-15.21 at fp8 and nvfp4 -- FlashInfer's
    0.76 GiB (2026-12-18)."""
    def start(n, dtype, quant, consumed, free, peak=0.7):
        return fit.Attempt(n, dtype, 0.0, quant=quant, memory={
            "consumed_memory_gib": consumed, "peak_activation_gib": peak,
            "cudagraph_memory_gib": 0.05, "warmup_free_gib": free})
    # And whatever its peak activation: 0.32 GiB at 32K, 0.70 at 128K, the same free after
    # warmup -- counted, it halved the cost (the user, 2026-12-18).
    small = start(4, "auto", "q@3.5", 11.48, 3.75, peak=0.32)
    assert fit.backend_costs([small, start(5, "nvfp4", "q@4.0", 12.95, 1.52)]) == \
        pytest.approx({"auto": 0.0, "nvfp4": 0.76}, abs=0.02)
    auto = start(1, "auto", "q@4.0", 12.95, 2.27)
    fp8 = start(2, "fp8", "q@4.0", 12.95, 1.51)
    nvfp4 = start(3, "nvfp4", "q@SC4.0", 12.79, 1.66)        # another quant, its weights less
    assert fit.backend_costs([auto, fp8, nvfp4]) == pytest.approx(
        {"auto": 0.0, "fp8": 0.76, "nvfp4": 0.76}, abs=0.02)      # a hundredth between quants
    # Two FlashInfer types alone: a difference of nothing, anchored to nothing -- not "free",
    # as a refit that started only those learned (the user, 2026-12-18).
    assert fit.backend_costs([fp8, nvfp4]) == {}
    # Anchored by a cost known: the other's follows.
    assert fit.backend_costs([fp8, nvfp4], {"fp8": 0.76}) == pytest.approx(
        {"fp8": 0.76, "nvfp4": 0.76}, abs=0.02)
    # One type alone says nothing either.
    assert fit.backend_costs([auto]) == {}


def test_a_prediction_takes_a_kv_type_s_backend_cost_out_of_its_room():
    from vllm_untwisted import choose as C
    base = C.Base("fp8", 32768, 1.0, 64000, token_bytes=40_000.0)
    plain = C.point(base, "nvfp4", 32768, max_slowdown=1.0)
    costly = C.point(C.replace(base, backend={"fp8": 0.0, "nvfp4": 0.83}), "nvfp4", 32768,
                     max_slowdown=1.0)
    assert costly.kv_tokens < plain.kv_tokens
    assert C.point(C.replace(base, backend={"fp8": 0.0, "nvfp4": 0.83}), "fp8", 32768,
                   max_slowdown=1.0).kv_tokens == C.point(base, "fp8", 32768,
                                                          max_slowdown=1.0).kv_tokens


async def test_a_backend_cost_measured_in_one_fit_is_kept_for_the_next(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_BACKEND_GIB", "fp8=0.5")
    await run_fit(c, app, slot="card0")              # auto short, fp8 held: both measured
    model = store.get_intent("Coder").model_id
    [scope] = store.observation(f"backend:{model}")["scopes"]
    assert scope["costs"] == {"auto": 0.0, "fp8": 0.5}
    # And which backend each type got, as the starts' logs said.
    assert scope["backends"] == {"auto": "TRITON_ATTN", "fp8": "FLASHINFER"}


def test_a_backend_s_cost_is_every_kv_type_s_that_gets_it():
    """The workspace cost is FlashInfer's, not fp8's: once a type is seen to get FlashInfer,
    what another type measured on it prices it unstarted. On Muse-Glimmer fp8's start priced
    FlashInfer, and nvfp4 -- seen on FlashInfer before -- was started only to learn its cost
    again (the user, 2026-12-20). Seen by its own starts, a type's backend is not assumed."""
    def start(n, dtype, free, backend):
        return fit.Attempt(n, dtype, 0.0, backend=backend, memory={
            "consumed_memory_gib": 12.95, "peak_activation_gib": 0.7,
            "cudagraph_memory_gib": 0.05, "warmup_free_gib": free})
    auto, fp8 = start(1, "auto", 2.27, "TRITON_ATTN"), start(2, "fp8", 1.51, "FLASHINFER")
    assert fit.backend_costs([auto, fp8]) == pytest.approx({"auto": 0.0, "fp8": 0.76})
    priced = fit.backend_costs([auto, fp8], backends={"nvfp4": "FLASHINFER"})
    assert priced == pytest.approx({"auto": 0.0, "fp8": 0.76, "nvfp4": 0.76})
    # Known from before, nothing measured here: the backend's cost carries to the type.
    assert fit.backend_costs([], {"fp8": 0.76}, {"fp8": "FLASHINFER", "nvfp4": "FLASHINFER"}) \
        == pytest.approx({"fp8": 0.76, "nvfp4": 0.76})
    # A type whose backend nothing has said: not priced by another's.
    assert "nvfp4" not in fit.backend_costs([auto, fp8])


def test_types_all_on_flashinfer_are_not_priced_by_their_noise():
    """16-bit is the anchor only on a backend with no workspace: Gemma with a DFlash drafter
    put every type on FlashInfer, 16-bit too, and their gaps -- 0.02 GiB, noise -- were
    learned as its cost (the user, 2026-12-23). Its cost as measured where it could be."""
    def start(n, dtype, free, backend):
        return fit.Attempt(n, dtype, 0.0, backend=backend, memory={
            "consumed_memory_gib": 12.95, "peak_activation_gib": 0.7,
            "cudagraph_memory_gib": 0.05, "warmup_free_gib": free})
    starts = [start(1, "auto", 1.51, "FLASHINFER"), start(2, "fp8", 1.49, "FLASHINFER"),
              start(3, "nvfp4", 1.50, "FLASHINFER")]
    costs = fit.backend_costs(starts)                # one backend, one cost: within noise
    assert set(costs) == {"auto", "fp8", "nvfp4"} and len(set(costs.values())) == 1
    assert costs["auto"] == pytest.approx(0.76, abs=0.02)
    assert fit.backend_costs(starts[:1]) == pytest.approx({"auto": 0.76})
    # A drafter on FlashInfer costs its workspace, its target on Triton or not.
    drafted = [fit.Attempt(n, d, 0.0, backend="TRITON_ATTN", draft_backend="FLASHINFER",
                           memory=starts[n - 1].memory) for n, d in ((1, "auto"), (2, "fp8"))]
    assert fit.backend_costs(drafted) == pytest.approx({"auto": 0.76, "fp8": 0.76}, abs=0.03)
    # A type on a free backend among them anchors as before, whichever it is.
    tri = start(4, "fp8", 2.27, "TRITON_ATTN")
    assert fit.backend_costs([starts[0], tri]) == pytest.approx({"auto": 0.76, "fp8": 0.0})


def test_a_resident_time_left_from_a_miss_heavy_decode_is_not_trusted():
    """Gemma 4 26B at 6.10bpw on 8 GiB, 91% of its experts outside VRAM: 41.8 ms a token,
    nearly all of it reckoned misses -- 0.5 ms left as resident -- and from that every
    smaller quant was predicted over 90% slower, 3.10bpw among them, which held within 35%
    (2026-12-13). The resident time is taken from a start with fewer misses instead, and
    what the misses cost from this one."""
    from vllm_untwisted import choose as C
    from vllm_untwisted import decode_cost as D
    from vllm_untwisted.requirements import Requirements
    experts = {"experts_vram_gib": "1.63", "experts_host_gib": "14.28", "experts_disk_gib": "1.50",
               "experts_pinned_gib": "15.91", "experts_spare_gib": "1.63", "moe_layers": "30",
               "experts_per_layer": "128", "expert_kv_planned_gib": "0.81"}
    def attempt():
        return fit.Attempt(1, "fp8", 16.0, outcome=fit.FITS, tokens=32817, context=32768,
                           experts=dict(experts), kv_gib=3.02,
                           decode={"tokens": 512, "warm_ms": 41.77, "hit_pct": 40.4})
    link, moe = D.Link(23.78, 4.48), (8, 128)
    alone = fit._estimate(attempt(), moe, link)
    assert alone.resident_ms < 1.0 and alone.slowdown > 0.95
    prior = fit.Prior(13.07, 1.0, link, "4.10bpw on 10GiB")
    a = attempt()
    est = fit._estimate(a, moe, link, prior)
    assert (est.token_ms, est.resident_ms) == (41.77, 13.07)
    assert a.resident_from == "4.10bpw on 10GiB" and 0 < a.miss_scale < 1
    # Predicted at its own placement, the base gives back the decode it measured.
    req = Requirements(quant="q", revision="6.10bpw", context=32768, max_slowdown=0.35,
                       offload_gib=16, offload=("experts",))
    base = fit._base(a, est, moe, link, req, quant="6.10")
    again = D.predict(base.experts.estimate, base.experts.shape, base.experts.placement,
                      base.experts.link, base.experts.scale)
    assert again.token_ms == pytest.approx(41.77, rel=1e-3)
    # Half the experts' bytes and a little less dense: within the bound now, as it held.
    half = C.Variant("3.10", None, True, 0.0, weights_gib=-9.6, dense_gib=-0.8,
                     expert_ratio=0.51, cached=True)
    assert C.point(C.rebase(base, half), "nvfp4", 32768, max_slowdown=0.35).feasible
    # With nothing measured before -- a fresh store -- the resident time assumed: a guess
    # near the mark, where what is left of the decode is none (the user, 2026-12-14).
    fresh = attempt()
    assumed = fit._estimate(fresh, moe, link, fit.Prior(18.0, 1.0, link, "assumed", assumed=True))
    assert assumed.resident_ms == 18.0 and fresh.resident_from == "assumed"
    # A start with few enough misses keeps its own.
    light = attempt()
    light.decode = {"tokens": 512, "warm_ms": 200.0, "hit_pct": 40.4}
    assert fit._estimate(light, moe, link, prior).resident_ms > 150


def test_spare_rows_come_out_of_the_allowance_not_the_experts():
    """The expert cache's spare host rows are pinned with the rest: what it hosts is the
    allowance less them (Gemma 4 26B on 8 GiB: 15.91 pinned, 1.63 spare, 14.28 hosted). With
    the allowance larger than what VRAM leaves, nothing is on disk -- as the plugin placed
    it -- not the spare's worth, priced at a tenth of the link."""
    from vllm_untwisted.render import Candidate, Estimate
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted import decode_cost as D
    from vllm_untwisted.store import Slot
    G = 2**30
    slot = Slot("s", "card", (0,), 8.0)
    def cand(allowance):
        e = Estimate(weights=12 * G, kv=1 * G, overhead=1 * G, offloaded=allowance * G,
                     budget=8 * G)
        return Candidate(slot, EngineConfig(name="c", options={"model": "m"}), e, [])
    prior = fit.Prior(13.0, 1.0, D.Link(24.0), "x", unplaced_gib=1.0)
    roomy, tight = (fit.predicted_slowdown(cand(a), 9 * G, (8, 128), prior) for a in (16, 4))
    hosted = fit.predicted_slowdown(cand(16), 9 * G, (8, 128),
                                    fit.Prior(13.0, 1.0, D.Link(24.0, 24.0), "x", unplaced_gib=1.0))
    assert roomy == pytest.approx(hosted)          # nothing on disk: its rate does not matter
    assert tight > roomy                          # an allowance too small leaves some there


async def test_what_fits_learned_is_shown_and_can_be_forgotten(box, monkeypatch):
    """An escape hatch for something learned wrongly: gemma-4-31B's fp8 and nvfp4 learned
    refused where the disk had filled, with no way to unlearn it (the user, 2026-12-14).
    What is believed is listed, each with why and where; forgotten, the next fit tries it."""
    c, store, app = box
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "auto")
    await run_fit(c, app, slot="card0")
    model = store.get_entry(store.get_intent("Coder").model_id).name
    got = (await c.get("/api/learned", params={"model": model})).json()
    [refusal] = got["refused"]
    assert (refusal["what"], refusal["kind"]) == ("auto", "kv") and refusal["why"]
    assert "software" in refusal and refusal["hardware"] is not None
    left = (await c.request("DELETE", "/api/learned",
                            params={"model": model, "key": refusal["key"]})).json()
    assert left["refused"] == []
    monkeypatch.delenv("FAKE_REFUSE_DTYPE")
    second = await run_fit(c, app, slot="card0")
    assert any(e.data["kv_cache_dtype"] == "auto" and e.data["outcome"] == "starting"
               for e in second if e.type == "fit.attempt")
    assert (await c.request("DELETE", "/api/learned",
                            params={"model": model, "key": "nvfp4"})).status_code == 404
    assert (await c.request("DELETE", "/api/learned", params={"model": model})).status_code == 200
    assert (await c.get("/api/learned", params={"model": "no/such"})).status_code == 404


async def test_the_box_s_rates_measured_by_a_fit_are_told(tmp_path, monkeypatch):
    """A fit's first measure of a disk was not seen on the dashboard until a reload (the
    user, 2026-12-14): what is measured anew is told, and what was known already is not."""
    from vllm_untwisted import engine_env
    from vllm_untwisted.store import Store

    async def probe(script, request, launcher, timeout=0):
        return {**({"link": {"uva_gbps": 20.0}} if "gpu" in request else {}),
                **({"disk": {"gbps": 4.5}} if "files" in request else {})}
    monkeypatch.setattr(engine_env, "run", probe)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"x")
    store = Store(tmp_path / "s.db")
    told = []
    link = await fit.box_link(store, 0, snap, ["vllm"], measured=told.append)
    assert told == [["link", "disk"]] and link.disk_gbps == 4.5
    await fit.box_link(store, 0, snap, ["vllm"], measured=told.append)
    assert told == [["link", "disk"]]
    store.close()


async def test_a_slot_out_of_the_intent_s_reach_is_not_stale_for_ever(box, monkeypatch):
    """An intent changed so that it can no longer start in a slot kept that slot's old fit,
    stale for ever: offered for every refit, and part of each (the user, 2026-12-15). The
    slot is recorded as out of reach instead -- what was kept there goes -- and only a
    change of the intent makes it worth fitting again."""
    from vllm_untwisted import render
    c, store, app = box
    await run_fit(c, app, slot="card0")
    intent = store.get_intent("Coder")
    card0 = next(s for s in app.state.manager.slots() if s.name == "card0")
    assert store.get_fit(intent.id, card0.id).config_id is not None
    # Changed so its old fit no longer holds -- stale.
    store.update_intent("Coder", requirements=dataclasses.replace(
        intent.requirements, tools=True))
    assert any("card0" in n["slots"] for n in (await c.get("/api/fits/needed")).json())
    monkeypatch.setattr(render, "out_of_reach", lambda cands, what="": "its weights alone need 40 GiB")
    events = await run_fit(c, app, slot="card0")
    assert [e.data["outcome"] for e in events if e.type == "fit.slot"] == ["unrenderable"]
    now = store.get_fit(intent.id, card0.id)
    assert now.config_id is None and "40 GiB" in now.doc["unrenderable"]
    assert store.get("Coder @ card0") is None                 # what it kept there is gone
    needed = (await c.get("/api/fits/needed")).json()
    assert not any("card0" in n["slots"] for n in needed if n["intent"] == intent.id)
    [shown] = [f for f in (await c.get(f"/api/intents/{intent.id}/fits")).json()
               if f["slot"] == "card0"]
    assert "40 GiB" in shown["unrenderable"]


async def test_turboquant_s_decode_cost_counts_against_the_slowdown_allowed(trading):
    """turboquant decodes ~0.8x fp8's speed, nvfp4 at about fp8's (the plugin's
    docs/kv-formats.md, 2026-12-17). The most residency of any KV once bought turboquant the
    fastest decode here; priced, at 17% allowed it is out, and nvfp4 -- the fast 4-bit
    cache -- is kept."""
    c, store, app = trading
    slowdown_allowed(store, 0.17)
    events = await run_fit(c, app, slot="card0")
    assert store.get("Coder @ card0").config.option("kv_cache_dtype") == "nvfp4"
    points = [e.data["points"] for e in events if e.type == "fit.points"][-1]
    tq = next(p for p in points if p["kv_cache_dtype"] == "turboquant_4bit_nc"
              and p["context"] == points[0]["context"])
    assert not tq["feasible"] and tq["slowdown"] > 0.2


def test_a_turboquant_start_s_resident_time_is_at_the_fastest_kv_s():
    """Measured with turboquant, a start's resident time holds its format's cost: taken as
    the model's, it predicts every other KV type too slow. At fp8's speed instead, and the
    cost counted in its slowdown."""
    from vllm_untwisted import decode_cost as D
    experts = {"experts_vram_gib": "6", "experts_host_gib": "9", "experts_disk_gib": "0",
               "experts_pinned_gib": "9.6", "experts_spare_gib": "0.6", "moe_layers": "40",
               "experts_per_layer": "256", "expert_kv_planned_gib": "2"}

    def start(dtype):
        return fit.Attempt(1, dtype, 9.0, outcome=fit.FITS, experts=dict(experts),
                           decode={"tokens": 512, "warm_ms": 20.0, "hit_pct": 70.0})
    link, moe = D.Link(20.0), (8, 256)
    fp8, tq = (fit._estimate(start(d), moe, link) for d in ("fp8", "turboquant_4bit_nc"))
    assert tq.resident_ms == pytest.approx(fp8.resident_ms / 1.25)
    assert tq.slowdown > fp8.slowdown
    assert tq.token_ms == fp8.token_ms == 20.0


async def test_a_narrower_kv_predicted_short_by_what_a_start_held_is_not_started(box, monkeypatch):
    """Muse-Glimmer's 16-bit start held 33,951 tokens of 68,623 needed: fp8, holding about
    twice that, is short too -- started anyway, as was each type on the next quant (the
    user, 2026-12-18). What a start held, at another type's bytes a token, says so first."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=4, kv_reserve=2.5))                 # 500,000 tokens at 200K
    monkeypatch.setenv("FAKE_KV_TOKENS", "210000")
    events = await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    started = [a["kv_cache_dtype"] for a in f["attempts"] if a["n"] > 0]
    assert started[0] == "auto" and "fp8" not in started
    [note] = [a for a in f["attempts"] if a["n"] < 0 and a["kv_cache_dtype"] == "fp8"]
    assert "auto held 210,000 tokens" in note["detail"] and "500,000 needed" in note["detail"]
    assert "turboquant_4bit_nc" in started                  # about 700,000: worth a start


def test_a_step_down_goes_by_what_a_short_start_held_and_needed():
    """Muse-Glimmer: 16-bit at 4.00bpw started, holding 33,951 tokens of 68,623 needed --
    four requests' windows besides the context. With nothing vLLM said to go by, the step
    was to a quant barely smaller, short again; the shortfall is what the start held against
    what it needed, not against the context alone."""
    from vllm_untwisted import choose as C
    opts = {k: fit.QuantOption(C.Variant(k, q, weights_gib=w), [], {})
            for k, q, w in (("4.00", 4.0, 0.0), ("SC_4.00_H5", 3.99, -0.2), ("3.50", 3.5, -1.6))}
    short = [fit.Attempt(1, "auto", 0.0, outcome=fit.SHORT, tokens=33_951, need=68_623,
                         quant="4.00")]
    req = Requirements(quant="q", context=32_768, concurrency=4)
    kv = lambda dtype: 40_000     # bytes a token  # noqa: E731
    assert fit.smaller_quant(opts, "4.00", short, req, kv).variant.key == "3.50"
    # As before, with no need recorded: the context's -- held past it, no gap to go by.
    short[0].need = None
    assert fit.smaller_quant(opts, "4.00", short, req, kv).variant.key == "SC_4.00_H5"


async def test_a_kv_type_refused_in_a_fit_is_not_started_on_its_next_quant(choosing, monkeypatch):
    """turboquant refused on the first quant measured -- no backend takes it -- is the type's
    refusal, not the quant's: not started on the next one too (Muse-Glimmer, 2026-12-18)."""
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"), min_bits=3.0)
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "turboquant_4bit_nc")
    monkeypatch.setenv("FAKE_KV_TOKENS", "10000")            # short everywhere: it steps down
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    started = [a for a in f["attempts"] if a["n"] > 0]
    assert len({a["quant"] for a in started}) > 1, started    # more than one quant measured
    refused = [a for a in started if a["kv_cache_dtype"] == "turboquant_4bit_nc"]
    assert len(refused) == 1


async def test_no_room_for_any_kv_leaves_only_the_floor_of_that_quant_and_type(box, monkeypatch):
    """Muse-Glimmer's 4.00bpw with nvfp4 had no room for any KV at 128K -- what was left went
    to activations and FlashInfer's workspaces -- and was tried again at 124K, none again
    (the user, 2026-12-18). A step down in context frees next to nothing of that: only the
    floor is worth a start of the quant and type."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=32768, prefer=("context", "kv_precision")))
    monkeypatch.setenv("FAKE_NO_ROOM", "fp8:200000")
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    long_fp8 = [a for a in f["attempts"] if a["n"] > 0 and a["kv_cache_dtype"] == "fp8"
                and a["context"] > 32768]
    assert len(long_fp8) == 1, [(a["kv_cache_dtype"], a["context"]) for a in f["attempts"]]
    assert any("only the floor" in (p["why"] or "") for p in f["points"])
    assert store.get("Coder @ card0") is not None            # something else was kept


async def test_a_context_vllm_says_holds_is_started_whatever_the_confirms_left(box, monkeypatch):
    """Muse-Glimmer's SC_4.00bpw_H5 with nvfp4 was refused at 128K but could hold 119,616
    where 44,720 were needed -- and the confirms ran out before it was started at a context
    that holds by vLLM's word (the user, 2026-12-18). That start is not a confirm spent."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, context=32768, prefer=("context", "kv_precision")))
    monkeypatch.setenv("FAKE_KV_SCALE", "fp8=1.5")           # holds a quarter less than predicted
    await run_fit(c, app, slot="card0", confirms=1)
    kept = store.get("Coder @ card0")
    assert (kept.config.option("kv_cache_dtype"), kept.config.option("max_model_len")) == \
        ("fp8", 258048)


async def test_a_start_s_kv_is_the_cache_its_tokens_are(box, monkeypatch):
    """The extensible cache re-sizes itself after warmup: Muse-Glimmer's 3.50bpw had 3.3 GiB
    available in the profile run and a cache of 2.56 GiB, which its 131,888 tokens are --
    every prediction from the first was 0.74 GiB too generous (2026-12-18)."""
    c, store, app = box
    monkeypatch.setenv("FAKE_EXTENDED_GIB", "2.56")
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert {a["kv_gib"] for a in f["attempts"] if a["n"] > 0 and a.get("tokens")} == {2.56}


async def test_a_quant_the_plan_passes_over_is_said_with_why(choosing, monkeypatch):
    """gemma-4-12B: the rule ranked yeasah's 6.00bpw best and the fit measured turboderp's,
    the next best, with no word of the first (the user, 2026-12-20). A quant whose facts
    cannot be read is passed over -- said, with why."""
    from vllm_untwisted import engine_env
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"), min_bits=3.0)
    real = F.gather

    async def gather(store_, repo, revision, *a, **kw):
        if revision == "6.0bpw":
            raise engine_env.EngineEnvError("the hub said 429: too many requests")
        return await real(store_, repo, revision, *a, **kw)
    monkeypatch.setattr(F, "gather", gather)
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    [note] = [a for a in f["attempts"] if a["n"] < 0 and (a.get("quant") or "").endswith("6.0bpw")]
    assert note["detail"].startswith("not considered: its facts could not be read")
    assert "429" in note["detail"]


async def test_what_is_in_use_is_checked_against_the_hub_and_taken_on_asking(box, monkeypatch, tmp_path):
    """No way at all to update a model (the user, 2026-12-20), and then no way to take one
    update without the rest (2026-12-22): what is in use is checked component by component
    against the commit each is held to, only files read counting -- a README's change, or
    the quant's own template, no change. Each update is reviewed -- its commits, its changed
    files' text -- and approved on its own, at the commit that was reviewed: downloaded,
    held there once here, the fits on it wanting a refit."""
    from vllm_untwisted import templates
    c, store, app = box
    await run_fit(c, app, slot="card0")
    config = store.get("Coder @ card0").config
    repo, revision = config.option("model"), str(config.option("revision") or "main")
    held = store.ref_pin(repo, revision)
    assert held                                     # held where the fit found it
    later = "c2" + "0" * 38
    old = {"model.safetensors": "aaa", "config.json": "bbb", "README.md": "ccc",
           "chat_template.jinja": "t1"}
    new = {"model.safetensors": "ddd", "config.json": "bbb", "README.md": "zzz",
           "model-2.safetensors": "eee", "chat_template.jinja": "t2"}
    asked = []

    async def hub(request, launcher, timeout=0):
        asked.append(request)
        op = request["op"]
        if op == "files" and request["repo"] == repo:
            return ({"commit": held, "files": old, "sizes": {"model.safetensors": 10}}
                    if request["revision"] == held else
                    {"commit": later, "files": new, "sizes": {"model.safetensors": 12}})
        if op == "files":
            return {"commit": request.get("revision") or "e1", "files": {}}
        if op == "commits":
            return {"commits": [{"id": later, "title": "requantize", "message": "", "authors": ["q"],
                                 "date": None}], "found": True}
        if op == "text":
            return {"text": f"{request['path']} at {request['revision']}"}
        if op == "bucket_hash":
            return {"hub": "h2", "here": "h1"}
        if op == "size":
            return {"bytes": 1, "commit": later}
        if op == "snapshot":
            downloaded(tmp_path / "hub", repo, request["revision"])
            return {"path": "", "revision": request["revision"]}
        raise AssertionError(op)
    monkeypatch.setattr(templates, "run", hub)
    await c.post("/api/updates/check")
    await app.state.updates_task
    found = (await c.get("/api/updates")).json()
    key = f"weights:{repo}@{revision}"
    [row] = [r for r in found["components"] if r["key"] == key]
    # Not the README, nor the quant's template, which the base model's replaces.
    assert [(f["path"], f["change"]) for f in row["changed"]] == \
        [("model-2.safetensors", "added"), ("model.safetensors", "modified")]
    assert (row["held"], row["hub"]) == (held, later)
    assert "Coder @ card0" in row["used_by"]
    assert any(b["changed"] for b in found["buckets"])
    assert not [r for r in asked if r["op"] == "snapshot"]                 # the check fetches nothing
    assert (await c.post("/api/updates/apply")).status_code in (404, 405)  # never all at once

    review = (await c.get("/api/updates/review", params={"key": key})).json()
    assert [x["title"] for x in review["commits"]] == ["requantize"] and review["found"]
    text = (await c.get("/api/updates/text", params={"key": key, "path": "model.safetensors",
                                                     "side": "new"})).json()
    assert text["text"] == f"model.safetensors at {later}"
    # Only what the update changes: not a way to read the hub at large.
    r = await c.get("/api/updates/text", params={"key": key, "path": "config.json", "side": "old"})
    assert r.status_code == 404

    r = await c.post("/api/updates/approve", json={"key": key, "commit": "f" * 40})
    assert r.status_code == 409                                            # not what was reviewed
    assert store.ref_pin(repo, revision) == held
    got = (await c.post("/api/updates/approve", json={"key": key, "commit": later})).json()
    assert got["downloading"] == f"{repo}@{revision}"
    await app.state.downloads[f"{repo}@{revision}"]["task"]
    assert store.ref_pin(repo, revision) == later
    assert [r for r in asked if r["op"] == "snapshot"][0]["revision"] == later
    needed = (await c.get("/api/fits/needed")).json()
    assert any("card0" in n["slots"] and n["why"] == "stale" for n in needed)
    [fitted] = [f for f in (await c.get("/api/intents/Coder/fits")).json() if f["slot"] == "card0"]
    assert any("changed upstream" in s for s in fitted["stale"])


async def test_a_base_models_template_update_is_pinned_on_approval_without_a_refit(box, monkeypatch):
    """The base model's template moved upstream: reviewed, and approved, it is read and
    pinned at that commit -- nothing downloaded, no fit wanting a refit for it."""
    from vllm_untwisted import templates
    c, store, app = box
    await run_fit(c, app, slot="card0")
    later = "c3" + "0" * 38

    async def hub(request, launcher, timeout=0):
        if request["op"] == "files":
            moved = request.get("revision", "main") == "main"
            return {"commit": later if moved else request["revision"],
                    "files": {"chat_template.jinja": "t2" if moved else "t1", "model.safetensors": "w"}}
        if request["op"] == "bucket_hash":
            return {"hub": "h", "here": "h"}
        raise AssertionError(request["op"])
    monkeypatch.setattr(templates, "run", hub)
    await c.post("/api/updates/check")
    await app.state.updates_task
    [row] = [r for r in (await c.get("/api/updates")).json()["components"]
             if r["kind"] == "base_template"]
    assert [f["path"] for f in row["changed"]] == ["chat_template.jinja"]
    got = await c.post("/api/updates/approve", json={"key": row["key"], "commit": later})
    assert got.status_code == 202 and "downloading" not in got.json()
    assert store.template_pin(row["key"].removeprefix("base_template:"))["revision"] == later
    needed = (await c.get("/api/fits/needed")).json()
    assert not any(n["why"] == "stale" for n in needed)


async def test_a_branch_moved_upstream_is_not_what_starts_or_downloads(box, monkeypatch, tmp_path):
    """A push to the hub reaches nothing here by itself: a start reads the commit the branch
    is held to, and a download -- the cache pruned, say -- fetches that commit, not the
    branch's newest."""
    import shutil
    from vllm_untwisted import templates
    c, store, app = box
    await run_fit(c, app, slot="card0")
    config = store.get("Coder @ card0").config
    repo, revision = config.option("model"), str(config.option("revision") or "main")
    held = store.ref_pin(repo, revision)
    # Upstream moved, and something followed the branch into the cache.
    downloaded(tmp_path / "hub", repo, "c-moved")
    (tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "refs" / revision).write_text("c-moved")
    from vllm_untwisted import pins
    started = pins.at_held(store, config)
    assert started.option("revision") == held
    asked = []

    async def hub(request, launcher, timeout=0):
        asked.append(request)
        if request["op"] == "size":
            return {"bytes": 1}
        downloaded(tmp_path / "hub", repo, request["revision"])
        return {"path": "", "revision": request["revision"]}
    monkeypatch.setattr(templates, "run", hub)
    shutil.rmtree(tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / held)
    r = await c.post("/api/downloads", json={"repo": repo, "revision": revision})
    assert r.status_code == 202
    await app.state.downloads[f"{repo}@{revision}"]["task"]
    assert [a["revision"] for a in asked if a["op"] == "snapshot"] == [held]
    assert store.ref_pin(repo, revision) == held
    # And the cache's branch points where it is held again.
    ref = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "refs" / revision
    assert ref.read_text() == held


async def test_the_image_sweep_starts_a_model_text_only_and_with_images(box, monkeypatch, capsys):
    """What taking images costs, one model per image processor: a kept configuration
    started text only and with images as the appliance serves them, each stopped and its
    trial configuration gone after; the KV each got, said (the user, 2026-12-20)."""
    from types import SimpleNamespace
    from vllm_untwisted import cli
    c, store, app = box
    await run_fit(c, app, slot="card0")
    real = F.gather
    qwen = {"image": {"image_processor_type": "Qwen2VLImageProcessorFast"}, "video": True,
            "audio": False}

    async def gather(*a, **kw):
        got = await real(*a, **kw)
        return {**got, "processor": qwen, "bytes": {**got["bytes"], "vision": 1 << 30}}
    monkeypatch.setattr(F, "gather", gather)
    monkeypatch.setenv("FAKE_EXTENDED_GIB", "2.5")
    before = {e.name for e in store.list()}
    args = SimpleNamespace(slot=None, only=None, timeout=60.0, dry_run=False)
    assert await cli.cmd_image_cost(c, args) == 0
    out = capsys.readouterr().out
    assert "Qwen2VLImageProcessorFast: Coder @ card0 on card0" in out
    assert "Qwen2VLImageProcessorFast" in out.splitlines()[-2] and "2.50" in out
    assert {e.name for e in store.list()} == before            # trial configurations gone
    assert not app.state.manager.live()                        # nothing left running


async def test_the_image_sweep_clears_what_an_interrupted_one_left(box, monkeypatch, capsys):
    """An interrupted sweep left its trial configuration behind, and every sweep after was
    refused, the name taken (Hy4-flash, the user, 2026-12-20): its own leftover goes first."""
    from types import SimpleNamespace
    from vllm_untwisted import cli
    from vllm_untwisted.engine import EngineConfig
    c, store, app = box
    await run_fit(c, app, slot="card0")
    real = F.gather

    async def gather(*a, **kw):
        got = await real(*a, **kw)
        return {**got, "processor": {"image": {"image_processor_type": "Qwen2VLImageProcessorFast"}},
                "bytes": {**got["bytes"], "vision": 1 << 30}}
    monkeypatch.setattr(F, "gather", gather)
    store.add(EngineConfig(name="image sweep: Coder @ card0 (text)", options={"model": "x"}))
    assert await cli.cmd_image_cost(c, SimpleNamespace(slot=None, only=None, timeout=60.0,
                                                       dry_run=False)) == 0
    assert "refused" not in capsys.readouterr().out
    assert not [e for e in store.list() if e.name.startswith("image sweep:")]


def test_a_fit_kept_with_either_offload_spelling_is_not_stale_for_it():
    """Fits kept before the plugin took parts name segments -- `experts`, `visual` -- and
    those after, parts: the same families either way, so neither is stale for it."""
    from vllm_untwisted.store import Fit, Intent, Slot
    req = Requirements(quant="q", offload_gib=16, offload=("experts", "vision"), vision=True)
    slot = Slot("s", "card", (0,), 15.5)
    for params in (["experts", "visual"], ["part:experts", "part:vision"]):
        doc = {"requirements": req.to_doc(), "slot": {"name": "card", "gpus": [0], "vram_gib": 15.5},
               "kept": {"quant": None, "kv_cache_dtype": "auto", "context": req.context,
                        "offload_gib": 8.0, "offload_params": params, "tokens": 10 ** 6,
                        "slowdown": 0.1}}
        fitted = Fit("i", "s", "c", fit.TIER, doc, "now")
        intent = Intent("i", "Coder", "coder", None, None, None, "authored", requirements=req)
        assert not [s for s in fit.stale(fitted, intent, slot) if "offloads" in s], params
    assert fit.offloads_experts(["part:experts"]) and fit.offloads_experts(["experts"])
    assert not fit.offloads_experts(["part:vision"])


def test_a_speculator_s_acceptance_is_read_by_position():
    """vLLM's counters, accepted and verified draft tokens at each position: of the drafts,
    the share kept at each -- what a longer draft is worth having for."""
    from vllm_untwisted import cli
    text = ('vllm:spec_decode_num_verified_tokens_per_pos_total{engine="0",position="0"} 100.0\n'
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 70.0\n'
            'vllm:spec_decode_num_verified_tokens_per_pos_total{engine="0",position="1"} 70.0\n'
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 40.0\n'
            '# HELP something else\n')
    assert cli.spec_positions(text) == ([70, 40], [100, 70])
    # A draft head inside the checkpoint is read at the target's revision, not main's.
    assert cli.spec_config({"method": "mtp", "num_speculative_tokens": 3}, "4.00bpw") == \
        {"method": "mtp", "num_speculative_tokens": 3, "revision": "4.00bpw"}
    assert "revision" not in cli.spec_config({"method": "dflash", "model": "o/d"}, "4.00bpw")


async def test_the_spec_sweep_runs_each_speculator_and_keeps_what_failed(box, monkeypatch,
                                                                       capsys, tmp_path):
    """Which catalogue speculators work, and how well -- many will not load: a kept
    configuration started without one and with each, the rate and per-position acceptance
    of those that work, and the log of each that fails, for review (the user, 2026-12-20)."""
    import json as j
    from types import SimpleNamespace
    from vllm_untwisted import cli
    c, store, app = box
    await run_fit(c, app, slot="card0")
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    doc = {**j.loads(row[1]), "spec_models": [{"method": "mtp", "num_speculative_tokens": 3},
                                              {"method": "dflash", "num_speculative_tokens": 7}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_SPEC_FAIL", "dflash")
    out = tmp_path / "sweep"
    args = SimpleNamespace(only=None, slot=None, tokens=64, context=8192, out=str(out),
                           timeout=60.0, dry_run=False, lengths=None,
                           speculators=None, concurrency=[1], fill=[0])
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((out / "results.json").read_text())}
    mtp = rows["mtp (its own head)"]
    assert mtp["state"] == "ready" and mtp["tokens"] == 64 and mtp["speedup"]
    assert mtp["per_position"] == [0.7, 0.48, 0.34] and mtp["config"]["revision"]
    assert mtp["agrees"] == 1.0           # the plain start's reply, as greedy speculation keeps it
    assert Path(mtp["log"]).is_file()     # a start that worked keeps its log too
    assert rows["none"]["state"] == "ready"
    failed = rows["dflash (its own head)"]
    assert failed["state"] == "failed" and "not supported" in Path(failed["log"]).read_text()
    assert not [e for e in store.list() if e.name.startswith("spec sweep:")]
    assert not app.state.manager.live()
    # At each draft length asked for -- and one that did not start, at its first only.
    args.lengths, args.out = [2, 4], str(tmp_path / "lengths")
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "lengths" / "results.json").read_text())}
    assert set(rows) == {"none", "mtp (its own head) k=2", "mtp (its own head) k=4",
                         "dflash (its own head) k=2"}
    assert len(rows["mtp (its own head) k=4"]["per_position"]) == 4
    assert rows["mtp (its own head) k=2"]["config"]["num_speculative_tokens"] == 2
    # Only the speculators asked for -- and a model with none of them, not at all.
    args.lengths, args.speculators, args.out = [3], ["mtp"], str(tmp_path / "only")
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"] for r in j.loads((tmp_path / "only" / "results.json").read_text())}
    assert rows == {"none", "mtp (its own head) k=3"}
    args.speculators = ["eagle"]
    assert await cli.cmd_spec_sweep(c, args) == 1
    # Where a drafter pays and where it costs: at each number of streams and depth of
    # context, each point against the start without one at the same point.
    args.speculators, args.lengths, args.out = ["mtp"], None, str(tmp_path / "grid")
    args.concurrency, args.fill = [1, 2], [0, 2048]
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "grid" / "results.json").read_text())}
    assert set(rows) == {f"{who}{c}{f}" for who in ("none", "mtp (its own head)")
                         for c in ("", " c=2") for f in ("", " fill=2K")}
    deep = rows["mtp (its own head) c=2 fill=2K"]
    assert deep["concurrency"] == 2 and deep["tokens"] == 128 and deep["speedup"]
    assert deep["per_position"] == [0.7, 0.48, 0.34]     # its own replies' drafts only
    assert deep["prompt_tokens"] > rows["mtp (its own head) c=2"]["prompt_tokens"] + 1000
    assert deep["config"] is not None and rows["none fill=2K"]["prefill_s"] is not None
    # A field of the drafter's own config, over the catalogue's.
    args.speculators, args.out, args.spec_set = ["mtp"], str(tmp_path / "spec-set"), [
        ("kv_cache_dtype", "auto")]
    args.concurrency, args.fill = [1], [0]
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "spec-set" / "results.json").read_text())}
    assert rows["mtp (its own head)"]["config"]["kv_cache_dtype"] == "auto"
    args.spec_set = None
    # An engine option over the fit's, for every start: here one the fake will not start at.
    monkeypatch.setenv("FAKE_OCCUPIED_DTYPE", "fp8")
    args.concurrency, args.fill, args.out = [1], [0], str(tmp_path / "set")
    args.set = [("kv_cache_dtype", "fp8")]
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "set" / "results.json").read_text())}
    assert rows["none"]["state"] == "failed" and "Free memory" in rows["none"]["error"]


def test_a_failed_start_is_said_by_its_root_error_not_its_wrappers():
    """A worker's own error, not the engine core's report that a worker failed; pydantic's
    with the line that says what was wrong (the user's sweep, 2026-12-21)."""
    from vllm_untwisted.cli import root_error
    worker = ["(Worker_TP1 pid=1) ERROR 12-21 08:12:39 [multiproc_executor.py:1094] "
              "vllm_exl3_plugin.format.EXL3FormatError: model.embed_tokens: no 'bq_q' tensor",
              "Exception: WorkerProc initialization failed due to an exception",
              "RuntimeError: Engine core initialization failed. See root cause above."]
    assert root_error(worker) == "EXL3FormatError: model.embed_tokens: no 'bq_q' tensor"
    pydantic = ["pydantic_core._pydantic_core.ValidationError: 1 validation error for "
                "SpeculativeConfig", "  Value error, DFly supports only unquantized targets"]
    assert root_error(pydantic).endswith("Value error, DFly supports only unquantized targets")
    assert root_error(["RuntimeError: Engine core initialization failed."]) is None


def test_a_drafter_s_own_context_is_held_to_its_target_s():
    from vllm_untwisted.cli import spec_config
    eagle = {"method": "eagle", "model": "m-eagle", "max_model_len": 65536}
    assert spec_config(eagle, "2.0bpw", 8192)["max_model_len"] == 8192
    assert "revision" not in spec_config(eagle, "2.0bpw", 8192)
    assert spec_config({"method": "mtp"}, "2.0bpw", 8192) == {"method": "mtp",
                                                               "revision": "2.0bpw"}


def test_speculators_are_measured_with_the_experts_resident_where_a_slot_holds_them():
    """With its experts offloaded a drafter takes expert cache, and its speedup counts the
    experts it displaced: the smallest weights, on a slot that holds them whole with room
    (the user, 2026-12-21)."""
    from vllm_untwisted.cli import spec_plan

    def kept(slot, vram, revision, size):
        return {"slot": slot, "vram": vram, "size": size, "config": {"name": slot, "options": {
            "revision": revision, "cpu_offload_gb": 10, "cpu_offload_params": ["experts"]}}}
    half, dual = kept("half", 8, "3.0bpw", 13), kept("dual", 32, "6.0bpw", 26)
    plan = spec_plan([half, dual])
    assert plan["slot"] == "dual" and plan["revision"] == "3.0bpw" and plan["resident"]
    alone = spec_plan([half])
    assert alone["slot"] == "half" and not alone["resident"] and not alone.get("revision")
    # A tight fit has no room for a drafter: a dense one too goes where there is.
    tight = {"slot": "single", "vram": 16, "size": 12, "config": {"name": "single", "options": {
        "revision": "3.0bpw"}}}
    plan = spec_plan([tight, {**dual, "size": 20}])
    assert plan["slot"] == "dual" and plan["room"] and plan["revision"] == "3.0bpw"
    assert spec_plan([{**tight, "size": 5}, dual])["slot"] == "single"


async def test_speculators_on_cached_experts_are_compared_at_one_slot_count(offloading,
                                                                            monkeypatch,
                                                                            tmp_path):
    """Its experts offloaded, a drafter takes expert slots, and a speedup would count the
    experts it displaced: the start without one is pinned at the fewest slots a speculator
    left (EXL3_EXPERT_SLOTS), apples to apples (the user, 2026-12-21)."""
    import json as j
    from types import SimpleNamespace
    from vllm_untwisted import cli
    c, store, app = offloading
    await run_fit(c, app, slot="card0")
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    doc = {**j.loads(row[1]), "spec_models": [{"method": "mtp", "num_speculative_tokens": 3}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_DRAFT_GIB", "2")
    args = SimpleNamespace(only=None, slot=None, tokens=64, context=8192,
                           out=str(tmp_path / "sweep"), timeout=60.0, dry_run=False,
                           lengths=None, speculators=None,
                           concurrency=[1], fill=[0])
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "sweep" / "results.json").read_text())}
    mtp, plain = rows["mtp (its own head)"], rows["none"]
    assert not mtp["experts_resident"] and not mtp["slots_pinned"]
    assert plain["slots_pinned"] and plain["expert_slots"] == mtp["expert_slots"] < 188
    assert mtp["speedup"]
    # At several lengths: each found once, at its longest draft, and the rest pinned.
    args.lengths, args.out = [2, 4], str(tmp_path / "lengths")
    assert await cli.cmd_spec_sweep(c, args) == 0
    rows = {r["speculator"]: r for r in j.loads((tmp_path / "lengths" / "results.json").read_text())}
    assert not rows["mtp (its own head) k=4"]["slots_pinned"]
    assert rows["mtp (its own head) k=2"]["slots_pinned"] and rows["none"]["slots_pinned"]
    assert len({r["expert_slots"] for r in rows.values()}) == 1


def test_a_long_speculator_label_keeps_its_draft_length():
    from vllm_untwisted.cli import fit_label
    long = "eagle mistralai/Mistral-Small-4-119B-2603-eagle k=15"
    assert len(fit_label(long)) == 44 and fit_label(long).endswith("… k=15")
    assert fit_label("mtp (its own head) k=3") == "mtp (its own head) k=3"
    assert fit_label("x" * 50).endswith("…") and len(fit_label("x" * 50)) == 44


def test_a_context_fill_is_about_the_tokens_asked_and_the_same_each_time():
    """A novel's text, whole paragraphs, at least the tokens asked and about that many; each
    stream of a point its own part of it, and a task about what it read (the user,
    2026-12-23) -- not random words, which a model may only echo."""
    from vllm_untwisted.speculation import FILL_TOKENS_PER_WORD, ask, fill_text
    text = fill_text(4096)
    tokens = len(text.split()) * FILL_TOKENS_PER_WORD
    assert 4096 <= tokens < 4096 + 600 and text.startswith("Chapter I.")
    assert fill_text(4096) == text and fill_text(0) == ""
    assert fill_text(4096, 0.5) != text                      # another stream, another part
    deep = ask(4096, 1, 2, 256)
    assert deep.startswith("Read the following text:") and "Summarize the story" in deep
    assert "lighthouse" in ask(0, 0, 1, 256)                 # no fill: a writing prompt


def test_a_sweep_option_is_read_as_json_where_it_is():
    import argparse
    from vllm_untwisted.cli import option_setting
    assert option_setting("kv_cache_dtype=fp8") == ("kv_cache_dtype", "fp8")
    assert option_setting("max_num_seqs=4") == ("max_num_seqs", 4)
    assert option_setting('hf_overrides={"a": 1}') == ("hf_overrides", {"a": 1})
    assert option_setting("kv_cache_dtype=") == ("kv_cache_dtype", None)
    with pytest.raises(argparse.ArgumentTypeError):
        option_setting("fp8")


def test_every_attention_backend_a_start_chose_is_kept():
    """A hybrid's first row is its linear layers' backend; the one its attention layers and
    its drafter ran on is what a slow speculator is explained by."""
    from vllm_untwisted.cli import attention_backends
    lines = ["INFO [utils.py:415]   attention |    30 | GDN_ATTN    | model.layers.[0-38].linear_attn",
             "INFO [utils.py:415]   attention |    10 | FLASH_ATTN  | model.layers.[3-39].self_attn.attn",
             "INFO [utils.py:415]   attention |    50 | FLASH_ATTN  | vision_encoder.blocks.attn",
             "INFO [utils.py:415]   attention |     1 | FLASHINFER  | mtp.layers.0.self_attn.attn"]
    assert attention_backends(lines) == {"GDN_ATTN": "model.layers.[0-38].linear_attn",
                                         "FLASH_ATTN": "model.layers.[3-39].self_attn.attn",
                                         "FLASHINFER": "mtp.layers.0.self_attn.attn"}


def test_the_spec_sweep_s_repeated_options_add_up():
    """`--set a=1 --set b=2` is both, not the last: a sweep's backend-and-dtype run ran with
    only its dtype (the user, 2026-12-22)."""
    from vllm_untwisted import cli
    args = cli.build_parser().parse_args([
        "spec-sweep", "--set", "attention_backend=FLASHINFER", "--set", "kv_cache_dtype=bfloat16",
        "--only", "Qwen3.6", "--only", "Qwen3.8", "--speculators", "mtp", "--speculators", "z-lab/"])
    assert dict(args.set) == {"attention_backend": "FLASHINFER", "kv_cache_dtype": "bfloat16"}
    spec = cli.build_parser().parse_args(["spec-sweep", "--spec-set", "kv_cache_dtype=auto",
                                          "--spec-set", "attention_backend=TRITON_ATTN"])
    assert dict(spec.spec_set) == {"kv_cache_dtype": "auto", "attention_backend": "TRITON_ATTN"}
    assert args.only == ["Qwen3.6", "Qwen3.8"] and args.speculators == ["mtp", "z-lab/"]
    assert args.concurrency == [1] and args.fill == [0]


async def test_a_fit_with_a_speculator_keeps_it_and_never_turboquant(box):
    """Chosen by hand in the intent, rendered into every candidate, kept with the fit: the
    model's own head at the quant's revision -- and turboquant KV never with it."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 2}))
    events = await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("speculative_config") == {"method": "mtp", "num_speculative_tokens": 2,
                                                 "revision": req.revision}
    assert all(d != "turboquant_4bit_nc" for d, _ in attempts(events))


async def test_a_speculator_found_on_fa2_is_started_again_on_triton(box, monkeypatch):
    """A KV type's backend not known: started as vLLM picks, and where that is FA2, whose
    verify collapses at depth, started again on Triton with its draft held to 7 -- what is
    kept. What the type gets is learned, so a refit chooses before it starts."""
    c, store, app = box
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", ",".join(
        f"{d}=FLASH_ATTN" for d in ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")))
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 10}))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("attention_backend") == "TRITON_ATTN"
    assert kept.option("speculative_config")["num_speculative_tokens"] == 7
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    redone = [a for a in f["attempts"] if "started again" in a["detail"]]
    assert redone and "FLASH_ATTN" in redone[0]["detail"]
    model = store.find_entry("model", "Org/M").id
    [scope] = store.observation(f"backend:{model}")["scopes"]
    assert set(scope["backends"].values()) == {"FLASH_ATTN"}       # vLLM's own, not forced
    # Known now: a refit starts on Triton from the first.
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert not [a for a in f["attempts"] if "started again" in a["detail"]]
    assert store.get("Coder @ card0").config.option("attention_backend") == "TRITON_ATTN"


async def test_a_speculator_triton_will_not_take_goes_to_flashinfer(box, monkeypatch):
    """Not a refusal of the KV type: of the backend it was given -- nothing learned against
    the type, and FlashInfer, whose verify holds at any draft, its draft left alone."""
    c, store, app = box
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", ",".join(
        f"{d}=FLASH_ATTN" for d in ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")))
    monkeypatch.setenv("FAKE_REFUSE_BACKEND", "TRITON_ATTN")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 10}))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("attention_backend") == "FLASHINFER"
    assert kept.option("speculative_config")["num_speculative_tokens"] == 10
    model = store.find_entry("model", "Org/M").id
    assert not (store.observation(f"refused:{model}") or {}).get("kv")
    # Learned of the backend, here: a refit goes to FlashInfer without asking Triton again.
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert not any("would not take it" in a["detail"] for a in f["attempts"])
    assert store.get("Coder @ card0").config.option("attention_backend") == "FLASHINFER"


async def test_a_drafter_s_backend_cost_is_learned_apart(box, monkeypatch):
    """A drafter's backend has a workspace of its own, which an engine without the drafter
    does not pay: what a fit with a speculator measured is kept apart from the model's other
    costs. Which backend each type gets is the target's, either way."""
    c, store, app = box
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", "auto=TRITON_ATTN,fp8=TRITON_ATTN")
    monkeypatch.setenv("FAKE_DRAFT_BACKEND", "FLASHINFER")
    monkeypatch.setenv("FAKE_BACKEND_GIB", "auto=0.0,fp8=0.0")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp"}))
    await run_fit(c, app, slot="card0")
    model = store.find_entry("model", "Org/M").id
    [scope] = store.observation(f"backend:{model}")["scopes"]
    assert scope["backends"] == {"auto": "TRITON_ATTN", "fp8": "TRITON_ATTN"}
    assert not scope.get("costs") and scope["draft_costs"]
    learned = (await c.get("/api/learned", params={"model": "Org/M"})).json()
    assert learned["backend"][0]["draft_costs"] == scope["draft_costs"]


def test_context_is_the_last_priority_where_it_costs_nothing():
    """Below everything stated, the longest context the KV holds: Gemma-4-12B kept 32K
    where its KV held 128K (the user, 2026-12-23). Not with experts in the expert cache,
    which plans KV for the context it is given and takes it from the slots."""
    from vllm_untwisted.requirements import Requirements
    plain = Requirements(quant="q", prefer=("quality", "kv_precision"))
    assert fit.fitting_priorities(plain, None) == ("quality", "kv_precision", "context")
    assert fit.fitting_priorities(dataclasses.replace(plain, prefer=("context", "quality")),
                                  None) == ("context", "quality")
    cached = dataclasses.replace(plain, offload=("experts",), offload_gib=16.0)
    assert fit.fitting_priorities(cached, (256, 8)) == ("quality", "kv_precision")
    assert fit.fitting_priorities(cached, None) == ("quality", "kv_precision", "context")


async def test_a_draft_on_triton_by_vllm_s_choice_is_started_again_held_to_7(box, monkeypatch):
    """Triton chosen by vLLM itself, its type's backend not known before: a draft longer than
    its 3D path takes is started again held to 7, nothing forced (Gemma-4-12B kept 15, the
    user, 2026-12-23)."""
    c, store, app = box
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", ",".join(
        f"{d}=TRITON_ATTN" for d in ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")))
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 15}))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("speculative_config")["num_speculative_tokens"] == 7
    assert kept.option("attention_backend") is None
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert any("draft longer than 7" in a["detail"] for a in f["attempts"])


async def test_a_speculator_s_start_is_probed_shallow_and_deep(box):
    """Its rate and acceptance at no context and at depth -- what step 4 is to decide with --
    kept with the fit; its decode not timed as the expert cache's."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 3}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    kept = [a for a in f["attempts"] if a["outcome"] == "fits"][-1]
    spec = kept["speculation"]
    assert spec["shallow"]["tokens_per_s"] and spec["shallow"]["per_position"] == [0.7, 0.48, 0.34]
    assert spec["deep"]["fill"] == 32768 and spec["deep"]["prompt_tokens"] > 20_000
    assert spec["collapses"] is False and kept["decode"] is None
    assert spec["shallow"]["sample"].startswith("t0t1")        # how its reply began
    assert spec["shallow"]["tail"].endswith("t1023")           # and how it ended


async def test_a_speculator_s_slowdown_is_predicted_from_its_placement(trading):
    """Its decode is a draft verified a step, not a token: the slowdown allowed is judged by
    its experts' placement as measured, at the resident time measured without one -- which
    its own start never teaches (the user, 2026-12-23)."""
    c, store, app = trading
    slowdown_allowed(store, 0.20)
    await run_fit(c, app, slot="card0")                       # resident time measured here
    [plain] = [a for a in (await c.get("/api/intents/Coder/fits")).json()[0]["attempts"]
               if a["outcome"] == "fits"][-1:]
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "mtp", "tokens": 2}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    spec = [a for a in f["attempts"] if a["outcome"] == "fits"][-1]
    assert spec["decode"] is None and spec["speculation"] is not None
    assert spec["slowdown"] == pytest.approx(plain["slowdown"], abs=0.02)
    assert spec["resident_from"]


async def test_a_drafter_on_flashinfer_is_started_again_on_triton(box, monkeypatch):
    """Its drafter seen on FlashInfer: started again with the drafter on Triton -- what is
    kept; where Triton refuses its drafter, back on FlashInfer, nothing learned of the type."""
    c, store, app = box
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    import json as j
    doc = {**j.loads(row[1]), "spec_models": [{"method": "dflash", "model": "org/m-dflash",
                                               "num_speculative_tokens": 7}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", ",".join(
        f"{d}=FLASHINFER" for d in ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")))
    monkeypatch.setenv("FAKE_DRAFT_BACKEND", "FLASHINFER")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "dflash", "model": "org/m-dflash"}))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("speculative_config")["attention_backend"] == "TRITON_ATTN"
    assert kept.option("attention_backend") is None
    # Triton will not take its drafter: back on FlashInfer, and the type not refused.
    monkeypatch.setenv("FAKE_REFUSE_DRAFT_BACKEND", "TRITON_ATTN")
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert "attention_backend" not in kept.option("speculative_config")
    model = store.find_entry("model", "Org/M").id
    assert not (store.observation(f"refused:{model}") or {}).get("kv")


def test_a_speculator_is_scheduled_by_batch_where_it_pays():
    """From plain decode at each number of streams and one probe of the speculator: Qwen3.6's
    MTP, 1.23x alone at three drafted, 1.0x at four streams (the user's sweeps, 2026-12-22) --
    two drafted alone, one at two or three, none from four, as its own benchmark found."""
    from vllm_untwisted import speculation as S
    timed = {1: 8.55, 2: 10.71, 4: 14.04, 8: 22.0, 16: 38.0, 32: 70.0}
    got = S.plan(timed, [0.72, 0.43, 0.23], 143.8, "mtp", 4)
    assert got["schedule"] == [[1, 1, 2], [2, 3, 1], [4, 4, 0]] and got["k"] == 2
    assert got["draft_ms"] == pytest.approx(2.5, abs=0.1)
    assert S.plan(timed, [0.72, 0.43, 0.23], 143.8, "mtp", 4, max_k=1)["schedule"][0] == [1, 3, 1]
    # A length asked for: kept where it pays, none where it does not, no other offered.
    assert S.plan(timed, [0.72, 0.43, 0.23], 143.8, "mtp", 4, fixed_k=3)["schedule"] == \
        [[1, 1, 3], [2, 4, 0]]
    # A drafter that pays nothing anywhere: none at every batch.
    assert S.plan(timed, [0.1, 0.0], 60.0, "dflash", 2)["schedule"] == [[1, 2, 0]]
    # A long draft's verify is far cheaper than as many streams' plain decode: priced so,
    # Qwen3.8-27B's DFlash2 at fifteen came to 0.96x, and was 1.65x (the user, 2026-12-25).
    # Scaled to its probe's step, the verify leaves nothing to drafting.
    big = {1: 20.243, 2: 26.667, 4: 33.003, 8: 45.872, 16: 71.942, 32: 144.928}
    pp = [0.733, 0.493, 0.32, 0.2, 0.16, 0.107, 0.093, 0.08, 0.067, 0.04, 0.04, 0.027, 0.027,
          0.013, 0.013]
    long = S.plan(big, pp, 81.2, "mtp", 4, fixed_k=15)
    assert long["verify_scale"] == pytest.approx(0.42, abs=0.01) and long["draft_ms"] == 0
    # A block drafter's one step is mostly drafting: verify at its measured share, the rest
    # the block's (Qwen3.8-27B's DFlash2, 36 ms at three verified, 38 at seven, 2026-12-26).
    block = S.plan(big, pp, 81.2, "dflash", 4, fixed_k=15)
    assert block["verify_scale"] == S.BLOCK_VERIFY_SCALE and block["draft_ms"] > 10
    assert long["by_batch"][1]["speedup"] == pytest.approx(81.2 * 20.243 / 1000, abs=0.02)
    # A shorter length verified of the whole block, which a block drafter still drafts: the
    # probe's first positions as they are, and a shorter one chosen where it pays more.
    assert S.plan(big, pp, 81.2, "dflash", 4)["by_batch"][1]["k"] < 15
    assert S.block_verified("dflash") and not S.block_verified("mtp")
    assert got["verify_scale"] == 1.0                     # MTP's: the curve stands
    # Never a longer draft at more streams than at fewer: a bump in the curve is its noise.
    bumpy = {1: 8.55, 2: 10.71, 4: 16.0, 8: 14.0, 16: 38.0, 32: 70.0}
    ks = [g["k"] for g in S.plan(bumpy, [0.72, 0.43, 0.23], 143.8, "mtp", 4)["by_batch"].values()]
    assert ks == sorted(ks, reverse=True)
    assert S.step_ms(timed, 3) == pytest.approx((10.71 + 14.04) / 2)
    assert S.step_ms(timed, 64) == pytest.approx(70.0 + 32 * (70.0 - 38.0) / 16)


def test_a_curve_on_experts_placed_otherwise_says_so():
    """What a curve prices is the placement it was timed on: Qwen3.6's, its slots pinned,
    had 3.7 GiB of experts on disk the kept start had none of (the user, 2026-12-24)."""
    kept = fit.Attempt(1, "auto", 5.0, experts={"experts_vram_gib": "8.66", "experts_disk_gib": "0.00"})
    timed = fit.Attempt(2, "auto", 5.0, experts={"experts_vram_gib": "4.13", "experts_disk_gib": "3.69"})
    assert fit.placement_moved(kept, timed) == "-4.53 GiB in VRAM, +3.69 GiB on disk"
    near = fit.Attempt(3, "auto", 5.0, experts={"experts_vram_gib": "8.61", "experts_disk_gib": "0.00"})
    assert fit.placement_moved(kept, near) is None
    assert fit.placement_moved(kept, fit.Attempt(4, "auto", 0.0)) is None


async def test_a_speculator_s_fit_times_plain_decode_and_schedules_it(box):
    """After the fit's choice: plain decode timed at 1 to 32 streams without the drafter,
    the draft length by batch from it, and that started again and kept."""
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=2, kv_reserve=1, speculator={"method": "mtp", "tokens": 3}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    timing = [a for a in f["attempts"] if a.get("curve")]
    assert len(timing) == 1 and set(timing[0]["curve"]) == {"1", "2", "4", "8", "16", "32"}
    assert timing[0]["plan"]["by_batch"] and "at once" in timing[0]["detail"]
    # Plain decode at the probe's depth too, each speedup against plain decode at its own.
    assert timing[0]["plain_deep"]["tokens_per_s"] and timing[0]["depth"]["speedup_deep"] > 0
    assert "plain decode" in timing[0]["detail"] and "x there" in timing[0]["detail"]
    plan = timing[0]["plan"]
    # The length asked for kept: here it pays at every batch, so nothing is scheduled.
    assert [s[2] for s in plan["schedule"]] == [3] and plan["by_batch"]["1"]["speedup"] > 1.1
    kept = store.get("Coder @ card0").config.option("speculative_config")
    assert kept["num_speculative_tokens"] == 3 and "num_speculative_tokens_per_batch_size" not in kept


async def test_a_schedule_this_vllm_will_not_start_falls_back_to_one_length(box, monkeypatch):
    """With a batch schedule this vLLM's MTP drafter fails its warmup (`_prefill` given
    `num_speculative_steps`): the length that pays alone, at every batch, instead."""
    c, store, app = box
    monkeypatch.setenv("FAKE_BATCH_COST", "0.3")
    monkeypatch.setenv("FAKE_SCHEDULE_FAILS", "1")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=4, kv_reserve=1, speculator={"method": "mtp"}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    [timing] = [a for a in f["attempts"] if a.get("curve")]
    ks = [s[2] for s in timing["plan"]["schedule"]]
    assert len(ks) > 1, timing["plan"]                       # it varies by batch
    kept = store.get("Coder @ card0").config.option("speculative_config")
    assert "num_speculative_tokens_per_batch_size" not in kept
    assert kept["num_speculative_tokens"] == timing["plan"]["by_batch"]["1"]["k"]
    assert any("not started so scheduled" in a["detail"] for a in f["attempts"])


def test_predictions_are_summarized_by_how_far_they_ran():
    """Each prediction a fit made of a start it then measured, by kind: a share of it for KV
    tokens and a speedup, points for a slowdown (the user, 2026-12-25)."""
    from vllm_untwisted import calibration as cal
    fits = [{"fitted_at": "2026-12-25T01", "model": "Org/M", "slot": "dual", "attempts": [
        {"n": 2, "predicted": {"kv_tokens": 100_000, "slowdown": 0.05}, "tokens": 90_000,
         "slowdown": 0.08},
        {"n": 5, "predicted": {"speedup": 1.6}, "speedup": 1.52},
        {"n": 1, "tokens": 50_000}]},                         # nothing predicted of it
        {"fitted_at": "2026-12-24T01", "attempts": [
            {"n": 3, "predicted": {"kv_tokens": 200_000}, "tokens": 210_000}]}]
    found = cal.pairs(fits)
    assert [(p["kind"], p["n"]) for p in found] == [
        ("kv_tokens", 2), ("slowdown", 2), ("speedup", 5), ("kv_tokens", 3)]
    s = cal.summary(found)
    assert s["kv_tokens"] == {"n": 2, "median": pytest.approx(-0.025), "spread": pytest.approx(0.075),
                              "off": 0, "unit": "share"}
    assert s["slowdown"]["median"] == pytest.approx(0.03) and s["slowdown"]["unit"] == "points"
    assert s["speedup"]["median"] == pytest.approx(-0.05) and s["speedup"]["off"] == 0
    # A spec start's slowdown is a placement costed, not a decode timed; a speedup scheduled
    # off was plain decode's.
    spec = cal.pairs([{"attempts": [
        {"n": 2, "predicted": {"slowdown": 0.19}, "slowdown": 0.02, "speculating": True},
        {"n": 5, "predicted": {"speedup": 0.53}, "speedup": 1.02,
         "plan": {"by_batch": {"1": {"k": 0, "speedup": 0.53}}}}]}])
    assert [p["kind"] for p in spec] == ["placement"]


async def test_a_fit_s_predictions_are_read_back_across_fits(box):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    got = (await c.get("/api/calibration", params={"model": "Org/M"})).json()
    assert got["summary"]["kv_tokens"]["n"] >= 1
    assert got["pairs"][0]["slot"] == "card0" and got["pairs"][0]["model"] == "Org/M"
    assert (await c.get("/api/calibration", params={"slot": "card1"})).json()["pairs"] == []


async def test_a_scheduled_speculator_says_its_speedup_predicted_and_measured(box, monkeypatch):
    c, store, app = box
    monkeypatch.setenv("FAKE_BATCH_COST", "0.3")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=4, kv_reserve=1, speculator={"method": "mtp"}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    [again] = [a for a in f["attempts"] if (a.get("predicted") or {}).get("speedup")]
    assert again["speedup"] and "measured alone" in again["detail"]
    got = (await c.get("/api/calibration")).json()
    assert got["summary"]["speedup"]["n"] == 1


async def test_a_block_drafter_drafts_its_whole_block_and_verifies_the_schedule_s(box, monkeypatch):
    """Its whole block drafted, which costs what part of it would; the length the plan finds
    best verified of it at each batch, one stream included (the user, 2026-12-26)."""
    import json as j
    c, store, app = box
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    doc = {**j.loads(row[1]), "spec_models": [{"method": "dflash", "model": "org/m-dflash",
                                               "num_speculative_tokens": 7}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_BATCH_COST", "0.3")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=4, kv_reserve=1, speculator={"method": "dflash", "model": "org/m-dflash"}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    [timing] = [a for a in f["attempts"] if a.get("curve")]
    kept = store.get("Coder @ card0").config.option("speculative_config")
    assert kept["num_speculative_tokens"] == 7                     # the whole block, drafted
    assert timing["plan"]["by_batch"]["1"]["k"] < 7                 # a shorter one verified
    # As the plan kept says -- planned again from both steps, where the first missed.
    [held] = [a for a in f["attempts"] if "kept, scheduled" in a["detail"]][-1:]
    assert kept["num_speculative_tokens_per_batch_size"] == held["plan"]["schedule"]


def test_a_drafter_s_length_is_what_it_declares():
    """Its speculators config's proposal, the most explicit; else its block -- a DFlash block
    an anchor and its masks, a DSpark block all drafts; else nothing declared (the user,
    2026-12-26): the catalogue's lengths are recipes' own tests."""
    from vllm_untwisted.speculation import declared_draft
    assert declared_draft({"block_size": 8, "speculators_config": {"proposal_methods": [
        {"speculative_tokens": 7}]}}, "dflash") == 7
    assert declared_draft({"dflash_config": {"block_size": 8}}, "dflash") == 7
    assert declared_draft({"block_size": 16}, "dflash") == 15
    assert declared_draft({"block_size": 7}, "dspark") == 7
    assert declared_draft({}, "mtp") is None and declared_draft(None, "eagle") is None


def test_a_block_drafter_s_drafting_and_verify_are_told_apart_by_two_steps():
    """One step can not say what is drafting and what verifying, and put all of Qwen3.8-27B's
    DFlash2's 42 ms on verifying -- 25 ms predicted at five verified, 37.6 measured. With the
    scheduled start's step too: verifying a seventh of the curve's slope, 14 ms drafting
    (the user's refit, 2026-12-26)."""
    from vllm_untwisted import speculation as S
    timed = {1: 20.28, 2: 27.027, 4: 35.461, 8: 49.261, 16: 76.923, 32: 147.059}
    pp = [0.733, 0.493, 0.32, 0.2, 0.16, 0.107, 0.093, 0.08, 0.067, 0.04, 0.04, 0.027, 0.027,
          0.013, 0.013]
    one = S.plan(timed, pp, 80.6, "dflash", 4)
    two = S.plan(timed, pp, 80.6, "dflash", 4, second=(5, 37.57))
    assert two["draft_ms"] == pytest.approx(14, abs=1.5)
    assert two["verify_scale"] == pytest.approx(0.14, abs=0.03)
    # Alone, near enough the same at any length verified; what it was measured at, met --
    # and one step at the share measured so comes to near the same.
    assert two["by_batch"][1]["speedup"] == pytest.approx(1.65, abs=0.05)
    assert one["by_batch"][1]["speedup"] == pytest.approx(two["by_batch"][1]["speedup"], abs=0.1)


async def test_a_scheduled_speculator_short_of_free_context_takes_the_context_it_holds(
        box, monkeypatch):
    """A longer verify reserves more KV a request: started short of a context past the
    intent's floor -- free, the last priority -- it starts again at what it holds, the
    schedule kept, not given up (Qwen3.8-27B, 220,800 of 240,640, the user, 2026-12-26)."""
    import json as j
    c, store, app = box
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    doc = {**j.loads(row[1]), "spec_models": [{"method": "dflash", "model": "org/m-dflash",
                                               "num_speculative_tokens": 7}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_BATCH_COST", "0.3")
    monkeypatch.setenv("FAKE_SCHEDULE_KV_TOKENS", "100000")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, concurrency=4, kv_reserve=1, speculator={"method": "dflash", "model": "org/m-dflash"}))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert any("started again at " in a["detail"] and " context" in a["detail"]
               for a in f["attempts"])
    kept = store.get("Coder @ card0").config
    assert kept.option("speculative_config").get("num_speculative_tokens_per_batch_size")
    assert req.context <= kept.option("max_model_len") < 262144


async def test_a_speculator_is_measured_without_thinking_unless_asked():
    """A thought stream's note-taking is a drafter's easiest text, and how much there is is the
    model's whim: every request measured asks for none (the user, 2026-12-26)."""
    import json as j
    import httpx
    from vllm_untwisted import speculation as S
    sent = []

    def answer(request):
        sent.append(j.loads(request.content))
        return httpx.Response(200, text='data: {"choices": [], "usage": {"completion_tokens": 1}}\n\n'
                                         'data: [DONE]\n\n')
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer),
                                 base_url="http://x") as direct:
        await S.stream_reply(direct, "m", "hi", 8)
        await S.stream_reply(direct, "m", "hi", 8, thinking=True)
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    assert "chat_template_kwargs" not in sent[1]


def test_a_shorter_context_is_found_where_the_shortfall_comes_to_none():
    """A shorter context leaves fewer tokens too, where sliding windows are paged: each step by
    the shortfall alone closed half of it, and the fit ran out of steps a hair short (the
    user's refit, 2026-12-26). On the line through two starts, else twice one's."""
    one = [(235_520, 3_766)]
    assert fit.context_short_of_none(one) == 235_520 - 2 * 3_766 - fit.SLIDING_BLOCK_SLACK
    two = [(235_520, 3_766), (231_626, 1_731)]
    got = fit.context_short_of_none(two)
    assert 228_000 < got < 228_400          # where the line through them crosses none


async def test_an_intent_with_a_list_of_its_own_is_fitted_by_it(box):
    """Capped lexicographic, no bound but the floor (docs/design/priorities.md): 16-bit KV
    first takes 16-bit at the most context it holds, where the bounds' 200K floor took fp8;
    256K first takes fp8, which holds it."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("context", 32768), Priority("kv_precision", "auto"), Priority("context"))))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert (kept.option("kv_cache_dtype") or "auto") == "auto"
    assert 32768 <= kept.option("max_model_len") < 200_000
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("context", 262144), Priority("kv_precision"))))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("kv_cache_dtype") == "fp8" and kept.option("max_model_len") >= 262144 * 0.9


async def test_concurrency_in_a_list_is_reached_for_as_far_as_the_slot_holds(box):
    """Soft, as every item: four at once each with its own 128K can not be held on a slot
    whose fp8 holds 344K tokens -- four sharing a context's KV can, and are kept, rather than
    no fit or one at a time (the user, 2026-12-27). Two each with their own can be held."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("context", 131072), Priority("concurrency", {"sequences": 4, "kv_reserve": 4.0}),
        Priority("context"))))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("max_num_seqs") == 4 and kept.option("max_model_len") >= 131072
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("context", 131072), Priority("concurrency", {"sequences": 2, "kv_reserve": 2.0}),
        Priority("context"))))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert kept.option("max_num_seqs") == 2 and kept.option("max_model_len") >= 131072
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    held = [a for a in f["attempts"] if a["outcome"] == "fits"][-1]
    assert held["tokens"] >= 2 * kept.option("max_model_len")


async def test_a_list_s_first_start_holds_the_floor_and_is_told_the_list_s_reserve(box, monkeypatch):
    """Ornith-1.5-35B-A3B on single: rendered for the bounds, its first start was told a
    reserve of 1 where the list asked 1.5 -- and judged against 1.5, it was short, three times,
    and nothing fit (2026-12-28). Told the list's, and judged by the floor alone: a slot that
    holds the floor at one request is measured, and the list reached for from there."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    monkeypatch.setenv("FAKE_KV_TOKENS", "12000")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("concurrency", {"sequences": 4, "kv_reserve": 4.0}), Priority("context"))))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    first = f["attempts"][0]
    assert "EXL3_KV_RESERVE=4" in first["config_yaml"] and "max_num_seqs: 4" in first["config_yaml"]
    assert first["outcome"] in ("fits", "unchosen")          # held: measured, then reached from
    kept = store.get("Coder @ card0")
    assert kept is not None and kept.config.option("max_num_seqs") == 4
    assert kept.config.option("max_model_len") >= 8192


async def test_quality_in_a_list_is_soft_and_a_rule_only_names_the_lines(choosing):
    """With a list of its own, a rule's minimum is no filter: every rate its lines allow is a
    candidate, and quality is reached for as an item. 4.0bpw meets "at least 4" as well as
    6.0bpw, and the most context decides -- where the rule's "6 or more" took 6.0bpw alone."""
    from vllm_untwisted.priorities import Priority
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"), min_bits=6.0)
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("quality", 4.0, "bpw"), Priority("kv_precision", "auto"), Priority("context"))))
    events = await run_fit(c, app, slot="card0")
    quants = {p["quant"] for e in events if e.type == "fit.points" for p in e.data["points"]}
    assert {"EXL3@3.0bpw", "EXL3@4.0bpw", "EXL3@6.0bpw"} <= quants
    assert store.get("Coder @ card0").config.option("revision") == "4.0bpw"
    # Quality uncapped: the best there is, 6.0bpw.
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("quality", None, "bpw"), Priority("context"))))
    await run_fit(c, app, slot="card0")
    assert store.get("Coder @ card0").config.option("revision") == "6.0bpw"


async def test_a_fit_by_a_list_is_judged_by_the_list(choosing):
    """Not by the bounds or a rule's limits it no longer uses: what it kept, each item met
    or short; a changed list stales only an item the fit no longer meets; the floor stales
    as a bound (docs/design/priorities.md, "Judging a fit")."""
    from vllm_untwisted.priorities import Priority
    c, store, app = choosing
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"), min_bits=6.0)
    req = store.get_intent("Coder").requirements
    items = (Priority("quality", 4.0, "bpw"), Priority("kv_precision", "auto"), Priority("context"))
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=items))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == []                        # 4.0bpw, though the rule says 6 or more
    report = {m["n"]: m for m in f["items"]}
    assert report[1]["met"] is True and report[1]["achieved"] == 4.0
    assert report[2]["met"] is True and report[3]["met"] is None     # best: nothing to meet
    # Changed so an item is not met: stale; changed with every item met: a refit might do better.
    now = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(now, priorities=(
        Priority("quality", 6.0, "bpw"), Priority("context"))))
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert len(f["stale"]) == 1 and "item 1 (quality 6.0 bpw) is not met" in f["stale"][0]
    store.update_intent("Coder", requirements=dataclasses.replace(now, priorities=(
        Priority("quality", 3.0, "bpw"), Priority("context"))))
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["stale"] == [] and any("priorities changed" in b for b in f["improvable"])
    # The floor, a bound: raised past what it keeps, stale.
    store.update_intent("Coder", requirements=dataclasses.replace(now, floor_context=10**7))
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert any("the least kept is" in w for w in f["stale"])


def test_a_start_that_held_the_expert_cache_s_plan_says_nothing_of_memory():
    """Qwen3.6-35B-A3B, told a reserve of 1 where DFlash2's windows needed 2.4: 8,355 tokens
    at every quant, experts given the rest -- and fp8 predicted to hold none (2026-12-27).
    Short of its plan, the cache was squeezed: what it held is what memory allowed."""
    experts = {"experts_vram_gib": "6.1", "expert_kv_planned_gib": "0.64"}
    planned = fit.Attempt(1, "auto", 8.0, outcome=fit.SHORT, tokens=8355, kv_gib=0.64,
                          experts=dict(experts))
    assert fit.held_its_plan(planned)
    squeezed = dataclasses.replace(planned, kv_gib=0.40)
    assert not fit.held_its_plan(squeezed)
    assert not fit.held_its_plan(dataclasses.replace(planned, experts=None))


def test_a_kept_speculator_s_speedup_is_the_report_s_and_the_next_fit_s():
    """Measured where its scheduled start was probed, else as planned; a base start's own
    probe against its plain decode as predicted, before either -- and performance in the
    report its plain share times it."""
    planned = fit.Attempt(1, "fp8", 0.0, plan={"by_batch": {1: {"k": 3, "speedup": 1.42}}})
    assert fit.kept_speedup(planned) == 1.42
    assert fit.kept_speedup(dataclasses.replace(planned, speedup=1.51)) == 1.51
    off = fit.Attempt(1, "fp8", 0.0, plan={"by_batch": {"1": {"k": 0, "speedup": 1.0}}})
    assert fit.kept_speedup(off) is None                 # scheduled off alone: no gain
    probed = fit.Attempt(1, "fp8", 0.0, speculating=True,
                         speculation={"shallow": {"tokens_per_s": 75.0}})
    assert fit.probed_gain(probed, D.Estimate(20.0, 4.0, 16.0)) == 1.5
    assert fit.probed_gain(probed, None) is None
    from vllm_untwisted.priorities import Priority
    [m] = fit.items_met((Priority("performance", 0.9),),
                        {"slowdown": 0.30, "speedup": 1.5, "kv_cache_dtype": "fp8"})
    assert m["achieved"] == 1.05 and m["met"] and "speculator 1.5x" in m["achieved_said"]


def test_a_point_s_performance_is_said_with_its_speculator_s_part():
    """The Ornith-1.5-35B-A3B fit chose by 94% plain at 0.66x and said "~94% of base" --
    the placement alone (2026-12-28)."""
    from vllm_untwisted import choose as C
    sped = C.Point("fp8", 120832, True, slowdown=0.06, speedup=0.66)
    assert fit.performance_said(sped) == "~62% of base (~94% plain, its speculator 0.66x)"
    assert fit.performance_said(C.Point("fp8", 120832, True, slowdown=0.06)) == "~94% of base"


async def test_the_fit_chooses_a_speculator_only_where_the_list_gains_from_it(box, monkeypatch):
    """Each quant again with the model's own MTP head, an option of its own: never measured,
    provisioned a gain, so chosen where performance past plain decode is asked -- and then
    probed, its measured speedup kept with the fit. Where nothing asks for performance, the
    head is memory for nothing, and none is chosen (docs/design/priorities.md, step 5)."""
    from vllm_untwisted.priorities import Priority

    async def with_head(store, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        return facts(weights=6.0, layers=4, max_pos=262144, mtp=0.3)
    monkeypatch.setattr(F, "gather", with_head)
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, choose_speculator=True, priorities=(Priority("performance", 1.15), Priority("context"))))
    await run_fit(c, app, slot="card0")
    kept = store.get("Coder @ card0").config
    assert (kept.option("speculative_config") or {}).get("method") == "mtp"
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["kept"]["speculator"] == {"method": "mtp"} and f["kept"]["speedup"] > 1.15
    first = f["attempts"][0]
    assert "by its probe" in f["attempts"][1]["detail"]              # measured, not provisioned
    stale, _ = await judged(c, store, choose_speculator=False)
    assert stale == ["it runs a speculator the fit chose, and the intent no longer lets it choose"]
    assert "speculative_config" not in first["config_yaml"]          # the base is plain
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, choose_speculator=True, priorities=(Priority("context"),)))
    await run_fit(c, app, slot="card0")
    assert store.get("Coder @ card0").config.option("speculative_config") is None


async def test_a_speculator_slower_than_none_is_declined_for_plain_decode(box, monkeypatch):
    """Probed and found to lose -- Ornith-1.5-35B-A3B's DFlash2 came to 0.66x (2026-12-28):
    its points take what it measured, the plain option wins, and no drafter is kept."""
    from vllm_untwisted.priorities import Priority

    async def with_head(store, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        return facts(weights=6.0, layers=4, max_pos=262144, mtp=0.3)
    monkeypatch.setattr(F, "gather", with_head)
    monkeypatch.setenv("FAKE_SPEC_GAIN", "0.6")
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, choose_speculator=True, priorities=(Priority("performance", 1.15), Priority("context"))))
    await run_fit(c, app, slot="card0")
    assert store.get("Coder @ card0").config.option("speculative_config") is None
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    probed = [a for a in f["attempts"] if "by its probe" in a["detail"]]
    assert probed and probed[0]["speedup"] < 1.0
    assert "speculator" not in f["kept"]
    # And no longer chosen by the fit: nothing it chose is running, so nothing to go stale.
    stale, _ = await judged(c, store, choose_speculator=False)
    assert stale == []


async def test_a_chosen_speculator_that_pays_at_no_batch_is_left_out_of_what_is_kept(box, monkeypatch):
    """Probed a little over none at its best length, chosen -- and timed at every batch,
    scheduled at none: kept,
    its drafter would take VRAM for nothing. Started again without it, and that kept
    (the user, 2026-12-28)."""
    from vllm_untwisted.priorities import Priority

    async def with_head(store, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        return facts(weights=6.0, layers=4, max_pos=262144, mtp=0.3)
    monkeypatch.setattr(F, "gather", with_head)
    # Three drafted a loss, one a gain of about 6%: chosen, and short of what a draft must
    # pay to be scheduled (`speculation.PAYS_BY`).
    monkeypatch.setenv("FAKE_SPEC_GAIN", "0.9")
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, choose_speculator=True, priorities=(Priority("performance", 1.15), Priority("context"))))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    timing = [a for a in f["attempts"] if a.get("plan")]
    assert timing and not any(s[2] for s in timing[0]["plan"]["schedule"])
    assert store.get("Coder @ card0").config.option("speculative_config") is None
    assert f["attempts"][-1]["detail"].endswith("kept, without its speculator")
    assert "speculator" not in f["kept"] and "speculator" not in (f["kept"]["quant"] or {})


async def test_a_refit_keeps_the_fit_it_replaces_and_says_what_changed(box):
    """One generation back, without its engine lines or its own previous: what a refit
    changed, said in a line, and the fit it replaced to see beside it (the user,
    2026-12-28: an anomaly went with the record its refit overwrote)."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, priorities=(Priority("context", 32768), Priority("kv_precision", "auto"), Priority("context"))))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["previous"] is None or f["previous"]["kept"] is None or f["changes"]
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, priorities=(Priority("context", 262144), Priority("kv_precision"))))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    prev = f["previous"]
    assert prev["kept"]["kv_cache_dtype"] == "auto" and prev["config"] == "Coder @ card0"
    assert prev["attempts"] and all("log" not in a for a in prev["attempts"])
    assert any(ch.startswith("KV auto → fp8") for ch in f["changes"])
    assert any(ch.startswith("context ") for ch in f["changes"])
    assert [i["item"]["attribute"] for i in prev["items"]] == ["context", "kv_precision"]
    # One generation: the record it replaced keeps none of its own.
    row = store.get_fit(store.get_intent("Coder").id, f["slot_id"])
    assert "previous" not in row.doc["previous"]


def test_what_changed_is_said_only_where_it_moved():
    before = {"quant": {"quant": "EXL3", "revision": "6.00bpw"}, "kv_cache_dtype": "fp8",
              "context": 129024, "sequences": 4, "slowdown": 0.06}
    after = {**before, "quant": {"quant": "EXL3", "revision": "5.00bpw"}, "context": 193536,
             "speculator": {"method": "mtp"}, "speedup": 1.28}
    assert fit.changes(before, after) == [
        "EXL3@6.00bpw → EXL3@5.00bpw", "context 126K → 189K",
        "speculator none → mtp (its own head)", "performance 94% → 120%"]
    assert fit.changes(before, dict(before)) == []
    assert fit.changes(None, before) == ["nothing was kept before"]


async def test_a_speculator_s_backends_are_learned_across_fits(box, monkeypatch):
    """A drafter put on FlashInfer, found at a start and started again on Triton: a refit
    starts it on Triton at once -- not a start more each fit to find again what this
    software and card do (the user, 2026-12-28). Said where fits' learning is shown."""
    c, store, app = box
    [row] = store.db.execute("SELECT id, doc FROM catalogue WHERE name = 'Org/M'").fetchall()
    import json as j
    doc = {**j.loads(row[1]), "spec_models": [{"method": "dflash", "model": "org/m-dflash",
                                               "num_speculative_tokens": 7}]}
    store.db.execute("UPDATE catalogue SET doc = ? WHERE id = ?", (j.dumps(doc), row[0]))
    store.db.commit()
    monkeypatch.setenv("FAKE_DEFAULT_BACKEND", ",".join(
        f"{d}=FLASHINFER" for d in ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")))
    monkeypatch.setenv("FAKE_DRAFT_BACKEND", "FLASHINFER")
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(
        req, speculator={"method": "dflash", "model": "org/m-dflash"}))

    async def restarted() -> int:
        await run_fit(c, app, slot="card0")
        [f] = (await c.get("/api/intents/Coder/fits")).json()
        return sum("its drafter ran on FLASHINFER" in a["detail"] for a in f["attempts"])
    assert await restarted() >= 1
    assert await restarted() == 0
    assert store.get("Coder @ card0").config.option("speculative_config")["attention_backend"] \
        == "TRITON_ATTN"
    known = (await c.get("/api/learned", params={"model": "Org/M"})).json()
    [scope] = [b for b in known["backend"] if b["speculation"]]
    assert scope["speculation"]["drafters"]["org/m-dflash"]["seen"]


def test_a_type_is_learned_refused_only_from_a_plain_start_made_to_measure():
    """LFM3-1.7B: its batch schedule failed on its mamba layers, at fp8 on one slot and nvfp4
    on another -- and each was learned as that type refused, until no type was left
    (2026-12-28). vLLM's own word against a type still counts, whatever started."""
    held = fit.Attempt(1, "fp8", 0.0, outcome=fit.FITS, tokens=100_000, quant="q")
    scheduled = fit.Attempt(2, "nvfp4", 0.0, outcome=fit.FAILED, quant="q", speculating=True,
                            purpose="scheduling its speculator", detail="exited with code 1")
    plain = fit.Attempt(3, "auto", 0.0, outcome=fit.FAILED, quant="q", detail="exited with code 1")
    said = fit.Attempt(4, "turboquant_4bit_nc", 0.0, outcome=fit.FAILED, quant="q",
                       speculating=True, refused_kv=True, detail="no attention backend")
    assert set(fit.refusals([held, scheduled, plain, said])) == {"auto", "turboquant_4bit_nc"}


async def test_a_rule_whose_every_type_is_refused_says_so_and_does_not_fail(choosing, monkeypatch):
    """Every KV type refused on the first quant: the next quant has nothing it may start,
    and a fit said "list index out of range" (LFM3-1.7B on single, 2026-12-28)."""
    c, store, app = choosing
    monkeypatch.setenv("FAKE_REFUSE_DTYPE", "auto,fp8,int8_per_token_head,turboquant_4bit_nc,nvfp4")
    by_bits(store, context=32768, prefer=("quality",), min_bits=3.0)
    events = await run_fit(c, app, slot="card0")
    [done] = [e for e in events if e.type == "fit.done"]
    assert not done.data.get("error"), done.data["error"]
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["config"] is None


async def test_throughput_mode_is_the_concurrency_item_s_once_it_is_met(box):
    """Asked of the item, and two at once met: throughput mode -- below the four past which
    it is always on. Not asked: off at two (the user, 2026-12-30)."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    req = store.get_intent("Coder").requirements
    for asked, mode in ((True, "throughput"), (False, None)):
        store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
            Priority("concurrency", {"sequences": 2, "kv_reserve": 1.0, "throughput": asked}),
            Priority("context"))))
        await run_fit(c, app, slot="card0")
        kept = store.get("Coder @ card0").config
        assert kept.option("max_num_seqs") == 2 and kept.option("performance_mode") == mode
        [f] = (await c.get("/api/intents/Coder/fits")).json()
        conc = next(i for i in f["items"] if i["item"]["attribute"] == "concurrency")
        assert conc["met"] and ("throughput mode" in conc["achieved_said"]) == asked


async def test_a_fit_takes_the_slot_s_preview_as_its_first_start(box):
    """Previewed just before fitting, the same requirements: the preview's start is the
    fit's base -- not measured again. Another slot, never previewed, starts its own (the
    user, 2026-12-30)."""
    c, store, app = box
    items = [{"attribute": "context", "target": 32768}, {"attribute": "context", "best": True}]
    sid = await survey(c, app, priorities=items)
    previewed = app.state.surveys[sid]
    assert previewed["state"] == "done" and previewed["base_attempt"] is not None
    store.update_intent("Coder", requirements=Requirements.from_doc(previewed["requirements"]))
    runs = len(store.db.execute("SELECT id FROM runs").fetchall())
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    first = f["attempts"][0]
    assert first["detail"].startswith("172,032 tokens of KV cache, 8,192 needed; measured by this slot's preview")
    assert store.get("Coder @ card0") is not None
    # One start fewer than a fit makes from nothing: the preview's is not made again.
    made = len(store.db.execute("SELECT id FROM runs").fetchall()) - runs
    assert made == len([a for a in f["attempts"] if a["n"] > 0]) - 1
    await run_fit(c, app, slot="card1")
    fits = (await c.get("/api/intents/Coder/fits")).json()
    other = next(x for x in fits if x["slot"] == "card1")
    assert "preview" not in other["attempts"][0]["detail"]


async def test_an_edit_s_list_is_previewed_against_each_slot_s_fit_without_a_start(box):
    """Fitted for context first, then asked 16-bit KV before it: each slot's grid chosen
    from again, no start -- what it would keep, each item met or short, and what changes
    (the user, 2026-12-30)."""
    from vllm_untwisted.priorities import Priority
    c, store, app = box
    req = store.get_intent("Coder").requirements
    store.update_intent("Coder", requirements=dataclasses.replace(req, priorities=(
        Priority("context", 262144), Priority("kv_precision"))))
    await run_fit(c, app, slot="card0")
    [f] = (await c.get("/api/intents/Coder/fits")).json()
    assert f["kept"]["kv_cache_dtype"] == "fp8"
    runs = len(store.db.execute("SELECT id FROM runs").fetchall())
    edited = [{"attribute": "context", "target": 32768}, {"attribute": "kv_precision", "target": "auto"},
              {"attribute": "context", "best": True}]
    r = await c.post("/api/intents/Coder/fits/preview", json={"priorities": edited})
    assert r.status_code == 200, r.text
    [row] = r.json()
    assert row["choice"]["kv_cache_dtype"] == "auto"
    assert "KV fp8 → auto" in row["changes"] and any(ch.startswith("context ") for ch in row["changes"])
    assert [i["met"] for i in row["items"]] == [True, True, None]
    assert row["beyond"] is None
    # Past the concurrency it predicted: said, not guessed.
    more = edited[:1] + [{"attribute": "concurrency", "target": {"sequences": 16}}] + edited[2:]
    [row] = (await c.post("/api/intents/Coder/fits/preview", json={"priorities": more})).json()
    assert "no more than" in row["beyond"]
    bad = await c.post("/api/intents/Coder/fits/preview", json={"priorities": edited[:1]})
    assert bad.status_code == 422
    assert len(store.db.execute("SELECT id FROM runs").fetchall()) == runs


def test_a_measured_miss_corrects_the_grid_s_other_predictions():
    """Laguna-S on single: tq4 at 464K predicted 49%, measured 46% -- then nvfp4 at the same
    context predicted 52%, measured 45%, and no shorter context that met the 50% asked was
    tried (2026-12-30). Each slowdown scaled by the miss: a point with few misses moves
    little, the measured not at all."""
    from vllm_untwisted import choose as C
    near = C.Point("nvfp4", 464896, True, slowdown=0.48)
    short = C.Point("turboquant_4bit_nc", 262144, True, slowdown=0.10)
    held = C.Point("auto", 24576, True, slowdown=0.29, measured=True)
    got = fit.corrected([near, short, held], 0.4892, 0.5412)
    assert got[0].slowdown == pytest.approx(0.48 * 0.5412 / 0.4892)
    assert got[1].slowdown == pytest.approx(0.1106, abs=1e-3)
    assert got[2] is held
    # Better than predicted: corrected the other way; a hair either way, left be.
    assert fit.corrected([near], 0.437, 0.383)[0].slowdown < 0.48
    assert fit.corrected([near], 0.50, 0.505) == [near]
    assert fit.corrected([near], 0.01, 0.30) == [near]           # nothing to miss


def test_a_backend_s_scratch_is_priced_apart_from_its_workspace():
    """Laguna-S on dual: 16-bit at 24K came to 15.04 GiB of memory accounted, ManifoldKV at
    1M to 13.01 -- learned as 2.03 GiB of backend, and charged at every length, where 1.9 of
    it is a bf16 scratch of the whole context (2026-12-30). The scratch taken out, what is
    left is the backend's own: a few hundredths."""
    def start(n, dtype, context, consumed, free):
        return fit.Attempt(n, dtype, 0.0, context=context, backend="MANIFOLD_4B4B" if dtype.startswith("manifold")
                           else "FLASH_ATTN", memory={"consumed_memory_gib": consumed, "peak_activation_gib": 0.26,
                                                       "cudagraph_memory_gib": 0.09, "warmup_free_gib": free})
    starts = [start(1, "auto", 24576, 2.27, 12.68), start(2, "manifold_4b4b", 1048576, 2.78, 10.14)]
    assert fit.backend_costs(starts)["manifold_4b4b"] == pytest.approx(2.03)
    scratch = lambda d, ctx: (2.0 * ctx / 1048576) if d.startswith("manifold") else 0.0  # noqa: E731
    assert fit.backend_costs(starts, scratch=scratch)["manifold_4b4b"] == pytest.approx(0.03, abs=0.01)
