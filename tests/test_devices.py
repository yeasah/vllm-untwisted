"""The cards as devices, by UUID, and the watch on their memory: least and most free since a
reset, and the most used that our engines' budgets do not account for."""

import httpx
import pytest

from vllm_untwisted import devices as V
from vllm_untwisted.placement import Gpu

CARD = "GPU-aaaa"


def s(used, free, total=16.0, uuid=CARD):
    return V.Sample(uuid, used, free, total)


def test_the_watch_keeps_the_extremes_and_what_was_not_ours():
    w = V.Watch()
    w.record([s(1.0, 15.0)], {})
    w.record([s(9.0, 7.0)], {CARD: 8.0})          # an engine of ours, at its budget
    w.record([s(11.5, 4.5)], {CARD: 8.0})         # and something else's 2.5 on top
    seen = w.cards[CARD]
    assert (seen.min_free_gib, seen.max_free_gib) == (4.5, 15.0)
    assert seen.unexpected_gib == 3.5 and seen.max_unexpected_gib == 3.5
    w.reset()
    seen = w.cards[CARD]
    assert (seen.min_free_gib, seen.max_free_gib, seen.max_unexpected_gib) == (4.5, 4.5, 3.5)
    w.record([s(2.0, 14.0)], {})
    assert (w.cards[CARD].min_free_gib, w.cards[CARD].max_free_gib) == (4.5, 14.0)


def test_what_was_seen_survives_a_restart():
    w = V.Watch()
    w.record([s(1.0, 15.0)], {})
    again = V.Watch()
    again.restore(CARD, w.cards[CARD].to_doc())
    assert again.cards[CARD].max_free_gib == 15.0


def test_a_device_is_remembered_with_what_the_person_set(tmp_path):
    from vllm_untwisted.store import Store
    with Store(tmp_path / "s.db") as store:
        store.saw_device(CARD, "RTX", 15.93, 0)
        store.set_capacity(CARD, 12.0)
        store.saw_device(CARD, "RTX", 15.93, 1)       # moved: what was set stays
        doc = store.devices()[CARD]
        assert (doc["index"], doc["capacity_gib"]) == (1, 12.0)
        with pytest.raises(ValueError, match="at most"):
            store.set_capacity(CARD, 20.0)


@pytest.fixture
async def api(tmp_path):
    from vllm_untwisted.api import create_app
    from vllm_untwisted.api.app import watch_once
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store
    store = Store(tmp_path / "s.db")
    gpus = [Gpu(0, 15.93, "RTX", CARD), Gpu(1, 15.93, "RTX", "GPU-bbbb")]
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=gpus), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c, app, lambda samples: watch_once(app, samples)
    store.close()


async def test_the_devices_say_what_each_card_is_and_has_done(api):
    c, app, sample = api
    sample([s(1.0, 14.9), s(0.5, 15.4, uuid="GPU-bbbb")])
    sample([s(4.0, 11.9), s(0.5, 15.4, uuid="GPU-bbbb")])
    d = (await c.get("/api/devices")).json()
    card = next(x for x in d["devices"] if x["uuid"] == CARD)
    assert (card["present"], card["index"], card["capacity_gib"]) == (True, 0, None)
    assert (card["watch"]["min_free_gib"], card["watch"]["max_free_gib"]) == (11.9, 14.9)
    assert card["watch"]["max_unexpected_gib"] == 4.0      # nothing of ours runs
    r = await c.patch(f"/api/devices/{CARD}", json={"capacity_gib": 11.5})
    assert r.status_code == 200 and r.json()["capacity_gib"] == 11.5
    assert (await c.patch("/api/devices/GPU-none", json={"capacity_gib": 1})).status_code == 404
    await c.post("/api/devices/watch/reset", json={"uuid": CARD})
    card = next(x for x in (await c.get("/api/devices")).json()["devices"] if x["uuid"] == CARD)
    assert card["watch"]["max_free_gib"] == 11.9


async def test_a_cards_space_changed_says_its_slots_changed(api):
    """Its slots' budgets move with it, and fits judged by them: a page showing them is told
    at once, as it is of a share changed -- not left saying fitted until a reload."""
    c, app, _ = api
    async with app.state.events.subscribe() as queue:
        await c.patch(f"/api/devices/{CARD}", json={"capacity_gib": 11.5})
        seen = [queue.get_nowait().type for _ in range(queue.qsize())]
    assert "slots.changed" in seen


# -- slots as shares of named cards ----------------------------------------------------------

def manager_with(tmp_path, gpus=None, slots=()):
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store
    store = Store(tmp_path / "m.db")
    for add in slots:
        add(store)
    gpus = gpus if gpus is not None else [Gpu(0, 15.93, "RTX", CARD),
                                          Gpu(1, 15.93, "RTX", "GPU-bbbb")]
    return store, Manager(store, fingerprint={}, reap_orphans=False, gpus=gpus)


def test_a_share_of_named_cards_is_resolved_against_the_cards_here(tmp_path):
    store, m = manager_with(tmp_path, slots=[
        lambda s: s.add_share_slot("half", [CARD], 0.5),
        lambda s: s.add_share_slot("pair", [CARD, "GPU-bbbb"], 0.25)])
    by = {s.name: s for s in m.slots()}
    assert (by["half"].gpus, by["half"].vram_gib) == ((0,), 7.96)
    assert (by["pair"].gpus, by["pair"].vram_gib) == ((0, 1), 3.98)
    # The card's space, set smaller -- a card something else uses -- and the share follows.
    store.set_capacity(CARD, 12.0)
    assert {s.name: s for s in m.slots()}["half"].vram_gib == 6.0
    # A card moved to another index: the slot follows it.
    _, moved = manager_with(tmp_path, gpus=[Gpu(0, 15.93, "RTX", "GPU-bbbb"),
                                            Gpu(1, 15.93, "RTX", CARD)])
    assert {s.name: s for s in moved.slots()}["half"].gpus == (1,)


def test_a_slot_whose_card_is_gone_is_unusable_and_says_why(tmp_path):
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("half", [CARD], 0.5)])
    _, gone = manager_with(tmp_path, gpus=[Gpu(0, 15.93, "RTX", "GPU-bbbb")])
    assert gone.slots() == [] or all(s.name != "half" for s in gone.slots())
    [half] = gone.all_slots()
    assert "not present" in half.unusable and "RTX" in half.unusable


def test_a_slot_defined_by_index_becomes_a_share_of_the_card_it_named(tmp_path):
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_slot("card1", [1], 7.5)])
    [card1] = m.all_slots()
    assert card1.devices == ("GPU-bbbb",) and card1.share == pytest.approx(7.5 / 15.93, abs=1e-4)
    assert card1.gpus == (1,) and card1.vram_gib == pytest.approx(7.5, abs=0.01)


def test_an_engine_on_a_shared_card_starts_with_what_is_free_or_not_at_all(tmp_path):
    """Every engine of a half-card slot is the half less its own start's overhead; one that
    finds a little less free starts a little smaller; one that finds much less, does not."""
    from vllm_untwisted.manager import NoRoom
    from vllm_untwisted.engine import EngineConfig
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("half", [CARD], 0.5)])
    [half] = m.slots()
    cfg = EngineConfig(name="c", options={"model": "m"})
    m.free_now = lambda: {CARD: 15.5}
    util, before = m._headroom(cfg, half)
    assert util == pytest.approx((7.965 - 0.6) / 15.93, abs=0.002) and before == {CARD: 15.5}
    m.free_now = lambda: {CARD: 7.4}                   # the other half, and its overhead
    smaller, _ = m._headroom(cfg, half)
    assert smaller < util and smaller * 15.93 == pytest.approx(7.4 - 0.6, abs=0.02)
    m.free_now = lambda: {CARD: 4.0}                   # something else holds most of it
    with pytest.raises(NoRoom, match="has 4.0 GiB free now"):
        m._headroom(cfg, half)


def test_what_a_start_costs_its_card_is_learned(tmp_path):
    from types import SimpleNamespace
    store, m = manager_with(tmp_path)
    m._learn_overhead(SimpleNamespace(free_before={CARD: 15.5}), {"memory_free_gib": "15.02"})
    assert store.observation(f"overhead:{CARD}")["gib"] == 0.48
    m._learn_overhead(SimpleNamespace(free_before={CARD: 15.5}), {"memory_free_gib": "15.2"})
    assert store.observation(f"overhead:{CARD}")["gib"] == 0.48      # the larger is kept


async def test_slots_are_made_edited_and_removed_over_the_api(api):
    c, app, sample = api
    r = await c.post("/api/slots", json={"name": "half", "devices": [CARD], "share": 0.5})
    assert r.status_code == 201, r.text
    assert (r.json()["vram_gib"], r.json()["gpus"]) == (7.96, [0])
    app.state.store.saw_device("GPU-big", "RTX 4090", 23.6, 7)
    bad = await c.post("/api/slots", json={"name": "odd", "devices": [CARD, "GPU-big"]})
    assert bad.status_code == 422 and "alike" in bad.json()["detail"]
    gone = await c.post("/api/slots", json={"name": "big", "devices": ["GPU-big"]})
    assert gone.json()["unusable"].startswith("RTX 4090")
    r = await c.patch("/api/slots/half", json={"name": "quarter", "share": 0.25})
    assert (r.json()["name"], r.json()["vram_gib"]) == ("quarter", 3.98)
    assert (await c.delete("/api/slots/quarter")).status_code == 204


async def test_an_engine_windows_is_paging_is_said_and_kept_until_it_recovers(api):
    from types import SimpleNamespace
    from vllm_untwisted.api.app import _paging
    c, app, sample = api
    engine = SimpleNamespace(paging=None)
    app.state.manager.engines["run_1"] = engine
    async with app.state.events.subscribe() as queue:
        _paging(app, "run_1", "(EngineCore pid=7) WARNING [wddm_budget.py:150] WDDM budget "
                              "exceeded: this process holds 15.20 GiB of VRAM against a budget "
                              "of 14.80 GiB (+0.40 GiB over). Windows is paging...")
        assert engine.paging.startswith("WDDM budget exceeded")
        _paging(app, "run_1", "INFO an ordinary line")
        assert engine.paging is not None
        _paging(app, "run_1", "WDDM budget recovered after 12 s (worst +0.40 GiB over): ...")
        assert engine.paging is None
        said = []
        while not queue.empty():
            e = queue.get_nowait()
            if e.type == "engine.paging":
                said.append(e.data["paging"] is not None)
    assert said == [True, False]


def test_an_engine_started_in_a_share_slot_by_name_gets_its_cards(tmp_path):
    from vllm_untwisted.engine import EngineConfig
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("quarter", ["GPU-bbbb"], 0.25)])
    store.add(EngineConfig(name="small", options={"model": "m"}))
    first = m.reserve("small", slot="quarter")
    m.engines[first.id] = first
    assert first.slot.gpus == (1,) and first.utilization == pytest.approx((3.98 - 0.6) / 15.93, abs=0.002)
    # A second in the same slot: it is a template, and the card holds four.
    second = m.reserve("small", slot="quarter")
    assert second.slot.gpus == (1,)


def test_a_share_is_of_the_card_as_vllm_reads_it_once_a_start_has_said(tmp_path):
    from types import SimpleNamespace
    from vllm_untwisted.engine import EngineConfig
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("quarter", ["GPU-bbbb"], 0.25)])
    [quarter] = m.slots()
    cfg = EngineConfig(name="c", options={"model": "m"})
    m._learn_overhead(SimpleNamespace(slot=quarter, free_before={"GPU-bbbb": 15.52}),
                      {"memory_free_gib": "15.31", "memory_total_gib": "15.52"})
    util, _ = m._headroom(cfg, quarter)
    # The budget less the measured 0.21, over vLLM's 15.52: what it multiplies by.
    assert util * 15.52 == pytest.approx(3.98 - 0.21, abs=0.02)


def test_the_watch_says_what_is_held_always_usually_and_at_most():
    w = V.Watch()
    for used in [0.4] * 90 + [2.0] * 8 + [6.0] * 2:   # the driver; a desktop; a game, once
        w.record([s(used, 15.93 - used)], {})
    doc = w.cards[CARD].to_doc()
    assert (doc["min_unexpected_gib"], doc["max_unexpected_gib"]) == (0.4, 6.0)
    assert doc["p95_unexpected_gib"] == 2.1            # 2.0, to its bin


def test_our_engines_in_transit_are_kept_out_of_what_else_uses_a_card():
    """Loading a model spikes past its budget; that is ours, not a tenant's -- kept, apart."""
    w = V.Watch()
    w.record([s(0.4, 15.5)], {})                                # the driver, always
    w.record([s(9.0, 6.9)], {CARD: 4.0}, settling={CARD})       # ours, loading: 4.6 over
    w.record([s(4.3, 11.6)], {CARD: 4.0})                       # ours, ready, in budget
    doc = w.cards[CARD].to_doc()
    assert doc["max_unexpected_gib"] == 0.4                     # the safe band is untouched
    assert doc["max_settling_over_gib"] == 4.6
    assert doc["min_free_gib"] == 11.6                          # and so is the free history


def test_a_card_settles_while_an_engine_starts_and_for_a_moment_after(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from vllm_untwisted import manager as M
    from vllm_untwisted.engine import EngineState
    from vllm_untwisted.store import Slot
    store, m = manager_with(tmp_path)
    slot = Slot("s", "s", (1,), 4.0)
    m.engines["e"] = SimpleNamespace(state=EngineState.STARTING, slot=slot, session=None)
    assert m.settling() == {"GPU-bbbb"}
    m.engines["e"].state = EngineState.READY
    assert m.settling() == set()
    m._forget(m.engines.pop("e"))
    assert m.settling() == {"GPU-bbbb"}
    monkeypatch.setattr(M, "SETTLE_SECONDS", 0.0)
    assert m.settling() == set()


def test_what_is_always_held_is_measured_only_where_none_of_ours_runs():
    """An engine seldom fills its budget, so with one running, used less budgets reads low."""
    w = V.Watch()
    w.record([s(0.41, 15.5)], {})
    w.record([s(3.91, 12.0)], {CARD: 3.86})              # ours holds 3.5 of its 3.86
    assert w.cards[CARD].to_doc()["min_unexpected_gib"] == 0.41


def test_what_an_engine_holds_is_measured_where_its_processes_are_listed(tmp_path):
    """Its processes are its session's; the driver says what each holds of a card, where it
    lists them in PIDs that are ours. Where it does not, its budget stands in."""
    import os
    from types import SimpleNamespace
    from vllm_untwisted.api.app import engine_usage
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted.store import Slot
    store, m = manager_with(tmp_path)
    me = os.getpid()
    sid = os.getsid(me)
    slot = Slot("s", "s", (1,), 4.0)
    cfg = EngineConfig(name="c", options={"model": "m", "gpu_memory_utilization": 0.25})
    from vllm_untwisted.engine import EngineState
    import time as t
    ready = EngineState.READY
    m.engines["listed"] = SimpleNamespace(id="listed", record=SimpleNamespace(pid=sid), slot=slot,
                                          launched=cfg, entry=SimpleNamespace(config=cfg), state=ready)
    m.engines["unlisted"] = SimpleNamespace(id="unlisted", record=SimpleNamespace(pid=999999999),
                                            slot=slot, launched=cfg, entry=SimpleNamespace(config=cfg),
                                            state=ready)
    # Starting, its process not listed yet: what its card lost since it was placed -- and how
    # long it has said nothing. One waiting on the network has lost the card nothing.
    m.engines["starting"] = SimpleNamespace(id="starting", record=None, slot=slot, launched=cfg,
                                            entry=SimpleNamespace(config=cfg),
                                            state=EngineState.STARTING,
                                            free_before={"GPU-bbbb": 10.4},
                                            downloading=None,
                                            last_output=t.monotonic() - 90)
    samples = [V.Sample("GPU-bbbb", 6.0, 9.9, 15.93, 50.0, 100.0, 60.0, {me: 3.5})]
    got = engine_usage(m, samples)
    assert got["listed"]["vram"] == {"GPU-bbbb": 3.5} and got["listed"]["vram_source"] == "measured"
    assert got["listed"]["host_gib"] > 0                       # this very process's memory
    assert got["unlisted"]["vram_source"] == "budget"
    assert got["unlisted"]["vram"]["GPU-bbbb"] == pytest.approx(0.25 * 15.93, abs=0.01)
    assert got["starting"]["vram_source"] == "starting"
    assert got["starting"]["vram"]["GPU-bbbb"] == pytest.approx(0.5)            # not its budget
    assert 89 <= got["starting"]["quiet_seconds"] <= 92 and got["listed"]["quiet_seconds"] is None


def test_a_slot_of_any_one_card_runs_on_whichever_is_here_and_free(tmp_path):
    from vllm_untwisted.engine import EngineConfig
    store, m = manager_with(tmp_path, slots=[
        lambda s: s.add_share_slot("either", [CARD, "GPU-bbbb"], 0.5, any_of=True)])
    [either] = m.slots()
    assert (either.gpus, either.vram_gib, either.any_of) == ((0, 1), 7.96, True)
    store.add(EngineConfig(name="small", options={"model": "m"}))
    first = m.reserve("small", slot="either")
    m.engines[first.id] = first
    second = m.reserve("small", slot="either")
    assert (first.slot.gpus, second.slot.gpus) == ((0,), (1,))
    assert m._sized(first.entry.config, first.slot).env["CUDA_VISIBLE_DEVICES"] == "0"
    # One of its cards gone: it runs on the other, rather than not at all.
    _, half_here = manager_with(tmp_path, gpus=[Gpu(0, 15.93, "RTX", "GPU-bbbb")])
    [left] = half_here.slots()
    assert (left.gpus, left.unusable) == ((0,), None)


async def test_a_slot_of_any_one_card_wants_the_same_card(api):
    c, app, sample = api
    r = await c.post("/api/slots", json={"name": "either", "devices": [CARD, "GPU-bbbb"],
                                         "share": 0.5, "any_of": True})
    assert r.status_code == 201 and r.json()["any_of"] is True, r.text
    app.state.store.saw_device("GPU-other", "RTX 5070", 15.93, 7)
    bad = await c.post("/api/slots", json={"name": "mixed", "devices": [CARD, "GPU-other"],
                                           "any_of": True})
    assert bad.status_code == 422 and "same card" in bad.json()["detail"]
    r = await c.patch("/api/slots/either", json={"any_of": False})
    assert r.json()["any_of"] is False and r.json()["share"] == 0.5


async def test_what_vllm_sees_of_a_card_is_learned_without_a_start(tmp_path, monkeypatch):
    """A CUDA context on each card says the total vLLM will multiply by -- once, for the
    cards nothing has said it of yet; a start's own report is not overwritten."""
    from vllm_untwisted import engine_env
    store, m = manager_with(tmp_path)
    store.observe("card:GPU-bbbb", {"total_gib": 15.5})          # from a start, earlier
    asked = []

    async def probe(script, request, launcher, timeout=0):
        asked.append(script)
        return {"cards": {CARD: 15.52, "GPU-bbbb": 15.52, "GPU-elsewhere": 23.5}}
    monkeypatch.setattr(engine_env, "run", probe)
    assert await m.learn_cards(("vllm",)) == [CARD]
    assert [g.total_gib for g in m.as_vllm_sees()] == [15.52, 15.5]
    assert await m.learn_cards(("vllm",)) == [] and len(asked) == 1   # all known: no probe

    async def broken(*a, **kw):
        raise engine_env.EngineEnvError("no interpreter")
    store.db.execute("DELETE FROM observations")
    monkeypatch.setattr(engine_env, "run", broken)
    assert await m.learn_cards(("vllm",)) == []


def test_a_whole_card_slot_is_budgeted_at_what_vllm_sees_of_it(tmp_path):
    """15.93 GiB by NVML, 15.52 to vLLM: a model the larger figure fits does not fit the
    smaller -- Gemma 4 26B at 4.10bpw estimated a fit, and was refused twice (2026-12-04)."""
    from test_render import MODEL, QUANT, facts, req
    from vllm_untwisted import render as R
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("card", [CARD], 1.0)])
    [card] = m.slots()
    f = facts(weights=14.4, experts=11.0, layers=4)    # 15.7 GiB needed: between the two
    want = req(context=8192)
    [nvml] = [c for c in R.render("n", want, MODEL, QUANT, f, card, m.gpus)
              if not c.config.option("kv_cache_dtype")]
    assert nvml.fits
    store.observe(f"card:{CARD}", {"total_gib": 15.52})
    [seen] = [c for c in R.render("n", want, MODEL, QUANT, f, card, m.as_vllm_sees())
              if not c.config.option("kv_cache_dtype")]
    assert seen.estimate.budget == pytest.approx(15.52 * 2**30)
    assert not seen.fits


def test_under_a_hard_cap_a_share_is_not_shrunk_by_what_a_start_costs(tmp_path):
    """The context, once outside every budget, is inside it: a share is its share."""
    from types import SimpleNamespace
    from vllm_untwisted.engine import EngineConfig
    store, m = manager_with(tmp_path, slots=[lambda s: s.add_share_slot("quarter", ["GPU-bbbb"], 0.25)])
    [quarter] = m.slots()
    cfg = EngineConfig(name="c", options={"model": "m"})
    m._learn_overhead(SimpleNamespace(slot=quarter, free_before={"GPU-bbbb": 15.52}),
                      {"memory_free_gib": "15.31", "memory_total_gib": "15.52"})
    before, _ = m._headroom(cfg, quarter)
    assert before * 15.52 == pytest.approx(3.98 - 0.21, abs=0.02)
    m.hard_budget = True
    capped, _ = m._headroom(cfg, quarter)
    assert capped * 15.52 == pytest.approx(3.98, abs=0.02)


def test_a_reset_with_ours_on_the_card_keeps_what_it_holds_always():
    """Reset while an engine ran, the floor it reads -- used less its budget -- became what
    the card holds always: 0.1 GiB of a card that holds 0.4 (2026-12-11)."""
    w = V.Watch()
    w.record([s(0.41, 15.5)], {})                        # idle: the driver and desktop
    w.record([s(5.6, 10.3)], {CARD: 15.5})               # ours, holding 5.6 of its 15.5
    assert w.cards[CARD].to_doc()["unexpected_gib"] == 0.41   # at least what it holds always
    w.reset()
    doc = w.cards[CARD].to_doc()
    assert doc["min_unexpected_gib"] == 0.41 and doc["unexpected_gib"] == 0.41
    # Ours a little over its budget: the floor reads above what is held always, and the
    # reset still keeps that.
    w.record([s(16.0, 0.0)], {CARD: 15.3})
    w.reset()
    assert w.cards[CARD].to_doc()["min_unexpected_gib"] == 0.41
    # Reset idle, what it holds now is what it holds always.
    w.record([s(0.6, 15.3)], {})
    w.reset()
    assert w.cards[CARD].to_doc()["min_unexpected_gib"] == 0.6


def test_with_no_slots_the_whole_box_is_the_space_for_the_appliance(tmp_path):
    """NVML's whole card is never free: the default slot is each card's space for the
    appliance, where it is set, else what vLLM sees of it."""
    store, m = manager_with(tmp_path)
    store.observe(f"card:{CARD}", {"total_gib": 15.52})
    store.observe("card:GPU-bbbb", {"total_gib": 15.52})
    [box] = m.slots()
    assert box.vram_gib == 15.52
    store.set_capacity(CARD, 10.0)
    [box] = m.slots()
    assert box.vram_gib == 10.0


def test_a_card_nobody_has_set_gets_a_margin_off_what_others_hold():
    """An appliance on a 12 GiB card under WSL counted all of it as its own, the desktop's
    1.3 GiB and all (the user, 2026-12-20): a first-seen card's space is its total less what
    others hold on it then, and 5% of it -- no less than half a GiB -- kept back."""
    from vllm_untwisted.manager import assumed_capacity
    assert assumed_capacity(12.0, 1.28) == (10.1, 0.6)
    assert assumed_capacity(8.0, 0.0) == (7.5, 0.5)            # the floor of the margin


async def test_an_assumed_space_is_kept_and_said_until_a_person_sets_one(api):
    """Worked out once, when the card is first seen, and kept: a budget that moved with what
    was seen since would leave every fit to it stale. Said as assumed until it is set --
    keeping the same value counts."""
    c, app, sample = api
    manager = app.state.manager
    manager.assume_capacities([g for g in manager.gpus if g.uuid == CARD], {CARD: 1.28})
    card = next(x for x in (await c.get("/api/devices")).json()["devices"] if x["uuid"] == CARD)
    assert card["capacity_gib"] == 13.8                      # 15.93 - 1.28 - 0.8
    assert card["capacity_assumed"] == {"held_gib": 1.28, "margin_gib": 0.8}
    other = next(x for x in (await c.get("/api/devices")).json()["devices"] if x["uuid"] != CARD)
    assert other["capacity_gib"] is None and not other["capacity_assumed"]
    await c.patch(f"/api/devices/{CARD}", json={"capacity_gib": 13.8})
    card = next(x for x in (await c.get("/api/devices")).json()["devices"] if x["uuid"] == CARD)
    assert card["capacity_gib"] == 13.8 and not card["capacity_assumed"]


def test_only_a_card_first_seen_gets_an_assumed_space(tmp_path, monkeypatch):
    """When untwisted first sees a card -- nothing of its own running, what the card holds is
    others' -- and never again: seen at the next start holding more, it keeps what it had."""
    from vllm_untwisted import placement
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store
    monkeypatch.setattr(placement, "detect", lambda: [Gpu(0, 12.0, "RTX 3060", CARD)])
    held = {"gib": 1.28}
    monkeypatch.setattr(V, "sample", lambda: [s(held["gib"], 12.0 - held["gib"], total=12.0)])
    with Store(tmp_path / "s.db") as store:
        Manager(store, fingerprint={}, reap_orphans=False)
        assert store.devices()[CARD]["capacity_gib"] == 10.1
        held["gib"] = 3.0
        Manager(store, fingerprint={}, reap_orphans=False)
        assert store.devices()[CARD]["capacity_gib"] == 10.1
