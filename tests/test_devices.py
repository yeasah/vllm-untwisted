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
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=gpus))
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
