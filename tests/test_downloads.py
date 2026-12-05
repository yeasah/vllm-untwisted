"""A revision downloaded with its progress said, rather than left to an engine's start."""

import asyncio

import httpx
import pytest

from vllm_untwisted import choose, templates
from vllm_untwisted.api import create_app
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store


@pytest.fixture
async def client(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    blobs = hub / "models--org--m" / "blobs"

    async def hub_fetch(request, launcher, timeout=0):
        if request["op"] == "size":
            return {"bytes": 3000, "commit": "c" * 40}
        assert request["op"] == "snapshot"
        blobs.mkdir(parents=True, exist_ok=True)
        for i in range(3):                       # a file a second, as a slow link would
            (blobs / f"b{i}.incomplete").write_bytes(b"x" * 1000)
            await asyncio.sleep(1.1)
        # A file caught mid-rename, missed by a sample: one that undercounts.
        aside = blobs.parent / "aside"
        (blobs / "b2.incomplete").rename(aside)
        await asyncio.sleep(1.1)
        aside.rename(blobs / "b2")
        return {"path": str(hub), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)

    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c, app
    store.close()


async def test_a_download_says_how_far_it_has_got_and_when_it_is_done(client):
    c, app = client
    async with app.state.events.subscribe() as queue:
        r = await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
        assert r.status_code == 202 and r.json()["state"] == "running"
        again = await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
        assert again.json()["key"] == "org/m@4.0bpw"           # the same one, not a second
        await app.state.downloads["org/m@4.0bpw"]["task"]
        seen = []
        while not queue.empty():
            seen.append(queue.get_nowait())
    progress = [e.data["bytes"] for e in seen if e.type == "download.progress"]
    assert progress == sorted(progress) and 0 < progress[-1] <= 3000 and len(progress) >= 2
    [done] = [e.data for e in seen if e.type == "download.done"]
    assert (done["state"], done["bytes"], done["total"]) == ("done", 3000, 3000)
    assert (await c.get("/api/downloads")).json()[0]["state"] == "done"


def test_a_grid_shows_a_readable_number_of_contexts():
    cols = choose.columns(2048, 262144, 8192)
    assert len(cols) <= choose.COLUMNS + 1 and cols[0] == 2048 and cols[-1] == 262144
    assert 8192 in cols and all(c % 1024 == 0 for c in cols)
