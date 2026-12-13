"""A revision downloaded with its progress said, rather than left to an engine's start."""

import asyncio
from pathlib import Path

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


async def test_a_download_nothing_waits_on_can_be_cancelled_and_stops(client, monkeypatch):
    """The fetch itself stops, not just the progress -- and one a fit waits on is the
    fit's to cancel."""
    c, app = client
    stopped = []
    fetch = templates.run

    async def watched(request, launcher, timeout=0):
        try:
            return await fetch(request, launcher, timeout)
        except asyncio.CancelledError:
            stopped.append(request["op"])
            raise
    monkeypatch.setattr(templates, "run", watched)
    body = {"repo": "org/m", "revision": "4.0bpw"}
    await c.post("/api/downloads", json=body)
    await asyncio.sleep(0.3)
    job = app.state.downloads["org/m@4.0bpw"]
    job["waiting"] = 1                                   # a fit about to start on it
    r = await c.post("/api/downloads/cancel", json=body)
    assert r.status_code == 409 and "waiting" in r.json()["detail"]
    job["waiting"] = 0
    r = await c.post("/api/downloads/cancel", json=body)
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    assert stopped == ["snapshot"]
    assert (await c.post("/api/downloads/cancel", json=body)).status_code == 404


def test_a_grid_shows_a_readable_number_of_contexts():
    cols = choose.columns(2048, 262144, 8192)
    assert len(cols) <= choose.COLUMNS + 1 and cols[0] == 2048 and cols[-1] == 262144
    assert 8192 in cols and all(c % 1024 == 0 for c in cols)


async def test_a_start_downloads_what_it_lacks_first_then_starts_offline(tmp_path, monkeypatch):
    """Offline, an engine cannot fetch its weights: a start of one never downloaded fetches
    them first, through the same download as anyone's, the engine said to be downloading."""
    import sys
    from pathlib import Path
    from vllm_untwisted.api import app as app_module
    from vllm_untwisted.api.app import start_in_background
    from vllm_untwisted.engine import EngineConfig, Supervisor
    from vllm_untwisted.manager import OFFLINE_VAR
    fake = (sys.executable, str(Path(__file__).parent / "fake_engine.py"))
    monkeypatch.setattr(app_module, "DEFAULT_LAUNCHER", fake)     # the fake, as vLLM
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    async def hub_fetch(request, launcher, timeout=0):
        root = hub / "models--org--new"
        if request["op"] == "size":
            return {"bytes": 10, "commit": "c" * 40}
        snap = root / "snapshots" / ("c" * 40)
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "model.safetensors").write_bytes(b"x" * 10)
        (root / "refs").mkdir(exist_ok=True)
        (root / "refs" / "main").write_text("c" * 40)
        return {"path": str(snap), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                                              shm_root=str(tmp_path)),
                                    fingerprint={}, reap_orphans=False, gpus=[]), require_login=False)
    store.add(EngineConfig(name="new", options={"model": "org/new"}, launcher=fake))
    async with app.state.events.subscribe() as queue:
        engine = app.state.manager.reserve("new")
        started = await start_in_background(app, engine)
        said = []
        while not queue.empty():
            e = queue.get_nowait()
            if e.type == "engine.state":
                said.append(e.data.get("downloading"))
    assert "org/new@main" in said
    assert started is not None and started.ok
    assert started.engine.launched.env[OFFLINE_VAR] == "1"
    assert (hub / "models--org--new" / "snapshots" / ("c" * 40) / "model.safetensors").is_file()
    await app.state.manager.stop()
    store.close()


async def test_a_download_that_will_not_fit_on_the_disk_is_refused_before_it_starts(client, monkeypatch):
    """A disk filled part way leaves some shards, read later as the revision: refused first."""
    import shutil
    from collections import namedtuple
    c, app = client
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 10**12 - 1000, 1000))
    r = await c.post("/api/downloads", json={"repo": "org/m", "revision": "5.0bpw"})
    await app.state.downloads["org/m@5.0bpw"]["task"]
    job = (await c.get("/api/downloads")).json()[-1]
    assert job["state"] == "failed" and "not enough disk" in job["error"]


async def test_a_download_counts_what_lands_in_the_shared_store(tmp_path, monkeypatch):
    """huggingface_hub 2.x: a Xet file lands in the shared store, the repo's blob a link to
    it -- uncounted, its progress came in jumps or not at all. And with nothing landing
    while Xet's transfer cache moves, it is working, not stalled."""
    from vllm_untwisted.api import app as app_module
    monkeypatch.setattr(app_module, "DOWNLOAD_SAMPLE_S", 0.05)
    monkeypatch.setattr(app_module, "DOWNLOAD_SETTLE_S", 0.3)
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_XET_CACHE", str(tmp_path / "xet"))
    (tmp_path / "xet").mkdir()
    store_dir = hub / "blobs" / "ab"
    blobs = hub / "models--org--m" / "blobs"

    async def hub_fetch(request, launcher, timeout=0):
        if request["op"] == "size":
            return {"bytes": 3000, "commit": "c" * 40}
        store_dir.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            (store_dir / f"p{i}").write_bytes(b"x" * 1000)
            (blobs / f"e{i}").symlink_to(store_dir / f"p{i}")
            await asyncio.sleep(0.2)
        for i in range(4):                       # reassembling: the transfer cache moves
            (tmp_path / "xet" / f"c{i}").write_bytes(b"y" * 10)
            await asyncio.sleep(0.2)
        return {"path": str(hub), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        async with app.state.events.subscribe() as queue:
            await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
            await app.state.downloads["org/m@4.0bpw"]["task"]
            seen = [queue.get_nowait() for _ in range(queue.qsize())]
    progress = [e.data for e in seen if e.type == "download.progress"]
    assert max(p["bytes"] for p in progress) == 3000          # the store's payloads, counted
    assert any(p["rate"] and p["eta_s"] is not None for p in progress)
    assert all(p["stalled_s"] < 1 for p in progress)          # the transfer cache moved
    store.close()


async def test_a_paused_download_resumes(client):
    c, app = client
    body = {"repo": "org/m", "revision": "4.0bpw"}
    await c.post("/api/downloads", json=body)
    await asyncio.sleep(0.3)
    r = await c.post("/api/downloads/pause", json=body)
    assert r.status_code == 200 and r.json()["state"] == "paused"
    assert (await c.get("/api/downloads")).json()[0]["state"] == "paused"
    r = await c.post("/api/downloads", json=body)
    assert r.json()["state"] == "running"
    await app.state.downloads["org/m@4.0bpw"]["task"]
    assert app.state.downloads["org/m@4.0bpw"]["state"] == "done"


def test_the_library_s_byte_bars_are_counted_into_a_file(tmp_path):
    """huggingface_hub sums its files' bytes into bars made with the class it is given:
    received ("Downloading bytes") and written ("Reconstructing ..."). Counted, and kept."""
    import json
    from vllm_untwisted import hub_fetch
    path = tmp_path / "progress.json"
    Progress = hub_fetch._progress_class(str(path))
    received = Progress(desc="Downloading bytes", total=0, unit="B")
    written = Progress(desc="Reconstructing (incomplete total...)", total=0, unit="B")
    files = Progress(range(3), desc="Fetching 3 files")
    received.update(1000)
    written.update(4000)
    assert list(files) == [0, 1, 2]                       # results pass through
    Progress.flush(force=True)
    assert json.loads(path.read_text()) == {"transfer": 1000, "written": 4000}
    assert received.format_dict["n"] == 1000              # a real tqdm, as the library asks


async def test_a_download_the_library_counts_is_followed_by_its_count(tmp_path, monkeypatch):
    """Nothing lands on disk until the end -- Xet's buffering -- but the library counts as
    it goes: followed by that, settled in seconds, the bytes received said apart."""
    import json
    from vllm_untwisted.api import app as app_module
    monkeypatch.setattr(app_module, "DOWNLOAD_SAMPLE_S", 0.05)
    monkeypatch.setattr(app_module, "DOWNLOAD_COUNTED_SETTLE_S", 0.1)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))

    async def hub_fetch(request, launcher, timeout=0):
        if request["op"] == "size":
            return {"bytes": 3000, "commit": "c" * 40}
        for i in range(1, 4):
            Path(request["progress"]).write_text(json.dumps({"transfer": 500 * i, "written": 1000 * i}))
            await asyncio.sleep(0.2)
        return {"path": str(tmp_path / "hub"), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        async with app.state.events.subscribe() as queue:
            await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
            await app.state.downloads["org/m@4.0bpw"]["task"]
            seen = [queue.get_nowait() for _ in range(queue.qsize())]
    progress = [e.data for e in seen if e.type == "download.progress"]
    assert [p["bytes"] for p in progress] == sorted(p["bytes"] for p in progress)
    assert max(p["bytes"] for p in progress) >= 2000          # counted, nothing on disk
    assert any(p["rate"] and p["eta_s"] is not None and p["net_rate"] for p in progress)
    # The rate is the network's; how far along, the greater of received and written.
    settled = [p for p in progress if p["rate"]]
    assert all(p["rate"] == p["net_rate"] for p in settled)
    store.close()


async def test_what_is_received_says_how_far_along_where_writing_trails(tmp_path, monkeypatch):
    """379 MiB written of 34.2 GiB while receiving 107 MiB/s: written trails, and the time
    left read an hour. Received is how far along it is."""
    import json
    from vllm_untwisted.api import app as app_module
    monkeypatch.setattr(app_module, "DOWNLOAD_SAMPLE_S", 0.05)
    monkeypatch.setattr(app_module, "DOWNLOAD_COUNTED_SETTLE_S", 0.1)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))

    async def hub_fetch(request, launcher, timeout=0):
        if request["op"] == "size":
            return {"bytes": 10_000, "commit": "c" * 40}
        for i in range(1, 4):                    # received runs ahead; written waits
            Path(request["progress"]).write_text(json.dumps({"transfer": 2500 * i, "written": 100}))
            await asyncio.sleep(0.2)
        return {"path": str(tmp_path / "hub"), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        async with app.state.events.subscribe() as queue:
            await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
            await app.state.downloads["org/m@4.0bpw"]["task"]
            seen = [queue.get_nowait() for _ in range(queue.qsize())]
    progress = [e.data for e in seen if e.type == "download.progress"]
    assert max(p["bytes"] for p in progress) >= 5000          # received, not the 100 written
    store.close()


async def test_a_resumed_download_counts_what_is_here_already(tmp_path, monkeypatch):
    """Resumed, it read from nothing and ended short: what its snapshot holds is counted."""
    import json
    from vllm_untwisted.api import app as app_module
    monkeypatch.setattr(app_module, "DOWNLOAD_SAMPLE_S", 0.05)
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    snap = hub / "models--org--m" / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    (snap / "model-00001-of-00003.safetensors").write_bytes(b"x" * 1000)
    (hub / "models--org--m" / "refs").mkdir()
    (hub / "models--org--m" / "refs" / "4.0bpw").write_text("c" * 40)

    async def hub_fetch(request, launcher, timeout=0):
        if request["op"] == "size":
            return {"bytes": 3000, "commit": "c" * 40}
        for i in range(1, 3):
            Path(request["progress"]).write_text(json.dumps({"transfer": 1000 * i, "written": 0}))
            await asyncio.sleep(0.2)
        return {"path": str(hub), "revision": "c" * 40}
    monkeypatch.setattr(templates, "run", hub_fetch)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        async with app.state.events.subscribe() as queue:
            await c.post("/api/downloads", json={"repo": "org/m", "revision": "4.0bpw"})
            await app.state.downloads["org/m@4.0bpw"]["task"]
            seen = [queue.get_nowait() for _ in range(queue.qsize())]
    progress = [e.data["bytes"] for e in seen if e.type == "download.progress"]
    assert progress[0] >= 1000 and max(progress) == 3000      # here already, then the rest
    store.close()
