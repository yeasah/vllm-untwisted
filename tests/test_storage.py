"""What the hub cache holds, read as the hub lays it out, and revisions taken out of it."""

import os
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import storage as S


def blob(root: Path, name: str, size: int) -> None:
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    (root / "blobs" / name).write_bytes(b"x" * size)


def snap(root: Path, commit: str, files: dict[str, str], ref: str | None = None) -> None:
    d = root / "snapshots" / commit
    d.mkdir(parents=True)
    for f, b in files.items():
        os.symlink(f"../../blobs/{b}", d / f)
    if ref:
        (root / "refs").mkdir(exist_ok=True)
        (root / "refs" / ref).write_text(commit)


@pytest.fixture
def cache(tmp_path) -> Path:
    c = tmp_path / "hub"
    m = c / "models--org--m-exl3"
    for name, size in (("w4", 4000), ("w6", 6000), ("cfg", 10), ("cfg6", 12)):
        blob(m, name, size)
    snap(m, "a" * 40, {"model.safetensors": "w4", "config.json": "cfg"}, ref="4.0bpw")
    snap(m, "b" * 40, {"model.safetensors": "w6", "config.json": "cfg6"}, ref="6.0bpw")
    snap(m, "c" * 40, {"config.json": "cfg"})                  # a facts read: no weights
    blob(m, "partial.incomplete", 500)
    only = c / "models--org--readme-only"                       # a card read: not listed
    blob(only, "r", 10)
    snap(only, "d" * 40, {"README.md": "r"}, ref="main")
    return c


def test_only_downloads_of_weights_are_listed_with_what_each_alone_holds(cache):
    [repo] = S.scan(cache)
    assert (repo.kind, repo.repo, repo.incomplete_bytes) == ("model", "org/m-exl3", 500)
    by = {r.names[0]: r for r in repo.revisions}
    assert (by["4.0bpw"].bytes, by["4.0bpw"].own_bytes) == (4010, 4000)  # config shared
    assert (by["6.0bpw"].bytes, by["6.0bpw"].own_bytes) == (6012, 6012)


def test_a_revision_taken_out_frees_only_what_nothing_else_links(cache):
    freed = S.remove(cache, "model", "org/m-exl3", "a" * 40).freed
    assert freed == 4000
    root = cache / "models--org--m-exl3"
    assert (root / "blobs" / "cfg").exists()                    # the facts read still links it
    assert not (root / "refs" / "4.0bpw").exists()
    assert [r.names for r in S.scan(cache)[0].revisions] == [["6.0bpw"]]
    with pytest.raises(KeyError):
        S.remove(cache, "model", "org/m-exl3", "a" * 40)


def test_the_last_snapshot_out_takes_the_repo_with_it(cache):
    root = cache / "models--org--small"
    blob(root, "w", 100)
    snap(root, "f" * 40, {"model.safetensors": "w"}, ref="main")
    assert S.remove(cache, "model", "org/small", "f" * 40).freed == 100
    assert not root.exists()


XET = "ab" * 32


def shared_cache(cache: Path):
    """Two repos sharing one payload in the hub's shared blob store, built by the library's
    own calls -- the payload once at blobs/ab/<hash>, each repo's blob a link to it, and a
    manifest of the links beside it."""
    sb = pytest.importorskip("huggingface_hub.utils._shared_blobs")
    for name, etag in (("org/one", "e1"), ("org/two", "e2")):
        root = cache / f"models--{name.replace('/', '--')}"
        (root / "blobs").mkdir(parents=True)
        if name == "org/one":
            (root / "blobs" / etag).write_bytes(b"x" * 9000)
            assert sb.publish_blob_to_shared_store(blob_path=str(root / "blobs" / etag), xet_hash=XET,
                                                   cache_dir=cache, expected_size=9000)
        else:
            assert sb.try_link_from_shared_store(blob_path=str(root / "blobs" / etag), xet_hash=XET,
                                                 cache_dir=cache, expected_size=9000)
        snap(root, "1" * 40, {"model.safetensors": etag}, ref="main")
    return cache / "blobs" / XET[:2] / XET


def test_a_shared_payload_is_freed_only_when_nothing_links_it_and_only_by_the_sweep(cache):
    """Newer hubs keep large files once, in a store every repo's blobs link into. A payload
    is the library's to remove -- by its sweep, which keeps the manifest beside it true --
    and only once no repo links it."""
    from vllm_untwisted import hub_fetch
    payload = shared_cache(cache)
    one = next(r for r in S.scan(cache) if r.repo == "org/one")
    assert (one.revisions[0].bytes, one.revisions[0].own_bytes) == (9000, 0)   # two share it
    gone = S.remove(cache, "model", "org/one", "1" * 40)
    assert (gone.freed, gone.shared) == (0, []) and payload.exists()
    two = next(r for r in S.scan(cache) if r.repo == "org/two")
    assert two.revisions[0].own_bytes == 9000                                   # now it's alone
    gone = S.remove(cache, "model", "org/two", "1" * 40)
    # Left for the sweep, not unlinked: the manifest is the library's.
    assert (gone.freed, gone.shared, gone.shared_bytes) == (0, [str(payload)], 9000)
    assert payload.exists()
    swept = hub_fetch.shared({"cache": str(cache), "sweep": gone.shared})
    assert swept["freed"] == 9000 and swept["unreferenced"] == 0
    assert not payload.exists() and not payload.with_name(XET + ".refs").exists()


def test_a_cache_behind_a_symlink_is_swept_all_the_same(tmp_path):
    """~/.cache/huggingface a link to another disk, as on the user's box: the payloads a
    removal reads by their resolved paths, the library takes only under the cache as named
    -- and quietly kept 100 GiB of them (2026-12-11)."""
    from vllm_untwisted import hub_fetch
    (tmp_path / "elsewhere" / "hub").mkdir(parents=True)
    (tmp_path / "huggingface").symlink_to(tmp_path / "elsewhere")
    cache = tmp_path / "huggingface" / "hub"
    payload = shared_cache(cache)
    S.remove(cache, "model", "org/one", "1" * 40)
    gone = S.remove(cache, "model", "org/two", "1" * 40)
    assert gone.shared == [os.path.realpath(payload)] != [str(payload)]
    swept = hub_fetch.shared({"cache": str(cache), "sweep": gone.shared})
    assert swept["freed"] == 9000 and not payload.exists()


def test_links_to_payloads_gone_are_lost_files_or_litter(cache):
    """What removing payloads by hand left: a repo's link to a payload no longer there --
    a lost file where a snapshot still names it, litter to take out where none does."""
    payload = shared_cache(cache)
    payload.chmod(0o600)
    payload.unlink()
    extra = cache / "models--org--two" / "blobs" / "e3"
    os.symlink(payload, extra)                                   # named by no snapshot
    found = {(b.repo, Path(b.link).name, b.used) for b in S.broken(cache)}
    assert found == {("org/one", "e1", True), ("org/two", "e2", True), ("org/two", "e3", False)}
    assert S.clear_broken(cache) == 1 and not os.path.lexists(extra)
    assert all(b.used for b in S.broken(cache))                  # lost files stay, said


@pytest.fixture
async def api(cache, tmp_path, monkeypatch):
    from vllm_untwisted.api import create_app
    from vllm_untwisted.engine import EngineConfig
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    store = Store(tmp_path / "s.db")
    store.add(EngineConfig(name="six", options={"model": "org/m-exl3", "revision": "6.0bpw"}))
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c
    store.close()


async def test_the_cache_is_listed_with_what_names_each_revision_and_taken_from(api):
    d = (await api.get("/api/storage")).json()
    [repo] = d["repos"]
    by = {r["names"][0]: r for r in repo["revisions"]}
    # Named by a configuration nothing runs: no use of the weights, but said.
    assert (by["6.0bpw"]["used_by"], by["6.0bpw"]["unlinked"]) == ([], ["six"])
    assert by["4.0bpw"]["used_by"] == [] and by["4.0bpw"]["unlinked"] == []
    assert d["disk"]["free"] > 0
    # Run by an intent: a use.
    six = (await api.get("/api/configs/six")).json()["id"]
    assert (await api.post("/api/intents", json={"name": "Six", "handle": "six",
                                                 "configuration": six})).status_code == 201
    by = {r["names"][0]: r for r in (await api.get("/api/storage")).json()["repos"][0]["revisions"]}
    assert (by["6.0bpw"]["used_by"], by["6.0bpw"]["unlinked"]) == (["six"], [])
    r = await api.delete("/api/storage", params={"kind": "model", "repo": "org/m-exl3",
                                                 "commit": "a" * 40})
    assert r.json()["freed"] == 4000
    gone = await api.delete("/api/storage", params={"kind": "model", "repo": "org/m-exl3",
                                                    "commit": "a" * 40})
    assert gone.status_code == 404


def test_snapshots_of_the_same_weights_are_one_download(cache):
    """A branch whose commit moved on a README: two snapshots, one set of weights."""
    m = cache / "models--org--m-exl3"
    blob(m, "readme2", 5)
    snap(m, "e" * 40, {"model.safetensors": "w6", "README.md": "readme2"}, ref="6.0bpw")
    by = {tuple(r.names): r for r in S.scan(cache)[0].revisions}
    six = by[("6.0bpw",)]
    assert sorted(six.commits) == ["b" * 40, "e" * 40] and six.own_bytes == 6017
    assert S.remove(cache, "model", "org/m-exl3", "b" * 40).freed == 6017
    assert not (m / "snapshots" / ("e" * 40)).exists()


async def test_a_removal_through_the_api_sweeps_what_it_freed(api, cache, monkeypatch):
    """The sweep runs in the engine's environment; here, in this one, as it would there."""
    from vllm_untwisted import hub_fetch, templates
    payload = shared_cache(cache)

    async def in_process(request, launcher, timeout=0):
        assert request["op"] == "shared"
        return hub_fetch.shared({k: v for k, v in request.items() if k != "op"})
    monkeypatch.setattr(templates, "run", in_process)
    before = (await api.get("/api/storage")).json()
    assert before["shared"]["unreferenced"] == 0 and before["broken"] == {"lost": [], "unused": 0}
    for repo in ("org/one", "org/two"):
        r = await api.delete("/api/storage", params={"kind": "model", "repo": repo, "commit": "1" * 40})
    assert r.json() == {"freed": 9000, "note": None} and not payload.exists()
    # Litter an unaware delete left, cleared on asking.
    extra = cache / "models--org--m-exl3" / "blobs" / "dangling"
    os.symlink(cache / "blobs" / "ff" / ("f" * 64), extra)
    assert (await api.get("/api/storage")).json()["broken"]["unused"] == 1
    done = (await api.post("/api/storage/clean")).json()
    assert done["links_removed"] == 1 and done["broken"]["unused"] == 0


async def test_the_box_names_the_disk_the_model_cache_is_on_now(api, cache):
    """A cache moved -- a bind mount, then a volume -- leaves the old disk's speed behind:
    which one is the cache's now is said, by device."""
    import os
    box = (await api.get("/api/box")).json()
    assert box["cache_disk"] == f"disk:dev{os.stat(cache).st_dev}"


async def test_the_box_is_measured_again_on_asking_but_not_a_card_in_use(cache, tmp_path, monkeypatch):
    """The cache moved to another disk, or a quiet moment: measured again, the figures
    before replaced -- and kept where a card has an engine on it."""
    import os
    from types import SimpleNamespace
    from vllm_untwisted import engine_env
    from vllm_untwisted.api import create_app
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.placement import Gpu
    from vllm_untwisted.store import Store
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    asked = []

    async def probe(script, request, launcher, timeout=0):
        asked.append(request)
        out = {}
        if "gpu" in request:
            out["link"] = {"uva_gbps": 9.0 + request["gpu"]}
        if "files" in request:
            out["disk"] = {"gbps": 2.38, "direct": True}
        return out
    monkeypatch.setattr(engine_env, "run", probe)
    store = Store(tmp_path / "s.db")
    disk = f"disk:dev{os.stat(cache).st_dev}"
    store.observe(disk, {"gbps": 0.59, "direct": True})
    store.observe("link:gpu1", {"uva_gbps": 8.21})
    manager = Manager(store, fingerprint={}, reap_orphans=False,
                      gpus=[Gpu(0, 16.0, "RTX", "GPU-a"), Gpu(1, 16.0, "RTX", "GPU-b")])
    manager.live = lambda: [SimpleNamespace(slot=SimpleNamespace(gpus=(1,)))]
    app = create_app(store, manager, require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = (await c.post("/api/box/measure")).json()
    assert r["measured"] == ["disk", "gpu0"] and r["skipped_busy_gpus"] == [1]
    assert store.observation(disk)["gbps"] == 2.38
    assert store.observation("link:gpu0")["uva_gbps"] == 9.0
    assert store.observation("link:gpu1")["uva_gbps"] == 8.21          # in use: kept
    store.close()


def test_a_version_past_a_release_is_said_as_the_release_it_is_built_from():
    from vllm_untwisted.api.app import base_version
    assert base_version("0.35.1.dev25+g6089ff6ee.precompiled") == "0.35"
    assert base_version("0.35.0+cu128") == "0.35"
    assert base_version("0.35.2") == "0.35.2"
    assert base_version(None) is None


async def test_the_box_says_what_the_engines_are_built_on(api):
    box = (await api.get("/api/box")).json()
    assert set(box["software"]) == {"vllm", "exllamav3"}


async def test_what_stopped_downloads_left_is_cleared_on_asking(api, cache):
    """A cache inside a container: the Storage page is the one way to reach its leftovers."""
    m = cache / "models--org--m-exl3" / "blobs"
    assert (m / "partial.incomplete").exists()
    r = await api.post("/api/storage/incomplete", json={"repo": "org/m-exl3"})
    assert r.json()["freed"] == 500 and not (m / "partial.incomplete").exists()
    assert (m / "w4").exists()                                  # the weights stay


async def test_a_hugging_face_token_is_kept_used_and_never_shown(api, monkeypatch):
    from vllm_untwisted import engine_env, templates

    async def hub(request, launcher, timeout=0):
        assert request["op"] == "whoami"
        assert engine_env.EXTRA_ENV.get("HF_TOKEN") == "hf_secretabcd"   # what it will run with
        return {"name": "someone"}
    monkeypatch.setattr(templates, "run", hub)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    try:
        assert (await api.get("/api/settings/hf-token")).json()["set"] is False
        r = (await api.put("/api/settings/hf-token", json={"token": "hf_secretabcd"})).json()
        assert (r["set"], r["from"], r["hint"], r["user"]) == (True, "settings", "…abcd", "someone")
        for path in ("/api/settings", "/api/box", "/api/settings/hf-token"):
            assert "hf_secretabcd" not in (await api.get(path)).text
        r = (await api.put("/api/settings/hf-token", json={"token": None})).json()
        assert r["set"] is False and "HF_TOKEN" not in engine_env.EXTRA_ENV
    finally:
        engine_env.EXTRA_ENV.pop("HF_TOKEN", None)


async def test_what_runs_in_the_engine_s_environment_gets_the_token(tmp_path, monkeypatch):
    import sys
    from vllm_untwisted import engine_env
    script = tmp_path / "show.py"
    script.write_text("import json, os\nprint(json.dumps({'token': os.environ.get('HF_TOKEN')}))\n")
    monkeypatch.setenv("HF_TOKEN", "hf_fromtheenvironment")
    try:
        engine_env.EXTRA_ENV["HF_TOKEN"] = "hf_fromsettings"
        assert (await engine_env.run(str(script), {}, (sys.executable,)))["token"] == "hf_fromsettings"
        engine_env.EXTRA_ENV.pop("HF_TOKEN")
        assert (await engine_env.run(str(script), {}, (sys.executable,)))["token"] == "hf_fromtheenvironment"
    finally:
        engine_env.EXTRA_ENV.pop("HF_TOKEN", None)
