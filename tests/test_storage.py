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
    freed = S.remove(cache, "model", "org/m-exl3", "a" * 40)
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
    assert S.remove(cache, "model", "org/small", "f" * 40) == 100
    assert not root.exists()


def test_a_file_kept_once_for_the_whole_cache_is_freed_only_when_nothing_links_it(cache):
    """Newer hubs keep large files once, in a store every repo's blobs link into."""
    store = cache / "blobs" / "ab"
    store.mkdir(parents=True)
    (store / "abcd").write_bytes(b"x" * 9000)
    for name in ("org/one", "org/two"):
        root = cache / f"models--{name.replace('/', '--')}"
        (root / "blobs").mkdir(parents=True)
        os.symlink(store / "abcd", root / "blobs" / "sha")
        snap(root, "1" * 40, {"model.safetensors": "sha"}, ref="main")
    one = next(r for r in S.scan(cache) if r.repo == "org/one")
    assert (one.revisions[0].bytes, one.revisions[0].own_bytes) == (9000, 0)   # two share it
    assert S.remove(cache, "model", "org/one", "1" * 40) == 0
    assert (store / "abcd").exists()
    two = next(r for r in S.scan(cache) if r.repo == "org/two")
    assert two.revisions[0].own_bytes == 9000                                   # now its alone
    assert S.remove(cache, "model", "org/two", "1" * 40) == 9000
    assert not (store / "abcd").exists()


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
    assert by["6.0bpw"]["used_by"] == ["six"] and by["4.0bpw"]["used_by"] == []
    assert d["disk"]["free"] > 0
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
    assert S.remove(cache, "model", "org/m-exl3", "b" * 40) == 6017
    assert not (m / "snapshots" / ("e" * 40)).exists()
