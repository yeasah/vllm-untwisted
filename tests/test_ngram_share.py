"""One n-gram table for every revision of an engram checkpoint's repo (`ngram_share`): the
most precise, downloaded once, and loaded by each revision instead of its own."""

import sys
import types

import httpx
import pytest

from vllm_untwisted import hub_fetch, ngram_share as N, templates
from vllm_untwisted.api import create_app
from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.manager import Manager, needs
from vllm_untwisted.store import Store

REPO = "org/m-exl3"


def test_the_most_precise_tables_are_chosen_downloaded_ones_among_peers():
    # By the precision a name states, then the bytes; one read without its tables (0) a peer.
    assert N.choose({"2.05bpw_h4_ng4": 10, "2.18bpw_h6_ng8": 20, "4.18bpw_h6_ng8": 0},
                    {"4.18bpw_h6_ng8"}) == "4.18bpw_h6_ng8"
    assert N.choose({"2.05bpw_h4_ng4": 10, "2.18bpw_h6_ng8": 20}, {"2.05bpw_h4_ng4"}) \
        == "2.18bpw_h6_ng8"                          # not the low-bit one because it is here
    # No precision in the names (Hy4-flash's): by the bytes, a downloaded peer first.
    assert N.choose({"sc_2.00bpw": 60, "sc_3.00bpw": 60, "sc_4.00bpw": 59}, {"sc_4.00bpw"}) \
        == "sc_4.00bpw"
    assert N.choose({"a": 30, "b": 60}, {"a"}) == "b"
    assert N.choose({}, set()) is None


def test_tables_are_known_by_the_config():
    assert N.has_tables({"text_config": {"engram_layer_ids": [2]}})      # Hy4-flash
    assert N.has_tables({"ple_embed_dim": 768})                          # Qwen4
    assert not N.has_tables({"num_hidden_layers": 4})


def test_a_download_s_size_and_files_come_in_parts(monkeypatch):
    listed = {"r1": [("model.safetensors", 100), (N.NGRAM_FILE, 1000), ("config.json", 1)],
              "r2": [("model.safetensors", 50), (N.NGRAM_FILE, 2000)]}

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            return types.SimpleNamespace(sha=revision, siblings=[
                types.SimpleNamespace(rfilename=n, size=s) for n, s in listed[revision]])
    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = Api
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    got = hub_fetch.size({"repo": REPO, "revision": "r1", "ignore": [N.NGRAM_FILE],
                          "then": [{"revision": "r2", "allow": [N.NGRAM_FILE]}]})
    assert got == {"bytes": 101 + 2000, "commit": "r1"}


def test_a_configuration_says_whose_tables_it_loads():
    from test_render import MODEL, QUANT, CARD, TWO, facts, req
    from vllm_untwisted import render as R
    [c, *_] = R.render("n", req(), MODEL, QUANT, facts(), CARD, TWO, ngram_revision="4.18bpw_ng8")
    assert c.config.env[N.ENV] == "4.18bpw_ng8"
    assert N.ENV not in R.render("n", req(), MODEL, QUANT, facts(), CARD, TWO)[0].config.env


def _snapshot(hub, revision, *files):
    root = hub / f"models--{REPO.replace('/', '--')}"
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / revision).write_text(f"c-{revision}")
    snap = root / "snapshots" / f"c-{revision}"
    snap.mkdir(parents=True, exist_ok=True)
    for name in files:
        (snap / name).write_bytes(b"x")
    return snap


def test_an_engine_whose_tables_are_not_here_needs_them(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    _snapshot(hub, "2.0bpw_ng4", "model.safetensors")
    config = EngineConfig(name="c", options={"model": REPO, "revision": "2.0bpw_ng4"},
                          env={N.ENV: "3.0bpw_ng8"})
    assert needs(config) == [(REPO, "2.0bpw_ng4", True)]
    _snapshot(hub, "3.0bpw_ng8", N.NGRAM_FILE)
    assert needs(config) == []


def _facts(revision: str, engram: int) -> dict:
    return {"config": {"engram_layer_ids": [2],
                       "quantization_config": {"quant_method": "exl3"}},
            "bytes": {"total": 100 + engram, "engram": engram, "vision": 0}}


@pytest.fixture
async def box(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    asked = []

    async def fetch(request, launcher, timeout=0):
        asked.append(request)
        if request["op"] == "size":
            return {"bytes": 10, "commit": "c"}
        return {"path": str(hub), "revision": "c"}
    monkeypatch.setattr(templates, "run", fetch)
    store = Store(tmp_path / "s.db")
    store.put_model_facts(REPO, "2.0bpw_ng4", _facts("2.0bpw_ng4", 10), "p1")
    store.put_model_facts(REPO, "3.0bpw_ng8", _facts("3.0bpw_ng8", 20), "p1")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c, app, hub, asked
    store.close()


async def test_a_revision_downloads_without_its_tables_and_the_chosen_ones_once(box):
    """Qwen3.8-Flash-Next's 2.05bpw_h4_ng4 and 2.18bpw_h6_ng8 each come with their own
    tables: the 4-bit ones are not fetched at all, the 8-bit ones once, for both."""
    c, app, hub, asked = box
    await c.post("/api/downloads", json={"repo": REPO, "revision": "2.0bpw_ng4"})
    await app.state.downloads[f"{REPO}@2.0bpw_ng4"]["task"]
    [snap] = [r for r in asked if r["op"] == "snapshot"]
    assert snap["ignore"] == [N.NGRAM_FILE]
    assert snap["then"] == [{"revision": "3.0bpw_ng8", "allow": [N.NGRAM_FILE]}]
    # The chosen tables here: not fetched again.
    _snapshot(hub, "3.0bpw_ng8", N.NGRAM_FILE)
    asked.clear()
    await c.post("/api/downloads", json={"repo": REPO, "revision": "2.0bpw_ng4"})
    await app.state.downloads[f"{REPO}@2.0bpw_ng4"]["task"]
    [snap] = [r for r in asked if r["op"] == "snapshot"]
    assert snap["ignore"] == [N.NGRAM_FILE] and "then" not in snap
    # The chosen revision itself: whole, its own tables and all.
    asked.clear()
    await c.post("/api/downloads", json={"repo": REPO, "revision": "3.0bpw_ng8"})
    await app.state.downloads[f"{REPO}@3.0bpw_ng8"]["task"]
    [snap] = [r for r in asked if r["op"] == "snapshot"]
    assert "ignore" not in snap and "then" not in snap
