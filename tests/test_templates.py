"""The template gate: a mode's chat template, fetched once and pinned, enforced on every
request that names the mode -- the client's own removed first -- and refused where an
endpoint cannot carry it rather than quietly not applied."""

import json
import sys
import textwrap
from pathlib import Path

import httpx
import pytest
import yaml

from vllm_untwisted import templates
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")

CATALOGUE = """\
    models:
    - model: 'Org/Base'
      chat_templates:
      - name: 'Sharp'
        type: 'hf_repo'
        repo: 'org/templates'
        path: 'sharp.jinja'
      - name: 'Unnamed'
        type: 'hf_repo'
        repo: 'org/templates'
      modes:
      - name: 'sharp'
        chat_template: 'Sharp'
      - name: 'unnamed'
        chat_template: 'Unnamed'
      - name: 'plain'
    """

SHARP = "{{ 'the mode template' }}"


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    """A Hugging Face cache holding a template repo, read offline."""
    cache = tmp_path / "hub"
    root = cache / "models--org--templates"
    snap = root / "snapshots" / "c0ffee"
    snap.mkdir(parents=True)
    (snap / "sharp.jinja").write_text(SHARP)
    (snap / "other.jinja").write_text("{{ 'another' }}")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("c0ffee")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return snap


@pytest.fixture
def events(tmp_path) -> Path:
    return tmp_path / "events"


@pytest.fixture
async def manager(tmp_path, cache, events):
    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent(CATALOGUE))
    load_shipped(store, path)
    for handle, modes in (("alpha", ["sharp", "plain"]), ("bare", ["plain"]),
                          ("broken", ["unnamed"])):
        cid = store.add(EngineConfig(name=handle, launcher=(sys.executable, FAKE),
                                     options={"model": "m", "events_file": str(events)}))
        store.add_intent(handle, handle, cid, model="Org/Base",
                         modes=[(m, None) for m in modes])
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    yield m
    await m.stop()
    store.close()


@pytest.fixture
async def endpoint(manager):
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield client


def sent(events: Path) -> dict:
    lines = [l for l in events.read_text().splitlines() if l.startswith("body ")]
    return json.loads(lines[-1].removeprefix("body "))


def handed(manager) -> dict:
    pid = next(iter(manager.engines.values())).record.pid
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return yaml.safe_load(Path(argv[argv.index(b"--config") + 1].decode()).read_text())


def chat(model: str, **extra) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


async def test_a_modes_template_is_on_every_request_that_names_it(manager, endpoint, events):
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    assert r.status_code == 200
    assert sent(events)["chat_template"] == SHARP
    assert "chat_template" in r.headers["x-untwisted-applied"].split(",")
    assert handed(manager)["trust_request_chat_template"] is True


async def test_the_clients_template_never_reaches_the_engine(endpoint, events):
    await endpoint.post("/v1/chat/completions",
                        json=chat("alpha:sharp", chat_template="{{ 'mine' }}"))
    assert sent(events)["chat_template"] == SHARP
    # And without a mode, the client's is simply removed.
    await endpoint.post("/v1/chat/completions", json=chat("alpha", chat_template="x"))
    assert "chat_template" not in sent(events)


async def test_an_engine_whose_modes_have_no_template_does_not_trust_any(manager, endpoint):
    await endpoint.post("/v1/chat/completions", json=chat("bare"))
    assert "trust_request_chat_template" not in handed(manager)


async def test_an_endpoint_that_cannot_carry_the_template_refuses_the_mode(manager, endpoint):
    """Not served under the engine's own template, which would be the mode in name only --
    and refused before anything is started for it."""
    r = await endpoint.post("/v1/responses", json={"model": "alpha:sharp", "input": "hi"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "template_unsupported"
    assert manager.engines == {}


async def test_a_template_is_pinned_once_fetched(manager, endpoint, events, cache):
    await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    (cache / "sharp.jinja").write_text("{{ 'changed underneath' }}")
    await manager.stop()
    await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    assert sent(events)["chat_template"] == SHARP
    pinned = manager.store.template(
        manager.store.find_entry("chat_template", "Sharp",
                                 manager.store.find_entry("model", "Org/Base").id).id)
    assert pinned["revision"] == "c0ffee"


async def test_a_template_that_cannot_be_found_refuses_the_start_with_the_reason(
        manager, endpoint):
    r = await endpoint.post("/v1/chat/completions", json=chat("broken"), timeout=30.0)
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_failed"
    assert "to find its template" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_a_vllm_template_is_read_from_vllms_own_tree():
    pytest.importorskip("vllm")
    got = await templates.fetch({"type": "vllm",
                                 "path": "examples/tool_chat_template_gemma4.jinja"},
                                (sys.executable,))
    assert got["text"] and got["revision"].startswith("vllm ")


@pytest.mark.parametrize("files,expect", [
    # The convention wins over any history kept beside it, as both seed repos do.
    (["archive/v21/chat_template.jinja", "chat_template.jinja", "README.md"],
     "chat_template.jinja"),
    (["templates/only-one.jinja"], "templates/only-one.jinja"),
    (["a.jinja", "b.jinja"], None),
])
def test_a_repo_template_is_found_by_convention(monkeypatch, tmp_path, files, expect):
    import huggingface_hub

    from vllm_untwisted import fetch_template

    def download(repo, path, revision=None):
        local = tmp_path / "snapshots" / "abc" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text("{{ x }}")
        return str(local)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, revision=None: files)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    if expect is None:
        with pytest.raises(SystemExit, match="none at the root"):
            fetch_template.from_repo("org/t", None, None)
    else:
        got = fetch_template.from_repo("org/t", None, None)
        assert (got["path"], got["revision"]) == (expect, "abc")


async def test_a_templated_mode_says_up_front_where_it_can_be_used(endpoint):
    """A harness can usually be pointed at chat completions; it should not have to find
    out by being refused."""
    models = {m["id"]: m for m in (await endpoint.get("/v1/models")).json()["data"]}
    assert models["alpha:sharp"]["endpoints"] == ["/v1/chat/completions"]
    assert "endpoints" not in models["alpha:plain"]
    assert "endpoints" not in models["alpha"]
