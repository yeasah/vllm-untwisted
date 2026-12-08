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
PINNED = "c0ffee" + "0" * 34
LATER = "beef00" + "0" * 34


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    """A Hugging Face cache holding a template repo, read offline."""
    cache = tmp_path / "hub"
    root = cache / "models--org--templates"
    # Real-shaped commits: huggingface_hub takes a revision as a commit only if it is 40 hex
    # digits, and looks anything else up as a branch.
    snap = root / "snapshots" / PINNED
    snap.mkdir(parents=True)
    (snap / "sharp.jinja").write_text(SHARP)
    (snap / "other.jinja").write_text("{{ 'another' }}")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(PINNED)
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


def sharp_id(store) -> str:
    return store.find_entry("chat_template", "Sharp",
                            store.find_entry("model", "Org/Base").id).id


async def test_a_template_is_pinned_and_the_repo_moving_on_does_not_move_it(
        manager, endpoint, events, cache):
    """The hub changes by new commits; a mode keeps meaning the commit it was pinned at.
    And untwisted keeps the pin, not the text, which stays the hub's."""
    await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    root = cache.parent.parent
    newer = root / "snapshots" / LATER
    newer.mkdir()
    (newer / "sharp.jinja").write_text("{{ 'a later version' }}")
    (root / "refs" / "main").write_text(LATER)
    await manager.stop()
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    assert r.status_code == 200  # served, at the pin -- not refused
    assert sent(events)["chat_template"] == SHARP
    pin = manager.store.template_pin(sharp_id(manager.store))
    assert (pin["revision"], pin["path"]) == (PINNED, "sharp.jinja")
    assert "text" not in pin


async def test_a_pruned_cache_is_read_again_and_its_absence_said(manager, endpoint, cache):
    """The cache is only a cache: gone, the pinned revision is fetched again -- and offline,
    as here, the start is refused with why rather than served without the template."""
    await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    await manager.stop()
    import shutil
    shutil.rmtree(cache)
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"), timeout=30.0)
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_failed"
    assert "cannot fetch" in r.json()["error"]["message"]


async def test_a_template_that_cannot_be_found_refuses_the_start_with_the_reason(
        manager, endpoint):
    r = await endpoint.post("/v1/chat/completions", json=chat("broken"), timeout=30.0)
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_failed"
    # A pathless entry means the default name -- which, offline, cannot be told apart from
    # being absent, and is said as what it is. (Online, absence is: see the next test.)
    assert "cannot fetch chat_template.jinja" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_a_vllm_template_is_read_from_vllms_own_tree():
    pytest.importorskip("vllm")
    got = await templates.fetch({"type": "vllm",
                                 "path": "examples/tool_chat_template_gemma4.jinja"},
                                (sys.executable,))
    assert got["text"] and got["revision"].startswith("vllm ")


@pytest.mark.parametrize("entry,present,expect", [
    # Hugging Face's default name, at the root: no path needed, whatever else is there.
    ({"repo": "org/t"}, {"chat_template.jinja", "archive/v1/chat_template.jinja"},
     "chat_template.jinja"),
    # Anything else must be named -- even a single template, since "the only one" stops
    # being true the day another is added, where the default name stays put.
    ({"repo": "org/t"}, {"templates/only-one.jinja"}, None),
    ({"repo": "org/t", "path": "templates/only-one.jinja"}, {"templates/only-one.jinja"},
     "templates/only-one.jinja"),
])
def test_a_repo_template_is_the_default_name_or_a_named_path(monkeypatch, tmp_path,
                                                             entry, present, expect):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    from vllm_untwisted import hub_fetch

    from huggingface_hub.errors import LocalEntryNotFoundError

    def download(repo, path, revision=None, local_files_only=False):
        if local_files_only:
            raise LocalEntryNotFoundError(path)        # nothing cached: the hub is asked
        if path not in present:
            raise EntryNotFoundError(path)
        local = tmp_path / "snapshots" / "abc" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text("{{ x }}")
        return str(local)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    if expect is None:
        with pytest.raises(SystemExit, match="at its root"):
            hub_fetch.template({"type": "hf_repo", **entry})
    else:
        got = hub_fetch.template({"type": "hf_repo", **entry})
        assert (got["path"], got["revision"]) == (expect, "abc")


async def test_a_templated_mode_says_up_front_where_it_can_be_used(endpoint):
    """A harness can usually be pointed at chat completions; it should not have to find
    out by being refused."""
    models = {m["id"]: m for m in (await endpoint.get("/v1/models")).json()["data"]}
    assert models["alpha:sharp"]["endpoints"] == ["/v1/chat/completions"]
    assert "endpoints" not in models["alpha:plain"]
    assert "endpoints" not in models["alpha"]


async def test_a_cached_file_that_differs_from_its_pin_is_refused(manager, endpoint, cache):
    """A commit's files never change on the hub, so the same commit reading differently means
    the cache is not what it claims -- served from, it would make the mode something else."""
    await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"))
    await manager.stop()
    (cache / "sharp.jinja").write_text("{{ 'not what was pinned' }}")
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:sharp"), timeout=30.0)
    assert r.status_code == 503 and "is not what was pinned" in r.json()["error"]["message"]



def test_a_template_in_the_cache_is_read_without_asking_the_hub(monkeypatch, tmp_path):
    """When the cache is freshened is the appliance's decision, not each start's."""
    import huggingface_hub

    from vllm_untwisted import hub_fetch
    local = tmp_path / "snapshots" / "abc" / "chat_template.jinja"
    local.parent.mkdir(parents=True)
    local.write_text("{{ x }}")
    asked = []

    def download(repo, path, revision=None, local_files_only=False):
        asked.append(local_files_only)
        return str(local)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    got = hub_fetch.template({"type": "hf_repo", "repo": "org/t"})
    assert got["text"] == "{{ x }}" and asked == [True]
