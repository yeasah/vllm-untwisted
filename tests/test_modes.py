"""Modes: `handle:mode` resolved, its recommendations applied as defaults, and its LoRA
loaded into the intent's engine and named by the request -- with nothing internal reaching
the client."""

import json
import sys
import textwrap
from pathlib import Path

import httpx
import pytest
import yaml

from vllm_untwisted import adapters, modes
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
      quants:
      - {name: 'BF16', repo: 'org/base'}
      loras:
      - name: 'Fast'
        repo: 'org/fast-lora'
      - name: 'Deep'
        repo: 'org/deep-lora'
        path: 'l07'
      - name: 'Remote'
        repo: 'org/not-downloaded'
      sampling_configs:
      - name: 'Instruct'
        temperature: 0.7
        top_k: 20
        presence_penalty: 1.5
      modes:
      - name: 'quick'
        description: 'fast and terse'
        lora: 'Fast'
        sampling_config: 'Instruct'
        default_reasoning: 'none'
      - name: 'deep'
        lora: 'Deep'
      - name: 'plain'
        sampling_config: 'Instruct'
      - name: 'remote'
        lora: 'Remote'
    - model: 'Org/Other'
      modes:
      - name: 'foreign'
    """


def cache_lora(cache: Path, repo: str, rank: int, sub: str | None = None) -> Path:
    root = cache / f"models--{repo.replace('/', '--')}"
    snap = root / "snapshots" / "abc123"
    target = snap / sub if sub else snap
    target.mkdir(parents=True)
    (target / "adapter_config.json").write_text(json.dumps({"r": rank}))
    (target / "adapter_model.safetensors").write_bytes(b"")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("abc123")
    return target


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cache_lora(cache, "org/fast-lora", 32)
    cache_lora(cache, "org/deep-lora", 8, sub="l07")
    return cache


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "s.db") as s:
        path = tmp_path / "models.yaml"
        path.write_text(textwrap.dedent(CATALOGUE))
        load_shipped(s, path)
        yield s


# -- resolution ----------------------------------------------------------------------

def intent(store, modes_=(("quick", None), ("plain", None)), handle="alpha", **kw):
    cid = store.add(EngineConfig(name=f"c-{handle}", options={"model": "m"},
                                 launcher=(sys.executable, FAKE)))
    return store.add_intent(f"intent {handle}", handle, cid, model="Org/Base",
                            modes=list(modes_), **kw)


def test_handle_colon_mode_resolves_to_the_intent_and_the_mode(store):
    iid = intent(store, modes_=[("quick", "q")])
    found = store.resolve("alpha:q")
    assert found.intent.id == iid and found.mode.as_ == "q"
    assert store.resolve("alpha:quick") is None  # what clients send is the `as`
    assert store.resolve("alpha").mode is None


def test_a_mode_must_belong_to_the_intents_base_model(store):
    with pytest.raises(KeyError, match="no mode"):
        intent(store, modes_=[("foreign", None)])
    # By id as well as by name, where nothing about the lookup scopes it to the model.
    other = store.find_entry("model", "Org/Other")
    foreign = store.find_entry("mode", "foreign", other.id)
    with pytest.raises(KeyError, match="no mode"):
        intent(store, modes_=[(foreign.id, None)], handle="beta")


def test_mode_parts_are_unique_and_typeable(store):
    with pytest.raises(ValueError, match="both be"):
        intent(store, modes_=[("quick", "x"), ("plain", "x")])
    with pytest.raises(ValueError, match="colon"):
        intent(store, modes_=[("quick", "has space")], handle="beta")


def test_modes_need_a_base_model(store):
    cid = store.add(EngineConfig(name="c", options={"model": "m"}))
    with pytest.raises(ValueError, match="base model"):
        store.add_intent("n", "h", cid, modes=[("quick", None)])


# -- what a mode does to a request ----------------------------------------------------------

def test_sampling_is_a_default_never_an_override():
    doc = {"temperature": 0.1}
    applied = modes.apply(doc, "/v1/chat/completions",
                          sampling={"temperature": 0.7, "top_k": 20})
    assert doc == {"temperature": 0.1, "top_k": 20} and applied == ["top_k"]


def test_each_endpoint_gets_only_what_it_takes():
    doc: dict = {}
    modes.apply(doc, "/v1/responses", sampling={"temperature": 0.7, "top_k": 20})
    assert doc == {"temperature": 0.7}


def test_reasoning_yields_to_anything_the_client_said_about_it():
    doc: dict = {}
    assert modes.apply(doc, "/v1/chat/completions", reasoning="none") == ["reasoning_effort"]
    doc = {"chat_template_kwargs": {"enable_thinking": True}}
    assert modes.apply(doc, "/v1/chat/completions", reasoning="none") == []
    doc = {"reasoning": {"summary": "auto"}}
    modes.apply(doc, "/v1/responses", reasoning="high")
    assert doc["reasoning"] == {"summary": "auto", "effort": "high"}


# -- adapters ---------------------------------------------------------------------------

async def test_a_cached_adapter_is_named_by_local_path_with_its_rank(cache):
    found = await adapters.locate({"repo": "org/fast-lora"}, (sys.executable,))
    assert Path(found.path).is_dir() and found.rank == 32


async def test_an_adapter_in_a_subfolder_is_found_there(cache):
    found = await adapters.locate({"repo": "org/deep-lora", "path": "l07"}, (sys.executable,))
    assert found.path.endswith("l07") and found.rank == 8


async def test_an_adapter_not_in_the_cache_is_fetched_and_a_failure_said(cache):
    """Downloaded rather than refused -- it has to be local to serve anyway -- and the rank
    read from it, never stated in the catalogue. Offline, as here, the refusal says why."""
    with pytest.raises(adapters.AdapterError, match="cannot download"):
        await adapters.locate({"repo": "org/not-downloaded"}, (sys.executable,))


def test_a_config_read_ahead_is_not_an_adapter_to_serve(cache):
    """Reading an adapter's rank ahead fetches its config alone: that tells its rank, but
    a start still needs its weights downloaded."""
    cache_lora(cache, "org/ahead-lora", 16)
    (cache / "models--org--ahead-lora/snapshots/abc123/adapter_model.safetensors").unlink()
    entry = {"repo": "org/ahead-lora"}
    assert adapters.cached_rank(entry) == 16
    assert adapters.cached(entry) is None
    assert adapters.cached({"repo": "org/fast-lora"}) is not None


async def test_a_config_is_read_from_the_cache_before_the_hub(cache):
    assert (await adapters.config({"repo": "org/fast-lora"}, (sys.executable,)))["r"] == 32
    with pytest.raises(adapters.AdapterError, match="cannot read"):
        await adapters.config({"repo": "org/nowhere-lora"}, (sys.executable,))


def test_lora_buffers_are_every_wrapped_layer_at_rank_one():
    """A dense model: q, k, v packed and o; gate and up packed and down -- each rank x (in
    per slice + out) -- with the embedding and head wrapped whatever the adapter targets."""
    config = {"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
              "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 16,
              "vocab_size": 100}
    got = adapters.buffer_elements(config)
    assert got["attention"] == 2 * ((3 * 8 + (2 + 2) * 4) + (2 * 4 + 8))
    assert got["mlp"] == 2 * ((2 * 8 + 2 * 16) + (16 + 8))
    assert got["embedding_head"] == 2 * (100 + 8) and got["experts"] == 0
    moe = adapters.buffer_elements({**config, "num_experts": 4, "moe_intermediate_size": 6})
    assert moe["experts"] == 2 * 4 * 3 * (8 + 6) and moe["mlp"] == 0
    # An output gate doubles q; a linear-attention layer is q, k, v, z in four slices,
    # b and a in two, and out.
    gated = adapters.buffer_elements({**config, "attn_output_gate": True})
    assert gated["attention"] - got["attention"] == 2 * (2 * 4)
    hybrid = adapters.buffer_elements(
        {**config, "linear_num_key_heads": 1, "linear_key_head_dim": 4,
         "linear_num_value_heads": 2, "linear_value_head_dim": 4}, {"full": 1, "linear": 1})
    assert hybrid["attention"] == ((3 * 8 + (2 + 2) * 4) + (2 * 4 + 8)) + \
        ((4 * 8 + 2 * 4 + 2 * 8) + (2 * 8 + 2 * 2) + (2 * 4 + 8))


def test_the_slot_rank_is_the_smallest_vllm_size_that_holds_them():
    assert adapters.slot_rank([8, 24]) == 32
    assert adapters.slot_rank([64]) == 64


# -- through the router ---------------------------------------------------------------------

@pytest.fixture
def events(tmp_path) -> Path:
    return tmp_path / "events"


@pytest.fixture
async def manager(store, cache, tmp_path, events):
    cid = store.add(EngineConfig(name="base", launcher=(sys.executable, FAKE),
                                 options={"model": "m", "events_file": str(events)}))
    store.add_intent("Alpha", "alpha", cid, model="Org/Base",
                     modes=[("quick", None), ("deep", None), ("plain", None)])
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    yield m
    await m.stop()


@pytest.fixture
async def endpoint(manager):
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield client


def sent(events: Path) -> dict:
    lines = [l for l in events.read_text().splitlines() if l.startswith("body ")]
    return json.loads(lines[-1].removeprefix("body "))


def handed(manager) -> dict:
    """The config file the intent's engine was started with."""
    pid = next(iter(manager.engines.values())).record.pid
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return yaml.safe_load(Path(argv[argv.index(b"--config") + 1].decode()).read_text())


def chat(model: str, **extra) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


async def test_models_lists_each_mode_beside_its_handle(endpoint):
    data = (await endpoint.get("/v1/models")).json()["data"]
    ids = [m["id"] for m in data]
    assert ids == ["alpha", "alpha:quick", "alpha:deep", "alpha:plain"]
    assert data[1]["description"] == "fast and terse"
    # Listed as vLLM lists a LoRA: under the model it runs on.
    assert {m.get("parent") for m in data[1:]} == {"alpha"} and "parent" not in data[0]


async def test_a_mode_names_its_lora_applies_its_defaults_and_is_answered_as_sent(
        manager, endpoint, store, events):
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:quick"))
    assert r.status_code == 200
    base = store.find_entry("model", "Org/Base")
    lora = store.find_entry("lora", "Fast", base.id)
    got = sent(events)
    assert got["model"] == lora.id  # the adapter, by its internal name
    assert (got["temperature"], got["top_k"], got["presence_penalty"],
            got["reasoning_effort"]) == (0.7, 20, 1.5, "none")
    assert r.json()["model"] == "alpha:quick"
    assert set(r.headers["x-untwisted-applied"].split(",")) == {
        "temperature", "top_k", "presence_penalty", "reasoning_effort"}


async def test_the_engine_is_started_with_every_modes_adapter(manager, endpoint, store, cache):
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    config = handed(manager)
    loaded = {json.loads(m)["path"] for m in config["lora_modules"]}
    assert loaded == {str(cache / "models--org--fast-lora/snapshots/abc123"),
                      str(cache / "models--org--deep-lora/snapshots/abc123/l07")}
    assert config["enable_lora"] is True
    assert config["max_lora_rank"] == 32
    # Per-batch concurrency, and costly: the configuration's to set, not ours.
    assert "max_loras" not in config


async def test_a_clients_own_sampling_is_kept(endpoint, events):
    await endpoint.post("/v1/chat/completions", json=chat("alpha:plain", temperature=0.2))
    assert sent(events)["temperature"] == 0.2


async def test_the_plain_handle_is_the_base_model_without_defaults(manager, endpoint, events):
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    engine = next(iter(manager.engines.values()))
    assert sent(events)["model"] == engine.id and "temperature" not in sent(events)
    assert "x-untwisted-applied" not in r.headers


async def test_an_unknown_mode_is_not_found(manager, endpoint):
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:nope"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


async def test_an_adapter_that_cannot_be_loaded_refuses_the_start_and_says_why(
        manager, endpoint, store):
    """Not a request held until the client gives up: the start is refused before anything
    is spawned, and the request is answered with the reason."""
    cid = store.add(EngineConfig(name="b2", options={"model": "m"},
                                 launcher=(sys.executable, FAKE)))
    store.add_intent("Remote", "remote", cid, model="Org/Base", modes=[("remote", None)])
    r = await endpoint.post("/v1/chat/completions", json=chat("remote"), timeout=5.0)
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_failed"
    assert "cannot download" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_an_item_on_its_own_is_a_mode_like_any_other(manager, endpoint, store, events):
    """No bundle written for it: the adapter alone, by its own name."""
    iid = store.get_intent("Alpha").id
    store.update_intent(iid, modes=[("quick", None), ("deep", None), ("plain", None),
                                    ("Fast", "fast")])
    r = await endpoint.post("/v1/chat/completions", json=chat("alpha:fast"))
    assert r.status_code == 200 and r.json()["model"] == "alpha:fast"
    base = store.find_entry("model", "Org/Base")
    assert sent(events)["model"] == store.find_entry("lora", "Fast", base.id).id
    assert "temperature" not in sent(events)  # nothing but the adapter


async def test_an_intent_mixing_loras_in_a_batch_starts_with_room_for_them(
        manager, endpoint, store):
    from vllm_untwisted.requirements import Requirements
    store.update_intent("Alpha", requirements=Requirements(quant="BF16", concurrency=4,
                                                           loras=2))
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    assert handed(manager)["max_loras"] == 2


async def test_the_configurations_own_lora_sizing_is_kept(manager, endpoint, store):
    """max_loras is the configuration's to choose; its max_lora_rank is raised to what the
    adapters need but never lowered."""
    base = store.get("base")
    store.update(base.id, base.config.with_options(max_loras=3, max_lora_rank=64))
    await endpoint.post("/v1/chat/completions", json=chat("alpha"))
    config = handed(manager)
    assert (config["max_loras"], config["max_lora_rank"]) == (3, 64)


def test_an_adapter_of_the_routed_experts_is_told_from_one_of_the_shared_expert():
    assert not adapters.routed_experts({"target_modules": ["q_proj", "v_proj"]})
    assert not adapters.routed_experts({"target_modules": ["mlp.shared_expert.gate_proj"]})
    assert adapters.routed_experts({"target_modules": ["mlp.experts.0.gate_proj"]})
    assert adapters.routed_experts({"target_modules": r".*\.(q_proj|experts\.\d+\.up_proj)"})
    # PEFT reaches transformers 5's fused 3D experts as parameters.
    assert adapters.routed_experts({"target_modules": ["q_proj"],
                                    "target_parameters": ["mlp.experts.gate_up_proj"]})


def test_an_adapter_s_largest_rank_counts_its_rank_pattern():
    """ZelligeAI/Tessera-27B-B-CJK-LoRA: r 32, and one module at 96 in rank_pattern."""
    from vllm_untwisted import adapters
    assert adapters.max_rank({"r": 32, "rank_pattern": {"model.layers.3.mlp.down_proj": 96}}) == 96
    assert adapters.max_rank({"r": 16}) == 16 and adapters.max_rank({}) is None
    assert adapters.adapts_embedding({"target_modules": ["q_proj", "lm_head"]})
    assert not adapters.adapts_embedding({"target_modules": "all-linear"})
    assert adapters.saves_whole({"modules_to_save": ["embed_tokens"]}) == ["embed_tokens"]


async def test_an_adapter_of_the_head_is_served_where_vllm_can_and_one_carried_whole_never(
        manager, store, cache):
    """vLLM 0.35 serves LoRA on the embedding and the head with enable_lora_embedding_modules
    -- and skips those weights, with a warning, without it. A module carried whole
    (modules_to_save) is no LoRA at all."""
    from vllm_untwisted import adapters, probe
    intent = store.get_intent("Alpha")
    config = store.get(intent.configuration_id).config
    fast = cache / "models--org--fast-lora/snapshots/abc123/adapter_config.json"
    fast.write_text(json.dumps({"r": 8, "target_modules": ["q_proj", "lm_head"],
                                "rank_pattern": {"lm_head": 64}}))
    got = await manager._adapters(intent, "e1", config)
    assert got["max_lora_rank"] == 64                       # the pattern's, not r
    assert "enable_lora_embedding_modules" not in got       # this vLLM cannot
    manager.software = {probe.LORA_EMBEDDING: "yes"}
    got = await manager._adapters(intent, "e1", config)
    assert got["enable_lora_embedding_modules"] is True
    fast.write_text(json.dumps({"r": 8, "modules_to_save": ["embed_tokens"]}))
    with pytest.raises(adapters.AdapterError, match="whole"):
        await manager._adapters(intent, "e1", config)
