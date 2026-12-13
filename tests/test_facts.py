"""Model facts: read from the checkpoint by revision, cached but never a source, and the
arithmetic that ranks candidates from them."""

import sys
from pathlib import Path

import pytest

from vllm_untwisted import engine_env, facts
from vllm_untwisted.store import Store


def synthetic(config: dict, *, total=10 * 2**30, vision=0, mtp=0, experts=0, tp=None,
              generation=None, commit="a" * 40) -> dict:
    from vllm_untwisted.facts_probe import SCHEMA
    return {"schema": SCHEMA, "repo": "org/m", "revision": "r", "commit": commit,
            "source": "cache", "config": config, "generation": generation or {},
            "bytes": {"total": total, "vision": vision, "mtp": mtp, "experts": experts,
                      "buckets": {}},
            "clean": True, "unrecognized": {}, "tp": tp or {}}


LLAMA = {"num_hidden_layers": 16, "num_key_value_heads": 8, "head_dim": 64}
QWEN_HYBRID = {"text_config": {"num_hidden_layers": 64, "num_key_value_heads": 4,
                               "head_dim": 256, "full_attention_interval": 4}}
GEMMA = {"text_config": {"num_hidden_layers": 30, "num_key_value_heads": 8, "head_dim": 256,
                         "num_global_key_value_heads": 2, "global_head_dim": 512,
                         "sliding_window": 1024,
                         "layer_types": ["sliding_attention"] * 25 + ["full_attention"] * 5}}


def test_layer_kinds_from_each_way_configs_say_it():
    assert facts.layer_kinds(synthetic(LLAMA)) == {"full": 16, "sliding": 0, "linear": 0}
    assert facts.layer_kinds(synthetic(QWEN_HYBRID)) == {"full": 16, "sliding": 0, "linear": 48}
    assert facts.layer_kinds(synthetic(GEMMA)) == {"full": 5, "sliding": 25, "linear": 0}


def test_kv_counts_full_layers_per_token_and_sliding_only_to_their_reach():
    llama = synthetic(LLAMA)
    assert facts.kv_bytes(llama, 1000) == 16 * 2 * 8 * 64 * 2 * 1000
    assert facts.kv_bytes(llama, 1000, "fp8") == facts.kv_bytes(llama, 1000) / 2
    gemma = synthetic(GEMMA)
    full = 5 * 2 * 2 * 512 * 2          # full layers, their own heads and width
    sliding = 25 * 2 * 8 * 256 * 2      # sliding layers, the window and what is in flight
    reach = 1023 + facts.SLIDING_IN_FLIGHT
    assert facts.kv_bytes(gemma, 100_000) == full * 100_000 + sliding * reach
    assert facts.kv_bytes(gemma, 2048) == (full + sliding) * 2048
    # Linear-attention layers cost nothing per token.
    assert facts.kv_bytes(synthetic(QWEN_HYBRID), 10) == 16 * 2 * 4 * 256 * 2 * 10


def test_weights_leave_out_what_is_not_loaded():
    f = synthetic(LLAMA, total=100, vision=10, mtp=5)
    assert facts.weight_bytes(f) == 95                      # no draft: MTP head not loaded
    assert facts.weight_bytes(f, vision=False) == 85        # language_model_only
    assert facts.weight_bytes(f, mtp=True) == 100


def test_a_checkpoint_may_split_only_serving_text():
    """Hy4-flash's shape: the language model splits, the vision tower does not."""
    f = synthetic(LLAMA, tp={"2": {"usable": False, "usable_without_vision": True,
                                   "blocked": 3, "uneven": 0, "busiest": 1.0,
                                   "provisional": False}})
    assert facts.splittable(f, 2) is False
    assert facts.splittable(f, 2, vision=False) is True
    assert facts.splittable(f, 1) is True
    assert facts.splittable(synthetic(LLAMA), 2) is None  # not judged: not EXL3


def test_sampling_defaults_are_the_generation_configs():
    f = synthetic(LLAMA, generation={"temperature": 0.6, "top_p": 0.9, "eos_token_id": 2})
    assert facts.sampling_defaults(f) == {"temperature": 0.6, "top_p": 0.9}


# -- the cache ---------------------------------------------------------------------------

@pytest.fixture
def store():
    with Store() as s:
        yield s


@pytest.fixture
def probes(monkeypatch):
    calls = []

    async def run(script, request, launcher, timeout=0):
        calls.append(request)
        return {**synthetic(LLAMA, commit=PROBED[0]), "complete": True}
    monkeypatch.setattr(engine_env, "run", run)
    return calls


PROBED = ["a" * 40]


async def test_facts_are_cached_by_repo_and_revision(store, probes):
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    assert len(probes) == 1


async def test_another_plugin_makes_them_stale(store, probes):
    """The splitting verdicts are the plugin's, and change with it."""
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p2")
    assert len(probes) == 2


async def test_a_revision_that_moved_makes_them_stale(store, probes, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    refs = tmp_path / "models--org--m" / "refs"
    refs.mkdir(parents=True)
    (refs / "r").write_text("a" * 40)
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    (refs / "r").write_text("b" * 40)
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    assert len(probes) == 2


# -- the probe itself, on real checkpoints when they are here ----------------------------------

def cached(repo: str, revision: str) -> bool:
    from vllm_untwisted.adapters import hub_cache
    return (hub_cache() / f"models--{repo.replace('/', '--')}" / "refs" / revision).is_file()


async def test_the_probe_reads_the_revision_asked_for():
    """A repo with a branch per bit rate: the snapshot is the one for this revision, not
    whichever cached one holds the most weights."""
    pytest.importorskip("vllm_exl3_plugin.tools")
    repo = "turboderp/Qwen3.8-27B-exl3"
    if not (cached(repo, "3.00bpw") and cached(repo, "5.00bpw")):
        pytest.skip("needs both revisions cached")
    from vllm_untwisted import facts_probe
    got = {}
    for rev in ("3.00bpw", "5.00bpw"):
        found = await engine_env.run(facts_probe.__file__, {"repo": repo, "revision": rev,
                                                            "degrees": [1, 2]},
                                     (sys.executable,))
        got[rev] = found["config"]["quantization_config"]["bits"]
    assert got == {"3.00bpw": 3.0, "5.00bpw": 5.0}


async def test_facts_from_an_older_probe_are_stale(store, probes):
    """A cached result missing what the probe now reports is not read as zeros."""
    old = synthetic(LLAMA)
    old["schema"] = 1
    store.put_model_facts("org/m", "r", old, "p1")
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    assert len(probes) == 1


def test_sliding_layers_are_paged_as_vllm_pads_them():
    """Gemma 4 26B: 5 full layers of 2 heads of 512, 25 sliding of 8 heads of 256 over 1024
    tokens, each at its own page. 8 full and 9 sliding are paged as 9 and 9."""
    gemma = {"config": {"text_config": {
        "num_hidden_layers": 30, "num_key_value_heads": 8, "head_dim": 256,
        "num_global_key_value_heads": 2, "global_head_dim": 512, "sliding_window": 1024,
        "layer_types": ["sliding_attention"] * 5 + ["full_attention"]
                       + (["sliding_attention"] * 5 + ["full_attention"]) * 4}}}
    assert facts.sliding_shape(gemma) == (5 * 4096, 25 * 8192, 1024)
    assert facts.sliding_shape(gemma, "fp8") == (5 * 2048, 25 * 4096, 1024)
    odd = {"config": {"num_hidden_layers": 17, "num_key_value_heads": 4, "head_dim": 128,
                      "sliding_window": 4096,
                      "layer_types": ["full_attention"] * 8 + ["sliding_attention"] * 9}}
    assert facts.sliding_shape(odd) == (9 * 2048, 9 * 2048, 4096)
    assert facts.sliding_shape({"config": {"num_hidden_layers": 4}}) is None


def test_an_mla_model_caches_a_latent_a_layer_whole_on_every_rank():
    """Hy4-flash: 30 sliding and 12 DeepSeek sparse layers, each caching a 512 + 64 latent
    a token, the sparse ones an fp8 indexer key beside it -- 0.34 GiB planned at 32K in fp8.
    Keys and values a head would have said seven times that."""
    hy4 = {"config": {"model_type": "hy_v4_flash", "num_hidden_layers": 42, "num_attention_heads": 32,
                      "num_key_value_heads": 32, "head_dim": 64, "kv_lora_rank": 512,
                      "qk_rope_head_dim": 64, "index_head_dim": 128, "sliding_window": 512,
                      "layer_types": ["sliding_attention"] * 30 + ["deepseek_sparse_attention"] * 12}}
    assert facts.mla(hy4) and facts.kv_replicated(hy4)
    assert facts.layer_bytes(hy4, "fp8") == (576 + 128 + 4, 576)
    assert facts.kv_bytes(hy4, 32768, "fp8") / 2**30 == pytest.approx(0.34, abs=0.01)
    assert not facts.kv_replicated(synthetic(LLAMA))



async def test_facts_read_from_part_of_a_download_are_read_again(store, probes):
    """A download stopped part way left a snapshot of some shards; what was read from it
    is not what the revision is, and is read again -- from the hub, by the probe."""
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    stored = store.model_facts("org/m", "r")
    store.put_model_facts("org/m", "r", {**stored["facts"], "source": "cache", "complete": False}, "p1")
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    assert len(probes) == 2


def test_a_snapshot_of_some_shards_is_not_a_download(tmp_path):
    from vllm_untwisted import facts_probe
    import json as j
    (tmp_path / "model.safetensors.index.json").write_text(j.dumps(
        {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
    (tmp_path / "model-1.safetensors").write_bytes(b"")
    (tmp_path / "ngram_embedding.safetensors").write_bytes(b"")
    assert not facts_probe.complete(str(tmp_path))
    (tmp_path / "model-2.safetensors").write_bytes(b"")
    assert facts_probe.complete(str(tmp_path))


def _remote(monkeypatch, tensors, siblings):
    """The probe reading from the hub, with the plugin's tools and the hub stood in."""
    import sys
    import types
    from vllm_untwisted import facts_probe
    tools = types.SimpleNamespace(
        _checkpoint=types.SimpleNamespace(remote_tensors=lambda r, v: tensors,
                                          remote_config=lambda r, v: {"num_hidden_layers": 1}),
        checkpoint_survey=types.SimpleNamespace(
            NEVER_LOADED=("visual", "mtp"),
            summarize=lambda t, c: {"bytes": sum(b for _s, _d, b in t.values()), "buckets": {},
                                    "clean": True, "unrecognized_families": {}}),
        tp_preflight=types.SimpleNamespace(trellis_shapes=lambda t: {}))
    pkg = types.ModuleType("vllm_exl3_plugin.tools")
    pkg.__dict__.update(vars(tools))
    monkeypatch.setitem(sys.modules, "vllm_exl3_plugin", types.ModuleType("vllm_exl3_plugin"))
    monkeypatch.setitem(sys.modules, "vllm_exl3_plugin.tools", pkg)
    hub = types.ModuleType("huggingface_hub")

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            return types.SimpleNamespace(sha="c" * 40, siblings=[
                types.SimpleNamespace(rfilename=n, size=s) for n, s in siblings])
    hub.HfApi = Api
    hub.hf_hub_download = lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(facts_probe, "snapshot", lambda r, v: (None, None))
    monkeypatch.setattr(facts_probe.metadata, "version", lambda name: "p1")
    return facts_probe.gather("org/m", "main", [1])


def test_an_engram_table_the_shards_index_is_counted_once(monkeypatch):
    """Qwen4-35B-A3B's base indexes its table in its shards, and the hub lists the file:
    read remotely, its bytes were the shards' sum -- table and all -- plus the table again,
    144 GiB for some 106 (2026-12-11)."""
    tensors = {"model.layers.0.mlp.weight": ((10,), "BF16", 1000),
               "model.ngram_embedding.weight": ((50,), "BF16", 5000)}
    got = _remote(monkeypatch, tensors, [("ngram_embedding.safetensors", 5000)])
    assert (got["bytes"]["total"], got["bytes"]["engram"]) == (6000, 5000)
    assert got["engram_once"] is True


def test_an_engram_table_the_index_never_names_is_added_from_the_listing(monkeypatch):
    """An EXL3 quant keeps its table in a file of its own, outside the index: its size is
    the hub's listing's."""
    tensors = {"model.layers.0.mlp.weight": ((10,), "BF16", 1000)}
    got = _remote(monkeypatch, tensors, [("ngram_embedding.safetensors", 5000)])
    assert (got["bytes"]["total"], got["bytes"]["engram"]) == (6000, 5000)


def test_hy4_flash_s_engram_table_is_known_by_its_own_name(monkeypatch):
    """Hy4-flash names its table `engram_layer.multi_head_embedding`, and the plugin lists
    its quant's separate file with the shards: unrecognized, the 60 GiB table read as
    weights -- twice from the hub, once as tensors and once from the listing -- and the
    base's 63B parameters of it as active ones (2026-12-13)."""
    table = "model.layers.1.engram_layer.multi_head_embedding.embedding.trellis"
    tensors = {"model.layers.0.mlp.experts.gate_up_proj": ((80,), "BF16", 1000),
               "model.layers.0.self_attn.o_proj.weight": ((20,), "BF16", 400),
               table: ((50,), "BF16", 5000)}
    got = _remote(monkeypatch, tensors, [("ngram_embedding.safetensors", 5000)])
    assert (got["bytes"]["total"], got["bytes"]["engram"]) == (6400, 5000)
    assert got["params"] == {"total": 100, "vision": 0, "experts": 80, "engram": 50}


def test_an_expert_count_under_any_of_its_names_makes_a_mixture():
    """Hy4-flash's `n_routed_experts`: read only as `num_experts`, it was dense, and the
    guide offered nothing to set for its experts."""
    f = {"repo": "tencent/Hy4-flash", "revision": "main", "commit": "c", "clean": True,
         "config": {"n_routed_experts": 512, "num_experts_per_tok": 16, "num_hidden_layers": 1},
         "bytes": {"total": 0, "vision": 0, "mtp": 0, "embedding": 0, "engram": 0, "experts": 0}}
    assert facts.summary(f)["experts"] == 512


async def test_facts_that_counted_an_indexed_engram_twice_are_read_again(store, probes):
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    stored = store.model_facts("org/m", "r")["facts"]
    old = {k: v for k, v in stored.items() if k != "engram_once"}
    store.put_model_facts("org/m", "r", {**old, "source": "hub",
                                         "params": {"total": 1, "engram": 20}}, "p1")
    await facts.gather(store, "org/m", "r", ("vllm",), plugin="p1")
    assert len(probes) == 2


@pytest.mark.parametrize("files,whole", [
    (["model.safetensors", "cal_trace.safetensors"], True),
    (["cal_trace.safetensors", "ngram_embedding.safetensors"], False),     # sidecars, no weights
    (["model-00001-of-00002.safetensors", "cal_trace.safetensors"], False),  # a shard short
    (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], True),
    (["weights.safetensors"], True),                                         # unusual: any will do
])
def test_without_an_index_only_the_model_s_shards_are_its_weights(tmp_path, files, whole):
    """exllamav3 publishes its calibration trace, n-gram tables and alternative MTP heads as
    safetensors beside the weights: a snapshot of those alone is not a download of the quant
    (the plugin's fix for index-less quants, 2026-12-12)."""
    from vllm_untwisted import adapters, facts_probe
    for f in files:
        (tmp_path / f).write_bytes(b"")
    assert facts_probe.complete(str(tmp_path)) is whole
    assert adapters.weights_without_index(files) is whole


def test_the_reserve_a_sliding_model_s_promise_takes_grows_with_its_sequences():
    """Rendered for the plugin too (EXL3_KV_RESERVE): it plans whole requests at the
    context, and each that may run at once pays its window."""
    gemma = {"config": {"text_config": {
        "num_hidden_layers": 30, "num_key_value_heads": 8, "head_dim": 256,
        "num_global_key_value_heads": 2, "global_head_dim": 512, "sliding_window": 1024,
        "layer_types": ["sliding_attention"] * 5 + ["full_attention"]
                       + (["sliding_attention"] * 5 + ["full_attention"]) * 4}}}
    one = facts.sliding_reserve(gemma, "auto", 32768, 1.0, 1)
    four = facts.sliding_reserve(gemma, "auto", 32768, 1.0, 4)
    assert one == 1.0 and 1.0 < four < 4.0
    assert facts.sliding_reserve(gemma, "auto", 262144, 1.0, 4) < four   # a smaller share
    flat = {"config": {"num_hidden_layers": 4, "num_key_value_heads": 8, "head_dim": 128}}
    assert facts.sliding_reserve(flat, "auto", 32768, 1.0, 4) == 1.0
