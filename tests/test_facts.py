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


def _remote(monkeypatch, tensors, kinds):
    """The probe reading from the hub, with the plugin's tools and the hub stood in: `kinds`
    names each tensor's part, as `vllm_exl3_plugin.parts` would."""
    import enum
    import sys
    import types
    from vllm_untwisted import facts_probe

    class Part(str, enum.Enum):
        EXPERTS = "experts"; DRAFTER = "drafter"; VISION = "vision"; AUDIO = "audio"
        ENGRAM = "engram"; EMBED = "embed"; HEAD = "head"; OTHER = "other"

    def parts_of(t, config=None):
        out = {}
        for name, (shape, _d, nbytes) in t.items():
            b, n = out.get(Part(kinds[name]), (0, 0))
            out[Part(kinds[name])] = (b + nbytes, n + shape[0])
        return out
    parts = types.ModuleType("vllm_exl3_plugin.parts")
    parts.Part, parts.parts_of = Part, parts_of
    parts.part_of = lambda name, config=None: Part(kinds[name])
    seen = {}

    def preflight(shapes, degrees, config):
        seen.setdefault("shapes", []).append(sorted(shapes))
        return {"degrees": {d: {"usable": True, "blocked": [], "uneven": [], "busiest": 0,
                                "provisional": False} for d in degrees}}
    tools = types.SimpleNamespace(
        _checkpoint=types.SimpleNamespace(remote_tensors=lambda r, v: tensors,
                                          remote_config=lambda r, v: {"num_hidden_layers": 1}),
        checkpoint_survey=types.SimpleNamespace(
            NEVER_LOADED=frozenset({Part.VISION, Part.AUDIO, Part.DRAFTER}),
            summarize=lambda t, c: {"bytes": sum(b for _s, _d, b in t.values()), "buckets": {},
                                    "clean": True, "unrecognized_families": {}}),
        tp_preflight=types.SimpleNamespace(trellis_shapes=lambda t: dict(t), preflight=preflight))
    pkg = types.ModuleType("vllm_exl3_plugin.tools")
    pkg.__dict__.update(vars(tools))
    plugin = types.ModuleType("vllm_exl3_plugin")
    plugin.parts = parts
    monkeypatch.setitem(sys.modules, "vllm_exl3_plugin", plugin)
    monkeypatch.setitem(sys.modules, "vllm_exl3_plugin.parts", parts)
    monkeypatch.setitem(sys.modules, "vllm_exl3_plugin.tools", pkg)
    hub = types.ModuleType("huggingface_hub")

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            return types.SimpleNamespace(sha="c" * 40, siblings=[])
    hub.HfApi = Api
    hub.hf_hub_download = lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(facts_probe, "snapshot", lambda r, v: (None, None))
    monkeypatch.setattr(facts_probe.metadata, "version", lambda name: "p1")
    return facts_probe.gather("org/m", "main", [2]), seen


def test_what_each_tensor_is_comes_from_the_plugin_s_parts(monkeypatch):
    """Hy4-flash's names -- `vit.`, `dfly_layers.`, `engram_layer.multi_head_embedding.` --
    were wrong here in four ways at once: the table read as weights and active parameters,
    the tower and drafter as language model, and the split judged with the tower in it
    (2026-12-13). The plugin says what each tensor is; the probe only adds up."""
    tensors = {"x.experts.gate_up_proj": ((80,), "BF16", 1000), "x.o_proj": ((20,), "BF16", 400),
               "x.embed_tokens": ((3,), "BF16", 30), "x.lm_head": ((3,), "BF16", 30),
               "vit.q": ((4,), "BF16", 40), "x.audio": ((1,), "BF16", 10),
               "dfly_layers.q": ((6,), "BF16", 60), "x.table": ((50,), "BF16", 5000)}
    kinds = {"x.experts.gate_up_proj": "experts", "x.o_proj": "other", "x.embed_tokens": "embed",
             "x.lm_head": "head", "vit.q": "vision", "x.audio": "audio",
             "dfly_layers.q": "drafter", "x.table": "engram"}
    got, seen = _remote(monkeypatch, tensors, kinds)
    assert got["bytes"] | {"buckets": None} == {
        "total": 6570, "vision": 50, "engram": 5000, "mtp": 60, "embedding": 30, "head": 30,
        "experts": 1000, "buckets": None}
    assert got["params"] == {"total": 117, "vision": 5, "drafter": 6, "experts": 80, "engram": 50}
    # Split twice: whole, and text only -- without what serving text never loads.
    assert seen["shapes"][1] == ["x.embed_tokens", "x.experts.gate_up_proj", "x.lm_head",
                                 "x.o_proj", "x.table"]
    f = {**got, "config": {"n_routed_experts": 8, "num_experts_per_tok": 2,
                           "num_hidden_layers": 1}}
    assert facts.summary(f)["params"] == {"total": 106, "active": 46, "vision": 5,
                                          "engram": 50, "drafter": 6}


def test_a_tied_head_is_the_embedding_on_the_card():
    """The plugin keeps the token embedding in host RAM; a tied model's head is that
    embedding, which the checkpoint stores once -- as the embedding -- and the card holds."""
    b = {"total": 1000, "vision": 0, "mtp": 0, "embedding": 100, "engram": 0}
    def vram(config, head):
        return facts.weight_bytes({"config": config, "bytes": {**b, "head": head}},
                                  embedding=False)
    assert vram({"tie_word_embeddings": False}, 100) == 900
    assert vram({"tie_word_embeddings": True}, 0) == 1000
    assert vram({}, 0) == 1000          # unsaid: transformers' default, and no head stored
    assert vram({}, 100) == 900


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


def test_a_checkpoint_s_processor_is_read_for_its_image_limit(tmp_path):
    """What an image's size is limited in, and whether video and audio are taken -- from
    the processor's configs, wherever the checkpoint keeps them (`inputs.py`)."""
    import json as j
    from vllm_untwisted import facts_probe
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    (qwen / "preprocessor_config.json").write_text(j.dumps({
        "image_processor_type": "Qwen2VLImageProcessorFast", "patch_size": 16,
        "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "image_mean": [0.5]}))
    (qwen / "video_preprocessor_config.json").write_text(j.dumps({"patch_size": 16}))
    got = facts_probe._processor(str(qwen), "q", "main")
    assert got["image"]["image_processor_type"] == "Qwen2VLImageProcessorFast"
    assert got["image"]["size"] == {"longest_edge": 16777216, "shortest_edge": 65536}
    assert "image_mean" not in got["image"] and got["video"] is True and got["audio"] is False
    gemma = tmp_path / "gemma"
    gemma.mkdir()
    (gemma / "processor_config.json").write_text(j.dumps({
        "image_processor": {"image_processor_type": "Gemma4ImageProcessor", "max_soft_tokens": 280},
        "video_processor": {"num_frames": 32}, "feature_extractor": {"sampling_rate": 16000}}))
    got = facts_probe._processor(str(gemma), "g", "main")
    assert (got["image"]["max_soft_tokens"], got["video"], got["audio"]) == (280, True, True)


def test_a_short_convolution_is_no_kv_a_token():
    """LFM3's 13 `conv` layers were counted as full attention: its KV a token thrice what it
    is, and every prediction of its tokens 40% short (2026-12-25)."""
    from vllm_untwisted import facts as F
    types = ["conv"] * 13 + ["full_attention"] * 6 + ["sliding_attention"] * 5
    assert F.layer_kinds({"config": {"num_hidden_layers": 24, "layer_types": types}}) == \
        {"full": 6, "sliding": 5, "linear": 13}


def test_a_drafter_s_layers_are_in_the_sliding_shape():
    """Its full layers beside the target's; its sliding ones at the target's window, scaled
    to what its own holds -- or, the target having none, at its own (Qwen3.5-2B's DFlash2)."""
    from vllm_untwisted import facts as F
    def cfg(types, window=None, heads=2, dim=128):
        return {"config": {"num_hidden_layers": len(types), "layer_types": types,
                           "num_key_value_heads": heads, "head_dim": dim,
                           **({"sliding_window": window} if window else {})}}
    hybrid = cfg(["full_attention"] * 6 + ["linear_attention"] * 18)
    drafter = cfg(["sliding_attention"] * 5, window=2048, heads=8)
    full, sliding, window = F.drafted_shape(hybrid, drafter)
    assert window == 2048 and full == 6 * F.layer_bytes(hybrid)[0]
    assert sliding == 5 * F.layer_bytes(drafter)[1]
    assert F.drafted_shape(hybrid, None) is None and F.sliding_shape(hybrid) is None
    gemma = cfg(["sliding_attention"] * 5 + ["full_attention"], window=1024)
    base = F.sliding_shape(gemma)
    full, sliding, window = F.drafted_shape(gemma, drafter)
    assert window == 1024 and full == base[0]
    assert sliding == pytest.approx(base[1] + 5 * F.layer_bytes(drafter)[1] * 2)
    head = F.drafted_shape(gemma, None, own_head=True)
    assert head[0] == base[0] + F.layer_bytes(gemma)[0] and head[1] == base[1]


def test_gigakv_s_scratch_is_one_flat_slab_at_any_context():
    """GigaKV keeps one capped bf16 slab beside its cache, reserved in the profile run:
    on the pinned plugin (a00f55d) Qwen3-4B's 4b4b cache is the same at 8K as at 32K -- where
    the plugin before it took a bf16 K and V of the whole context, 2 GiB on Laguna-S at 1M.
    None for another type."""
    laguna = {"config": {"num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": 128,
                         "layer_types": ["full_attention"] * 10 + ["sliding_attention"] * 30,
                         "sliding_window": 512}}
    assert facts.kv_scratch_bytes(laguna, "giga_4b4b", 1048576, degree=2) == 16 * 2**20
    assert facts.kv_scratch_bytes(laguna, "giga_2b2b", 1000) == 16 * 2**20
    assert facts.kv_scratch_bytes(laguna, "manifold_4b4b", 1000) == 16 * 2**20   # its old name
    assert facts.kv_scratch_bytes(laguna, "turboquant_4bit_nc", 1048576) == 0.0
