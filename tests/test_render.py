"""Rendering an intent for a slot: what it chooses, why, and what it refuses to render --
with the estimate ranking candidates and never deciding them."""

import httpx
import pytest

from vllm_untwisted import facts as F
from vllm_untwisted import render as R
from vllm_untwisted.facts_probe import SCHEMA
from vllm_untwisted.placement import Gpu, whole_box
from vllm_untwisted.requirements import Requirements
from vllm_untwisted.store import CatalogueEntry, Slot

GiB = 2**30
TWO = [Gpu(0, 16.0), Gpu(1, 16.0)]
CARD = Slot("slot_a", "card0", (0,), 15.5)
PAIR = Slot("slot_p", "pair", (0, 1), 15.5)
MODEL = CatalogueEntry("cat_m", "model", "", "Org/M", None,
                       {"tool_parser": "qwen3_coder", "reasoning_parser": "qwen3"},
                       "shipped", False)
BARE = CatalogueEntry("cat_b", "model", "", "Org/B", None, {}, "shipped", False)
QUANT = CatalogueEntry("cat_q", "quant", "cat_m", "EXL3", None, {"repo": "org/m-exl3"},
                       "shipped", False)


def facts(*, weights=8.0, vision=0.0, experts=0.0, mtp=0.0, embedding=0.0, layers=16,
          kv_heads=8, head=128, tp=None, exl3=True, max_pos=131072) -> dict:
    return {"schema": SCHEMA, "repo": "org/m-exl3", "revision": "4.0bpw", "commit": "c" * 40,
            "source": "cache", "generation": {}, "clean": True, "unrecognized": {},
            "config": {"num_hidden_layers": layers, "num_key_value_heads": kv_heads,
                       "head_dim": head, "max_position_embeddings": max_pos,
                       "quantization_config": {"quant_method": "exl3" if exl3 else "fp8"}},
            "bytes": {"total": int((weights + vision + mtp) * GiB), "vision": int(vision * GiB),
                      "mtp": int(mtp * GiB), "experts": int(experts * GiB),
                      "embedding": int(embedding * GiB), "buckets": {}},
            "tp": tp or {}}


def req(**kw) -> Requirements:
    return Requirements(**{"quant": "cat_q", "revision": "4.0bpw", "context": 8192, **kw})


def best(**kw):
    model = kw.pop("model", MODEL)
    slot = kw.pop("slot", CARD)
    f = kw.pop("facts", facts())
    return R.render("n", req(**kw), model, QUANT, f, slot, TWO)[0]


def test_the_stated_needs_become_the_configuration():
    c = best(context=16384, concurrency=2, kv_reserve=1.5, tools=True, reasoning=True)
    o = c.config.options
    assert (o["model"], o["revision"], o["max_model_len"], o["max_num_seqs"]) == \
        ("org/m-exl3", "4.0bpw", 16384, 2)
    assert (o["tool_call_parser"], o["reasoning_parser"], o["enable_auto_tool_choice"]) == \
        ("qwen3_coder", "qwen3", True)
    # The reserve is the expert cache's to size from, and the KV the estimate counts.
    assert c.config.env == {"EXL3_KV_RESERVE": "1.5"}
    assert c.estimate.kv == F.kv_bytes(facts(), 16384) * 1.5


def test_a_parser_the_catalogue_does_not_name_is_said_not_invented():
    c = best(model=BARE, tools=True)
    assert "tool_call_parser" not in c.config.options
    assert any("no tool parser" in n for n in c.notes)


def test_the_most_precise_kv_that_fits_comes_first():
    # Big enough a context that full precision does not fit one card, fp8 does.
    f = facts(weights=9.0, layers=32)
    cands = R.render("n", req(context=65536), MODEL, QUANT, f, CARD, TWO)
    assert [c.config.option("kv_cache_dtype") for c in cands] == \
        ["fp8", "int8_per_token_head", "turboquant_4bit_nc", "nvfp4", None]
    assert [c.fits for c in cands] == [True, True, True, True, False]
    assert "nothing more precise fits" in cands[0].notes[0]
    assert "as precise as fp8, which also fits" in cands[1].notes[0]
    assert "less precise than fp8, which also fits" in cands[2].notes[0]
    assert "less precise than fp8" in cands[3].notes[0]


def test_turboquant_is_the_more_precise_4bit_cache():
    """Not peers: on the plugin's paired grid turboquant holds retrieval within a point where
    nvfp4 loses 2.5-6 (docs/kv-formats.md, 2026-12-17) -- nvfp4 is the fast one."""
    f = facts(weights=11.0, layers=32)    # only the 4-bit caches fit
    cands = R.render("n", req(context=65536), MODEL, QUANT, f, CARD, TWO)
    tq, nvfp4 = cands[0], cands[1]
    assert (tq.config.option("kv_cache_dtype"), nvfp4.config.option("kv_cache_dtype")) == \
        ("turboquant_4bit_nc", "nvfp4")
    assert tq.fits and nvfp4.fits
    assert "less precise than turboquant_4bit_nc" in nvfp4.notes[0]


def test_text_only_from_a_multimodal_checkpoint_leaves_the_tower_out():
    c = best(facts=facts(vision=1.0))
    assert c.config.option("language_model_only") is True
    assert c.estimate.weights == 8 * GiB


def test_vision_from_a_checkpoint_without_it_is_unrenderable():
    with pytest.raises(R.Unrenderable, match="no vision tower"):
        best(vision=True)


QWEN = {"image": {"image_processor_type": "Qwen2VLImageProcessorFast", "patch_size": 16},
        "video": True, "audio": False}


def test_images_are_held_to_a_size_in_their_processor_s_terms():
    """Images wanted: held to about 1 MP by default, as the processor takes it; video, which
    the profiler would otherwise measure instead, off; vLLM's processor cache at 0.5 GiB --
    kept twice, in the API server and the engine (`inputs.py`, the user, 2026-12-20)."""
    f = {**facts(vision=1.0), "processor": QWEN}
    c = best(facts=f, vision=True)
    assert c.config.option("mm_processor_kwargs") == {"max_pixels": 1 << 20}
    assert c.config.option("limit_mm_per_prompt") == {"video": 0}
    assert c.config.option("mm_processor_cache_gb") == 0.5
    assert c.config.option("language_model_only") is None
    assert best(facts=f, vision=True, max_pixels=1 << 22).config.option(
        "mm_processor_kwargs") == {"max_pixels": 1 << 22}
    # A processor whose limit is not known here: none set, and said.
    bare = best(facts=facts(vision=1.0), vision=True)
    assert bare.config.option("mm_processor_kwargs") is None
    assert any("model's own largest size" in n for n in bare.notes)
    # The model's own processor, where the quant carries none.
    assert best(facts=facts(vision=1.0), vision=True).config.option("mm_processor_kwargs") is None
    given = R.render("n", req(vision=True), MODEL, QUANT, facts(vision=1.0), CARD, TWO,
                     processor=QWEN)[0]
    assert given.config.option("mm_processor_kwargs") == {"max_pixels": 1 << 20}


def test_each_image_processor_is_limited_in_its_own_terms():
    """Read from vLLM and transformers (2026-12-20): pixels for Qwen's and HY-V4's, the
    longest edge for Pixtral's, tokens for Muse-Glimmer's, a token step for Gemma 4's --
    and none for one that cannot be held, Inkling-2's."""
    from vllm_untwisted import inputs as I
    def of(kind, **image):
        return I.image_limit({"image": {"image_processor_type": kind, **image}})
    assert of("Qwen2VLImageProcessorFast") == {"max_pixels": 1048576}
    assert of("HYV4VLImageProcessor") == {"max_pixels": 1048576}
    assert of("PixtralImageProcessorFast") == {"size": {"longest_edge": 1024}}
    assert of("MuseGlimmerImageProcessor", patch_size=14, merge_size=2) == {"max_image_tokens": 1337}
    assert of("Gemma4ImageProcessor", patch_size=16, pooling_kernel_size=3) == {"max_soft_tokens": 280}
    assert of("Gemma4UnifiedImageProcessor", patch_size=16, pooling_kernel_size=3) == \
        {"max_soft_tokens": 280}
    assert of("Inkling2ImageProcessor") is None
    assert I.image_limit(None) is None
    assert I.others_off({"video": True, "audio": True}) == {"video": 0, "audio": 0}
    assert I.others_off({"video": False, "audio": False}) == {}


def test_a_checkpoint_split_only_without_its_vision_tower():
    """Hy4-flash's shape, said as what it is when vision is wanted."""
    tp = {"2": {"usable": False, "usable_without_vision": True, "blocked": 4, "uneven": 0,
                "busiest": 1.0, "provisional": False}}
    f = facts(vision=1.0, tp=tp)
    assert best(facts=f, slot=PAIR).config.option("tensor_parallel_size") == 2
    with pytest.raises(R.Unrenderable, match="only without vision"):
        best(facts=f, slot=PAIR, vision=True)


def test_a_checkpoint_that_cannot_split_is_unrenderable_for_a_pair():
    tp = {"2": {"usable": False, "usable_without_vision": False, "blocked": 90,
                "uneven": 0, "busiest": 1.0, "provisional": False}}
    with pytest.raises(R.Unrenderable, match="cannot be split"):
        best(facts=facts(tp=tp), slot=PAIR)


def test_more_context_than_the_model_takes_is_unrenderable():
    with pytest.raises(R.Unrenderable, match="at most"):
        best(context=262144)


def test_offloaded_experts_get_the_whole_allowance():
    """A MoE whose experts do not fit with full-precision KV. The expert cache keeps in VRAM
    what fits whatever the host is allowed, so less allowed only means more on disk: the
    whole allowance, in whole GiB, never past the experts themselves -- a fit trims it."""
    f = facts(weights=16.0, experts=12.0)
    c = R.render("n", req(offload_gib=8.5, offload=("experts",)), MODEL, QUANT, f, CARD,
                 TWO)[0]
    off = c.config.option("cpu_offload_gb")
    assert c.fits and off == 8 and off == c.estimate.offloaded / GiB
    assert c.config.option("cpu_offload_params") == ["experts"]
    roomy = R.render("n", req(offload_gib=40, offload=("experts",)), MODEL, QUANT, f, CARD,
                     TWO)[0]
    assert roomy.config.option("cpu_offload_gb") == 12
    # Nothing allowed, nothing offloaded -- and so nothing fits.
    plain = R.render("n", req(), MODEL, QUANT, f, CARD, TWO)
    assert not any(c.fits for c in plain) and plain[0].config.option("cpu_offload_gb") is None


def test_vision_offload_is_named_as_vllm_names_it():
    f = facts(weights=15.0, vision=2.0, experts=6.0)
    c = best(facts=f, vision=True, offload_gib=8, offload=("experts", "vision"))
    assert c.config.option("cpu_offload_params") == ["experts", "visual"]


def test_throughput_mode_past_four_sequences():
    assert best(concurrency=4).config.option("performance_mode") is None
    assert best(concurrency=8, kv_reserve=2).config.option("performance_mode") == "throughput"


def test_an_estimate_that_rejects_still_says_by_how_much():
    c = best(facts=facts(weights=20.0))
    assert not c.fits and any("over the slot's budget" in n for n in c.notes)


def test_the_whole_box_renders_across_every_card():
    c = best(slot=whole_box(TWO))
    assert c.config.option("tensor_parallel_size") == 2
    assert c.estimate.budget == 32 * GiB


# -- over the API ----------------------------------------------------------------------------

@pytest.fixture
async def client(tmp_path, monkeypatch):
    import textwrap

    from vllm_untwisted.api import create_app
    from vllm_untwisted.catalogue import load_shipped
    from vllm_untwisted.engine import Supervisor
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store

    async def fake_gather(store, repo, revision, launcher, degrees=(), plugin=None,
                          refresh=False):
        return facts(weights=6.0)
    monkeypatch.setattr(F, "gather", fake_gather)

    async def no_probe(launcher, **kw):
        return {}
    from vllm_untwisted import fingerprint
    monkeypatch.setattr(fingerprint, "software", no_probe)

    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent("""\
        models:
        - model: 'Org/M'
          tool_parser: qwen3_coder
          quants:
          - name: 'EXL3'
            repo: 'org/m-exl3'
            revisions: '.*bpw'
        """))
    load_shipped(store, path)
    store.add_slot("card0", [0], 15.5)
    store.add_intent("Coder", "coder", model="Org/M",
                     requirements=Requirements(quant="EXL3", revision="4.0bpw", tools=True))
    app = create_app(store, Manager(store, lambda: Supervisor(), fingerprint={},
                                    reap_orphans=False, gpus=TWO), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c, store
    store.close()


async def test_render_over_the_api(client):
    c, _ = client
    [slot] = (await c.get("/api/intents/Coder/render")).json()
    assert slot["slot"] == "card0" and slot["candidates"][0]["fits"]
    assert "tool_call_parser: qwen3_coder" in slot["candidates"][0]["rendered"]


async def test_a_saved_render_is_a_derived_configuration_and_can_be_linked(client):
    c, store = client
    r = await c.post("/api/intents/Coder/render", json={"slot": "card0", "name": "coder-1",
                                                         "link": True})
    assert r.status_code == 201, r.text
    saved = store.get("coder-1")
    assert (saved.origin, saved.derived_by) == ("derived", "render")
    assert store.get_intent("Coder").configuration_id == saved.id


def test_an_exl3_token_embedding_is_not_counted_against_vram():
    # Measured on Qwen3.8-27B 3.00bpw: 11.81 GiB of weights by the file, 9.48 loaded --
    # its 2.37 GiB bf16 embedding is re-quantized into host RAM by the plugin.
    f = facts(weights=9.4, embedding=2.4)
    assert best(facts=f).estimate.weights == f["bytes"]["total"] - int(2.4 * GiB)
    stock = facts(weights=9.4, embedding=2.4, exl3=False)
    assert best(facts=stock).estimate.weights == stock["bytes"]["total"]


def test_offload_without_the_expert_cache_is_only_what_is_needed():
    """Not EXL3, or no experts offloaded: nothing reclaims VRAM afterwards, so only as much
    as the estimate is short, within the allowance."""
    f = facts(weights=16.0, experts=12.0, exl3=False)
    c = R.render("n", req(offload_gib=8, offload=("experts",)), MODEL, QUANT, f, CARD,
                 TWO)[0]
    assert c.fits and 1 <= c.config.option("cpu_offload_gb") < 8


def test_an_excluded_kv_dtype_is_never_a_candidate_whatever_it_would_win():
    f = facts(weights=11.0, layers=32)    # only the 4-bit caches fit
    cands = R.render("n", req(context=65536, exclude={"kv_cache_dtype": ("nvfp4",)}),
                     MODEL, QUANT, f, CARD, TWO)
    assert "nvfp4" not in [c.config.option("kv_cache_dtype") for c in cands]
    assert cands[0].config.option("kv_cache_dtype") == "turboquant_4bit_nc"


def test_an_engram_table_never_counts_against_vram():
    """Read from disk a step at a time (the plugin's engram.py): Qwen3.8-Flash-Next 2.05bpw
    is 33.9 GiB of weights and 24.4 GiB of table, and only the first is loaded."""
    f = facts(weights=33.9)
    f["bytes"]["total"] += int(24.4 * GiB)
    f["bytes"]["engram"] = int(24.4 * GiB)
    assert F.weight_bytes(f) == int(33.9 * GiB)


def test_parameters_are_total_and_active_with_the_tower_and_table_apart():
    """Qwen3.6-35B-A3B's base: 35.5B in the language model, 8 of 256 experts a token."""
    f = facts()
    f["config"].update(num_experts=256, num_experts_per_tok=8)
    f["params"] = {"total": 35.9e9, "vision": 0.4e9, "experts": 33.3e9, "engram": 0}
    p = F.summary(f)["params"]
    assert p["total"] == pytest.approx(35.5e9)
    assert p["active"] == pytest.approx(35.5e9 - 33.3e9 * (1 - 8 / 256))
    f["params"] = {"total": 27.8e9, "vision": 0.5e9, "experts": 0, "engram": 0}
    assert F.summary(f)["params"]["active"] == F.summary(f)["params"]["total"]   # dense


def test_a_bit_rate_comes_to_the_same_on_the_gpu_however_its_embedding_is_stored():
    """Qwen3.8-27B at 4.00bpw: turboderp's stores the embedding as bf16 (2.37 GiB), yeasah's
    quantized (0.60) -- 15.70 and 13.94 GiB of files, 12.27 and 12.28 on the GPU, since the
    plugin keeps either in host RAM. And 1.06 GiB of vision tower and MTP head beside."""
    def ckpt(embedding):
        f = facts(weights=12.27 - 0.2 + embedding, vision=0.86, mtp=0.2, embedding=embedding)
        return F.summary(f)
    bf16, quantized = ckpt(2.37), ckpt(0.60)
    assert bf16["weights_gib"] - quantized["weights_gib"] == pytest.approx(1.77, abs=0.02)
    assert bf16["vram_gib"] == pytest.approx(quantized["vram_gib"], abs=0.02)
    assert bf16["embedding_on_host"] and bf16["embedding_gib"] == 2.37
    stock = F.summary(facts(weights=12.0, embedding=1.0, exl3=False))
    assert not stock["embedding_on_host"] and stock["vram_gib"] == pytest.approx(12.0, abs=0.01)


def test_two_cards_hold_more_than_half_each_and_a_near_fit_uses_the_expert_cache():
    """A tensor-parallel engine holds more than its share of the weights on each card; and
    a fit the estimate makes by a hair is not counted on where the expert cache can be had --
    a 6.00bpw 35B-A3B on two 16 GB cards ran out of memory with nothing offloaded."""
    dual = Slot("slot_d", "dual", (0, 1), 15.5)
    alone = R.render("n", req(context=8192), MODEL, QUANT, facts(weights=26.0), dual, TWO)[0]
    assert alone.estimate.overhead == pytest.approx(2 * (R.OVERHEAD_PER_GPU + R.TP_EXTRA_PER_GPU))
    near = facts(weights=24.0, experts=18.0)
    cached = req(context=8192, offload_gib=24.0, offload=("experts",))
    whole = R.render("n", req(context=8192), MODEL, QUANT, near, dual, TWO)[0]
    assert whole.fits and whole.estimate.headroom < R.EXPERT_CACHE_MARGIN * whole.estimate.budget
    c = R.render("n", cached, MODEL, QUANT, near, dual, TWO)[0]
    assert c.config.option("cpu_offload_gb") == 9           # 18 GiB of experts, 9 a rank
    # With room to spare, the experts stay where they are.
    roomy = R.render("n", cached, MODEL, QUANT, facts(weights=16.0, experts=12.0), dual, TWO)[0]
    assert roomy.config.option("cpu_offload_gb") is None


def test_an_mla_models_kv_is_counted_on_every_card_it_spans():
    """Each rank holds the whole latent: two cards hold it twice, where heads would split."""
    f = facts(weights=8.0)
    f["config"].update({"kv_lora_rank": 512, "qk_rope_head_dim": 64})
    dual = Slot("slot_d", "dual", (0, 1), 15.5)
    one = R.render("n", req(context=65536), MODEL, QUANT, f, CARD, TWO)[0].estimate.kv
    two = R.render("n", req(context=65536), MODEL, QUANT, f, dual, TWO)[0].estimate.kv
    assert two == pytest.approx(2 * one)


def test_the_host_allowance_is_the_engines_and_divided_among_its_ranks():
    """vLLM's cpu_offload_gb is a rank's: a 16 GiB allowance on two cards is 8 each, not 16
    each -- which pinned 17 GiB for a 16 GiB intent (2026-12-11)."""
    f = facts(weights=40.0, experts=30.0)
    want = req(context=8192, offload_gib=16.0, offload=("experts",))
    dual = Slot("slot_d", "dual", (0, 1), 15.5)
    assert R.render("n", want, MODEL, QUANT, f, CARD, TWO)[0].config.option("cpu_offload_gb") == 16
    assert R.render("n", want, MODEL, QUANT, f, dual, TWO)[0].config.option("cpu_offload_gb") == 8


def test_experts_past_the_host_allowance_are_left_on_disk_not_out_of_reach():
    """Hy4-flash at 2.00bpw on one 16 GiB card: 35 GiB of its 41 are experts, 16 allowed the
    host. The expert cache reads the rest from disk as they are routed to, so the slot can
    serve it -- slowly, which is for the decode estimate to say; it was called out of reach
    (2026-12-13). A token's worth of experts a layer stays in VRAM, its working set."""
    f = facts(weights=41.0, experts=35.0, layers=4)
    f["config"].update(n_routed_experts=512, num_experts_per_tok=16)
    cands = R.render("n", req(offload_gib=16, offload=("experts",)), MODEL, QUANT, f, CARD, TWO)
    assert R.out_of_reach(cands) is None
    c = cands[0]
    assert c.fits and c.estimate.offloaded == 16 * GiB
    assert 0 < c.estimate.on_disk <= (35 - 16 - 35 * 16 / 512) * GiB
    assert c.estimate.needed <= c.estimate.budget
    assert any("on disk" in n for n in c.notes)
    # Without the expert cache, nothing goes to disk: out of reach, as it is.
    plain = R.render("n", req(offload_gib=16, offload=("experts",)), MODEL, QUANT,
                     {**f, "config": {**f["config"], "quantization_config": {"quant_method": "fp8"}}},
                     CARD, TWO)
    assert R.out_of_reach(plain) is not None
    assert all(c.estimate.on_disk == 0 for c in plain)


def test_offload_names_parts_where_the_plugin_takes_them():
    """Hy4-flash's tower is `vit`, Pixtral's `vision_tower`, Gemma's `embed_vision`: a module
    name segment, `visual`, offloaded only some. The plugin's `part:` selectors name what a
    tensor is (2026-12-20); an older plugin, segments as before."""
    f = facts(weights=15.0, vision=2.0, experts=6.0)
    r = req(vision=True, offload_gib=8, offload=("experts", "vision"))
    parted = R.render("n", r, MODEL, QUANT, f, CARD, TWO, parts=True)[0]
    assert parted.config.option("cpu_offload_params") == ["part:experts", "part:vision"]
    assert R.render("n", r, MODEL, QUANT, f, CARD, TWO)[0].config.option(
        "cpu_offload_params") == ["experts", "visual"]


SPECULATING = CatalogueEntry("cat_s", "model", "", "Org/S", None, {"spec_models": [
    {"method": "mtp", "num_speculative_tokens": 3},
    {"method": "eagle", "model": "org/s-eagle", "num_speculative_tokens": 3,
     "max_model_len": 65536}]}, "shipped", False)


def test_a_speculator_is_rendered_as_the_catalogue_lists_it():
    """The model's own head read at the target's revision -- a repo of a branch per bit rate
    would give it another's -- a drafter's repo at its own; a draft length the intent asks;
    a drafter's context no longer than the target's, which vLLM refuses rather than caps."""
    o = best(model=SPECULATING, speculator={"method": "mtp"}).config.options
    assert o["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3,
                                       "revision": "4.0bpw"}
    o = best(model=SPECULATING, speculator={"method": "eagle", "model": "org/s-eagle",
                                            "tokens": 2}).config.options
    assert o["speculative_config"] == {"method": "eagle", "model": "org/s-eagle",
                                       "num_speculative_tokens": 2, "max_model_len": 8192}
    assert "speculative_config" not in best(model=SPECULATING).config.options


def test_turboquant_is_never_rendered_with_a_speculator():
    """It gave dramatically wrong output with one (the user, 2026-12-23)."""
    dtypes = lambda **kw: [c.config.option("kv_cache_dtype") or "auto" for c in  # noqa: E731
                           R.render("n", req(**kw), SPECULATING, QUANT, facts(), CARD, TWO)]
    assert "turboquant_4bit_nc" in dtypes()
    assert "turboquant_4bit_nc" not in dtypes(speculator={"method": "mtp"})


def test_manifold_kv_is_rendered_with_a_model_s_own_head_only():
    """Correct under every speculator, but a drafter's own cache needs another dtype beside it
    and costs a hybrid its capacity: MTP only (the user, 2027-01-01)."""
    dtypes = lambda **kw: [c.config.option("kv_cache_dtype") or "auto" for c in  # noqa: E731
                           R.render("n", req(**kw), SPECULATING, QUANT, facts(), CARD, TWO,
                                    plugins=("manifold-kv",))]
    assert "manifold_4b4b" in dtypes(speculator={"method": "mtp"})
    eagle = dtypes(speculator={"method": "eagle", "model": "org/s-eagle"})
    assert not any(d.startswith("manifold_") for d in eagle) and "fp8" in eagle


def test_a_speculator_the_catalogue_no_longer_lists_is_unrenderable():
    with pytest.raises(R.Unrenderable, match="no longer lists"):
        best(model=SPECULATING, speculator={"method": "dflash", "model": "gone/drafter"})


def test_a_speculator_never_verifies_on_fa2():
    """FA2 splits the KV across thread blocks only for one-token queries: a draft's verify
    there collapses at depth. Triton instead, its draft held to what its 3D path takes;
    FlashInfer where Triton is refused, its draft left alone (the user, 2026-12-23)."""
    from vllm_untwisted.engine import EngineConfig
    spec = {"method": "dflash", "model": "d", "num_speculative_tokens": 15}
    c = EngineConfig(name="c", options={"model": "m", "kv_cache_dtype": "fp8",
                                        "speculative_config": spec})
    on, why = R.speculation_backend(c, {"fp8": "FLASH_ATTN"})
    assert on.option("attention_backend") == "TRITON_ATTN"
    assert on.option("speculative_config")["num_speculative_tokens"] == 7 and "FLASH_ATTN" in why
    on, _ = R.speculation_backend(c, {"fp8": "FLASH_ATTN"}, {"TRITON_ATTN"})
    assert on.option("attention_backend") == "FLASHINFER"
    assert on.option("speculative_config")["num_speculative_tokens"] == 15
    # Triton by vLLM's own choice (Gemma): the draft held, nothing forced.
    on, why = R.speculation_backend(c, {"fp8": "TRITON_ATTN"})
    assert on.option("attention_backend") is None
    assert on.option("speculative_config")["num_speculative_tokens"] == 7
    # FlashInfer, a backend not known yet, or no speculator: left alone.
    for known, conf in (({"fp8": "FLASHINFER"}, c), ({}, c),
                        ({"fp8": "FLASH_ATTN"}, c.with_options(speculative_config=None))):
        assert R.speculation_backend(conf, known) == (conf, None)


def test_a_speculator_s_weights_and_kv_are_counted_beside_the_target_s():
    """A head of the model's own: its weights, left out unless it drafts, and a layer of the
    target's KV a token. A drafter of its own: its weights as stored, and its KV by its own
    config -- a sliding drafter's held to its window, whatever the context."""
    f = facts(mtp=0.5)
    plain = best(model=SPECULATING, facts=f).estimate
    head = best(model=SPECULATING, facts=f, speculator={"method": "mtp"}).estimate
    assert head.weights - plain.weights == pytest.approx(0.5 * GiB)
    assert head.kv - plain.kv == pytest.approx(F.layer_bytes(f, "auto")[0] * 8192)
    drafter = {**facts(weights=1.0), "config": {
        "num_hidden_layers": 5, "num_key_value_heads": 8, "head_dim": 128,
        "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048}}
    own = R.render("n", req(speculator={"method": "eagle", "model": "org/s-eagle"}),
                   SPECULATING, QUANT, f, CARD, TWO, drafter=drafter)[0].estimate
    assert own.weights - plain.weights == pytest.approx(1.0 * GiB)
    window = 2047 + F.SLIDING_IN_FLIGHT
    assert own.kv - plain.kv == pytest.approx(5 * F.layer_bytes(drafter, "auto")[1] * window)
    assert F.draft_token_bytes(f, drafter) == 0.0                 # no full layer: no growth
    assert F.draft_token_bytes(f, None) == F.layer_bytes(f, "auto")[0]


def test_a_drafter_of_its_own_is_moved_off_flashinfer_unless_triton_refused_it():
    """Qwen3.6's DFlash2 drafted worse at depth on FlashInfer than on Triton, and its
    workspace costs besides; Gemma's on nvfp4, which Triton will not take, stays (the user's
    sweeps, 2026-12-24). A head of the model's own is the target's to place."""
    from vllm_untwisted.engine import EngineConfig
    spec = {"method": "dflash", "model": "d", "num_speculative_tokens": 7}
    c = EngineConfig(name="c", options={"model": "m", "kv_cache_dtype": "fp8",
                                        "speculative_config": spec})
    on, why = R.speculation_backend(c, {"fp8": "FLASHINFER"}, set(), "FLASHINFER")
    assert on.option("speculative_config")["attention_backend"] == "TRITON_ATTN" and "drafter" in why
    assert on.option("attention_backend") is None                   # the target's left alone
    assert R.speculation_backend(c, {}, set(), "FLASHINFER", True) == (c, None)
    assert R.speculation_backend(c, {}, set(), "TRITON_ATTN") == (c, None)
    head = c.with_options(speculative_config={"method": "mtp", "num_speculative_tokens": 3})
    assert R.speculation_backend(head, {}, set(), "FLASHINFER") == (head, None)


def test_a_speculator_drafts_what_its_drafter_declares_where_the_catalogue_says_nothing():
    bare = CatalogueEntry("cat_s2", "model", "", "Org/S", None, {"spec_models": [
        {"method": "mtp"}, {"method": "dflash", "model": "org/s-dflash"}]}, "shipped", False)
    o = best(model=bare, speculator={"method": "mtp"}).config.options
    assert o["speculative_config"]["num_speculative_tokens"] == 7        # nothing declared
    drafter = {**facts(weights=1.0), "config": {"num_hidden_layers": 5, "block_size": 16,
                                                "num_key_value_heads": 8, "head_dim": 128}}
    c = R.render("n", req(speculator={"method": "dflash", "model": "org/s-dflash"}), bare,
                 QUANT, facts(), CARD, TWO, drafter=drafter)[0]
    assert c.config.options["speculative_config"]["num_speculative_tokens"] == 15


def test_the_expert_cache_is_told_the_reserve_a_drafter_s_windows_take():
    """The plugin plans `EXL3_KV_RESERVE` requests at the context, a drafter's layers among
    them; told 1.0 for Qwen3.6-35B-A3B with DFlash2's five sliding layers, it kept 8,355
    tokens at every quant for a need of 19,959 (the user, 2026-12-27)."""
    f = facts()
    drafter = {**facts(weights=1.0), "config": {
        "num_hidden_layers": 5, "num_key_value_heads": 8, "head_dim": 128,
        "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048}}
    spec = {"method": "eagle", "model": "org/s-eagle"}
    alone = R.render("n", req(concurrency=4), SPECULATING, QUANT, f, CARD, TWO)[0]
    drafting = R.render("n", req(concurrency=4, speculator=spec), SPECULATING, QUANT, f, CARD,
                        TWO, drafter=drafter)[0]
    assert alone.config.env["EXL3_KV_RESERVE"] == "1"
    shape = R.kv_shape(f, R.speculator_entry(spec, SPECULATING.doc.get("spec_models")),
                       drafter, "auto")
    want = F.shaped_reserve(shape, 8192, 1.0, 4)
    assert want > 1.5
    assert drafting.config.env["EXL3_KV_RESERVE"] == f"{round(want, 3):g}"


def _by_kv(cands):
    return {(c.config.option("kv_cache_dtype") or "auto"): c for c in cands}


def test_turboquant_goes_unprotected_where_the_engine_rebalances_and_the_model_can_take_it():
    """`boundary:0` engages the fork's Q/K rebalancing (`probe.QK_BALANCE`): turboquant then
    keeps no layer at 16-bit -- better on Qwen3-4B than the stock four, at 32% more tokens --
    priced so. Without the capability, or without QK-norm gains to rebalance, protection
    stays: `boundary:0` alone would drop it for nothing (docs/kv-formats.md)."""
    qk = {**facts(), "qk_norm": True}
    def tq(f, qk_balance):
        c = _by_kv(R.render("n", req(), MODEL, QUANT, f, CARD, TWO, qk_balance=qk_balance))
        return c["turboquant_4bit_nc"], c["nvfp4"]
    tq_on, nv_on = tq(qk, True)
    tq_off, _ = tq(qk, False)
    assert tq_on.config.option("kv_cache_dtype_skip_layers") == ["boundary:0"]
    assert tq_off.config.option("kv_cache_dtype_skip_layers") is None
    assert tq_on.estimate.kv < nv_on.estimate.kv < tq_off.estimate.kv   # 16 layers, 4 of them 16-bit
    assert nv_on.config.option("kv_cache_dtype_skip_layers") is None
    plain, _ = tq(facts(), True)
    assert plain.config.option("kv_cache_dtype_skip_layers") is None


def _sliding(qk: bool) -> dict:
    """Laguna's shape: three sliding layers to a full one; QK-norm as Laguna has it, or not,
    as Muse-Glimmer has not."""
    f = {**facts(), "qk_norm": qk}
    f["config"] = {**f["config"], "sliding_window": 512,
                   "layer_types": ["sliding_attention"] * 3 + ["full_attention"]
                   + ["sliding_attention", "sliding_attention", "full_attention", "full_attention"]
                   + ["sliding_attention"] * 3 + ["full_attention"] * 5}
    return f


def test_turboquant_holds_a_sliding_model_s_sliding_layers_native():
    """turboquant cannot serve a sliding window: its sliding layers are listed native
    (verified on Laguna and Muse-Glimmer), and with QK-norm and the capability the rest goes
    unprotected beside them -- `sliding_window` is an attention type, not protection."""
    def skip(f, qk_balance):
        c = _by_kv(R.render("n", req(), MODEL, QUANT, f, CARD, TWO, qk_balance=qk_balance))
        return {d: c[d].config.option("kv_cache_dtype_skip_layers")
                for d in ("turboquant_4bit_nc", "nvfp4")}
    assert skip(_sliding(True), True) == {"turboquant_4bit_nc": ["sliding_window", "boundary:0"],
                                          "nvfp4": None}
    assert skip(_sliding(True), False)["turboquant_4bit_nc"] == ["sliding_window"]
    assert skip(_sliding(False), True)["turboquant_4bit_nc"] == ["sliding_window"]   # Muse-Glimmer


def test_turboquant_s_sliding_layers_and_boundary_are_priced_at_16_bit():
    """Its sliding layers 16-bit over their window, and of its first and last two layers only
    the full ones extra: here layers 14 and 15 (0 and 1 are sliding)."""
    from vllm_untwisted import facts as F
    f = _sliding(False)
    assert F.protected_layers(f, "turboquant_4bit_nc") == 2
    assert F.protected_layers(f, "turboquant_4bit_nc", balanced=True) == 0
    assert F.protected_layers(f, "nvfp4") == 0
    full, sliding = F.layer_bytes(f, "turboquant_4bit_nc")
    auto_full, auto_sliding = F.layer_bytes(f)
    ctx = 2048
    reach = min(ctx, 512 - 1 + F.SLIDING_IN_FLIGHT)
    want = (8 * full + 2 * (auto_full - full)) * ctx + 8 * auto_sliding * reach
    assert F.kv_bytes(f, ctx, "turboquant_4bit_nc") == pytest.approx(want)


def test_a_plugin_s_kv_type_is_offered_only_where_its_plugin_is():
    """ManifoldKV 4b4b comes with its plugin (`requirements.PLUGIN_KV`): offered where the
    engines have `manifold-kv`, not elsewhere -- a start would only be refused."""
    def kvs(**kw):
        return set(_by_kv(R.render("n", req(), MODEL, QUANT, facts(), CARD, TWO, **kw)))
    assert "manifold_4b4b" in kvs(plugins=("manifold-kv",))
    assert "manifold_4b4b" not in kvs()
    c = _by_kv(R.render("n", req(), MODEL, QUANT, facts(), CARD, TWO, plugins=("manifold-kv",)))
    assert c["manifold_4b4b"].config.option("kv_cache_dtype_skip_layers") is None
