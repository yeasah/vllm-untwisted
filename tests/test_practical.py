"""The smallest card each catalogue model is practical on, worked out."""

import pytest

from vllm_untwisted import decode_cost as D
from vllm_untwisted import practical as P
from test_render import facts

LINK = D.Link(23.78, None)


def moe(weights, experts, **kw):
    f = facts(weights=weights, experts=experts, layers=40, **kw)
    f["config"].update(num_experts_per_tok=8, num_experts=256)
    return f


def test_a_dense_model_needs_its_weights_kv_and_overhead_resident():
    row = P.work_out("org/dense", 16, [("4.0bpw", facts(weights=12.0))], None, None, LINK,
                     P.Params())
    # 12 GiB at 4 bpw is 9 at 3; the KV at 32K and the overhead on top.
    assert row.bits == 3.0 and row.basis == "resident"
    assert 10.2 < row.needs_gib < 12 and row.card == 12


def test_the_rate_is_chosen_by_the_model_s_size():
    def size(total_gib):
        base = facts(weights=total_gib, exl3=False)
        base["config"]["quantization_config"] = None
        return P.work_out("m", None, [("4.0bpw", facts(weights=total_gib / 4))], base, None,
                          LINK, P.Params())
    assert (size(6.0).size, size(6.0).bits) == ("small", 4.0)          # ~3B parameters
    assert (size(60.0).size, size(60.0).bits) == ("mid", 3.0)
    assert (size(300.0).size, size(300.0).bits) == ("large", 2.0)


def test_an_moe_needs_less_the_more_slowdown_it_may_take_and_more_on_a_slower_bus():
    quants = [("3.0bpw", moe(14.0, 12.0))]
    strict = P.work_out("m", 12, quants, None, (16.0, 1.0), LINK, P.Params(max_slowdown=0.2))
    loose = P.work_out("m", 12, quants, None, (16.0, 1.0), LINK, P.Params(max_slowdown=0.5))
    slow_bus = P.work_out("m", 12, quants, None, (16.0, 1.0), LINK,
                          P.Params(max_slowdown=0.2, derate=0.5))
    assert loose.needs_gib < strict.needs_gib < slow_bus.needs_gib <= strict.resident_gib
    assert "measured" in strict.basis
    assumed = P.work_out("m", 12, quants, None, None, LINK, P.Params())
    assert "18 ms, assumed" in assumed.basis


def test_without_a_quant_s_headers_the_model_s_own_are_scaled():
    base = facts(weights=18.0, exl3=False)
    base["config"]["quantization_config"] = None
    row = P.work_out("m", 8, [], base, None, LINK, P.Params())
    assert row.revision.startswith("main") and row.bits == 3.0
    assert P.work_out("m", 8, [], None, None, LINK, P.Params()).basis == "no facts on the box"


async def test_the_table_is_served_with_its_parameters(tmp_path):
    import httpx
    from vllm_untwisted.api import create_app
    from vllm_untwisted.catalogue import load_shipped
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store
    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text("models:\n- model: 'Org/M'\n  min_vram: 24\n  quants:\n"
                    "  - {name: 'EXL3', repo: 'org/m-exl3', revisions: '.*bpw'}\n")
    load_shipped(store, path)
    store.put_model_facts("org/m-exl3", "4.0bpw", {**facts(weights=12.0), "complete": True}, None)
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]),
                     require_login=False)
    load_shipped(store, path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.get("/api/catalogue/practical", params={"bits": 2.0})
        assert r.status_code == 200, r.text
        [m] = [m for m in r.json()["models"] if m["model"] == "Org/M"]
        assert (m["current"], m["bits"], m["card"]) == (24, 2.0, 10)
        assert (await c.get("/api/catalogue/practical", params={"derate": 1.5})).status_code == 422
    store.close()


def test_a_model_s_size_is_its_shapes_count_where_the_headers_give_one():
    """Qwen4-35B-A3B: 144 GiB of headers, 60 GiB of it unrecognized, read 55B by bytes; its
    shapes count 35.9B with the engram apart -- its card says 35B."""
    base = facts(weights=144.0, exl3=False)
    base["config"]["quantization_config"] = None
    base["params"] = {"total": 36_342_803_091, "vision": 446_571_248, "engram": 20_480_458_752,
                      "experts": 33_017_561_088}
    assert P.parameters(base, None, None) == pytest.approx(35.9e9, rel=0.01)


def test_kv_no_smaller_than_asked_and_none_its_engines_refused():
    """Qwen4-35B-A3B and Qwen3.8-Flash-Next take bf16 or fp8 KV only, in vLLM as it is:
    priced at turboquant they look smaller than they are."""
    f = {**facts(weights=12.0), "qk_norm": True}
    quants = [("4.0bpw", f)]
    smallest = P.work_out("m", 16, quants, None, None, LINK, P.Params(qk_balance=True))
    fp8 = P.work_out("m", 16, quants, None, None, LINK, P.Params(min_kv="fp8"))
    refused = P.work_out("m", 16, quants, None, None, LINK, P.Params(qk_balance=True),
                         refused={"turboquant_4bit_nc", "nvfp4"})
    assert (smallest.kv, fp8.kv, refused.kv) == ("turboquant_4bit_nc", "fp8", "fp8")
    assert smallest.needs_gib < fp8.needs_gib == refused.needs_gib
    none = P.work_out("m", 16, quants, None, None, LINK, P.Params(min_kv="auto"),
                      refused={"auto"})
    assert none.basis == "every KV type allowed was refused"


def test_a_resident_time_not_a_start_s_own_lends_nothing():
    """The least resident time of a model's one-card starts is its row's: one left from a
    decode mostly misses -- Gemma 4 26B's 0.5 ms on 8 GiB -- or taken from another's, said
    it needed 16 GB where it serves on 8 (2026-12-13)."""
    from types import SimpleNamespace as NS
    experts = {"experts_vram_gib": "2", "experts_host_gib": "8", "experts_disk_gib": "0"}
    def start(ms, **kw):
        return NS(intent_id="i", doc={"slot": {"gpus": [0]}, "attempts": [
            {"resident_ms": ms, "experts": experts, "decode": {"warm_ms": 20.0}, **kw}]})
    fits = [start(13.0), start(0.5, slowdown=0.98),
            start(9.0, slowdown=0.5, resident_from="4.10bpw on 10GiB")]
    store = NS(intents=lambda: [NS(id="i", model_id="m")], fits=lambda: fits)
    assert P._resident_times(store)["m"][0] == 13.0


def test_an_moe_is_priced_at_the_kv_type_that_needs_least_its_decode_cost_counted():
    """turboquant is the smallest KV but ~0.8x fp8's decode speed (the plugin's
    docs/kv-formats.md): offloading, that costs more VRAM back than its size saves, and
    nvfp4 is what a practical minimum is priced at. Resident, the smallest still wins."""
    quants = [("3.0bpw", moe(14.0, 12.0))]
    row = P.work_out("m", 12, quants, None, (16.0, 1.0), LINK, P.Params())
    assert row.kv == "nvfp4" and row.basis.startswith("experts offloaded")
    qk = {**facts(weights=12.0), "qk_norm": True}
    dense = P.work_out("d", 16, [("4.0bpw", qk)], None, None, LINK, P.Params(qk_balance=True))
    assert dense.kv == "turboquant_4bit_nc"


def test_turboquant_s_boundary_layers_are_priced_unless_the_engine_rebalances():
    """turboquant keeps a dense model's first and last two layers 16-bit, unless the engine
    rebalances Q/K norms instead (`probe.QK_BALANCE`) for a model with QK-norm: on 16 layers
    that is 0.89 bytes an element against 0.525, and nvfp4's 0.5625 between them."""
    plain, qk = facts(weights=12.0), {**facts(weights=12.0), "qk_norm": True}
    def kv(f, params):
        return P.work_out("d", 16, [("4.0bpw", f)], None, None, LINK, params).kv
    assert kv(qk, P.Params(qk_balance=True)) == "turboquant_4bit_nc"
    assert kv(qk, P.Params()) == "nvfp4"          # a vLLM without it: protection stays
    assert kv(plain, P.Params(qk_balance=True)) == "nvfp4"   # nothing to rebalance


def test_a_plugin_s_kv_type_is_priced_only_where_its_plugin_is():
    """ManifoldKV 4b4b, 0.547 bytes an element: between rebalanced turboquant and nvfp4, and
    priced only on a box whose engines have its plugin."""
    qk = {**facts(weights=12.0), "qk_norm": True}
    def kv(**params):
        return P.work_out("d", 16, [("4.0bpw", qk)], None, None, LINK,
                          P.Params(min_kv="manifold_4b4b", **params)).kv
    assert kv(plugins=("manifold-kv",)) == "manifold_4b4b"
    assert kv() == "nvfp4"
