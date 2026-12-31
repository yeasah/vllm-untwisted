"""The KV benchmark's harness: plans that pair, sweeps that resume, reports that pair only
what pairs. The runner itself needs a card and a stack; a fake one stands in for it here."""

import json
import sys
import textwrap

import pytest

from vllm_untwisted.kvbench import plan as P
from vllm_untwisted.kvbench import report as R
from vllm_untwisted.kvbench import sweep as S


def test_every_plan_names_each_cell_once():
    for name in P.PLANS:
        assert P.plan(name)


def test_formats_under_one_quality_instrument_share_everything_but_the_format():
    # Pairing rests on it: cells that differ only in their cache -- a format of a different
    # size, layers native, the rebalancing -- must not run a different schedule.
    by = {}
    for c in [c for name in P.PLANS for c in P.plan(name)]:
        if c.instrument in P.QUALITY:
            rest = tuple((k, str(v)) for k, v in c.variant if k not in R.CACHE_KEYS)
            by.setdefault((c.stack, c.model.name, c.instrument, rest), set()).add(
                R._setting(c.request()))
    assert by and all(len(s) == 1 for s in by.values())


def test_quality_cells_pin_the_schedule():
    for c in P.plan("manifold"):
        if c.instrument in P.QUALITY:
            assert c.request()["engine"]["max_num_seqs"] >= 1, c.key


def test_speed_context_covers_the_deepest_depth():
    for c in P.plan("manifold"):
        r = c.request()
        if r["instrument"] == "speed":
            assert r["max_model_len"] > max(r["depths"])
            assert r["eager"] is False


FAKE = textwrap.dedent("""
    import json, sys
    req, out = json.loads(sys.argv[1]), sys.argv[2]
    if req["kv"] == "crash":
        sys.exit(3)
    import os
    json.dump({"request": req, "identity": {"pkg.vllm": "0.0", "gpu": "x"},
               "resolved": {"cards": os.environ["CUDA_VISIBLE_DEVICES"],
                            "env": os.environ.get("EXL3_TEST")},
               "result": {"items": [1, 0], "n": 2, "acc": 0.5}}, open(out, "w"))
""")


@pytest.fixture
def opts(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE)
    return S.Options(stacks={"s": sys.executable}, out=tmp_path / "out", runner=str(runner))


def _cells(*kvs):
    return P.cells("s", [P.QWEN3_4B], kvs, ["gsm8k-0.7k"])


def test_a_sweep_runs_what_is_missing_and_only_that(opts):
    cells = _cells("auto", "fp8")
    assert S.sweep(cells, opts, say=lambda s: None) == {S.DONE: 2, S.FAILED: 0}
    assert S.todo(cells, opts) == []
    assert S.sweep(cells, opts, say=lambda s: None) == {S.DONE: 0, S.FAILED: 0}


def test_a_runner_that_dies_leaves_a_failure_and_is_not_retried(opts):
    cells = _cells("crash")
    S.sweep(cells, opts, say=lambda s: None)
    assert S.status(cells[0], opts.out) == S.FAILED
    assert "exited 3" in json.loads((opts.out / f"{cells[0].key}.json").read_text())["error"]
    assert S.todo(cells, opts) == []
    opts.retry_failed = True
    assert S.todo(cells, opts) == cells


def test_a_changed_request_is_stale_and_kept_unless_asked(opts):
    cells = _cells("auto")
    S.sweep(cells, opts, say=lambda s: None)
    path = opts.out / f"{cells[0].key}.json"
    doc = json.loads(path.read_text())
    doc["request"]["n"] = 7
    path.write_text(json.dumps(doc))
    assert S.status(cells[0], opts.out) == S.STALE and S.todo(cells, opts) == []
    opts.rerun_stale = True
    S.sweep(cells, opts, say=lambda s: None)
    assert S.status(cells[0], opts.out) == S.DONE
    assert len(list(opts.out.glob("*.json.old"))) == 1


def test_a_stack_without_an_interpreter_is_refused(opts):
    with pytest.raises(ValueError, match="stack t"):
        S.sweep(P.cells("t", [P.QWEN3_4B], ["auto"], ["gsm8k-0.7k"]), opts, say=lambda s: None)


def test_mcnemar():
    assert R.mcnemar([1, 1, 0, 0], [1, 1, 0, 0]) == (0, 0, 1.0)
    lost, gained, p = R.mcnemar([1] * 10 + [0] * 2, [0] * 10 + [1] * 2)
    assert (lost, gained) == (10, 2) and p == pytest.approx(0.0386, abs=1e-4)


def _doc(kv, items, vllm="0.35", **req):
    cell = P.Cell("s", P.QWEN3_4B, kv, "niah-8k")
    return {"_file": f"{cell.key}.json", "request": cell.request() | req,
            "identity": {"pkg.vllm": vllm, "gpu": "x", "gpu.total_gib": 16.0},
            "resolved": {}, "result": {"items": items, "n": len(items),
                                       "acc": sum(items) / len(items)}}


def test_quality_pairs_within_a_stack_and_never_across():
    same = R.quality([_doc("auto", [1, 1, 1, 1]), _doc("fp8", [1, 1, 0, 0])])
    assert any(line.lstrip().startswith("fp8") and "-50.00%" in line for line in same)
    across = R.quality([_doc("auto", [1, 1, 1, 1]), _doc("fp8", [1, 1, 0, 0], vllm="0.30")])
    assert not any("-50.00%" in line for line in across)
    assert sum("no auto in this setting" in line for line in across) == 1


def test_a_stack_name_that_changed_identity_is_called_out():
    out = R.stacks([_doc("auto", [1]), _doc("fp8", [1], vllm="0.36")])
    assert any("do not pair" in line for line in out)


def test_capacity_against_auto_and_the_assumed_ratio():
    def cap(kv, tokens):
        cell = P.Cell("s", P.QWEN3_4B, kv, "capacity")
        return {"_file": f"{cell.key}.json", "request": cell.request(),
                "identity": {"pkg.vllm": "0.35", "gpu": "x", "gpu.total_gib": 16.0},
                "resolved": {"kv_tokens": tokens, "kv_gib": 1.0, "block_size": 64,
                             "num_gpu_blocks": tokens // 64},
                "result": {"device_used_gib": 15.0}}

    lines = R.capacity([cap("auto", 40000), cap("fp8", 80000)])
    fp8 = next(line for line in lines if line.lstrip().startswith("fp8"))
    cols = fp8.split()
    assert cols[2] == "80,000" and cols[3] == "2.00" and cols[4] == "2.00" and cols[5] == "2.00"


def test_speed_as_factors_of_its_references():
    def sp(kv, ms, prefill):
        cell = P.Cell("s", P.QWEN3_4B, kv, "speed")
        rows = [{"depth": d, "batch": 1, "decode_ms_per_step": ms, "prefill_tok_s": prefill,
                 "decode_tok_s": 1000 / ms} for d in P.QWEN3_4B.depths]
        return {"_file": f"{cell.key}.json", "request": cell.request(),
                "identity": {"pkg.vllm": "0.35", "gpu": "x"}, "resolved": {},
                "result": {"rows": rows}}

    lines = R.speed([sp("auto", 20.0, 6000), sp("fp8", 20.0, 6000),
                     sp("turboquant_4bit_nc", 25.0, 3000)])
    tq = [line for line in lines if line.lstrip().startswith("turboquant")]
    assert "(1.25)" in tq[0] and "assumed 1.25" in tq[0]
    assert "(0.50)" in tq[1]


def test_a_cache_variant_pairs_against_plain_auto():
    plain, bal = _doc("auto", [1, 1, 1, 1]), _doc("turboquant_4bit_nc", [1, 0, 0, 0], qk_balance=True)
    nat = _doc("turboquant_4bit_nc", [1, 1, 0, 0], native_layers=[])
    lines = R.quality([bal, nat, plain])
    assert any("(qk)" in line and "-75.00%" in line for line in lines)
    assert any("(native none)" in line and "-50.00%" in line for line in lines)
    assert sum(line.startswith("needles") for line in lines) == 1


def _attention(dim=16, heads=3, offset=0.0, seed=0):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)

    class Norm(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = torch.nn.Parameter(w)

    class GemmaNorm(Norm):
        pass

    norm = GemmaNorm if offset else Norm
    attn = torch.nn.Module()
    kgain = torch.rand(dim, generator=g) + 0.5
    kgain[3] = 40.0                           # one channel large on every token, as layer 0's
    attn.q_norm = norm(torch.rand(dim, generator=g) + 0.5 - offset)
    attn.k_norm = norm(kgain - offset)
    q, k = torch.randn(5, heads, dim, generator=g), torch.randn(7, heads, dim, generator=g)
    return torch, attn, q, k, offset


def _scores(torch, attn, q, k, offset):
    """Normed, NeoX-rotated q.k for every pair of positions, as attention scores them."""
    def rope(x, pos):
        half = x.shape[-1] // 2
        freq = 1.0 / (10000 ** (torch.arange(half) / half))
        ang = pos[:, None, None] * freq
        a, b = x[..., :half], x[..., half:]
        return torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], -1)

    def norm(x, w):
        return x / x.pow(2).mean(-1, keepdim=True).sqrt() * (w + offset)

    qr = rope(norm(q, attn.q_norm.weight), torch.arange(q.shape[0]).float())
    kr = rope(norm(k, attn.k_norm.weight), torch.arange(k.shape[0]).float() + 3)
    return torch.einsum("qhd,khd->hqk", qr, kr), kr


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_qk_balance_keeps_every_score_and_flattens_k(offset):
    from vllm_untwisted.kvbench.runner import qk_balance

    torch, attn, q, k, offset = _attention(offset=offset)
    with torch.no_grad():
        before, k0 = _scores(torch, attn, q, k, offset)
        changed = qk_balance(attn, clamp=16.0)
        after, k1 = _scores(torch, attn, q, k, offset)
    assert len(changed) == 1 and changed[0][2] < changed[0][1]
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-4)
    assert k1.abs().max() < k0.abs().max() / 2


def test_a_cell_another_sweep_holds_or_finished_is_left_alone(opts):
    import os
    cells = _cells("auto")
    opts.out.mkdir(parents=True)
    (opts.out / f"{cells[0].key}.lock").write_text(str(os.getpid()))   # a live holder
    assert S.run_cell(cells[0], "0", opts) is None
    (opts.out / f"{cells[0].key}.lock").write_text("999999999")       # a dead one
    assert S.run_cell(cells[0], "0", opts) == S.DONE
    assert not (opts.out / f"{cells[0].key}.lock").exists()
    assert S.run_cell(cells[0], "0", opts) is None                     # finished since planned


def test_an_ignored_field_joins_stacks():
    a, b = _doc("auto", [1, 1]), _doc("fp8", [1, 0])
    b["identity"]["pkg.vllm-exl3-plugin.dirty"] = "abc"
    try:
        assert R.stack_id(a) != R.stack_id(b)
        R.IGNORED = ("pkg.vllm-exl3-plugin",)
        assert R.stack_id(a) == R.stack_id(b)
    finally:
        R.IGNORED = ()


def test_a_split_model_s_cells_go_to_a_worker_with_its_cards(opts):
    import dataclasses
    wide = dataclasses.replace(P.QWEN3_4B, name="wide", engine={"tensor_parallel_size": 2},
                               env={"EXL3_TEST": "on"})
    cells = P.cells("s", [wide], ["auto"], ["gsm8k-0.7k"]) + _cells("fp8")
    opts.gpus = ("0+1", "2")
    assert S.sweep(cells, opts, say=lambda s: None)[S.DONE] == 2
    got = {c.kv: json.loads((opts.out / f"{c.key}.json").read_text())["resolved"] for c in cells}
    assert got["auto"] == {"cards": "0,1", "env": "on"}
    assert got["fp8"] == {"cards": "2", "env": None}


def test_a_sweep_with_no_worker_wide_enough_says_so(opts):
    import dataclasses
    wide = dataclasses.replace(P.QWEN3_4B, name="wide", engine={"tensor_parallel_size": 2})
    with pytest.raises(ValueError, match="no worker has as many"):
        S.sweep(P.cells("s", [wide], ["auto"], ["gsm8k-0.7k"]), opts, say=lambda s: None)


def test_kl_from_16_bit_over_its_top_k_and_a_tail():
    """Identical distributions: no divergence, every top token the same. A known shift: the
    KL worked by hand. A token of 16-bit's top k outside the format's takes the format's least
    kept logprob."""
    import numpy as np
    lp = np.log(np.array([[[0.6, 0.3]]]))           # one window, one position, top 2; tail 0.1
    ref = {"ids": np.array([[[5, 7]]]), "logprobs": lp, "actual": np.array([[-0.5]])}
    same = R.kld_against(ref, ref)
    assert same["kl"][0] == pytest.approx(0, abs=1e-12) and same["top1"][0] == 1.0
    q = {"ids": np.array([[[5, 7]]]), "logprobs": np.log(np.array([[[0.5, 0.4]]])),
         "actual": np.array([[-0.7]])}
    want = 0.6 * np.log(0.6 / 0.5) + 0.3 * np.log(0.3 / 0.4) + 0.1 * np.log(0.1 / 0.1)
    got = R.kld_against(ref, q)
    assert got["kl"][0] == pytest.approx(want) and got["dnll"][0] == pytest.approx(0.2)
    missing = {"ids": np.array([[[5, 9]]]), "logprobs": np.log(np.array([[[0.6, 0.2]]])),
               "actual": np.array([[-0.5]])}
    m = R.kld_against(ref, missing)            # token 7 not kept: q(7) taken as 0.2
    assert m["kl"][0] == pytest.approx(0.3 * np.log(0.3 / 0.2) + 0.1 * np.log(0.1 / 0.2))
