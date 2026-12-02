"""Predicting every point a fit could start from one it did, and ranking them by priority --
pure, so the rules are checked here and the fit only has to use them."""

import pytest

from vllm_untwisted import choose as C
from vllm_untwisted import decode_cost as D

DTYPES = ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")


def dense(tokens=200_000, dtype="auto", context=32768, reserve=1.0) -> C.Base:
    return C.Base(dtype, context, reserve, tokens)


def moe(*, vram=6.0, host=9.0, kv=4.0, t0=10.0, context=65536) -> C.Base:
    """15 GiB of experts, 6 in VRAM with auto KV planned at 4 GiB, as the fake engine has it."""
    shape = D.Shape(40, 8, 15 * D.GiB / (40 * 256))
    placement = D.Placement(vram, host, 0.0)
    link = D.Link(20.0)
    base = D.from_measurement(shape, placement, link, t0 + D.miss_ms(shape, placement, link))
    return C.Base("auto", context, 1.0, context,
                  C.ExpertBase(shape, placement, link, base, 1.0, kv, rows_gib=11.0))


def point(dtype, ctx, *, ms=None, ok=True):
    return C.Point(dtype, ctx, ok, token_ms=ms)


def test_contexts_step_up_from_the_floor_to_the_cap():
    assert C.contexts(32768, 32768) == [32768]
    steps = C.contexts(32768, 131072)
    assert steps[0] == 32768 and steps[-1] == 131072
    assert all(b > a for a, b in zip(steps, steps[1:]))
    assert all(s % 1024 == 0 for s in steps)


def test_without_an_expert_cache_capacity_scales_with_the_dtype():
    pts = C.predict(dense(tokens=200_000), floor=150_000, max_context=None,
                    max_slowdown=0.1, dtypes=DTYPES, prefer_context=False)
    by = {p.kv_cache_dtype: p for p in pts}
    assert by["auto"].feasible and by["fp8"].kv_tokens == 400_000
    tight = C.predict(dense(tokens=120_000), floor=150_000, max_context=None,
                      max_slowdown=0.1, dtypes=DTYPES, prefer_context=False)
    assert [p.feasible for p in tight] == [False, True, True, True]


def test_preferring_context_offers_the_longest_each_dtype_holds_up_to_the_models_limit():
    pts = C.predict(dense(tokens=200_000), floor=32768, max_context=262144,
                    max_slowdown=0.1, dtypes=("auto", "fp8"), prefer_context=True)
    longest = {d: max(p.context for p in pts if p.kv_cache_dtype == d and p.feasible)
               for d in ("auto", "fp8")}
    assert longest == {"auto": 199680, "fp8": 262144}   # capacity, then the model's limit


def test_with_an_expert_cache_a_smaller_kv_buys_residency_and_speed():
    pts = C.predict(moe(), floor=65536, max_context=None, max_slowdown=1.0,
                    dtypes=DTYPES, prefer_context=False)
    by = {p.kv_cache_dtype: p for p in pts}
    assert by["auto"].vram_share == pytest.approx(6 / 15)
    assert by["fp8"].vram_share == pytest.approx(8 / 15)        # 2 GiB of KV to slots
    assert by["turboquant_4bit_nc"].token_ms < by["fp8"].token_ms < by["auto"].token_ms


def test_with_an_expert_cache_more_context_costs_residency_until_none_is_left():
    pts = C.predict(moe(vram=1.0, kv=4.0), floor=65536, max_context=262144,
                    max_slowdown=1.0, dtypes=("auto",), prefer_context=True)
    assert pts[0].feasible and not pts[-1].feasible
    assert "no VRAM for expert slots" in pts[-1].why
    shares = [p.vram_share for p in pts if p.feasible]
    assert shares == sorted(shares, reverse=True)


def test_the_slowdown_ceiling_is_a_bound():
    pts = C.predict(moe(), floor=65536, max_context=None, max_slowdown=0.15,
                    dtypes=DTYPES, prefer_context=False)
    assert [p.kv_cache_dtype for p in pts if p.feasible] == ["turboquant_4bit_nc"]
    assert "allowed" in next(p.why for p in pts if p.kv_cache_dtype == "auto")


def test_precision_first_takes_the_most_precise_that_meets_the_bounds():
    pts = [point("auto", 1, ok=False), point("fp8", 1), point("nvfp4", 1),
           point("turboquant_4bit_nc", 1)]
    assert C.best(pts, ["kv_precision"]).kv_cache_dtype == "fp8"


def test_performance_first_keeps_a_band_for_the_next_priority():
    """Without the band, performance first would take the smallest KV for a 1% gain."""
    pts = [point("fp8", 1, ms=10.2), point("nvfp4", 1, ms=10.1),
           point("turboquant_4bit_nc", 1, ms=10.0), point("auto", 1, ms=12.0)]
    assert C.best(pts, ["performance", "kv_precision"]).kv_cache_dtype == "fp8"
    assert C.best(pts, ["performance"]).kv_cache_dtype == "fp8"   # what is left: precision
    far = [point("fp8", 1, ms=11.0), point("turboquant_4bit_nc", 1, ms=10.0)]
    assert C.best(far, ["performance", "kv_precision"]).kv_cache_dtype == "turboquant_4bit_nc"


def test_the_two_4bit_caches_are_peers_settled_by_preference_order():
    pts = [point("turboquant_4bit_nc", 1, ms=10.0), point("nvfp4", 1, ms=10.2)]
    assert C.best(pts, ["kv_precision"]).kv_cache_dtype == "nvfp4"


def test_context_is_the_floor_unless_preferred():
    pts = [point("fp8", 32768), point("fp8", 65536), point("fp8", 131072)]
    assert C.best(pts, ["kv_precision"]).context == 32768
    assert C.best(pts, ["kv_precision", "context"]).context == 131072


def test_context_first_then_precision_within_its_band():
    pts = [point("fp8", 131072), point("auto", 122880), point("auto", 65536)]
    # auto at 120K is within 10% of the longest: precision decides among them.
    assert C.best(pts, ["context", "kv_precision"]).key == ("auto", 122880)


def test_ranked_orders_every_feasible_point():
    pts = [point("auto", 1, ok=False), point("fp8", 1), point("turboquant_4bit_nc", 1)]
    assert [p.kv_cache_dtype for p in C.ranked(pts, ["kv_precision"])] == \
        ["fp8", "turboquant_4bit_nc"]
    assert C.best([point("auto", 1, ok=False)], ["kv_precision"]) is None
