"""Predicting every point a fit could start from one it did, and ranking them by priority --
pure, so the rules are checked here and the fit only has to use them."""

import math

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
    # turboquant's room, but its decode ~20% slower than fp8's: past the 10% allowed.
    assert [p.feasible for p in tight] == [False, True, True, False]
    assert "of base with turboquant_4bit_nc KV" in tight[3].why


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
    assert by["nvfp4"].token_ms < by["fp8"].token_ms < by["auto"].token_ms
    # turboquant buys the most residency and pays its format's decode cost past it
    # (docs/kv-formats.md: ~0.8x fp8's speed).
    assert by["turboquant_4bit_nc"].vram_share > by["nvfp4"].vram_share
    assert by["turboquant_4bit_nc"].token_ms > by["nvfp4"].token_ms


def test_with_an_expert_cache_more_context_costs_residency_until_none_is_left():
    pts = C.predict(moe(vram=1.0, kv=4.0), floor=65536, max_context=262144,
                    max_slowdown=1.0, dtypes=("auto",), prefer_context=True)
    assert pts[0].feasible and not pts[-1].feasible
    assert "no VRAM for expert slots" in pts[-1].why
    shares = [p.vram_share for p in pts if p.feasible]
    assert shares == sorted(shares, reverse=True)


def test_the_slowdown_ceiling_is_a_bound():
    pts = C.predict(moe(), floor=65536, max_context=None, max_slowdown=0.17,
                    dtypes=DTYPES, prefer_context=False)
    assert [p.kv_cache_dtype for p in pts if p.feasible] == ["nvfp4"]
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


def test_turboquant_is_the_more_precise_4bit_cache():
    """docs/kv-formats.md: turboquant holds retrieval, nvfp4 loses 2.5-6 points."""
    pts = [point("nvfp4", 1, ms=10.0), point("turboquant_4bit_nc", 1, ms=12.0)]
    assert C.best(pts, ["kv_precision"]).kv_cache_dtype == "turboquant_4bit_nc"
    assert C.best(pts, ["performance"]).kv_cache_dtype == "nvfp4"


def test_context_is_the_floor_unless_preferred():
    pts = [point("fp8", 32768), point("fp8", 65536), point("fp8", 131072)]
    assert C.best(pts, ["kv_precision"]).context == 32768
    assert C.best(pts, ["kv_precision", "context"]).context == 131072


def test_context_first_then_precision_within_its_band():
    pts = [point("fp8", 131072), point("auto", 122880), point("auto", 65536)]
    # auto at 120K is within 10% of the longest: precision decides among them.
    assert C.best(pts, ["context", "kv_precision"]).key == (None, "auto", 122880)


def test_ranked_orders_every_feasible_point():
    pts = [point("auto", 1, ok=False), point("fp8", 1), point("turboquant_4bit_nc", 1)]
    assert [p.kv_cache_dtype for p in C.ranked(pts, ["kv_precision"])] == \
        ["fp8", "turboquant_4bit_nc"]
    assert C.best([point("auto", 1, ok=False)], ["kv_precision"]) is None


# -- when nothing meets the bounds ---------------------------------------------------------

def by_bound(found):
    return {c["bound"]: c for c in found}


def test_each_bound_says_the_least_it_would_have_to_give():
    base = moe()
    found = by_bound(C.compromises(base, floor=65536, max_slowdown=0.12, dtypes=DTYPES,
                                   excluded=()))
    slow = found["slowdown"]
    assert slow["with"] == "nvfp4" and 0.12 < slow["to"] <= 0.17      # the fastest KV
    assert C.point(base, "nvfp4", 65536, max_slowdown=slow["to"]).feasible
    ctx = found["context"]
    assert ctx["to"] < 65536 and ctx["to"] % 1024 == 0
    assert C.point(base, ctx["with"], ctx["to"], max_slowdown=0.12).feasible
    assert not C.point(base, ctx["with"], ctx["to"] + 1024, max_slowdown=0.12).feasible
    # A ceiling no context reaches -- even none at all frees too little: nothing offered.
    tight = by_bound(C.compromises(base, floor=65536, max_slowdown=0.10, dtypes=DTYPES,
                                   excluded=()))
    assert "context" not in tight and "slowdown" in tight


def test_a_reserve_compromise_is_the_largest_that_fits():
    base = dense(tokens=200_000, reserve=2.0)
    found = by_bound(C.compromises(base, floor=150_000, max_slowdown=0.1, dtypes=("auto",),
                                   excluded=()))
    assert found["kv_reserve"]["to"] == 1.3          # 200K holds 1.33 contexts of 150K
    assert found["context"]["to"] == 99328           # or half the context, to 1 KiB


def test_an_exclusion_that_would_fit_is_offered_as_a_compromise():
    base = dense(tokens=120_000)
    found = by_bound(C.compromises(base, floor=150_000, max_slowdown=0.1, dtypes=("auto",),
                                   excluded=("fp8",)))
    assert found["exclude"]["detail"] == "allowing fp8 KV"
    # One that would not fit either is not offered.
    none = by_bound(C.compromises(dense(tokens=120_000), floor=400_000, max_slowdown=0.1,
                                  dtypes=("auto",), excluded=("fp8",)))
    assert "exclude" not in none


def test_with_nothing_started_vllms_own_could_hold_is_what_there_is():
    found = by_bound(C.compromises_unstarted({"auto": 172032, "fp8": 344064},
                                             floor=400_000, reserve=1.0))
    assert found["context"] == {"bound": "context", "from": 400_000, "to": 344064,
                                "with": "fp8", "detail": "at least 344,064 context, with fp8 KV"}
    assert C.compromises_unstarted({}, floor=1, reserve=1.0) == []


# -- a survey, evaluated against bounds ------------------------------------------------------

def evaluated(base=None, **kw):
    args = dict(floor=65536, display_floor=16384, max_context=262144, max_slowdown=0.15,
                reserve=1.0, dtypes=DTYPES, excluded=(), failed={}, prefer=["kv_precision"])
    return C.evaluate(base or moe(), **{**args, **kw})


def test_the_grid_spans_the_display_floor_to_the_models_limit_marking_the_bounds():
    out = evaluated()
    ctxs = sorted({p["context"] for p in out["points"]})
    assert ctxs[0] == 16384 and ctxs[-1] == 262144 and 65536 in ctxs
    below = [p for p in out["points"] if p["context"] < 65536]
    assert below and all(not p["feasible"] and "context floor" in p["why"] for p in below)
    assert any(p["measured"] for p in out["points"])


def test_moving_a_bound_moves_the_choice_without_another_start():
    assert evaluated(max_slowdown=0.17)["choice"]["kv_cache_dtype"] == "nvfp4"
    assert evaluated(max_slowdown=0.30)["choice"]["kv_cache_dtype"] == "auto"
    # nvfp4 the fastest by more than the band (13.8% slower than resident against fp8's
    # 17.9%: at its real 0.5625 bytes it keeps that many more experts in VRAM), so precision
    # never gets a say (the band itself: `test_performance_first_keeps_a_band...`).
    assert evaluated(max_slowdown=0.30, prefer=["performance", "kv_precision"]
                     )["choice"]["kv_cache_dtype"] == "nvfp4"


def test_a_larger_reserve_costs_residency_and_speed():
    one = {(p["kv_cache_dtype"], p["context"]): p for p in evaluated(max_slowdown=1)["points"]}
    two = {(p["kv_cache_dtype"], p["context"]): p
           for p in evaluated(max_slowdown=1, reserve=2.0)["points"]}
    key = ("fp8", 65536)
    assert two[key]["slowdown"] > one[key]["slowdown"]
    assert two[key]["vram_share"] < one[key]["vram_share"]


def test_excluded_and_failed_dtypes_are_shown_and_never_chosen():
    out = evaluated(max_slowdown=0.30, dtypes=("fp8", "turboquant_4bit_nc"),
                    excluded=("nvfp4",), failed={"auto": "vLLM refused 65,536 tokens"})
    whys = {p["kv_cache_dtype"]: p["why"] for p in out["points"] if p["context"] == 65536}
    assert whys["nvfp4"] == "excluded" and whys["auto"].startswith("vLLM refused")
    assert out["choice"]["kv_cache_dtype"] == "fp8"


def test_nothing_within_the_bounds_comes_with_compromises():
    out = evaluated(max_slowdown=0.12)
    assert out["choice"] is None
    assert {c["bound"] for c in out["compromises"]} >= {"slowdown", "context"}


# -- a quant chosen by a rule ----------------------------------------------------------------

def test_a_larger_quant_without_an_expert_cache_costs_kv_tokens():
    base = C.Base("auto", 32768, 1.0, 100_000, token_bytes=64 * 1024)   # 64 KiB a token
    bigger = C.rebase(base, C.Variant("q@6", 6.0, weights_gib=1.0))
    assert bigger.tokens == 100_000 - 16384 and bigger.quant == "q@6"
    assert C.rebase(base, C.Variant("q@8", 8.0, weights_gib=7.0)) is None
    unknown = C.predict(C.Base("auto", 32768, 1.0, 100_000), floor=32768, max_context=None,
                        max_slowdown=0.1, dtypes=("auto",), prefer_context=False,
                        variants=[C.Variant("q@6", 6.0, weights_gib=1.0)])
    assert "cannot be predicted" in unknown[0].why


def test_a_larger_quant_with_an_expert_cache_has_fewer_slots_and_bigger_experts():
    base = moe()
    v = C.Variant("q@6", 6.0, weights_gib=6.0, dense_gib=1.0, expert_ratio=1.5)
    b = C.rebase(base, v)
    p = b.experts.placement
    assert p.vram == pytest.approx(5.0) and p.total == pytest.approx(22.5)
    assert b.experts.estimate.resident_ms == pytest.approx(base.experts.estimate.resident_ms)
    assert b.experts.estimate.token_ms > base.experts.estimate.token_ms


def qpoint(quant, quality, dtype="fp8", *, ms=None, band=0.0, higher=True):
    return C.Point(dtype, 1, True, token_ms=ms, quant=quant, quality=quality,
                   quality_band=band, quality_higher=higher)


def test_quality_first_keeps_its_band_for_the_next_priority():
    # KLD, lower better, a 10% band: 0.0105 is a tie with 0.010; performance decides.
    pts = [qpoint("a", 0.010, ms=12.0, band=0.001, higher=False),
           qpoint("b", 0.0105, ms=10.0, band=0.00105, higher=False),
           qpoint("c", 0.020, ms=8.0, band=0.002, higher=False)]
    assert C.best(pts, ["quality", "performance"]).quant == "b"
    assert C.best(pts, ["performance"]).quant == "c"
    # What no priority settles goes to the better quant.
    assert C.best(pts[::-1], ["kv_precision"]).quant == "a"


def test_each_variant_is_predicted_and_ranked():
    base = C.Base("fp8", 32768, 1.0, 100_000, token_bytes=32 * 1024, quant="q@4")
    variants = [C.Variant("q@6", 6.0, weights_gib=1.0), C.Variant("q@4", 4.0)]
    pts = C.predict(base, floor=50_000, max_context=None, max_slowdown=0.1,
                    dtypes=("auto", "fp8"), prefer_context=False, variants=variants)
    ok = {(p.quant, p.kv_cache_dtype) for p in pts if p.feasible}
    assert ok == {("q@6", "fp8"), ("q@4", "auto"), ("q@4", "fp8")}
    assert C.best(pts, ["quality"]).key == ("q@6", "fp8", 50_000)
    assert C.best(pts, ["kv_precision", "quality"]).key == ("q@4", "auto", 50_000)


def test_a_quants_tokens_move_at_the_pessimistic_bound_on_a_tokens_cost():
    """Averaged over the cache, a token costs the linear-attention state too; from the
    headers, none of vLLM's paging. A larger quant loses at the cheaper, a smaller one gains
    at the dearer -- Qwen3.8-27B's 3.50bpw from a 4.00bpw start, as measured."""
    base = C.Base("fp8", 32768, 1.0, 100_000, token_bytes=80 * 1024, token_bytes_min=32 * 1024)
    assert C.rebase(base, C.Variant("q@6", 6.0, weights_gib=1.0)).tokens == 100_000 - 32768
    assert C.rebase(base, C.Variant("q@3", 3.0, weights_gib=-1.0)).tokens == 100_000 + 13107


def test_a_quant_without_a_score_is_behind_every_one_with():
    """Seen on a real survey: a 2-bit quant unscored for the use slipped past quality, and
    KV precision then chose it."""
    pts = [qpoint("scored", 0.004, "nvfp4", band=0.0004, higher=False),
           qpoint("unscored", None, "auto")]
    assert C.best(pts, ["quality", "kv_precision"]).quant == "scored"
    assert C.best([qpoint("unscored", None, "auto")], ["quality"]).quant == "unscored"


def test_what_a_start_held_corrects_every_prediction_of_its_kv_type():
    """nvfp4 predicted at 66K tokens held 62K: the next step down, 63K, is short too -- and
    60K, which the steps never offered, is the longest that holds."""
    # 18,670 16-bit tokens are 66,382 at nvfp4's 0.5625 bytes.
    base = C.Base("auto", 16384, 1.0, 18670, quant="q@3.5")
    pts = C.predict(base, floor=16384, max_context=262144, max_slowdown=0.1,
                    dtypes=("auto", "nvfp4"), prefer_context=True,
                    variants=[C.Variant("q@3.5", 3.5)])
    top = C.best(pts, ["context", "kv_precision"])
    assert (top.kv_cache_dtype, top.context) == ("nvfp4", 65536)
    refused = C.measured(top, feasible=False, why="vLLM refused", estimate=None)
    pts = [refused if p.key == top.key else p for p in pts]
    pts = C.recalibrated(pts, top, 61952, reserve=1.0, floor=16384, max_context=262144,
                         prefer_context=True)
    nvfp4 = {p.context: p for p in pts if p.kv_cache_dtype == "nvfp4"}
    assert not nvfp4[64512].feasible and nvfp4[64512].kv_tokens == 61952
    assert C.best(pts, ["context", "kv_precision"]).key == ("q@3.5", "nvfp4", 61440)
    # Another KV type's predictions are its own.
    assert {p.kv_tokens for p in pts if p.kv_cache_dtype == "auto"} == {18670}


# -- sliding-window layers: KV that stops growing past the window ------------------------

#: Gemma 4 26B as vLLM pages it: 5 full layers at 4 KiB a token each, 25 sliding at 8 KiB
#: over 1024 tokens (`facts.sliding_shape`), reaching what a 16 GB card's start held.
GEMMA = C.Sliding(full_bytes=20480.0, sliding_bytes=204800.0, reach=1023 + 2 * 2048 + 128)


def test_a_sliding_model_with_an_expert_cache_grows_only_its_full_layers():
    """Measured on the 5060 Ti: one 8K sequence needs 1.15 GiB of KV. At 128K it is the full
    layers' 120K tokens more -- about 3.5 GiB, not the 18 of every layer growing (the 42
    of the survey reported was that at another start's figure)."""
    assert (20480 * 8192 + 204800 * min(8192, GEMMA.reach)) / C.GiB == pytest.approx(1.15, abs=0.02)
    base = C.replace(moe(kv=1.15, context=8192, vram=12.0), sliding=GEMMA)
    linear = C.point(moe(kv=1.15, context=8192, vram=12.0), "auto", 131072, max_slowdown=1.0)
    assert "18.40 GiB" in linear.why
    assert C.seq_bytes(base, 131072) / C.GiB == pytest.approx(1.15 + 20480 * 122880 / C.GiB, abs=0.01)
    assert C.point(base, "auto", 131072, max_slowdown=1.0).feasible
    assert C.point(base, "fp8", 131072, max_slowdown=1.0).feasible


def test_a_sliding_model_without_one_holds_longer_contexts_than_its_tokens_say():
    """vLLM's token count is sequences times the context it was measured at: four
    sequences of 8K. One of 64K costs far less than four of 8K's tokens scaled up would."""
    per = 20480 * 8192 + 204800 * GEMMA.reach      # a sequence at 8K, the sliding at reach
    base = C.Base("auto", 8192, 1.0, 4 * 8192, token_bytes=per / 8192, sliding=GEMMA)
    linear = C.point(C.Base("auto", 8192, 1.0, 4 * 8192, token_bytes=per / 8192), "auto",
                     65536, max_slowdown=1.0)
    assert not linear.feasible
    p = C.point(base, "auto", 65536, max_slowdown=1.0)
    assert p.feasible and p.kv_tokens >= 65536, p
    # The longest it offers is where one sequence no longer fits, bisected: the pool of
    # four, less the sliding layers' one, at 20 KB a token for the rest.
    pts = C.predict(base, floor=8192, max_context=262144, max_slowdown=1.0,
                    dtypes=("auto",), prefer_context=True)
    longest = max(p.context for p in pts if p.feasible)
    expect = 8192 + 3 * per / 20480
    assert expect - 1024 < longest <= expect           # bisected, then a whole KiB
    assert not C.point(base, "auto", longest + 1024, max_slowdown=1.0).feasible


def test_a_split_model_grows_by_its_ranks_share_and_its_measure_stands():
    """Laguna-S-2.1 at TP=2 on two 5060 Tis (2026-12-05): 1.78 GiB of nvfp4 KV planned at
    256K, 2.20 at 320K, decode 16.0% then 17.5% slower. The headers' bytes are the whole
    model's: halved for one rank, the prediction lands; a floor of the full layers' whole
    context once said 6.0 GiB, and 45% slower."""
    from vllm_untwisted.fit import per_rank
    whole = (19660.8, 58982.4, 512)
    _, shape = per_rank(lambda d: 78643.2, lambda d: whole, 2)
    full, sliding, window = shape("nvfp4")
    base = C.replace(moe(kv=1.78, context=262144, vram=8.83),
                     sliding=C.Sliding(full, sliding, window - 1 + 2 * 2048 + 128))
    assert C.seq_bytes(base, 327680) / C.GiB == pytest.approx(1.78 + 9830.4 * 65536 / C.GiB, abs=0.01)
    assert C.seq_bytes(base, 327680) / C.GiB < 2.5
    one, _ = per_rank(lambda d: 100.0, None, 1)
    assert one("auto") == 100.0


def test_a_quant_already_downloaded_wins_within_every_band():
    """A better quant within quality's band of one already here is no gain worth fetching;
    outside the band it is, and wins whatever it costs to fetch."""
    here = C.Point("fp8", 65536, True, quant="q@4.00bpw", quality=0.0100, quality_band=0.0010,
                   quality_higher=False, cached=True)
    near = C.replace(here, quant="q@4.50bpw", quality=0.0095, cached=False)   # within 10%
    far = C.replace(here, quant="q@6.00bpw", quality=0.0040, cached=False)    # well outside
    assert C.best([near, here], ["quality"]).quant == "q@4.00bpw"
    assert C.best([near, here, far], ["quality"]).quant == "q@6.00bpw"
    # With nothing downloaded, the better as ever.
    assert C.best([C.replace(here, cached=False), near], ["quality"]).quant == "q@4.50bpw"


def test_a_variant_says_whether_it_is_downloaded_on_every_point():
    v = C.Variant("q@4.50bpw", 0.0095, False, 0.001, cached=False)
    [p] = C.tagged([C.Point("fp8", 65536, True)], v)
    assert p.cached is False


def test_on_a_sliding_model_each_request_at_once_pays_its_window():
    """Gemma 4: one request at 64K fits where four at once -- each its window, besides the
    tokens one reserve's worth of them hold -- do not. Four sequences at a reserve of 1
    left four requests about 9K each (the user, 2026-12-13): the promise is kept, or not
    made."""
    per = 20480 * 8192 + 204800 * GEMMA.reach
    one = C.Base("auto", 8192, 1.0, 4 * 8192, token_bytes=per / 8192, sliding=GEMMA)
    four = C.replace(one, sequences=4)
    alone = C.point(one, "auto", 65536, max_slowdown=1.0)
    at_once = C.point(four, "auto", 65536, max_slowdown=1.0)
    assert alone.feasible and not at_once.feasible
    assert "with 4 requests' windows" in at_once.why
    # Without sliding layers, the sequences share the reserve's tokens: no window to pay.
    flat = C.Base("auto", 8192, 1.0, 4 * 8192, token_bytes=per / 8192, sequences=4)
    assert C.point(flat, "auto", 8192, max_slowdown=1.0).feasible


def test_the_reserve_a_promise_takes_on_a_sliding_model():
    from vllm_untwisted import facts as F
    assert F.effective_reserve(1.0, 1, 0.3) == 1.0              # one request: as it was
    assert F.effective_reserve(1.0, 4, 0.08) == pytest.approx(1.24)
    assert F.effective_reserve(1.5, 1, 0.1) == pytest.approx(1.5 * 0.9 + 2 * 0.1)  # 2 at once
    assert F.effective_reserve(2.0, 4, 0.0) == 2.0             # no sliding layers
    share = F.window_share(20480.0, 204800.0, GEMMA.reach, 262144)
    assert 0 < share < F.window_share(20480.0, 204800.0, GEMMA.reach, 8192) < 1


def _on_disk(rows: float, kv=4.0) -> C.Base:
    """15 GiB of experts a rank: 2 in VRAM, `rows` in host rows, the rest read from disk."""
    shape = D.Shape(40, 8, 15 * D.GiB / (40 * 256))
    placement = D.Placement(2.0, rows, 15.0 - 2.0 - rows)
    link = D.Link(20.0, disk_gbps=2.0)
    base = D.from_measurement(shape, placement, link, 10.0 + D.miss_ms(shape, placement, link))
    return C.Base("auto", 32768, 1.0, 32768,
                  C.ExpertBase(shape, placement, link, base, 1.0, kv, rows_gib=rows))


def test_more_host_ram_is_offered_where_experts_on_disk_are_what_is_slow():
    """Hy4-flash at 2.00bpw on one 16 GiB card: ~78% slower, 17 GiB of its experts on disk.
    Not a smaller quant -- the fit would have tried one -- but the host allowance at which
    it would decode within the bound: the remedy a person can act on, and how much."""
    b = _on_disk(4.0)
    now = C.point(b, "auto", 32768, max_slowdown=1.0).slowdown
    all_host = C.point(_on_disk(13.0), "auto", 32768, max_slowdown=1.0).slowdown
    bound = (now + all_host) / 2
    out = C.compromises(b, floor=32768, max_slowdown=bound, dtypes=["auto"], excluded=[],
                        allowance=8.0, ranks=2)
    [more] = [c for c in out if c["bound"] == "offload"]
    assert more["from"] == 8.0 and more["to"] > 8 and "GiB of host RAM" in more["detail"]
    rows_at = lambda allowance: 4.0 + (allowance - 8.0) / 2      # noqa: E731 -- two ranks
    assert C.point(_on_disk(rows_at(more["to"])), "auto", 32768, max_slowdown=bound).feasible
    assert not C.point(_on_disk(rows_at(more["to"] - 1)), "auto", 32768,
                       max_slowdown=bound).feasible
    # Unasked -- no allowance given -- or nothing on disk to move: none offered.
    assert all(c["bound"] != "offload" for c in C.compromises(
        b, floor=32768, max_slowdown=bound, dtypes=["auto"], excluded=[]))
    assert all(c["bound"] != "offload" for c in C.compromises(
        moe(), floor=32768, max_slowdown=0.001, dtypes=["auto"], excluded=[], allowance=8.0))
    # Even every expert in host RAM too slow: no allowance would do.
    assert all(c["bound"] != "offload" for c in C.compromises(
        b, floor=32768, max_slowdown=all_host / 2, dtypes=["auto"], excluded=[],
        allowance=8.0))


def test_a_correction_judges_a_sliding_model_s_contexts_with_their_windows():
    """Muse-Glimmer at 128K, four requests at once: 163K tokens held where 180K were needed
    -- each request's window besides its tokens. Judged by the reserve alone, the correction
    called 128K good and offered 124K, both short (the user, 2026-12-18)."""
    per = 20480 * 8192 + 204800 * GEMMA.reach
    base = C.Base("auto", 8192, 1.0, 4 * 8192, token_bytes=per / 8192, sliding=GEMMA,
                  sequences=4)
    at = C.point(base, "auto", 131072, max_slowdown=1.0)
    need = math.ceil(131072 * C.promised(base, 131072, 1.0))
    assert need > 131072                                   # the windows' share
    held = (need + 131072) // 2                            # more than the context, short of it
    other = C.point(base, "auto", 120 * 1024, max_slowdown=1.0)
    out = C.recalibrated([at, other], at, held, reserve=1.0, floor=32768, max_context=262144,
                         prefer_context=True, base=base)
    judged = next(p for p in out if p.context == other.context)
    windowed = math.ceil(other.context * C.promised(base, other.context, 1.0))
    assert judged.feasible == (windowed <= judged.kv_tokens)
    assert windowed > other.context                        # judged by the windows' need
    [offered] = [p for p in out if not p.measured and p.feasible and p.kv_tokens == held]
    assert math.ceil(offered.context * C.promised(base, offered.context, 1.0)) <= held
    assert offered.context < held                           # not the reserve alone's 1x


def test_a_large_miss_is_room_every_kv_type_lost_past_the_base_s_context():
    """Muse-Glimmer: 4.00bpw with nvfp4 could hold 75,968 at 128K, and SC_4.00bpw_H5 at
    16-bit was then predicted to hold 99K -- it held 48,896 (the user, 2026-12-18). Missing by
    that much, the miss is room -- activations grown past the base's context -- which every
    KV type lost, in its own tokens; missing by a few per cent, it is the type's own."""
    base = C.Base("auto", 16384, 1.0, 200_000, quant="q")
    pts = C.predict(base, floor=16384, max_context=262144, max_slowdown=0.1,
                    dtypes=("auto", "nvfp4"), prefer_context=True,
                    variants=[C.Variant("q", 3.5)])
    top = max((p for p in pts if p.kv_cache_dtype == "nvfp4"), key=lambda p: p.context)
    auto = {p.context: p for p in pts if p.kv_cache_dtype == "auto"}
    out = C.recalibrated(pts, top, top.kv_tokens // 2, reserve=1.0, floor=16384,
                         max_context=262144, prefer_context=True, base=base)
    after = {p.context: p for p in out if p.kv_cache_dtype == "auto"}
    assert after[16384].kv_tokens == auto[16384].kv_tokens          # at the base's context: none
    longer = max(c for c in after if c > 16384)
    assert after[longer].kv_tokens < auto[longer].kv_tokens         # past it: room lost
    near = C.recalibrated(pts, top, int(top.kv_tokens * 0.95), reserve=1.0, floor=16384,
                          max_context=262144, prefer_context=True, base=base)
    assert {p.kv_tokens for p in near if p.kv_cache_dtype == "auto"} == \
        {p.kv_tokens for p in auto.values()}                       # a few per cent: its own


def test_a_quant_s_weights_are_spread_over_the_cards_its_base_ran_across():
    """A base's measures are a card's -- its KV pool logged per rank -- and a quant's weights
    are spread over the cards. Taken whole on two cards, Muse-Glimmer's 6.00bpw (5.9 GiB
    more) was predicted at 209,184 tokens from 4.00bpw's 754,765 in 7.34 GiB a card, and held
    620,448; corrected by that, every 16-bit prediction came out three times too large (the
    user, 2026-12-20)."""
    one = C.Base("auto", 32768, 1.0, 754_765, token_bytes=7.34 * C.GiB / 754_765)
    two = C.replace(one, ranks=2)
    v = C.Variant("6.00", 6.0, weights_gib=5.9)
    assert C.rebase(two, v).tokens == C.rebase(one, C.replace(v, weights_gib=2.95)).tokens
    assert C.rebase(two, v).tokens > 2 * C.rebase(one, v).tokens


def test_a_point_is_charged_its_backend_s_scratch_at_its_own_context():
    """ManifoldKV's scratch grows with the context: at 1M it takes 2 GiB that at 32K it does
    not -- a resident model's tokens fewer by it, not by a fixed figure at every length."""
    from dataclasses import replace
    from vllm_untwisted import choose as C
    base = C.Base("auto", 32768, 1.0, 400_000, token_bytes=64 * 1024)
    scratch = lambda d, ctx: (2.0 * ctx / 1048576) if d.startswith("manifold") else 0.0  # noqa: E731
    plain = C.point(base, "manifold_4b4b", 32768, max_slowdown=1.0)
    near = C.point(replace(base, scratch=scratch), "manifold_4b4b", 32768, max_slowdown=1.0)
    far = C.point(replace(base, scratch=scratch), "manifold_4b4b", 262144, max_slowdown=1.0)
    assert near.kv_tokens < plain.kv_tokens and far.kv_tokens < near.kv_tokens
    # Half a GiB at 256K: that share of the base's pool, 400K tokens at 64 KB.
    pool = 400_000 * 64 * 1024
    assert (plain.kv_tokens - far.kv_tokens) / plain.kv_tokens == pytest.approx(0.5 * 2**30 / pool, rel=0.01)


def test_every_kv_type_is_predicted_at_the_contexts_any_other_ends_at():
    """Each type's longest is a context of the grid; each reaching past it is predicted there
    too -- not a gap that reads as out of its reach (the user, 2026-12-30)."""
    from vllm_untwisted import choose as C
    base = C.Base("auto", 32768, 1.0, 300_000, token_bytes=64 * 1024)
    pts = C.predict(base, floor=32768, max_context=1_048_576, max_slowdown=1.0,
                    dtypes=["auto", "fp8", "nvfp4"], prefer_context=True)
    by = {d: sorted(p.context for p in pts if p.kv_cache_dtype == d) for d in ("auto", "fp8", "nvfp4")}
    auto_end = by["auto"][-1]
    assert auto_end in by["fp8"] and auto_end in by["nvfp4"]
    assert by["fp8"][-1] in by["nvfp4"]
    # Each row continuous: every context of the grid up to its own end.
    every = sorted({p.context for p in pts})
    for d, got in by.items():
        assert got == [c for c in every if c <= got[-1]]
