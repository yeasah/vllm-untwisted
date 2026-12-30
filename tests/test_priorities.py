"""An intent's priorities: one ordered list of targets (`docs/design/priorities.md`) -- read,
checked, linted, and migrated from the bounds and order of before."""

import pytest

from vllm_untwisted import priorities as P
from vllm_untwisted.priorities import Priority
from vllm_untwisted.requirements import Requirements


def test_a_list_is_kept_as_written():
    items = (Priority("context", 32768), Priority("quality", 3.0, "bpw"),
             Priority("performance", 0.7), Priority("concurrency", {"sequences": 4, "kv_reserve": 1.5}),
             Priority("kv_precision", "fp8"), Priority("context", 262144),
             Priority("quality", 5.0, "bpw"), Priority("performance"))
    doc = P.to_doc(items)
    assert doc[0] == {"attribute": "context", "target": 32768}
    assert doc[-1] == {"attribute": "performance", "best": True}
    assert P.from_doc(doc) == items
    P.check(items)
    assert P.lint(items) == []


def test_the_bounds_and_order_of_before_become_a_list():
    """Each floor and ceiling a target, in the order they bound; what was preferred, best
    possible, in its order -- and every list ending with a best item."""
    got = P.migrate(context=65536, concurrency=4, kv_reserve=2.0, max_slowdown=0.3,
                    prefer=("quality", "kv_precision"),
                    select={"by": "evals", "rank_by": "kld",
                            "limits": [{"metric": "kld", "at_most": 0.02}]})
    assert got == (Priority("context", 65536), Priority("quality", 0.02, "kld"),
                   Priority("performance", 0.7),
                   Priority("concurrency", {"sequences": 4, "kv_reserve": 2.0}),
                   Priority("quality", None, "kld"), Priority("kv_precision"))
    bits = P.migrate(context=8192, concurrency=1, kv_reserve=1.0, max_slowdown=0.1, prefer=(),
                     select={"by": "bits", "min_bits": 4.0})
    assert bits[1] == Priority("quality", 4.0, "bpw") and bits[-1] == Priority("performance")


def test_requirements_stored_before_read_as_their_list_and_judged_the_same():
    """Nothing refitted on day one: a document without a list reads as one, and a fit's
    measurement is judged by the bounds still, until fitting reads the list."""
    old = {"quant": "q", "at_least": {"context": 65536, "sequences": 4, "kv_reserve": 2},
           "at_most": {"slowdown": 0.3}, "prefer": ["quality", "kv_precision"]}
    req = Requirements.from_doc(old)
    assert req.priorities == () and req.ordered()[0] == Priority("context", 65536)
    again = Requirements.from_doc(req.to_doc())
    assert again == req and again.ordered() == req.ordered() and again.sizing() == req.sizing()
    own = Requirements.from_doc({**old, "priorities": P.to_doc(P.DEFAULT), "floor_context": 16384})
    assert own.ordered() == P.DEFAULT and own.floor_context == 16384


@pytest.mark.parametrize("items,why", [
    ((), "at least one"),
    ((Priority("speed", 1.0), Priority("context")), "no attribute"),
    ((Priority("context", 32768),), "best possible"),
    ((Priority("context", "lots"), Priority("context")), "tokens"),
    ((Priority("performance", 0), Priority("context")), "share of base"),
    ((Priority("kv_precision", "int3"), Priority("context")), "KV precision"),
    ((Priority("concurrency", {"sequences": 2, "kv_reserve": 3}), Priority("context")), "reserve"),
    ((Priority("quality", 3.0, "vibes"), Priority("context")), "measured in"),
    ((Priority("context", 1024, "bpw"), Priority("context")), "only quality"),
])
def test_a_list_is_checked(items, why):
    with pytest.raises(ValueError, match=why):
        P.check(items)


def test_an_item_that_can_change_nothing_is_said():
    """Harmless, and probably not meant: an attribute reached for as far before."""
    items = (Priority("context", 65536), Priority("kv_precision", "fp8"),
             Priority("context", 32768), Priority("kv_precision", "nvfp4"),
             Priority("quality", 0.02, "kld"), Priority("quality", 0.05, "kld"),
             Priority("performance"), Priority("performance", 0.9))
    said = P.lint(items)
    assert [s.split(" ")[1] for s in said] == ["3", "4", "6", "8"]
    assert "best performance possible" in said[-1]
    # Further, not lower: nothing said.
    assert P.lint((Priority("context", 32768), Priority("context", 65536),
                   Priority("quality", 0.05, "kld"), Priority("quality", 0.02, "kld"),
                   Priority("context"))) == []


def test_the_floor_is_the_intent_s_use_s_unless_set():
    """An agent's harness spends 8.4K before a session starts (the user, 2026-12-27)."""
    assert P.floor_context("chat") == 8192 and P.floor_context("agentic") == 24576
    assert P.floor_context("agentic", 16384) == 16384 and P.floor_context(None) == 8192


# -- choosing by a list (`choose.best_by`) ------------------------------------------------

def pt(dtype, context, *, slowdown=None, bits=None, kld=None, feasible=True, slow=False,
       quant=None, cached=True):
    from vllm_untwisted.choose import Point
    return Point(dtype, context, feasible, None if feasible else "no", slowdown=slowdown,
                 bits=bits, scores={"kld": kld} if kld is not None else None, slow=slow,
                 quant=quant, cached=cached)


def test_each_item_is_reached_for_up_to_its_target_and_the_next_decides_past_it():
    """Context to 32K, then quality, then context to the most: a point past 32K is as good as
    one at it for the first item, and the better quant wins -- then the longer context."""
    from vllm_untwisted.choose import best_by
    points = [pt("fp8", 32768, bits=3.0), pt("fp8", 65536, bits=3.0),
              pt("fp8", 32768, bits=5.0), pt("fp8", 49152, bits=5.0), pt("fp8", 16384, bits=6.0)]
    items = (Priority("context", 32768), Priority("quality", 5.0, "bpw"), Priority("context"))
    got = best_by(points, items)
    assert (got.bits, got.context) == (5.0, 49152)
    # Quality first, uncapped: 6.0bpw at 16K, the most it holds.
    got = best_by(points, (Priority("quality", None, "bpw"), Priority("context")))
    assert (got.bits, got.context) == (6.0, 16384)


def test_a_point_too_slow_for_a_bound_is_still_a_point_that_holds():
    """No bound under a list: performance is an item, reached for as far as it goes."""
    from vllm_untwisted.choose import best_by
    fast, slowish = pt("fp8", 32768, slowdown=0.10), pt("auto", 32768, slowdown=0.40,
                                                       feasible=False, slow=True)
    items = (Priority("kv_precision", "auto"), Priority("performance"))
    assert best_by([fast, slowish], items).kv_cache_dtype == "auto"
    items = (Priority("performance", 0.80), Priority("kv_precision"))
    assert best_by([fast, slowish], items).kv_cache_dtype == "fp8"
    # A point that does not hold is no candidate, whatever it would win.
    gone = pt("auto", 65536, feasible=False)
    assert best_by([gone, fast], (Priority("context"),)).context == 32768


def test_the_floor_is_hard_and_bands_tie_what_is_near():
    from vllm_untwisted.choose import best_by
    tiny, ok = pt("fp8", 4096), pt("fp8", 16384)
    assert best_by([tiny], (Priority("context"),), floor=8192) is None
    assert best_by([tiny, ok], (Priority("context"),), floor=8192) is ok
    # Within 3 points of performance, tied: the next item decides.
    a, b = pt("fp8", 32768, slowdown=0.10), pt("auto", 32768, slowdown=0.12)
    assert best_by([a, b], (Priority("performance"), Priority("kv_precision"))) is b


def test_quality_in_a_measure_of_its_own_and_the_default_as_resolved():
    from vllm_untwisted.choose import best_by
    lo, hi = pt("fp8", 32768, bits=3.0, kld=0.030), pt("fp8", 32768, bits=4.0, kld=0.012)
    assert best_by([lo, hi], (Priority("quality", 0.02, "kld"), Priority("context"))) is hi
    # Both under the cap of 0.05: tied, and the next item decides.
    near = pt("auto", 32768, bits=3.0, kld=0.030)
    assert best_by([hi, near], (Priority("quality", 0.05, "kld"),
                                Priority("kv_precision"))) is near
    # The default, resolved by the fit: 3bpw asked, both meet it.
    assert best_by([lo, near], (Priority("quality", "default", "bpw"), Priority("kv_precision")),
                   defaults={"quality": 3.0}) is near
    # Unscored goes behind scored.
    unknown = pt("auto", 32768)
    assert best_by([unknown, lo], (Priority("quality", None, "kld"), Priority("context"))) is lo


def test_concurrency_is_reached_for_sequences_first_then_reserve():
    from vllm_untwisted.choose import Point, best_by, concurrency_ladder
    assert concurrency_ladder(4, 1.5) == [(1, 1.0), (2, 1.0), (2, 1.5), (4, 1.0), (4, 1.5)]
    assert concurrency_ladder(1, 1.0) == [(1, 1.0)]

    def at(s, r, ctx=32768):
        return Point("fp8", ctx, True, sequences=s, reserve=r)
    item = Priority("concurrency", {"sequences": 4, "kv_reserve": 1.5})
    # Four sharing one context's KV over two each with more: sequences first.
    assert best_by([at(2, 1.5), at(4, 1.0)], (item, Priority("context"))).sequences == 4
    # Past what is asked, as good as it -- the next item decides.
    got = best_by([at(4, 1.5, 32768), at(8, 2.0, 16384)], (item, Priority("context")))
    assert (got.sequences, got.context) == (4, 32768)


def test_a_reference_is_reached_for_as_far_as_its_own_figure():
    """"No worse than" another quant: its figure from the eval set, a cap like any other --
    not the best possible, which would decide every item after it."""
    from vllm_untwisted.choose import best_by
    item = Priority("quality", {"no_worse_than": "ref:o/m-gguf@Q4_K_M"}, "kld")
    refs = {"ref:o/m-gguf@Q4_K_M": {"kld": 0.03, "bpw": 4.8}}
    assert P.quality_target(item, None, refs) == 0.03
    assert P.quality_target(item, None, {}) is None
    assert P.quality_target(Priority("quality", "default", "bpw"), 3.0) == 3.0
    assert P.references((item, Priority("context"))) == {"ref:o/m-gguf@Q4_K_M"}
    near, best = pt("auto", 32768, bits=3.0, kld=0.025), pt("fp8", 32768, bits=5.0, kld=0.010)
    # Both no worse than the reference: tied, and the next item decides.
    items = (item, Priority("kv_precision"))
    assert best_by([best, near], items, defaults={"refs": refs}) is near
    # Not resolved: the best possible, as before.
    assert best_by([best, near], items) is best


def test_a_speculator_s_gain_is_performance_and_buys_what_comes_after():
    """Performance is plain decode's share of base times the speculator's speedup: 70%
    asked of a placement that keeps 60% is met with a 1.3x speculator -- and the context
    that costs the plain share is then the next item's to take."""
    from dataclasses import replace
    from vllm_untwisted.choose import best_by, performance
    near = pt("fp8", 32768, slowdown=0.25)            # 75% plain
    far = pt("fp8", 131072, slowdown=0.40)            # 60% plain: more misses, more context
    items = (Priority("performance", 0.70), Priority("context"))
    assert best_by([near, far], items) is near
    sped = [replace(p, speedup=1.3) for p in (near, far)]
    assert performance(sped[1]) == pytest.approx(0.78)
    assert best_by(sped, items).context == 131072


def test_concurrency_says_its_loras_in_a_batch_and_throughput_mode():
    """LoRAs one batch may mix, and throughput mode once it is met: concurrency's own, moved
    from the modes and the bounds (the user, 2026-12-30)."""
    item = Priority("concurrency", {"sequences": 4, "kv_reserve": 1.0, "loras": 2, "throughput": True})
    P.check((item, Priority("context")))
    assert P.said(item) == "concurrency 4 at 1x, 2 LoRAs a batch, throughput mode"
    with pytest.raises(ValueError, match="LoRAs in one batch"):
        P.check((Priority("concurrency", {"sequences": 2, "loras": 3}), Priority("context")))
    with pytest.raises(ValueError, match="throughput mode"):
        P.check((Priority("concurrency", {"sequences": 2, "throughput": "yes"}), Priority("context")))
    # A stored intent's figure carried into its list, and read from the list where it has one.
    old = Requirements.from_doc({"quant": "q", "at_least": {"context": 32768, "sequences": 4,
                                                            "loras": 3}})
    assert P.concurrency_target(old.ordered())["loras"] == 3 and old.batch_loras == 3
    own = Requirements.from_doc({**old.to_doc(), "priorities": P.to_doc((item, Priority("context")))})
    assert own.batch_loras == 2


def test_kv_types_of_one_precision_tie_and_the_next_item_decides():
    """ManifoldKV 4b4b ties fp8 on precision (`requirements.PRECISION`): with KV precision
    first and context next, the one that holds more context wins, either way round, and
    asking for one is not "more" than the other."""
    from vllm_untwisted.choose import best_by
    items = (Priority("kv_precision"), Priority("context"))
    pts = [pt("fp8", 65536), pt("manifold_4b4b", 131072), pt("turboquant_4bit_nc", 262144)]
    assert best_by(pts, items).kv_cache_dtype == "manifold_4b4b"
    pts = [pt("fp8", 131072), pt("manifold_4b4b", 65536)]
    assert best_by(pts, items).kv_cache_dtype == "fp8"
    # 16-bit still above both.
    assert best_by([pt("auto", 16384), pt("manifold_4b4b", 131072)], items).kv_cache_dtype == "auto"
    said = P.lint((Priority("kv_precision", "fp8"), Priority("kv_precision", "manifold_4b4b"),
                   Priority("context")))
    assert [s.split(" ")[1] for s in said] == ["2"]
