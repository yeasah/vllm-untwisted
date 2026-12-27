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
