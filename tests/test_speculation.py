

def test_which_speculator_first_by_what_is_known_before_a_start():
    """Measured before, the best gain first and a loss last; never measured, with an
    expert cache the cheapest -- a block drafter last where the slot verifies shallow --
    and without one the finest the room buys (the user, 2026-12-28)."""
    from vllm_untwisted.speculation import SpecOption, trial_order
    head = SpecOption({"method": "mtp"}, 0.4)
    eagle = SpecOption({"method": "eagle3", "model": "o/eagle"}, 0.9)
    dflash = SpecOption({"method": "dflash", "model": "o/dflash"}, 1.6, block=True)
    names = lambda got: [o.spec["method"] for o, _ in got]          # noqa: E731
    assert names(trial_order([dflash, eagle, head], expert_cache=True)) == ["mtp", "eagle3", "dflash"]
    shallow = trial_order([dflash, eagle, head], expert_cache=True, depth=2)
    assert names(shallow) == ["mtp", "eagle3", "dflash"] and "no deeper than 2" in shallow[2][1]
    assert names(trial_order([head, eagle, dflash], expert_cache=False, room_gib=8.0)) == \
        ["dflash", "eagle3", "mtp"]
    tight = trial_order([head, eagle, dflash], expert_cache=False, room_gib=1.0)
    assert names(tight) == ["eagle3", "mtp", "dflash"] and "more than the 1.0 GiB" in tight[2][1]
    learned = [SpecOption({"method": "mtp"}, 0.4, learned=1.31),
               SpecOption({"method": "dflash", "model": "o/d"}, 1.6, block=True, learned=0.66),
               eagle]
    assert names(trial_order(learned, expert_cache=True)) == ["mtp", "eagle3", "dflash"]


def test_a_probe_says_the_best_length_alone_not_only_the_length_probed():
    """Ornith-1.5-35B-A3B's MTP head, three drafted: 60.4 tok/s keeping 1.85 a step against
    15.8 ms of plain decode, 0.95x -- at one drafted, 1.18x, where its schedule then kept
    1.28x (2026-12-28). A block drafter drafts its whole block whatever is verified."""
    from vllm_untwisted.speculation import best_alone
    k, got = best_alone([0.55, 0.2, 0.1], 60.4, 15.8, "mtp")
    assert k == 1 and 1.1 < got < 1.25
    k, got = best_alone([0.55, 0.2, 0.1], 32.0, 15.8, "dflash")
    assert got < 1.0                                   # a loss at any length
    assert best_alone([], 60.0, 15.8, "mtp") == (0, 1.0)


def test_a_speculator_at_depth_is_set_against_plain_decode_there():
    """Qwen3.5-2B's DFlash2 on dual: 333 tok/s at none, 230 at 32K -- its steps 24% dearer
    there, as plain decode's are too on a model this small (2026-12-28). Each speedup
    against plain decode at its own depth."""
    from vllm_untwisted.speculation import at_depth
    probe = {"shallow": {"tokens_per_s": 333.4}, "deep": {"tokens_per_s": 230.1, "fill": 32768}}
    got = at_depth(probe, {"tokens_per_s": 180.0}, {1: 4.43})
    assert got == {"fill": 32768, "plain_tokens_per_s": 180.0, "speedup_none": 1.48,
                   "speedup_deep": 1.28}
    assert at_depth(probe, None, {1: 4.43}) is None


def test_agreement_is_how_much_of_each_reply_matches_before_it_first_differs():
    """Greedy speculation is lossless: a drafter's replies are the plain start's. A late flip
    is batch numerics; an early one a fault -- turboquant's with a drafter (2026-12-23)."""
    from vllm_untwisted.speculation import agreement
    assert agreement(["the same reply"], ["the same reply"]) == 1.0
    assert agreement(["abcdefghij", "abcdefghij"], ["abcdefghXX", "Xbcdefghij"]) == 0.4
    assert agreement(["short"], ["short and longer"]) == round(5 / 16, 3)
    assert agreement([], ["x"]) is None and agreement(["a"], ["a", "b"]) is None
