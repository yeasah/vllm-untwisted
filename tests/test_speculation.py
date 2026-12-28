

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
