"""Which slots can take a configuration, and what would have to stop. Pure arithmetic on
the definitions; the choice of whether to stop anything is not made here."""

import pytest

from vllm_untwisted import placement
from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.placement import Gpu, Need
from vllm_untwisted.store import Slot

TWO_CARDS = [Gpu(0, 15.9), Gpu(1, 15.9)]
PRIMARY = Slot("slot_p", "primary", (0, 1), 15.5)
HALF_A = Slot("slot_a", "secondary-1", (0,), 7.5)
HALF_B = Slot("slot_b", "secondary-2", (0,), 7.5)
AUX = Slot("slot_x", "auxiliary", (1,), 4.0)
CARD1 = Slot("slot_c", "card-1", (1,), 15.5)
ALL = [PRIMARY, HALF_A, HALF_B, AUX, CARD1]


def cfg(**opts) -> EngineConfig:
    return EngineConfig(name="c", options={"model": "m", **opts})


def test_need_reads_parallelism_and_utilization():
    assert placement.need(cfg()) == Need(1, None)
    assert placement.need(cfg(tensor_parallel_size=2, gpu_memory_utilization=0.9)) == Need(2, 0.9)


def test_card_count_must_match_exactly():
    assert placement.fits(Need(2, None), PRIMARY, TWO_CARDS) is None
    assert "needs 1" in placement.fits(Need(1, None), PRIMARY, TWO_CARDS)
    assert "needs 2" in placement.fits(Need(2, None), HALF_A, TWO_CARDS)


def test_a_configuration_asking_for_more_than_the_slot_does_not_fit():
    """A recipe fitted for a whole card (0.97) cannot run in half of one."""
    assert "allows 7.5" in placement.fits(Need(1, 0.97), HALF_A, TWO_CARDS)
    assert placement.fits(Need(1, 0.4), HALF_A, TWO_CARDS) is None


def test_coexistence_is_per_card_budgets():
    assert placement.coexist([HALF_A, HALF_B, AUX], TWO_CARDS)  # 7.5+7.5 | 4
    assert placement.coexist([HALF_A, CARD1], TWO_CARDS)
    assert not placement.coexist([PRIMARY, AUX], TWO_CARDS)
    assert not placement.coexist([AUX, CARD1], TWO_CARDS)  # 4 + 15.5 on card 1


def test_free_and_smallest_first():
    opts = placement.options(Need(1, None), ALL, occupied=[HALF_A], gpus=TWO_CARDS)
    # A slot is a template: secondary-1, with one engine in it, takes another beside it.
    assert [o.slot.name for o in opts] == ["auxiliary", "secondary-1", "secondary-2", "card-1"]
    assert all(o.free for o in opts)
    full = placement.options(Need(1, None), ALL, occupied=[HALF_A, HALF_B], gpus=TWO_CARDS)
    assert len({o.slot.name: o.displaced for o in full}["secondary-1"]) == 1   # one of two


def test_a_slot_is_placed_as_many_times_as_its_cards_hold():
    quarter = Slot("slot_q", "quarter", (0,), 3.9)
    one = placement.options(Need(1, None), [quarter], occupied=[quarter] * 3, gpus=TWO_CARDS)
    assert one[0].free                                   # a fourth quarter fits
    full = placement.options(Need(1, None), [quarter], occupied=[quarter] * 4, gpus=TWO_CARDS)
    assert not full[0].free                              # a fifth does not


def test_displacement_is_only_what_conflicts():
    opts = placement.options(Need(2, None), ALL, occupied=[HALF_A, AUX], gpus=TWO_CARDS)
    assert len(opts) == 1
    assert set(opts[0].displaced) == {"slot_a", "slot_x"}


def test_utilization_confines_an_engine_that_shares_its_card_rounded_down():
    assert placement.utilization_for(HALF_A, TWO_CARDS, ALL) == pytest.approx(0.471)
    assert placement.utilization_for(placement.whole_box(TWO_CARDS), TWO_CARDS, ALL) is None


def test_a_slot_with_its_cards_to_itself_leaves_vllms_default():
    """vLLM 0.34's extensible KV cache: set a utilization only to partition VRAM."""
    alone = [HALF_A, CARD1]  # nothing else on either card
    assert placement.utilization_for(HALF_A, TWO_CARDS, alone) is None
    assert placement.utilization_for(CARD1, TWO_CARDS, alone) is None


def test_with_no_slots_defined_the_box_is_one():
    box = placement.whole_box(TWO_CARDS)
    assert placement.fits(Need(2, 0.97), box, TWO_CARDS) is None
    assert not placement.coexist([box, box], TWO_CARDS)
    # And with nothing known about the cards, one engine at a time, anything fits.
    assert placement.fits(Need(4, None), placement.whole_box([]), []) is None


def test_a_slot_of_any_one_card_places_an_engine_on_one_spreading_them():
    """One slot over like cards: an engine on either, fitted once -- and the next engine on
    the card with less of the slot's on it."""
    either = Slot("slot_e", "either", (0, 1), 7.9, share=0.5, any_of=True)
    assert placement.fits(Need(1, None), either, TWO_CARDS) is None
    assert "any one" in placement.fits(Need(2, None), either, TWO_CARDS)
    first = placement.options(Need(1, None), [either], [], TWO_CARDS)
    assert [o.slot.gpus for o in first] == [(0,), (1,)] and {o.slot.id for o in first} == {"slot_e"}
    after = placement.options(Need(1, None), [either], [first[0].slot], TWO_CARDS)
    assert after[0].slot.gpus == (1,) and after[0].free
    # Four halves on two cards hold; a fifth displaces one.
    full = [replace_gpus(either, 0), replace_gpus(either, 0), replace_gpus(either, 1),
            replace_gpus(either, 1)]
    assert not any(o.free for o in placement.options(Need(1, None), [either], full, TWO_CARDS))


def replace_gpus(slot, i):
    from dataclasses import replace
    return replace(slot, gpus=(i,))
