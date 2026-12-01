"""Ids for the machine, names for people, handles for clients -- as the store keeps them.

The rules are `docs/design.md` ("Identity"); this is that they hold where it matters, in
the one place references are made.
"""

import pytest

from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.store import Store
from vllm_untwisted.store.ids import ID_SHAPE, kind_of


@pytest.fixture
def store():
    with Store() as s:
        yield s


def cfg(name="c") -> EngineConfig:
    return EngineConfig(name=name, options={"model": "m"})


def test_every_id_says_what_it_is(store):
    cid = store.add(cfg())
    rid = store.record_run(cid, outcome="ready")
    sid = store.add_slot("whole-card", [0], 15.5)
    iid = store.add_intent("coding", "qwen-coder", cid)
    assert [kind_of(i) for i in (cid, rid, sid, iid)] == ["cfg", "run", "slot", "int"]


@pytest.mark.parametrize("make", [
    lambda s: s.add(cfg("cfg_0123456789ab")),
    lambda s: s.add_slot("slot_0123456789ab", [0], 8.0),
    lambda s: s.add_intent("int_0123456789ab", "h", s.add(cfg("x"))),
    lambda s: s.add_intent("fine", "run_0123456789ab", s.add(cfg("x"))),
])
def test_nothing_named_by_a_person_can_look_like_an_id(store, make):
    """Which is what lets "an id or a name" never be ambiguous."""
    with pytest.raises(ValueError, match="shaped like an id"):
        make(store)


@pytest.mark.parametrize("handle", ["has space", "colon:not-here", "", "x" * 65, "ü"])
def test_a_handle_is_short_and_typeable(store, handle):
    with pytest.raises(ValueError):
        store.add_intent("n", handle, store.add(cfg()))


def test_handles_are_unique_with_case_ignored_and_matched_exactly(store):
    cid = store.add(cfg())
    store.add_intent("one", "Qwen-Coder", cid)
    with pytest.raises(ValueError, match="differs only in case"):
        store.add_intent("two", "qwen-coder", cid)
    assert store.resolve("Qwen-Coder").via == "handle"
    assert store.resolve("qwen-coder") is None


def test_a_client_model_resolves_by_handle_only(store):
    """Never by the intent's name, never by its id: the handle is the one contract."""
    cid = store.add(cfg())
    iid = store.add_intent("Qwen in 16GiB for coding", "qwen-coder", cid)
    assert store.resolve("qwen-coder").intent.id == iid
    assert store.resolve("Qwen in 16GiB for coding") is None
    assert store.resolve(iid) is None


def test_renaming_an_intent_never_touches_its_handle(store):
    iid = store.add_intent("old name", "h", store.add(cfg()))
    store.update_intent(iid, name="new name")
    assert store.get_intent(iid).handle == "h"


def test_a_retired_handle_resolves_only_to_say_what_replaced_it(store):
    iid = store.add_intent("n", "old", store.add(cfg()))
    store.change_handle(iid, "new")
    found = store.resolve("old")
    assert found.via == "retired" and found.intent.handle == "new"
    assert store.former_handles(iid) == [("old", "retired")]


def test_an_alias_keeps_working(store):
    iid = store.add_intent("n", "old", store.add(cfg()))
    store.change_handle(iid, "new", keep_old="alias")
    assert store.resolve("old").via == "alias"
    store.forget_handle("old")
    assert store.resolve("old") is None


def test_a_former_handle_is_free_to_reuse(store):
    cid = store.add(cfg())
    first = store.add_intent("first", "shared", cid)
    store.change_handle(first, "first-new")
    second = store.add_intent("second", "shared", cid)
    assert store.resolve("shared").intent.id == second
    assert store.former_handles(first) == []


def test_a_configuration_an_intent_runs_cannot_be_deleted(store):
    cid = store.add(cfg())
    store.add_intent("n", "h", cid)
    with pytest.raises(ValueError, match="configuration of intent"):
        store.delete(cid)


def test_slots_name_their_gpus(store):
    with pytest.raises(ValueError):
        store.add_slot("none", [], 8.0)
    with pytest.raises(ValueError):
        store.add_slot("twice", [0, 0], 8.0)
    sid = store.add_slot("pair", [0, 1], 15.5, description="both cards")
    slot = store.get_slot("pair")
    assert (slot.id, slot.gpus, slot.vram_gib) == (sid, (0, 1), 15.5)


def test_settings_have_defaults_and_keep_their_types(store):
    assert store.settings()["on_demand"] is True
    store.set_setting("switch_idle_minutes", 2)
    assert store.settings()["switch_idle_minutes"] == 2
    with pytest.raises(ValueError):
        store.set_setting("on_demand", "yes")
    with pytest.raises(KeyError):
        store.set_setting("nonsense", 1)
