"""What an intent needs: checked against the catalogue when it is stated, and enough on its
own for an intent to exist -- one that cannot run until it is fitted, and says so."""

import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted.api import create_app
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.requirements import Requirements
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

CATALOGUE = """\
    models:
    - model: 'Org/Base'
      spec_models:
      - method: 'mtp'
        num_speculative_tokens: 3
      - method: 'dflash'
        model: 'org/base-dflash'
        num_speculative_tokens: 7
      quants:
      - name: 'EXL3'
        repo: 'org/base-exl3'
        revisions: '[0-9.]+bpw'
      - name: 'FP8'
        repo: 'org/base-fp8'
    - model: 'Org/Other'
      quants:
      - name: 'EXL3'
        repo: 'org/other-exl3'
        revisions: '.*'
    """


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "s.db") as s:
        path = tmp_path / "models.yaml"
        path.write_text(textwrap.dedent(CATALOGUE))
        load_shipped(s, path)
        yield s


def req(**kw) -> Requirements:
    return Requirements(**{"quant": "EXL3", "revision": "3.00bpw", **kw})


def add(store, handle="h", **kw):
    return store.add_intent(handle, handle, model="Org/Base", requirements=req(**kw))


def test_requirements_alone_make_an_intent(store):
    iid = add(store)
    intent = store.get_intent(iid)
    assert intent.configuration_id is None
    assert store.get_entry(intent.requirements.quant).name == "EXL3"  # stored as an id


def test_an_intent_needs_requirements_or_a_configuration(store):
    with pytest.raises(ValueError, match="or both"):
        store.add_intent("n", "h")
    iid = add(store)
    with pytest.raises(ValueError, match="or both"):
        store.update_intent(iid, clear_requirements=True)


@pytest.mark.parametrize("kw,why", [
    ({"revision": "SC_3.00bpw_H4"}, "is not a revision"),        # the quant's pattern, fully
    ({"quant": "FP8", "revision": "3.00bpw"}, "main branch"),     # no pattern: main only
    ({"kv_reserve": 0.5}, "between one context"),
    ({"concurrency": 2, "kv_reserve": 3}, "between one context"),
    ({"offload": ("experts",)}, "host RAM"),
    ({"offload_gib": 8, "offload": ("kv",)}, "cannot offload"),
    ({"max_pixels": 1 << 20}, "without vision"),
    ({"offload_gib": 8, "offload": ("vision",)}, "no vision tower"),
    ({"exclude": {"kv_cache_dtype": ("int3",)}}, "has no value"),
    ({"exclude": {"quant": ("x",)}}, "cannot exclude"),
    ({"exclude": {"kv_cache_dtype": ("auto", "fp8", "nvfp4", "turboquant_4bit_nc")}},
     "every kv_cache_dtype is excluded"),
    ({"prefer": ("speed",)}, "cannot prefer"),
    ({"prefer": ("context", "context")}, "at most once"),
    ({"max_slowdown": 1.5}, "between 0 and 1"),
    ({"speculator": {"method": "eagle"}}, "no speculator eagle"),
    ({"speculator": {"method": "dflash", "model": "org/other-dflash"}}, "no speculator"),
    ({"speculator": {"method": "mtp", "tokens": 0}}, "1 to 32"),
])
def test_requirements_are_checked_when_stated(store, kw, why):
    with pytest.raises(ValueError, match=why):
        add(store, **kw)


def test_a_quant_must_be_the_base_models_own(store):
    other = store.find_entry("model", "Org/Other")
    foreign = store.find_entry("quant", "EXL3", other.id)
    with pytest.raises(KeyError, match="no quant"):
        add(store, quant=foreign.id)


def test_a_new_base_model_rechecks_the_requirements(store):
    """Its quants are not the old model's."""
    iid = add(store)
    with pytest.raises(KeyError, match="no quant"):
        store.update_intent(iid, model="Org/Other")


def test_a_reserve_may_be_less_than_one_context_per_sequence(store):
    """One long session beside several short ones: not context times concurrency."""
    iid = add(store, concurrency=4, kv_reserve=1.5)
    assert store.get_intent(iid).requirements.kv_reserve == 1.5


# -- serving an intent that is not fitted ----------------------------------------------------

async def test_an_unfitted_intent_is_listed_and_refused_with_what_to_do(store, tmp_path):
    add(store, handle="pending")
    manager = Manager(store, lambda: Supervisor(start_timeout=5.0, shm_root=str(tmp_path)),
                      fingerprint={}, reap_orphans=False, gpus=[])
    async with running_server(Router(manager).app) as url:
        async with httpx.AsyncClient(base_url=url) as c:
            assert [m["id"] for m in (await c.get("/v1/models")).json()["data"]] == ["pending"]
            r = await c.post("/v1/chat/completions",
                             json={"model": "pending", "messages": []})
    # 503, not the retryable 429: retrying gets nowhere until someone fits it.
    assert r.status_code == 503 and r.json()["error"]["code"] == "intent_unfitted"
    assert "untwisted fit" in r.json()["error"]["message"]
    assert manager.engines == {}


async def test_requirements_over_the_api(store):
    app = create_app(store, Manager(store, lambda: Supervisor(), fingerprint={},
                                    reap_orphans=False, gpus=[]), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        r = await c.post("/api/intents", json={
            "name": "n", "handle": "h", "model": "Org/Base",
            "requirements": {"quant": "EXL3", "revision": "4.00bpw",
                             "at_least": {"context": 65536, "sequences": 3, "kv_reserve": 2},
                             "exclude": {"kv_cache_dtype": ["nvfp4"]},
                             "prefer": ["performance", "kv_precision"],
                             "features": {"tools": True}}})
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["configuration"] is None
        req = body["requirements"]
        assert (req["quant"], req["at_least"]["kv_reserve"]) == ("EXL3", 2)
        assert req["exclude"] == {"kv_cache_dtype": ["nvfp4"]}
        assert req["prefer"] == ["performance", "kv_precision"]
        assert req["at_most"] == {"slowdown": 0.10} and req["features"]["tools"] is True
        # The flat shape of before is refused, not quietly read as defaults.
        flat = await c.post("/api/intents", json={
            "name": "f", "handle": "f", "model": "Org/Base",
            "requirements": {"quant": "EXL3", "revision": "4.00bpw", "context": 65536}})
        assert flat.status_code == 422
        bad = await c.post("/api/intents", json={
            "name": "m", "handle": "m", "model": "Org/Base",
            "requirements": {"quant": "EXL3", "revision": "nope"}})
        assert bad.status_code == 422 and "is not a revision" in bad.json()["detail"]
        # Its priorities: as migrated from its bounds, and a list of its own kept as given,
        # what in it changes nothing said (docs/design/priorities.md).
        assert req["priorities"][0] == {"attribute": "context", "target": 65536}
        assert req["priorities"][-1] == {"attribute": "kv_precision", "best": True}
        own = await c.post("/api/intents", json={
            "name": "p", "handle": "p", "model": "Org/Base",
            "requirements": {"quant": "EXL3", "revision": "4.00bpw", "floor_context": 16384,
                             "priorities": [{"attribute": "context", "target": 65536},
                                            {"attribute": "context", "target": 32768},
                                            {"attribute": "performance", "best": True}]}})
        assert own.status_code == 201, own.text
        got = own.json()["requirements"]
        assert len(got["priorities"]) == 3 and got["floor_context"] == 16384
        assert got["priority_warnings"] and "item 2" in got["priority_warnings"][0]
        wrong = await c.post("/api/intents", json={
            "name": "w", "handle": "w", "model": "Org/Base",
            "requirements": {"quant": "EXL3", "revision": "4.00bpw",
                             "priorities": [{"attribute": "context", "target": 65536}]}})
        assert wrong.status_code == 422 and "best possible" in wrong.json()["detail"]


async def test_revisions_are_the_hubs_branches_through_the_pattern(store, monkeypatch):
    """Looked up, never catalogued; the pattern is the catalogue's judgement of which
    branches are this quant."""
    from vllm_untwisted import templates

    async def branches(request, launcher, timeout=0):
        return {"branches": ["3.00bpw", "4.00bpw", "SC_3.00bpw_H4", "main"]}
    monkeypatch.setattr(templates, "run", branches)
    app = create_app(store, Manager(store, lambda: Supervisor(), fingerprint={},
                                    reap_orphans=False, gpus=[]), require_login=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        got = (await c.get("/api/revisions", params={"model": "Org/Base",
                                                      "quant": "EXL3"})).json()
        plain = (await c.get("/api/revisions", params={"model": "Org/Base",
                                                        "quant": "FP8"})).json()
    assert [r["revision"] for r in got["revisions"]] == ["3.00bpw", "4.00bpw"]
    assert [r["revision"] for r in plain["revisions"]] == ["main"]


def test_the_document_states_bounds_and_priorities_and_round_trips():
    r = Requirements(quant="q", context=65536, concurrency=4, kv_reserve=2, loras=2,
                     max_slowdown=0.5,
                     exclude={"kv_cache_dtype": ("nvfp4",)},
                     prefer=("performance", "kv_precision", "context"), tools=True,
                     offload_gib=8, offload=("experts",))
    doc = r.to_doc()
    assert doc["at_least"] == {"context": 65536, "sequences": 4, "kv_reserve": 2, "loras": 2}
    assert doc["at_most"] == {"slowdown": 0.5}
    assert doc["exclude"] == {"kv_cache_dtype": ["nvfp4"]}
    assert doc["prefer"] == ["performance", "kv_precision", "context"]
    assert Requirements.from_doc(doc) == r


def test_the_flat_shape_of_before_reads_as_the_same_bounds():
    """Intents and fits stored before bounds and priorities: context and concurrency become
    floors, the slowdown a ceiling, and the priority what fitting did then."""
    old = {"quant": "q", "revision": "4.0bpw", "context": 65536, "concurrency": 2,
           "kv_reserve": 1.5, "tools": True, "reasoning": False, "vision": False,
           "max_pixels": None, "offload_gib": 8.0, "offload": ["experts"]}
    r = Requirements.from_doc(old)
    assert (r.context, r.concurrency, r.kv_reserve, r.offload) == (65536, 2, 1.5, ("experts",))
    assert r.max_slowdown == 0.10 and r.prefer == ("kv_precision",) and r.exclude == {}


def test_a_preference_is_not_part_of_what_a_fit_is_sized_by():
    r = Requirements(quant="q")
    import dataclasses
    assert dataclasses.replace(r, prefer=("performance",), max_slowdown=0.4).sizing() == \
        r.sizing()
    assert dataclasses.replace(r, context=1024).sizing() != r.sizing()


def test_loras_in_a_batch_are_between_one_and_one_per_sequence(store):
    assert store.get_intent(add(store, concurrency=4, loras=4)).requirements.loras == 4
    with pytest.raises(ValueError, match="LoRAs in one batch"):
        add(store, handle="more", concurrency=2, loras=3)


def test_a_speculator_is_one_the_catalogue_lists_for_the_base_model(store):
    """Named by what it is -- its method, and its drafter's repo where it has one -- with a
    draft length of its own if asked; stored as said, and kept through the document."""
    iid = add(store, speculator={"method": "dflash", "model": "org/base-dflash", "tokens": 5})
    got = store.get_intent(iid).requirements
    assert got.speculator == {"method": "dflash", "model": "org/base-dflash", "tokens": 5}
    assert Requirements.from_doc(got.to_doc()).speculator == got.speculator
    assert add(store, "h2", speculator={"method": "mtp"}).startswith("int")
    assert Requirements.from_doc({"quant": "q"}).speculator is None


def test_a_speculator_chosen_by_the_fit_is_kept_and_never_beside_one_chosen_by_hand():
    """Off for every intent stored before it -- read, written and sized as it was."""
    from vllm_untwisted.requirements import Requirements
    old = Requirements.from_doc({"quant": "q", "at_least": {"context": 32768}})
    assert not old.choose_speculator and "choose_speculator" not in old.to_doc()
    on = Requirements.from_doc({**old.to_doc(), "choose_speculator": True})
    assert on.choose_speculator and Requirements.from_doc(on.to_doc()) == on
    assert on.sizing() != old.sizing()           # a change a fit is judged by
