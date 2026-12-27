"""What each model can do, where harnesses look: LiteLLM's `/model/info` at both its paths,
and what LiteLLM lists inline on `/v1/models` -- context, the reply's budget, tools, images,
the reasoning efforts its rendering distinguishes -- with the token limits a client that
budgets prompt and reply apart needs."""

import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import effort_probe, model_info
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.efforts import derive
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

from test_efforts import GEMMA_THINK_EFFORT, INKLING, QWEN4_JINJA

FAKE = str(Path(__file__).parent / "fake_engine.py")
COPILOT = "litellm-vscode-chat/0.9.1 VSCode/1.146.0"

CATALOGUE = """\
    models:
    - model: 'Org/Base'
      chat_templates:
      - name: 'Effort'
        type: 'hf_repo'
        repo: 'org/templates'
      modes:
      - name: 'efforts'
        chat_template: 'Effort'
      - name: 'quick'
        default_reasoning: 'medium'
    """


def served(**over) -> model_info.Served:
    base = dict(context=131072, tools=True, vision=False, reasoning=True,
                efforts=derive(QWEN4_JINJA), default_effort=None)
    return model_info.Served(**{**base, **over})


def test_the_reply_budget_is_a_share_of_the_context_up_to_the_cap():
    assert model_info.output_budget(262144, 0.25, 32768) == 32768
    assert model_info.output_budget(65536, 0.25, 32768) == 16384
    assert model_info.output_budget(2, 0.25, 32768) == 1


def test_a_client_that_budgets_prompt_and_reply_apart_is_told_the_context_less_the_reply():
    assert model_info.input_budget(131072, 32768, COPILOT) == 98304
    for agent in (None, "RooCode/3.30.0", "opencode/1.2", "node"):
        assert model_info.input_budget(131072, 32768, agent) == 131072


def test_an_entry_is_in_litellms_shape_with_what_harnesses_read():
    entry = model_info.entry("qwen", served(), share=0.25, cap=32768, user_agent=None)
    assert entry["model_name"] == "qwen"
    assert entry["litellm_params"] == {"model": "hosted_vllm/qwen"}
    info = entry["model_info"]
    assert info["mode"] == "chat"
    assert (info["max_input_tokens"], info["max_output_tokens"], info["max_tokens"]) == (
        131072, 32768, 32768)
    assert info["supports_function_calling"] and info["supports_tool_choice"]
    assert info["supports_vision"] is False
    assert info["supports_reasoning"] is True
    assert info["reasoning_effort_levels"] == ["none", "low", "high", "xhigh"]
    assert info["default_reasoning_effort"] == "high"
    assert info["thinking_always_on"] is False
    # Per effort as well, since some harnesses read only those: medium explicitly false,
    # which keeps it out of the menus that assume low, medium and high.
    assert info["supports_medium_reasoning_effort"] is False
    assert info["supports_xhigh_reasoning_effort"] is True
    assert {"reasoning_effort", "tools", "temperature"} <= set(info["supported_openai_params"])


def test_a_modes_default_effort_is_reported_as_what_it_is_sent_as():
    info = model_info.entry("q:quick", served(default_effort="medium"), share=0.25,
                            cap=32768, user_agent=None)["model_info"]
    assert info["default_reasoning_effort"] == "high"
    info = model_info.entry("q:lo", served(default_effort="low"), share=0.25, cap=32768,
                            user_agent=None)["model_info"]
    assert info["default_reasoning_effort"] == "low"


def test_what_is_not_known_is_left_out_rather_than_guessed():
    info = model_info.entry("q", served(context=None, efforts=None), share=0.25, cap=32768,
                            user_agent=None)["model_info"]
    assert "max_input_tokens" not in info and "max_output_tokens" not in info
    assert info["supports_reasoning"] is True
    assert "reasoning_effort_levels" not in info
    assert "reasoning_effort" not in info["supported_openai_params"]
    info = model_info.entry("q", served(reasoning=False, tools=False), share=0.25, cap=32768,
                            user_agent=None)["model_info"]
    assert info["supports_reasoning"] is False
    assert "tools" not in info["supported_openai_params"]


def test_reasoning_that_cannot_be_adjusted_but_is_always_on_says_so():
    always = derive({**INKLING, "none": {"rejected": "no", "status": 400}})
    info = model_info.entry("i", served(efforts=always), share=0.25, cap=32768,
                            user_agent=None)["model_info"]
    assert info["thinking_always_on"] is True
    assert "none" not in info["reasoning_effort_levels"]


def test_images_are_served_where_the_checkpoint_takes_them_and_text_alone_is_not_asked():
    assert model_info.vision_served({}, True)
    assert not model_info.vision_served({"language_model_only": True}, True)
    assert not model_info.vision_served({}, False)
    assert model_info.vision_served({"mm_processor_kwargs": {"max_pixels": 1}}, None)
    assert not model_info.vision_served({}, None)


@pytest.fixture
async def router(tmp_path, monkeypatch):
    events = tmp_path / "events"
    store = Store(tmp_path / "s.db")
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent(CATALOGUE))
    load_shipped(store, path)
    cid = store.add(EngineConfig(name="q", launcher=(sys.executable, FAKE), options={
        "model": "m", "events_file": str(events), "max_model_len": 65536,
        "enable_auto_tool_choice": True, "tool_call_parser": "qwen3_coder",
        "reasoning_parser": "qwen3"}))
    store.add_intent("q", "qwen", cid, model="Org/Base",
                     modes=[("efforts", None), ("quick", None)])
    other = store.add(EngineConfig(name="o", launcher=(sys.executable, FAKE),
                                   options={"model": "o"}))
    store.add_intent("o", "other", other)
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    intent = store.get_intent("q")
    template = next(e.id for e in store.catalogue(kind="chat_template"))
    monkeypatch.setattr(m, "efforts_for", lambda i: {
        "": derive(QWEN4_JINJA), template: derive(GEMMA_THINK_EFFORT)}
        if i.id == intent.id else None)
    store.set_setting("router_requires_key", False)
    async with running_server(Router(
            m, keys=lambda: bool(store.settings()["router_requires_key"])).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield client, store
    await m.stop()
    store.close()


def _by_name(data: list[dict], key: str) -> dict:
    return {d[key]: d for d in data}


async def test_model_info_is_answered_at_both_paths_for_every_model(router):
    client, store = router
    for path in ("/model/info", "/v1/model/info"):
        r = await client.get(path)
        assert r.status_code == 200
        names = set(_by_name(r.json()["data"], "model_name"))
        assert names == {"qwen", "qwen:efforts", "qwen:quick", "other"}
    info = _by_name((await client.get("/v1/model/info")).json()["data"], "model_name")
    qwen = info["qwen"]["model_info"]
    assert (qwen["max_input_tokens"], qwen["max_output_tokens"]) == (65536, 16384)
    assert qwen["supports_function_calling"] is True
    assert qwen["reasoning_effort_levels"] == ["none", "low", "high", "xhigh"]
    # A mode's template has efforts of its own; and it is served on chat completions alone.
    efforts = info["qwen:efforts"]["model_info"]
    assert efforts["reasoning_effort_levels"] == ["none", "low", "medium", "high", "xhigh"]
    assert efforts["supported_endpoints"] == ["/v1/chat/completions"]
    assert info["qwen:quick"]["model_info"]["default_reasoning_effort"] == "high"
    # Nothing known of one never measured, nor of its context: neither is guessed.
    plain = info["other"]["model_info"]
    assert plain["supports_function_calling"] is False and plain["supports_reasoning"] is False
    assert "max_input_tokens" not in plain


async def test_copilots_provider_is_told_the_prompts_budget_apart_from_the_replys(router):
    client, _ = router
    r = await client.get("/v1/model/info", headers={"User-Agent": COPILOT})
    qwen = _by_name(r.json()["data"], "model_name")["qwen"]["model_info"]
    assert (qwen["max_input_tokens"], qwen["max_output_tokens"]) == (49152, 16384)
    r = await client.get("/v1/models", headers={"User-Agent": COPILOT})
    assert _by_name(r.json()["data"], "id")["qwen"]["max_input_tokens"] == 49152


async def test_v1_models_lists_what_litellm_lists_inline(router):
    client, _ = router
    data = _by_name((await client.get("/v1/models")).json()["data"], "id")
    qwen = data["qwen"]
    assert qwen["max_model_len"] == 65536
    assert (qwen["mode"], qwen["max_input_tokens"], qwen["max_output_tokens"]) == (
        "chat", 65536, 16384)
    assert qwen["architecture"] == {"input_modalities": ["text"]}
    assert data["qwen:efforts"]["endpoints"] == ["/v1/chat/completions"]
    assert data["qwen:efforts"]["parent"] == "qwen"
    assert "endpoints" not in qwen


async def test_the_reply_budget_is_the_boxs_unless_a_model_sets_its_own(router):
    client, store = router
    store.set_setting("output_cap", 8192)
    info = _by_name((await client.get("/model/info")).json()["data"], "model_name")
    assert info["qwen"]["model_info"]["max_output_tokens"] == 8192
    store.update_intent("q", output={"share": 0.5})
    info = _by_name((await client.get("/model/info")).json()["data"], "model_name")
    assert info["qwen"]["model_info"]["max_output_tokens"] == 8192
    store.update_intent("q", output={"share": 0.5, "cap": 65536})
    info = _by_name((await client.get("/model/info")).json()["data"], "model_name")
    assert info["qwen"]["model_info"]["max_output_tokens"] == 32768
    store.update_intent("q", clear_output=True)
    assert store.get_intent("q").output is None


async def test_a_key_sees_only_the_models_it_may_use(router):
    client, store = router
    store.set_setting("router_requires_key", True)
    secret = store.add_key("k", models=[store.get_intent("o").id])[1]
    r = await client.get("/model/info", headers={"Authorization": f"Bearer {secret}"})
    assert [d["model_name"] for d in r.json()["data"]] == ["other"]
    assert (await client.get("/model/info")).status_code == 401


def test_an_output_budget_out_of_range_is_refused(tmp_path):
    store = Store(tmp_path / "s.db")
    for bad in ({"share": 0}, {"share": 1}, {"share": True}, {"cap": 0}, {"cap": 1.5},
                {"tokens": 4}):
        with pytest.raises(ValueError):
            store.add_intent("x", "x", store.add(EngineConfig(name="c", options={"model": "m"})),
                             output=bad)
    with pytest.raises(ValueError):
        store.set_setting("output_share", 1.5)
    with pytest.raises(ValueError):
        store.set_setting("output_cap", 0)
    store.close()


def test_the_probe_and_the_entry_agree_on_the_efforts():
    assert set(effort_probe.LEVELS) == {
        k.removeprefix("supports_").removesuffix("_reasoning_effort")
        for k in model_info.entry("q", served(), share=0.25, cap=32768,
                                  user_agent=None)["model_info"]
        if k.startswith("supports_") and k.endswith("_reasoning_effort")}
