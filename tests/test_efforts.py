"""Reasoning efforts, worked out by rendering: grouped where they render the same, refused
ones sent as the nearest the configuration has, the probe run against a render server, and
the router applying it -- after a mode's own default, which may be one a model lacks too."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import effort_probe, efforts
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.efforts import OFF, Efforts, derive, rewrite_request
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.router import Router
from vllm_untwisted.store import Store

FAKE = str(Path(__file__).parent / "fake_engine.py")
CASES = ("", "none", "minimal", "low", "medium", "high", "xhigh", "max",
         "thinking_off", "thinking_on")


def table(row: str) -> dict:
    """A probe's renders from one row: a letter per case, in `CASES` order, the same letter
    for the same rendering, `-` for refused."""
    assert len(row) == len(CASES)
    return {case: {"rejected": "no", "status": 400} if c == "-" else {"hash": c}
            for case, c in zip(CASES, row)}


# Each as rendered through vLLM's render server on 2026-12-26.
#                         . n m l m h x m o o
#                         . o i o e i h a f n
QWEN4_JINJA = table("B--A-BC-DB")    # the EXL3 quant, through its Jinja template
GEMMA_BASE = table("OOTTTTTTOT")
GEMMA_THINK_EFFORT = table("OOTLTHXTOT")
INKLING = table("EABCDEFFEE")        # its native encoder; enable_thinking ignored
FLASH_NEXT = table("XO-LM-X-OX")


def test_qwen4_has_three_efforts_and_off_only_by_the_template_variable():
    found = derive(QWEN4_JINJA)
    assert found.levels == ("none", "low", "high", "xhigh")
    assert found.default == "high"
    assert found.rewrite == {"none": OFF, "minimal": "low", "medium": "high", "max": "xhigh"}
    assert not found.always_on


def test_efforts_that_render_the_same_are_one_effort():
    assert derive(GEMMA_BASE).levels == ("none", "high")
    assert derive(GEMMA_BASE).default == "none"
    # Its unrecognized efforts all fall through to plain thinking: one group, named so it
    # keeps its place between the efforts on either side of it.
    assert derive(GEMMA_THINK_EFFORT).levels == ("none", "low", "medium", "high", "xhigh")
    assert derive(INKLING).levels == ("none", "minimal", "low", "medium", "high", "xhigh")
    assert derive(INKLING).rewrite == {}


def test_a_refused_effort_goes_to_the_next_one_up_else_down():
    found = derive(FLASH_NEXT)
    assert found.levels == ("none", "low", "medium", "xhigh")
    assert found.default == "xhigh"
    assert found.rewrite == {"minimal": "low", "high": "xhigh", "max": "xhigh"}


def test_an_effort_that_asks_for_thinking_is_never_sent_as_none():
    found = derive(table("BA---B----"))
    assert found.levels == ("none", "high")
    assert found.rewrite["max"] == "high"
    assert found.rewrite["minimal"] == "high"


def test_nothing_to_turn_thinking_off_is_always_on():
    found = derive(table("A-BCAAAAAA"))
    assert found.always_on
    assert found.rewrite["none"] == "minimal"
    assert derive(INKLING).always_on is False


def test_a_configuration_that_renders_nothing_says_why():
    renders = {case: {"rejected": "requires native chat encoding", "status": 400}
               for case in CASES}
    assert derive(renders) == Efforts(refused="requires native chat encoding")


def test_reasoning_that_cannot_be_adjusted_has_no_efforts():
    assert derive(table("AAAAAAAAAA")).levels == ()


def test_a_refused_effort_is_rewritten_and_said():
    found = derive(QWEN4_JINJA)
    doc = {"reasoning_effort": "medium"}
    assert rewrite_request(doc, "/v1/chat/completions", found) == [
        "reasoning_effort:medium->high"]
    assert doc == {"reasoning_effort": "high"}
    doc = {"reasoning_effort": "none", "chat_template_kwargs": {"x": 1}}
    assert rewrite_request(doc, "/v1/chat/completions", found) == [
        "reasoning_effort:none->enable_thinking=false"]
    assert doc == {"chat_template_kwargs": {"enable_thinking": False, "x": 1}}
    doc = {"reasoning": {"effort": "max"}}
    assert rewrite_request(doc, "/v1/responses", found) == ["reasoning.effort:max->xhigh"]
    assert doc == {"reasoning": {"effort": "xhigh"}}


def test_an_effort_the_configuration_has_is_left_alone():
    found = derive(QWEN4_JINJA)
    for doc, path in (({"reasoning_effort": "low"}, "/v1/chat/completions"),
                      ({}, "/v1/chat/completions"),
                      ({"reasoning_effort": "medium"}, "/v1/completions")):
        before = json.loads(json.dumps(doc))
        assert rewrite_request(doc, path, found) == []
        assert doc == before


def test_what_a_probe_is_cached_by_leaves_out_sizing_but_not_the_template():
    options = {"model": "m", "revision": "abc", "max_model_len": 4096}
    first = efforts.key(options, {}, {"": "h1"}, {"pkg.vllm": "1"})
    assert efforts.key({**options, "max_model_len": 8192, "gpu_memory_utilization": 0.9},
                       {}, {"": "h1"}, {"pkg.vllm": "1", "gpu_count": "2"}) == first
    assert efforts.key(options, {}, {"": "h2"}, {"pkg.vllm": "1"}) != first
    assert efforts.key({**options, "revision": "def"}, {}, {"": "h1"},
                       {"pkg.vllm": "1"}) != first
    assert efforts.key(options, {}, {"": "h1"}, {"pkg.vllm": "2"}) != first


def _probe_request(**extra) -> dict:
    return {"config": "model: org/m\nserved_model_name: run_x\n",
            "env": {"PYTHONPATH": str(Path(__file__).parent)}, "module": "fake_render",
            "templates": {"": None, "cat_t": "{{ 'a template' }}"}, "timeout": 30, **extra}


def test_the_probe_renders_each_case_through_a_render_server():
    out = effort_probe.probe(_probe_request())
    assert out["schema"] == effort_probe.SCHEMA
    assert set(out["renders"]) == {"", "cat_t"}
    assert set(out["renders"][""]) == set(CASES)
    found = efforts.from_stored(out)
    assert found[""].levels == ("none", "low", "high", "xhigh")
    assert found[""].default == "high"
    assert found["cat_t"].levels == effort_probe.LEVELS


def test_a_render_server_that_cannot_start_says_why():
    request = _probe_request()
    request["env"]["FAKE_RENDER_EXIT"] = "1"
    with pytest.raises(RuntimeError, match="no such model"):
        effort_probe.probe(request)


@pytest.fixture
async def started(tmp_path, monkeypatch):
    """An intent's engine up, its efforts measured by a probe that answers as Qwen4's do."""
    probes: list[dict] = []

    async def probe(config_text, env, templates, launcher, timeout=300.0):
        probes.append({"config": config_text, "templates": dict(templates)})
        return {"schema": effort_probe.SCHEMA, "renders": {"": QWEN4_JINJA}}
    monkeypatch.setattr(efforts, "probe", probe)
    events = tmp_path / "events"
    store = Store(tmp_path / "s.db")
    cid = store.add(EngineConfig(name="q", launcher=(sys.executable, FAKE),
                                 options={"model": "m", "events_file": str(events)}))
    store.add_intent("q", "q", cid)
    m = Manager(store, lambda: Supervisor(start_timeout=15.0, poll_interval=0.05,
                                          shm_root=str(tmp_path)),
                fingerprint={}, reap_orphans=False, gpus=[])
    async with running_server(Router(m).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=20.0) as client:
            yield m, client, events, probes
    await m.stop()
    store.close()


def _sent(events: Path) -> dict:
    lines = [l for l in events.read_text().splitlines() if l.startswith("body ")]
    return json.loads(lines[-1].removeprefix("body "))


async def _measured(m: Manager) -> None:
    for _ in range(200):
        if any(e.efforts for e in m.engines.values()):
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the efforts were never measured")


async def test_an_engine_is_measured_once_and_its_refused_efforts_rewritten(started):
    m, client, events, probes = started
    chat = {"model": "q", "messages": [{"role": "user", "content": "hi"}]}
    r = await client.post("/v1/chat/completions", json={**chat, "reasoning_effort": "low"})
    assert r.status_code == 200
    await _measured(m)
    assert len(probes) == 1
    assert "served_model_name: run_" in probes[0]["config"]
    r = await client.post("/v1/chat/completions", json={**chat, "reasoning_effort": "medium"})
    assert _sent(events)["reasoning_effort"] == "high"
    assert "reasoning_effort:medium->high" in r.headers["x-untwisted-applied"]
    await client.post("/v1/chat/completions", json={**chat, "reasoning_effort": "none"})
    sent = _sent(events)
    assert "reasoning_effort" not in sent
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


async def test_a_measured_configuration_is_answered_for_without_running(started):
    m, client, events, probes = started
    await client.post("/v1/chat/completions",
                      json={"model": "q", "messages": [{"role": "user", "content": "hi"}]})
    await _measured(m)
    intent = m.store.get_intent("q")
    await m.stop()
    assert m.engine_for(intent) is None
    assert m.efforts_for(intent)[""].levels == ("none", "low", "high", "xhigh")
    # And a second start takes it from the cache rather than probing again.
    await client.post("/v1/chat/completions",
                      json={"model": "q", "messages": [{"role": "user", "content": "hi"}]})
    assert m.engine_for(intent).efforts is not None
    assert len(probes) == 1


def test_a_probe_killed_outright_takes_its_render_server_with_it(tmp_path):
    """As the manager kills it when what asked is cancelled: no cleanup of its own runs."""
    import os
    import signal
    import subprocess
    import time
    pidfile = tmp_path / "render.pid"
    request = _probe_request()
    request["env"]["FAKE_RENDER_PIDFILE"] = str(pidfile)
    script = subprocess.Popen([sys.executable, "-I", effort_probe.__file__,
                               json.dumps(request)])
    try:
        for _ in range(200):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.05)
        render = int(pidfile.read_text())
        script.send_signal(signal.SIGKILL)
        script.wait()
        for _ in range(100):
            try:
                os.kill(render, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        os.kill(render, signal.SIGKILL)
        raise AssertionError("the render server outlived the probe")
    finally:
        script.kill()
