"""A per-test deadline, so a hang is a failure with a stack rather than a suite that never ends.

The suite drives real processes and real sockets, and the way a test goes wrong when an
engine start fails is often to wait for an event that is never coming. That reads as a
silent stall, minutes long, with nothing saying where. So each phase of each test gets a
deadline; on expiry every thread's stack is dumped and the test fails.

In a conftest rather than `pytest-timeout`, because an `ini` option for a plugin that is not
installed is only a warning -- the net would be missing without anything saying so. SIGALRM
fires in the main thread, which is where pytest-asyncio runs the event loop, so async tests
are interrupted too.
"""

from __future__ import annotations

import asyncio
import faulthandler
import signal
import sys

import pytest

#: Per phase (setup, call, teardown). The whole suite takes about 15 s and the slowest
#: test a few, so this only ever fires on a hang. Override with UNTWISTED_TEST_TIMEOUT.
TIMEOUT = 60


def _deadline() -> int:
    import os
    return int(os.environ.get("UNTWISTED_TEST_TIMEOUT", TIMEOUT))


def _expired(signum, frame):
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    # An async hang usually shows only an idle loop in `select`; what is actually stuck is
    # a task, so name every pending one and where it is waiting.
    try:
        tasks = asyncio.all_tasks(asyncio.get_running_loop())
    except RuntimeError:
        tasks = set()
    for task in tasks:
        print(f"\npending {task!r}", file=sys.stderr)
        # Down the await chain, which `Task.print_stack` does not follow: it shows only
        # the outermost coroutine, and the frame that is stuck is usually the innermost.
        coro = task.get_coro()
        while coro is not None:
            frame = getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None)
            if frame is not None:
                print(f'  File "{frame.f_code.co_filename}", line {frame.f_lineno}, '
                      f'in {frame.f_code.co_name}', file=sys.stderr)
            coro = getattr(coro, "cr_await", None) or getattr(coro, "gi_yieldfrom", None)
    pytest.fail(f"test phase exceeded {_deadline()}s (stacks dumped above)", pytrace=False)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    yield from _guarded()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield from _guarded()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item):
    yield from _guarded()


def _guarded():
    previous = signal.signal(signal.SIGALRM, _expired)
    signal.alarm(_deadline())
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


#: The base model's template every engine starts with (`Manager._base_template`), as the
#: suite sees it: the hub is not asked for it. `test_templates.py` reads the real thing.
BASE_TEMPLATE = "{{ 'the base model template' }}"


@pytest.fixture(autouse=True)
def base_templates(request, monkeypatch, tmp_path_factory):
    """Every base model has a template, read without asking the hub -- unless the test is
    marked `real_base_templates`. Returns the calls made, (repo, revision, path)."""
    asked: list[tuple] = []
    if request.node.get_closest_marker("real_base_templates"):
        return asked
    from vllm_untwisted import templates

    local = tmp_path_factory.mktemp("base-template") / "chat_template.jinja"
    local.write_text(BASE_TEMPLATE)

    async def fetch_base(repo, launcher, revision=None, path=None, offline=False):
        asked.append((repo, revision, path))
        return {"text": BASE_TEMPLATE, "revision": revision or "b45e" + "0" * 36,
                "path": path or "chat_template.jinja", "file": str(local),
                "generation": None}
    monkeypatch.setattr(templates, "fetch_base", fetch_base)
    return asked


@pytest.fixture(autouse=True)
def effort_probes(request, monkeypatch):
    """No reasoning-effort probe starts vLLM's render server: a test's configuration is no
    model vLLM could load, and each attempt costs vLLM's import. Each probe is refused, as
    one that could not run is, and returns the calls made -- unless the test supplies its
    own probe, or is marked `real_effort_probes`."""
    asked: list[dict] = []
    if request.node.get_closest_marker("real_effort_probes"):
        return asked
    from vllm_untwisted import efforts

    async def probe(config_text, env, templates, launcher, timeout=300.0):
        asked.append({"config": config_text, "templates": dict(templates)})
        raise RuntimeError("the suite does not start render servers")
    monkeypatch.setattr(efforts, "probe", probe)
    return asked


def pytest_configure(config):
    config.addinivalue_line("markers", "real_base_templates: read base models' templates "
                                       "through hub_fetch, not the suite's stand-in")
    config.addinivalue_line("markers", "real_effort_probes: let reasoning-effort probes "
                                       "start vLLM's render server")
