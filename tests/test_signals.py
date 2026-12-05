"""Signals, sent to real processes: whatever arrives, the engine never outlives untwisted.

Nothing else will stop an engine. It runs in its own session so that a stray Ctrl-C at a
terminal cannot kill one mid-serve, and the price of that is that only untwisted can --
so every way untwisted can be told to go away has to take the engine with it, and none
may hang doing so. Before 2026-12-01 several did not: `serve` waited for ever with an
event stream or a completion attached, a second interrupt abandoned the engine, and a
hangup orphaned it outright (`api/serve.py` has the account).

Each case runs the CLI in a process group of its own and signals the group, which is what
Ctrl-C at a terminal does, then checks how long it took to go and whether any engine
carrying its store's owner mark is left. The fake engine stands in for vLLM, including a
slow exit (`ignore_sigterm`), which is the window a second signal lands in.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FAKE = str(Path(__file__).parent / "fake_engine.py")
INT, TERM, HUP = signal.SIGINT, signal.SIGTERM, signal.SIGHUP

#: Long enough for a stop that has to wait out the engine's whole grace, which a single
#: signal on a slow engine does; anything slower than this is a hang.
EXIT_WITHIN = 15.0


def engines(store: Path) -> list[int]:
    mark = f"UNTWISTED_ENGINE_OWNER={store}".encode()
    found = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if mark in (d / "environ").read_bytes().split(b"\0"):
                    found.append(int(d.name))
            except OSError:
                pass
    return found


class Proc:
    """The CLI in a process group of its own, its output collected off the pipe."""

    def __init__(self, store: Path, *args: str) -> None:
        self.p = subprocess.Popen(
            [sys.executable, "-m", "vllm_untwisted.cli", "--store", str(store), *args],
            cwd=ROOT, start_new_session=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        self.out = ""
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            self.out += line

    def wait_for(self, text: str, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while text not in self.out:
            assert time.monotonic() < deadline, f"never saw {text!r}:\n{self.out}"
            time.sleep(0.05)

    def signal(self, *signals: tuple[int, float]) -> None:
        for sig, then_wait in signals:
            os.killpg(self.p.pid, sig)
            time.sleep(then_wait)

    def kill(self) -> None:
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait()


@pytest.fixture
def store(tmp_path, request, monkeypatch):
    """A store with one fake configuration, `e`; options from the test's `engine` mark --
    and an account with a managing key for the CLI at --url (in the environment, as
    UNTWISTED_KEY), and a router key for the clients (ROUTER_KEY)."""
    marker = request.node.get_closest_marker("engine")
    options = {"model": "m", **(marker.kwargs if marker else {})}
    path = tmp_path / "s.db"
    doc = tmp_path / "c.json"
    doc.write_text(json.dumps([{"name": "e", "options": options,
                                "launcher": [sys.executable, FAKE]}]))
    subprocess.run([sys.executable, "-m", "vllm_untwisted.cli", "--store", str(path),
                    "import-json", str(doc)], cwd=ROOT, check=True, capture_output=True)
    from vllm_untwisted.store import Store
    s = Store(path)
    uid = s.add_user("tester", "a long enough password")
    monkeypatch.setenv("UNTWISTED_KEY", s.add_key("cli", "manage", user_id=uid)[1])
    monkeypatch.setenv("ROUTER_KEY", s.add_key("client")[1])
    s.close()
    yield path
    for pid in engines(path):  # never leave one behind, whatever the test did
        os.kill(pid, signal.SIGKILL)


@pytest.fixture
def processes():
    started: list[Proc] = []
    yield started
    for proc in started:
        proc.kill()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gone(proc: Proc, store: Path) -> None:
    """Exited in time, and took its engine with it."""
    try:
        proc.p.wait(EXIT_WITHIN)
    except subprocess.TimeoutExpired:
        pytest.fail(f"still running {EXIT_WITHIN}s after the signal:\n{proc.out}")
    time.sleep(0.3)
    assert engines(store) == [], f"engine left running:\n{proc.out}"


# -- `untwisted run`, with the server embedded in the command ---------------------------

@pytest.mark.parametrize("signals", [
    pytest.param([(INT, 0)], id="ctrl-c"),
    pytest.param([(TERM, 0)], id="sigterm"),
    pytest.param([(HUP, 0)], id="sighup-terminal-closed"),
])
def test_run_stops_its_engine(store, processes, signals):
    proc = Proc(store, "run", "e")
    processes.append(proc)
    proc.wait_for("serving; ctrl-c")
    proc.signal(*signals)
    gone(proc, store)


@pytest.mark.engine(ready_delay=6.0)
def test_run_interrupted_while_starting(store, processes):
    proc = Proc(store, "run", "e")
    processes.append(proc)
    deadline = time.monotonic() + 10
    while not engines(store):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    time.sleep(1.0)
    proc.signal((INT, 0))
    gone(proc, store)


@pytest.mark.engine(ignore_sigterm=True)
@pytest.mark.parametrize("second", [INT, TERM], ids=["then-ctrl-c", "then-sigterm"])
def test_run_signalled_again_during_a_slow_stop(store, processes, second):
    """The second signal lands while the stop waits out a slow engine. It used to end the
    process there and orphan the engine; it now stops the waiting instead."""
    proc = Proc(store, "run", "e")
    processes.append(proc)
    proc.wait_for("serving; ctrl-c")
    started = time.monotonic()
    proc.signal((INT, 1.0), (second, 0))
    gone(proc, store)
    assert time.monotonic() - started < 5.0, "waited out the grace instead of escalating"


# -- `untwisted serve` -------------------------------------------------------------------

def serve(store: Path, processes: list[Proc]) -> tuple[Proc, str, int]:
    mport, rport = free_port(), free_port()
    proc = Proc(store, "serve", "--port", str(mport), "--router-port", str(rport))
    processes.append(proc)
    proc.wait_for("Application startup complete")
    url = f"http://127.0.0.1:{mport}"
    subprocess.run([sys.executable, "-m", "vllm_untwisted.cli", "--url", url, "run", "e",
                    "-d"], cwd=ROOT, check=True, capture_output=True, timeout=30)
    return proc, url, rport


@pytest.mark.parametrize("signals", [
    pytest.param([(INT, 0)], id="ctrl-c"),
    pytest.param([(TERM, 0)], id="sigterm"),
    pytest.param([(HUP, 0)], id="sighup-session-ended"),
])
def test_serve_stops_its_engine(store, processes, signals):
    proc, _, _ = serve(store, processes)
    proc.signal(*signals)
    gone(proc, store)


@pytest.mark.parametrize("signals", [
    pytest.param([(INT, 0)], id="ctrl-c"),
    pytest.param([(INT, 1.0), (INT, 0)], id="ctrl-c-twice"),
])
def test_serve_is_not_held_open_by_an_event_stream(store, processes, signals):
    """A follower's stream never ends by itself, and the server waits for connections
    before it shuts down -- this was a server that never exited."""
    proc, url, _ = serve(store, processes)
    follower = subprocess.Popen(["curl", "-sN", f"{url}/api/events", "-H",
                                 f"Authorization: Bearer {os.environ['UNTWISTED_KEY']}"],
                                stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.5)
        proc.signal(*signals)
        gone(proc, store)
    finally:
        follower.kill()


def test_serve_is_not_held_open_by_a_streaming_completion(store, processes):
    """The completion ends when its engine stops, and the engine was stopped only after
    connections closed: the same deadlock from the other side."""
    proc, _, rport = serve(store, processes)
    client = subprocess.Popen(
        ["curl", "-sN", f"http://127.0.0.1:{rport}/v1/chat/completions", "-H",
         "content-type: application/json", "-H",
         f"Authorization: Bearer {os.environ['ROUTER_KEY']}", "-d",
         json.dumps({"model": "m", "messages": [], "stream": True, "chunks": 1000,
                     "interval": 0.5})], stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.5)
        proc.signal((TERM, 0))
        gone(proc, store)
    finally:
        client.kill()


@pytest.mark.engine(ignore_sigterm=True)
def test_serve_signalled_again_during_a_slow_stop(store, processes):
    proc, _, _ = serve(store, processes)
    started = time.monotonic()
    proc.signal((TERM, 1.0), (TERM, 0))
    gone(proc, store)
    assert time.monotonic() - started < 5.0, "waited out the grace instead of escalating"


# -- a client of a running manager --------------------------------------------------------

@pytest.mark.engine(ignore_sigterm=True)
def test_a_client_interrupted_twice_hurries_the_managers_stop(store, processes):
    """Its engine belongs to a manager elsewhere; the second interrupt reaches that
    manager as a forced stop rather than as this client giving up."""
    server, url, _ = serve(store, processes)
    subprocess.run([sys.executable, "-m", "vllm_untwisted.cli", "--url", url, "stop"],
                   cwd=ROOT, check=True, capture_output=True, timeout=30)
    client = Proc(store, "--url", url, "run", "e")
    processes.append(client)
    client.wait_for("serving; ctrl-c")
    started = time.monotonic()
    client.signal((INT, 1.0), (INT, 0))
    client.p.wait(EXIT_WITHIN)
    assert time.monotonic() - started < 5.0
    time.sleep(0.3)
    assert engines(store) == []
    assert server.p.poll() is None  # the manager itself carries on
