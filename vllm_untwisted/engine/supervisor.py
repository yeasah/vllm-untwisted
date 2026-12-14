"""One engine, started and stopped honestly.

The lifecycle is vllm-tuner's trial loop, which is the same state machine a manager
needs anyway: start, health check with a deadline, run, read the log for what actually
happened, clean up. The log-reading step is not incidental -- it is where both the
failure reason and the startup measurements come from.

v1 supervises exactly one engine. The record still carries an id, and the supervisor
still holds a table with one row, because the cost of foreclosing multi-engine is
letting a singleton assumption spread through everything downstream.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable

import httpx

from vllm_untwisted.engine.config import EngineConfig
from vllm_untwisted.engine.logscan import LogScanner
from vllm_untwisted.engine import shm
from vllm_untwisted.engine.runtime import EngineHandle, EngineRuntime, SubprocessRuntime
from vllm_untwisted.engine.state import EngineRecord, EngineState, Failure, FailureKind

#: How much log to keep in memory. A tail is what makes an unclassified failure still
#: diagnosable; keeping all of it would grow without bound on a long-running engine.
LOG_TAIL_LINES = 400


def pick_free_port() -> int:
    """Bind port 0 and let the OS choose.

    There is an unavoidable race: the port is free when we look and the child binds it a
    moment later. On a single-engine appliance the window is not contended, and a lost
    race surfaces cleanly as PORT_IN_USE rather than as corruption.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class EngineStartError(RuntimeError):
    """Raised when start() is called on a supervisor that is not idle."""


class Supervisor:
    def __init__(
        self,
        runtime: EngineRuntime | None = None,
        *,
        health_path: str = "/health",
        start_timeout: float = 600.0,
        poll_interval: float = 0.5,
        sweep_shm: bool = True,
        shm_root: str = shm.SHM_ROOT,
    ) -> None:
        self.runtime = runtime or SubprocessRuntime()
        self.health_path = health_path
        #: Generous by default. A cold start pays interpreter startup, imports, CUDA
        #: context creation, weight load and graph capture, and none of that can be
        #: amortized by reusing a process -- see the leak note in docs/design.md.
        self.start_timeout = start_timeout
        self.poll_interval = poll_interval
        #: Reclaim shared-memory regions a crashed engine left behind, before starting.
        #: On by default because the failure it prevents is silent: a leftover region of
        #: matching size is adopted as the new engine's KV cache. See `vllm_untwisted.engine.shm`.
        self.sweep_shm = sweep_shm
        self.shm_root = shm_root

        self.record: EngineRecord | None = None
        #: Called when a ready engine's process goes away by itself (`_watch_liveness`):
        #: nothing else says so, and a client was left showing it ready (2026-12-14).
        self.on_died: Callable[[], None] | None = None
        self._handle: EngineHandle | None = None
        self._stopping = asyncio.Lock()
        #: Called with each engine's handle the moment it is spawned -- before weight
        #: loading, which is when an engine is hardest to kill and a crash of whatever is
        #: watching it is most likely to leave it behind.
        self.on_spawn: Callable[[EngineHandle], None] | None = None
        self._scanner = LogScanner()
        self._log: deque[str] = deque(maxlen=LOG_TAIL_LINES)
        self._pump: asyncio.Task[None] | None = None
        self._watch: asyncio.Task[None] | None = None
        self._subscribers: set[Callable[[str], None]] = set()

    # -- observation ------------------------------------------------------------

    @property
    def state(self) -> EngineState:
        return self.record.state if self.record else EngineState.STOPPED

    @property
    def compile_state(self) -> str:
        """Which compile-cache state this start was in -- part of a run's provenance,
        because it is upstream of how much compiling contaminated the profiling run."""
        return self._scanner.compile_state

    def log_tail(self, n: int = 50) -> tuple[str, ...]:
        return tuple(self._log)[-n:]

    def subscribe(self, sink: Callable[[str], None]) -> Callable[[], None]:
        """Watch the log as it arrives. The event stream will be built on this."""
        self._subscribers.add(sink)
        return lambda: self._subscribers.discard(sink)

    # -- lifecycle --------------------------------------------------------------

    async def start(self, config: EngineConfig, port: int | None = None,
                    engine_id: str | None = None) -> EngineRecord:
        if self.state in (EngineState.STARTING, EngineState.READY, EngineState.STOPPING):
            raise EngineStartError(f"engine is {self.state}; stop it first")

        # Every start is a fresh process. Never reuse one: vLLM leaks across engine
        # constructions, so a warm process is not an optimization that is available.
        self._scanner = LogScanner()
        self._log.clear()

        # Before anything else. A region left by a crashed engine is adopted silently by
        # the next start whose size matches, which is the retry case exactly.
        reclaimed: tuple[str, ...] = ()
        if self.sweep_shm:
            reclaimed = tuple(
                f"{r.path} ({r.size_bytes / 2**30:.2f} GiB)"
                for r in shm.sweep(self.shm_root)
            )

        port = port or pick_free_port()
        record = EngineRecord(
            # The run's id, from a manager: an engine and its run are one event.
            id=engine_id or uuid.uuid4().hex[:8],
            config_name=config.name,
            state=EngineState.STARTING,
            port=port,
            started_at=time.monotonic(),
            reclaimed_shm=reclaimed,
        )
        self.record = record

        self._handle = await self.runtime.spawn(config, port)
        record.pid = self._handle.pid
        if self.on_spawn is not None:
            self.on_spawn(self._handle)
        self._pump = asyncio.create_task(self._pump_log(), name=f"log-{record.id}")

        try:
            await self._await_ready(record)
        except Exception:
            await self._reap()
            raise

        if record.state is EngineState.FAILED:
            # Reaped now, not at the next stop. A start that timed out is still running
            # and holding the GPU, and nothing requires anyone to call stop before the
            # next start -- which would replace the handle and strand this engine with
            # no way left to stop it. The record and its failure are kept.
            await self._reap()

        return record

    async def stop(self, grace: float = 10.0) -> None:
        # Serialized: a graceful stop can still be waiting out its grace when an impatient
        # one arrives, and the second should find the first's work done, not redo it.
        async with self._stopping:
            if self.record is None:
                return
            # A failed start has already been reaped (see `start`), so there may be no
            # process left; stopping still settles the state.
            if self._handle is not None:
                if self.record.state is not EngineState.FAILED:
                    self.record.state = EngineState.STOPPING
                await self._reap(grace)
            self.record.state = EngineState.STOPPED
            self.record.pid = None

    def kill(self) -> None:
        """Escalate a stop that is waiting out its grace: SIGKILL the engine's group now.

        For a second interrupt. Nothing else stops an engine -- it runs in its own session
        so a stray Ctrl-C cannot reach it -- so an impatient exit must never mean exiting
        without it. It means not waiting for it to leave politely. A stop in progress then
        finishes at once.
        """
        if self._handle is not None:
            self._handle.kill()

    # -- internals --------------------------------------------------------------

    async def _pump_log(self) -> None:
        """Read the engine's output for as long as it produces any."""
        assert self._handle is not None
        failing = 0
        while True:
            try:
                line = await self._handle.readline()
                failing = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Never left unread: an engine whose output nobody drains blocks on its
                # pipe. Said, and read on -- unless reading has plainly broken for good.
                failing += 1
                if failing > 100:
                    break
                line = f"[untwisted: a line of output could not be read: {exc}]\n"
            if line is None:
                break
            text = line.rstrip("\n")
            self._log.append(text)
            self._scanner.feed(line)
            for sink in list(self._subscribers):
                with contextlib.suppress(Exception):
                    sink(text)

    async def _await_ready(self, record: EngineRecord) -> None:
        """Poll for health until it answers, the process dies, or the deadline passes."""
        assert self._handle is not None
        deadline = time.monotonic() + self.start_timeout
        url = f"http://127.0.0.1:{record.port}{self.health_path}"

        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if (code := self._handle.returncode) is not None:
                    record.state = EngineState.FAILED
                    record.failure = self._classify_exit(code)
                    # What it measured before it gave up is often why: the cache it got,
                    # and the length that would have fitted it.
                    record.facts = self._scanner.facts
                    return
                with contextlib.suppress(httpx.HTTPError):
                    if (await client.get(url)).status_code == 200:
                        record.state = EngineState.READY
                        record.ready_at = time.monotonic()
                        # The scanner's own dict, not a copy: health can answer while
                        # lines are still in the pipe, and vLLM prints its most useful
                        # numbers late. Facts accrue for the life of the engine.
                        record.facts = self._scanner.facts
                        self._watch = asyncio.create_task(
                            self._watch_liveness(record), name=f"watch-{record.id}"
                        )
                        return
                await asyncio.sleep(self.poll_interval)

        record.state = EngineState.FAILED
        record.facts = self._scanner.facts
        record.failure = Failure(
            kind=FailureKind.START_TIMEOUT,
            summary=f"no health response within {self.start_timeout:.0f}s",
            log_tail=self.log_tail(),
        )

    def _classify_exit(self, code: int) -> Failure:
        """What the exit code cannot tell us, the log usually can."""
        if self._scanner.failure_kind is not None:
            return Failure(
                kind=self._scanner.failure_kind,
                summary=self._scanner.failure_line or str(self._scanner.failure_kind),
                exit_code=code,
                log_tail=self.log_tail(),
            )
        return Failure(
            kind=FailureKind.EXIT_BEFORE_READY,
            summary=f"exited with code {code} before becoming healthy",
            exit_code=code,
            log_tail=self.log_tail(),
        )

    async def _watch_liveness(self, record: EngineRecord) -> None:
        """A ready engine that goes away is a failure, not a stop.

        Open question this does not yet answer: whether vLLM's in-process leak has a
        per-request component. If it does, an unattended appliance needs RSS drift
        monitoring here and a restart policy above it.
        """
        assert self._pump is not None
        await self._pump  # returns at EOF, which means the process closed its output
        if record.state is EngineState.READY:
            record.state = EngineState.FAILED
            record.failure = Failure(
                kind=FailureKind.DIED_WHILE_READY,
                summary="engine exited while serving",
                exit_code=self._handle.returncode if self._handle else None,
                log_tail=self.log_tail(),
            )
            if self.on_died is not None:
                with contextlib.suppress(Exception):
                    self.on_died()

    async def _reap(self, grace: float = 10.0) -> None:
        if self._handle is not None:
            await self._handle.stop(grace)
        for task in (self._watch, self._pump):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._watch = self._pump = None
        self._handle = None


@contextlib.asynccontextmanager
async def running(
    config: EngineConfig, supervisor: Supervisor | None = None, **kw
) -> AsyncIterator[Supervisor]:
    """Start an engine, hand it over, and make sure it is gone afterwards.

    The fit tiers each pay a process launch per candidate, so a shape that cannot leak a
    process on an exception is worth having before the loop that uses it exists.
    """
    sup = supervisor or Supervisor(**kw)
    try:
        await sup.start(config)
        yield sup
    finally:
        await sup.stop()
