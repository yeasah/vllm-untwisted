"""The process boundary, behind a seam thin enough to be worth having.

There is one implementation and there will be one for a long time. The interface exists
because it is where a container or remote runtime would land if multi-node ever mattered,
and because naming the boundary is what stops the manager from growing calls into an
engine's internals.

Engines are child processes rather than in-process, and that is forced rather than
preferred: vLLM leaks in-process across engine constructions, so a process is never
reused for a second start. A crash also stays a crash of the child, which is what lets
the manager be the thing that notices.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

from vllm_untwisted.engine import session
from vllm_untwisted.engine.config import EngineConfig
from vllm_untwisted.engine.orphans import OWNER_VAR


@runtime_checkable
class EngineHandle(Protocol):
    """A live engine process."""

    @property
    def pid(self) -> int | None: ...

    @property
    def returncode(self) -> int | None: ...

    async def readline(self) -> str | None:
        """Next line of merged stdout/stderr, or None at EOF."""

    async def stop(self, grace: float = 10.0) -> int | None:
        """Ask it to go away, then insist. Returns the exit code."""

    def kill(self) -> None:
        """Insist now, without waiting out the grace. Synchronous and safe to call from a
        signal handler, since that is where an impatient second interrupt arrives."""

    @property
    def session(self) -> session.Recorded | None:
        """The session the engine runs in, for recording against a later crash."""


class EngineRuntime(Protocol):
    async def spawn(self, config: EngineConfig, port: int) -> EngineHandle: ...


class SubprocessHandle:
    def __init__(self, proc: asyncio.subprocess.Process,
                 workdir: Path | None = None) -> None:
        self._proc = proc
        #: Holds the config file the engine was handed; removed once the engine is gone.
        self._workdir = workdir
        # Captured now: once the process is reaped, getpgid can no longer find it, and
        # the group is what we actually have to clear.
        try:
            self._pgid: int | None = os.getpgid(proc.pid)
        except ProcessLookupError:
            self._pgid = None
        #: The engine's session, which is what actually holds all of it: spawned with
        #: `start_new_session`, so the session id is the engine's pid, and it outlasts
        #: retitled processes, `setpgrp`, and the leader's own death (`session.py`).
        self.session = session.Recorded.of(proc.pid)

    @property
    def pid(self) -> int | None:
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    async def readline(self) -> str | None:
        assert self._proc.stdout is not None
        return await read_line(self._proc.stdout)

    async def stop(self, grace: float = 10.0) -> int | None:
        try:
            return await self._stop(grace)
        finally:
            if self._workdir is not None:
                shutil.rmtree(self._workdir, ignore_errors=True)

    async def _stop(self, grace: float) -> int | None:
        if self._proc.returncode is not None:
            # The leader is gone, but that is not the engine gone: an API server that dies
            # during weight loading leaves EngineCore and the workers loading, holding the
            # GPUs. Whatever is left of the session is cleared exactly as it would be
            # behind a leader that went politely.
            if self._anything_left():
                self._signal_group(signal.SIGTERM)
                await self._drain_group(grace)
            return self._proc.returncode
        # Signal the *group*, not the process. vLLM spawns its own children
        # (EngineCore among them); terminating only the parent orphans them still
        # holding VRAM, which is the failure that makes the next start look like a
        # code regression rather than a leftover.
        self._signal_group(signal.SIGTERM)
        try:
            code = await asyncio.wait_for(self._proc.wait(), timeout=grace)
        except TimeoutError:
            self._signal_group(signal.SIGKILL)
            code = await self._proc.wait()
        # Waiting on the parent is not the same as the group being gone. Returning
        # early would report "stopped" while a child still holds VRAM, which is
        # precisely what makes the *next* start look like a code regression.
        await self._drain_group(grace)
        return code

    async def _drain_group(self, grace: float) -> None:
        deadline = asyncio.get_running_loop().time() + grace
        escalated = False
        while self._anything_left():
            now = asyncio.get_running_loop().time()
            if now >= deadline:
                return
            if not escalated and now >= deadline - grace / 2:
                self._signal_group(signal.SIGKILL)
                escalated = True
            await asyncio.sleep(0.05)

    def _anything_left(self) -> bool:
        if self.session is not None and session.members(
                self.session.sid, started_since=self.session.leader_start):
            return True
        if self._pgid is not None:
            try:
                os.killpg(self._pgid, 0)  # signal 0 only probes
                return True
            except (ProcessLookupError, PermissionError):
                pass
        return False

    def kill(self) -> None:
        # Not conditional on the leader: it may be the one part already gone.
        self._signal_group(signal.SIGKILL)

    def _signal_group(self, sig: int) -> None:
        """The group, then everything else in the session -- whatever has left the group
        (`setpgrp`) or outlived the leader the group was found through."""
        if self._pgid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._pgid, sig)
        if self.session is not None:
            session.signal_all(self.session.sid, sig, started_since=self.session.leader_start)
        if self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._proc.send_signal(sig)


#: Namespaces the engine stack reads as *configuration*. Anything here that untwisted did
#: not put there is ambient state leaking into a run, so it is dropped unless the
#: configuration asks for it.
#:
#: This is not hypothetical. The first real capture through this supervisor inherited
#: `VLLM_DISABLE_COMPILE_CACHE=1` from the developer's shell and paid 50 s of
#: compilation that the config it was reproducing does not pay -- the shell script being
#: replaced starts with `unset VLLM_DISABLE_COMPILE_CACHE` for exactly this reason.
#: On a development box it is the difference between a measurement and a coincidence.
#:
#: An environment that means its settings -- the image, which puts the compilers' caches
#: on the cache volume -- names them in `UNTWISTED_ENGINE_ENV`, and those pass: declared,
#: not ambient. What the platform needs is not a setting, and is set (`WSL_ENV`).
TUNING_PREFIXES = (
    "VLLM_", "EXL3_", "PYTORCH_", "TORCH_", "TRITON_", "CUDA_", "NCCL_", "TORCHINDUCTOR_",
)


#: Names, space- or comma-separated, that the environment means engines to have.
DECLARED_ENV = "UNTWISTED_ENGINE_ENV"

#: What the platform needs, not a tuning: set by untwisted wherever it applies, whatever
#: the environment says. Under WSL2 vLLM will not pin host RAM without being told it may
#: -- and offloading, the expert cache, and every configuration that leans on host RAM
#: fail without it. The image declared it; a shell running the manager did not, and lost
#: it to the scrub with everything else.
WSL_ENV = {"VLLM_WSL2_ENABLE_PIN_MEMORY": "1"}


def platform_env(wsl: bool | None = None) -> dict[str, str]:
    """What this platform needs every engine to have (`WSL_ENV`, under WSL)."""
    from vllm_untwisted.devices import wsl as on_wsl
    return dict(WSL_ENV) if (on_wsl() if wsl is None else wsl) else {}


def declared_env(ambient: dict[str, str] | None = None,
                 wsl: bool | None = None) -> tuple[dict[str, str], list[str]]:
    """Ambient environment with engine-tuning variables removed, and what the platform
    needs added (`WSL_ENV`, under WSL -- detected, unless `wsl` says).

    Returns the base and the names dropped, because a silently filtered environment is
    its own kind of surprise -- the supervisor reports what it took away.
    """
    ambient = dict(ambient if ambient is not None else os.environ)
    platform = platform_env(wsl)
    declared = set((ambient.get(DECLARED_ENV) or "").replace(",", " ").split())
    dropped = [k for k in ambient if k.startswith(TUNING_PREFIXES) and k not in declared
               and k not in platform]
    for k in dropped:
        del ambient[k]
    ambient.update(platform)
    return ambient, sorted(dropped)


class SubprocessRuntime:
    """Spawns `vllm serve` locally."""

    def __init__(self, base_env: dict[str, str] | None = None,
                 owner: str | None = None) -> None:
        #: Stamped into every engine's environment so an orphan can be recognised after
        #: the manager that started it is gone. See `vllm_untwisted.engine.orphans`.
        self.owner = owner
        #: The environment engines start from. A configuration *adds* to this; nothing
        #: reaches an engine that untwisted did not decide to send.
        self.base_env, self.dropped_env = declared_env(base_env)

    async def spawn(self, config: EngineConfig, port: int) -> SubprocessHandle:
        env = {**self.base_env, **config.env}
        if self.owner:
            env[OWNER_VAR] = self.owner
        # The engine reads its configuration from a file, as a person running it by hand
        # would: vLLM's own loader then does the translation to flags (engine/config.py).
        # One directory per engine, so two engines never share or race on a file.
        workdir = Path(tempfile.mkdtemp(prefix="untwisted-engine-"))
        config_file = workdir / "config.yaml"  # vLLM insists on the extension
        config_file.write_text(config.render())
        try:
            proc = await asyncio.create_subprocess_exec(
                *config.argv(port, config_file),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,  # one ordered stream; interleaving matters
                env=env,
                # Its own session, so the whole tree can be signalled as a unit.
                start_new_session=True,
            )
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
        return SubprocessHandle(proc, workdir)


#: Of a line an engine writes, what is kept: the rest is cut, and said to be.
MAX_LINE = 16 * 1024


async def read_line(stream: asyncio.StreamReader) -> str | None:
    """A line of an engine's output, None at its end. A line past the reader's limit (64
    KiB) is read in pieces and cut to `MAX_LINE`, not raised: vLLM can write one that long,
    and `readline` raising ended the log's pump -- leaving the engine's output unread, its
    pipe to fill, and why it failed unsaid (an OOM loading weights, 2026-12-12)."""
    parts: list[bytes] = []
    kept = cut = 0
    while True:
        done = True
        try:
            chunk = await stream.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:     # the end, mid-line or not
            chunk = exc.partial
            if not chunk and not parts:
                return None
        except asyncio.LimitOverrunError as exc:       # past the limit: a piece of it
            chunk = await stream.read(max(exc.consumed, 1))
            done = False
        room = max(MAX_LINE - kept, 0)
        parts.append(chunk[:room])
        kept += min(len(chunk), room)
        cut += max(len(chunk) - room, 0)
        if done:
            break
    text = b"".join(parts).decode(errors="replace")
    if cut:
        text = f"{text.rstrip(chr(10))} ... [{cut:,} more bytes of this line cut]\n"
    return text
