"""Run the API on a loopback port, for the length of one command.

The obvious shortcut for a CLI that wants to be a client without requiring a server is
to mount the ASGI app in-process. It does not work here, and the reason is worth
recording: httpx's ASGI transport buffers a whole response before returning it, so an
endpoint that never completes -- which is exactly what an event stream is -- hangs
forever. Half the API would work and the interesting half would not.

Rather than keeping two ways to learn what happened (stream when remote, poll when
local), the client starts a real server and speaks to it over a socket. Same transport
as production, streaming included, and no second code path to keep honest. It costs a
few hundred milliseconds and a loopback port.

**Shutting down.** Every server here is a `ManagerServer`, because uvicorn's own order
deadlocks this application. uvicorn waits for open connections to finish and only then
runs the app's shutdown -- which is what stops the engine. But a streaming completion ends
only when its engine does, and an event stream never ends by itself, so with either one
attached a signal produced a server waiting for ever with its engine still running. A
second Ctrl-C then forced an exit that skipped the shutdown entirely, leaving the engine
orphaned. Measured 2026-12-01; the cases are in `tests/test_signals.py`.

So: the first signal stops the engine and ends the event streams *before* uvicorn waits
for connections, which then finish on their own. A further signal never abandons the
engine -- nothing else will stop it, since it runs in its own session so a stray Ctrl-C
cannot -- it escalates to SIGKILL on the engine's group, and the stop completes at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import socket
import threading
from collections.abc import AsyncIterator, Awaitable, Callable

import uvicorn
from fastapi import FastAPI
from starlette.types import ASGIApp


#: The backstop on waiting for connections, once the engine is stopped and the event
#: streams are ended. Nothing known holds a connection past that; this is for what is not.
GRACEFUL_SHUTDOWN = 10


class ManagerServer(uvicorn.Server):
    """uvicorn, with the manager's shutdown run before connections are waited on."""

    def __init__(self, config: uvicorn.Config,
                 on_shutdown: Callable[[], Awaitable[None]],
                 on_hurry: Callable[[], None]) -> None:
        super().__init__(config)
        self._on_shutdown = on_shutdown
        self._on_hurry = on_hurry

    @contextlib.contextmanager
    def capture_signals(self):
        """uvicorn's SIGINT and SIGTERM, and SIGHUP: an ended session or a closed terminal
        sends it, and by default it ends the process with the engine still running."""
        with super().capture_signals():
            if threading.current_thread() is not threading.main_thread():
                yield
                return
            previous = signal.signal(signal.SIGHUP, self.handle_exit)
            try:
                yield
            finally:
                signal.signal(signal.SIGHUP, previous)

    def handle_exit(self, sig, frame) -> None:
        if self.should_exit:
            # A second signal: uvicorn will skip the lifespan shutdown on its own account;
            # the engine is not left to that. Kill it now instead of waiting it out.
            self._on_hurry()
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets=None) -> None:
        await self._on_shutdown()
        await super().shutdown(sockets)


def manager_server(app: ASGIApp, management: FastAPI | None, **config) -> ManagerServer:
    """A server for `app`; when it hosts the management app, its shutdown is the
    manager's. Without one -- the router alone, in tests -- there is nothing to stop."""
    from vllm_untwisted.api.app import begin_shutdown, hurry

    async def nothing() -> None:
        pass

    return ManagerServer(
        uvicorn.Config(app, lifespan="on", timeout_graceful_shutdown=GRACEFUL_SHUTDOWN,
                       **config),
        on_shutdown=(lambda: begin_shutdown(management)) if management else nothing,
        on_hurry=(lambda: hurry(management)) if management else (lambda: None))


@contextlib.asynccontextmanager
async def running_server(app: ASGIApp, host: str = "127.0.0.1") -> AsyncIterator[str]:
    """Serve `app` on an ephemeral port and yield its base URL."""
    # uvicorn captures SIGINT and SIGTERM while it serves, and `run` replaces those with
    # its own for as long as it has an engine to stop (cli.py).
    management = app if getattr(getattr(app, "state", None), "manager", None) else None
    server = manager_server(app, management, host=host, port=0, log_level="warning",
                            access_log=False)
    task = asyncio.create_task(server.serve(), name="untwisted-api")
    try:
        while not server.started:
            if task.done():
                await task  # surface whatever stopped it
                raise RuntimeError("server exited before it started")
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(task, timeout=10.0)


# -- the management API and the router, from one process ----------------------------


def bind(host: str, port: int) -> socket.socket:
    """A listening socket, bound now so its real port is known before serving starts."""
    family, kind, proto, _, addr = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    sock = socket.socket(family, kind, proto)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(addr)
    return sock


def by_listener(management: ASGIApp, routes: dict[int, ASGIApp]) -> ASGIApp:
    """One ASGI app that hands each connection to the app for the port it arrived on.

    Why one server with two sockets rather than two servers: uvicorn captures SIGINT and
    SIGTERM per server for as long as it serves, so two in one process race for the same
    handlers and one of them never hears the shutdown. One server shuts both down, and the
    management app's lifespan -- which is what stops the engine -- runs once.
    """
    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return await management(scope, receive, send)
        return await routes.get(scope["server"][1], management)(scope, receive, send)
    return app


async def serve_listeners(app: ASGIApp, management: FastAPI, sockets: list[socket.socket],
                          log_level: str = "info") -> None:
    await manager_server(app, management, log_level=log_level).serve(sockets=sockets)
