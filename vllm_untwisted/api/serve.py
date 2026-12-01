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
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import AsyncIterator

import uvicorn
from fastapi import FastAPI
from starlette.types import ASGIApp


class _QuietServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        """Leave SIGINT to the caller: this server is embedded in a client."""


@contextlib.asynccontextmanager
async def running_server(app: FastAPI, host: str = "127.0.0.1") -> AsyncIterator[str]:
    """Serve `app` on an ephemeral port and yield its base URL."""
    # `lifespan="on"`, because shutdown is where the engine gets stopped. And signal
    # handlers off: uvicorn installs its own in the main thread, which would swallow the
    # interrupt the client needs in order to shut an engine down before exiting.
    config = uvicorn.Config(app, host=host, port=0, log_level="warning",
                            lifespan="on", access_log=False)
    server = _QuietServer(config)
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


async def serve_listeners(app: ASGIApp, sockets: list[socket.socket],
                          log_level: str = "info") -> None:
    server = uvicorn.Server(uvicorn.Config(app, lifespan="on", log_level=log_level))
    await server.serve(sockets=sockets)
