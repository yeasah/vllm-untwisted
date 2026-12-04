"""One event stream, multiplexed, with typed events.

Not a stream per subject: browsers cap concurrent connections per origin on HTTP/1.1,
and a page watching engine state, logs and progress would spend that budget on plumbing
before it displayed anything.

The stream is also what keeps the request rate down. Clients never poll for state --
they act over HTTP and learn what happened here -- so polling turning up anywhere is the
signal that something belongs on this stream instead.

Subscribers are bounded. A client that stops reading is a client whose queue grows
without limit, so a full queue drops the oldest event and records that it did: a viewer
missing a log line is a nuisance, and a manager growing until it is killed is an outage.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

#: Deep enough to absorb a burst of engine startup logging, shallow enough that a dead
#: reader costs bounded memory.
QUEUE_DEPTH = 512


@dataclass
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)


#: Put on every queue at close: the stream reading it ends.
CLOSED = Event("closed")


class EventBus:
    def __init__(self) -> None:
        self._queues: set[asyncio.Queue[Event]] = set()
        self.dropped = 0
        self.closed = False
        #: Called with every event as it is published, synchronously: what keeps a record
        #: of some of them for a client that arrives part way (the fit's, `GET /api/fit`).
        self.taps: list = []

    def close(self) -> None:
        """End every stream, now and for any subscriber that arrives later.

        A subscriber's stream never ends by itself, and a server shutting down waits for
        its connections to finish -- so without this, one client following events holds
        the whole manager open, engine and all (`api/serve.py`).
        """
        self.closed = True
        for queue in self._queues:
            with contextlib.suppress(asyncio.QueueEmpty):
                while queue.full():
                    queue.get_nowait()  # room for the sentinel, whatever it displaces
            queue.put_nowait(CLOSED)

    def publish(self, type: str, **data: Any) -> None:
        """Synchronous on purpose: it is called from the supervisor's log pump, which is
        not the place to await a slow consumer."""
        event = Event(type, data)
        for tap in self.taps:
            with contextlib.suppress(Exception):
                tap(event)
        for queue in self._queues:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()  # drop the oldest, keep the newest
                self.dropped += 1
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(event)

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[Event]]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=QUEUE_DEPTH)
        if self.closed:
            queue.put_nowait(CLOSED)
        self._queues.add(queue)
        try:
            yield queue
        finally:
            self._queues.discard(queue)

    @property
    def subscribers(self) -> int:
        return len(self._queues)
