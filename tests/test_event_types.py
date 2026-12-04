"""Every event the manager publishes is one the UI listens for: its stream dispatches typed
events by name, so an event left off its list (`frontend/src/api/events.ts`) is dropped in
the browser without a word -- as `intent.changed` was, the day it was added."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_ui_listens_for_every_event_published():
    published = set()
    for path in (ROOT / "vllm_untwisted").rglob("*.py"):
        published |= set(re.findall(r"""publish\(\s*["']([a-z_]+\.[a-z_]+)["']""",
                                    path.read_text()))
    listed = re.search(r"EVENT_TYPES = \[(.*?)\]", (ROOT / "frontend/src/api/events.ts")
                       .read_text(), re.S).group(1)
    known = set(re.findall(r'"([a-z_]+\.[a-z_]+)"', listed))
    assert published and published <= known, sorted(published - known)
