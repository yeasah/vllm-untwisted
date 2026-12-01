"""Chat templates for modes: fetched once in the engine's environment, then pinned.

A mode's template is applied by the router to every request that names the mode
(`docs/design.md`, "Templates are the security boundary"), so its text has to be in hand
before the engine serves. It is fetched by `fetch_template.py` under the engine's
interpreter -- where `huggingface_hub` and vLLM's own files are -- and kept in the store
with the revision it was read at. Kept, not re-read: a template that could change under a
running mode would make the mode mean something different from one request to the next.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence

from vllm_untwisted import fetch_template
from vllm_untwisted.fingerprint import engine_python


class TemplateError(ValueError):
    """A template a mode needs and cannot have, and why."""


async def fetch(entry: dict, launcher: Sequence[str], timeout: float = 120.0) -> dict:
    """Fetch a catalogue template entry's text, as the engine's environment sees it."""
    python = engine_python(launcher)
    if python is None:
        raise TemplateError(f"no interpreter found for {launcher[0] if launcher else '?'}")
    request = {k: entry.get(k) for k in ("type", "repo", "path", "revision")}
    proc = await asyncio.create_subprocess_exec(
        python, "-I", fetch_template.__file__, json.dumps(request),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise TemplateError(f"fetching {request.get('repo') or request.get('path')} "
                            f"took longer than {timeout:g}s") from None
    if proc.returncode != 0:
        lines = err.decode(errors="replace").strip().splitlines()
        raise TemplateError(lines[-1] if lines else f"the fetch exited {proc.returncode}")
    return json.loads(out)
