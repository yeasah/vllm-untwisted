"""Chat templates for modes: read from the hub's cache at a pinned revision.

A mode's template is applied by the router to every request that names the mode
(`docs/design.md`, "Templates are the security boundary"), so its text has to be in hand
before the engine serves. The text is the hub's and lives in the hub's cache; untwisted
keeps only the **pin** -- the revision and path it was read at, and a hash -- which is
judgement, not data: "this mode means this template, as of this commit". The text is read
at that revision whenever an engine starts, fetched again if the cache has been pruned, and
held for that engine's life, so it cannot change under a running mode.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence

from vllm_untwisted import hub_fetch
from vllm_untwisted.fingerprint import engine_python


class TemplateError(ValueError):
    """A template a mode needs and cannot have, and why."""


class HubError(ValueError):
    """Something the hub (or its cache) could not provide, and why."""


async def run(request: dict, launcher: Sequence[str], timeout: float = 600.0) -> dict:
    """Run one `hub_fetch` operation in the engine's environment."""
    python = engine_python(launcher)
    if python is None:
        raise HubError(f"no interpreter found for {launcher[0] if launcher else '?'}")
    proc = await asyncio.create_subprocess_exec(
        python, "-I", hub_fetch.__file__, json.dumps(request),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise HubError(f"fetching from {request.get('repo') or request.get('path')} took "
                       f"longer than {timeout:g}s") from None
    if proc.returncode != 0:
        lines = err.decode(errors="replace").strip().splitlines()
        raise HubError(lines[-1] if lines else f"the fetch exited {proc.returncode}")
    return json.loads(out)


async def fetch(entry: dict, launcher: Sequence[str], revision: str | None = None) -> dict:
    """A template's text, path and revision -- at `revision` if pinned."""
    request = {k: entry.get(k) for k in ("type", "repo", "path", "revision")}
    if revision is not None and entry.get("type") == "hf_repo":
        request["revision"] = revision
    try:
        return await run({"op": "template", **request}, launcher, timeout=120.0)
    except HubError as exc:
        raise TemplateError(str(exc)) from None
