"""Chat templates for modes: read from the hub's cache at a pinned revision.

A mode's template is applied by the router to every request that names the mode
(`docs/design/router.md`, "Templates are the security boundary"), so its text has to be in hand
before the engine serves. The text is the hub's and lives in the hub's cache; untwisted
keeps only the **pin** -- the revision and path it was read at, and a hash -- which is
judgement, not data: "this mode means this template, as of this commit". The text is read
at that revision whenever an engine starts, fetched again if the cache has been pruned, and
held for that engine's life, so it cannot change under a running mode.
"""

from __future__ import annotations

from collections.abc import Sequence

from vllm_untwisted import engine_env, hub_fetch


class TemplateError(ValueError):
    """A template a mode needs and cannot have, and why."""


class HubError(engine_env.EngineEnvError):
    """Something the hub (or its cache) could not provide, and why."""


async def run(request: dict, launcher: Sequence[str], timeout: float = 600.0) -> dict:
    """Run one `hub_fetch` operation in the engine's environment."""
    try:
        return await engine_env.run(hub_fetch.__file__, request, launcher, timeout)
    except engine_env.EngineEnvError as exc:
        raise HubError(str(exc)) from None


async def fetch(entry: dict, launcher: Sequence[str], revision: str | None = None) -> dict:
    """A template's text, path and revision -- at `revision` if pinned."""
    request = {k: entry.get(k) for k in ("type", "repo", "path", "revision")}
    if revision is not None and entry.get("type") == "hf_repo":
        request["revision"] = revision
    try:
        return await run({"op": "template", **request}, launcher, timeout=120.0)
    except HubError as exc:
        raise TemplateError(str(exc)) from None


async def fetch_base(repo: str, launcher: Sequence[str], revision: str | None = None,
                     path: str | None = None, offline: bool = False) -> dict:
    """A base model's own template (`hub_fetch.base_template`) -- at `revision` and `path`
    if pinned, else wherever the repo keeps it now. `offline`, from the cache alone."""
    try:
        return await run({"op": "base_template", "repo": repo, "revision": revision,
                          "path": path, "offline": offline}, launcher, timeout=120.0)
    except HubError as exc:
        raise TemplateError(f"the base model's chat template: {exc}") from None
