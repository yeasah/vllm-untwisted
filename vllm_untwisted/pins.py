"""The commit each branch in use is held to, until someone approves another.

A push to a repo on the hub is, for anyone following its branch, code and weights pulled and
run at once: no signing, no releases, nothing between the publisher's account and every user
of it. That makes trusting a repo also trusting its publisher to keep that account safe for
as long as it is followed. Engines here read only the cache, so nothing is pulled behind
anyone's back by a start; this makes the rest of the appliance the same
(`docs/design/catalogue.md`, "Every update is approved"). Each (repo, branch) is held to a
commit -- the first one downloaded, or the one the cache held when pins began -- and moves only
when an update is approved (`/api/updates`).

The cache's own `refs/<branch>` is kept at the held commit too, so everything that reads a
branch through the cache -- `adapters.snapshot`, vLLM offline, the plugin's n-gram revision --
reads the same commit an engine is started at.
"""

from __future__ import annotations

import re
from pathlib import Path

from vllm_untwisted import adapters

#: What a revision is when it is a commit, not a branch: forty hex digits, as huggingface_hub
#: tells them apart.
COMMIT = re.compile(r"[0-9a-f]{40}")


def is_commit(revision: str | None) -> bool:
    return bool(revision and COMMIT.fullmatch(revision))


def held(store, repo: str, ref: str, cache: Path | None = None) -> str | None:
    """The commit `repo@ref` is held to: its pin; else the commit the cache holds, pinned now
    -- downloaded before pins began, which was choosing it; else None, never downloaded. A
    commit is held to itself."""
    if is_commit(ref):
        return ref
    pin = store.ref_pin(repo, ref)
    if pin is not None:
        return pin
    snap = adapters.snapshot(repo, ref, cache)
    if snap is None:
        return None
    store.pin_ref(repo, ref, snap.name)
    return snap.name


def point(repo: str, ref: str, commit: str, cache: Path | None = None) -> None:
    """Set the cache's `refs/<ref>` to `commit`, as huggingface_hub writes it."""
    if is_commit(ref):
        return
    path = (cache or adapters.hub_cache()) / f"models--{repo.replace('/', '--')}" / "refs" / ref
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    part.write_text(commit)
    part.replace(path)


def hold(store, repo: str, ref: str, commit: str, cache: Path | None = None) -> None:
    """Hold `repo@ref` to `commit` from now on: an update approved, or a first download."""
    if is_commit(ref):
        return
    store.pin_ref(repo, ref, commit)
    point(repo, ref, commit, cache)


def lora(store, doc: dict) -> dict:
    """A LoRA entry at the commit it is held to: one naming a commit already, as one made
    from the hub index does, is its own; one naming a branch, or none, is held as any is."""
    commit = held(store, doc["repo"], doc.get("revision") or "main")
    return {**doc, "revision": commit} if commit else doc


def at_held(store, config):
    """An engine configuration reading the commits it is held to rather than branches: its
    model, its draft, its tokenizer. One not downloaded yet is left by its branch -- a start
    downloads it first (`manager.needs`), and pins what it fetched."""
    options = {}
    model = config.option("model")
    if isinstance(model, str) and model and not Path(model).is_dir():
        ref = str(config.option("revision") or "main")
        if (commit := held(store, model, ref)) and commit != ref:
            options["revision"] = commit
    tokenizer = config.option("tokenizer")
    if isinstance(tokenizer, str) and tokenizer != model and not Path(tokenizer).is_dir():
        ref = str(config.option("tokenizer_revision") or "main")
        if (commit := held(store, tokenizer, ref)) and commit != ref:
            options["tokenizer_revision"] = commit
    spec = config.option("speculative_config")
    draft = spec.get("model") if isinstance(spec, dict) else None
    if isinstance(draft, str) and draft != model and not Path(draft).is_dir():
        ref = str(spec.get("revision") or "main")
        if (commit := held(store, draft, ref)) and commit != ref:
            options["speculative_config"] = {**spec, "revision": commit}
    return config.with_options(**options) if options else config
