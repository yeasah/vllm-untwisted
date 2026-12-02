"""LoRA adapters for an intent's engine: where each is, and how large a slot it needs.

An engine serves the LoRAs of every mode its intent exposes, loaded at start -- runtime
loading is refused at the router (`router.ALLOWED`) and is not needed. Two facts have to be
known before the engine starts, because vLLM fixes both at construction:

- **Where it is.** vLLM takes a Hugging Face repo id and downloads the snapshot itself, but
  only for an adapter at the root of its repo. One in a subfolder (the Anthropos adapter
  lives in `l07`) has to be named by local path, so an adapter already in the cache is
  always named that way -- which also spares a start the network.
- **Its rank.** `max_lora_rank` sizes the LoRA buffers and defaults to 16; an adapter of
  larger rank fails the load. The rank is read from the adapter's `adapter_config.json`,
  rounded up to a size vLLM accepts -- never stated in the catalogue, which would be a
  second copy of something the hub holds (`docs/design.md`, "What the catalogue is for").

An adapter not yet in the cache is downloaded -- its own files, not the rest of its repo --
since it has to be local to serve anyway. A download that fails refuses the start with the
reason, before anything is spawned.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

#: The ranks vLLM accepts for `max_lora_rank` (`vllm.config.lora.MaxLoRARanks`).
RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


class AdapterError(ValueError):
    """An adapter the engine cannot be started with, and why."""


@dataclass(frozen=True, slots=True)
class Located:
    #: What vLLM is given: a local directory, or a repo id it will download.
    path: str
    rank: int


def hub_cache() -> Path:
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    if home := os.environ.get("HF_HOME"):
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot(repo: str, revision: str = "main", cache: Path | None = None) -> Path | None:
    """The cached snapshot of a repo at a revision, if it has been downloaded."""
    root = (cache or hub_cache()) / f"models--{repo.replace('/', '--')}"
    ref = root / "refs" / revision
    commit = ref.read_text().strip() if ref.is_file() else revision
    found = root / "snapshots" / commit
    return found if found.is_dir() else None


def cached(entry: dict, cache: Path | None = None) -> Path | None:
    """The adapter's directory in the cache, if its files are there."""
    snap = snapshot(entry["repo"], entry.get("revision") or "main", cache)
    if snap is None:
        return None
    local = snap / entry["path"] if entry.get("path") else snap
    return local if (local / "adapter_config.json").is_file() else None


def cached_rank(entry: dict, cache: Path | None = None) -> int | None:
    """The adapter's rank, if its files are in the cache; None if they are not yet. For
    judging a fit before anything starts -- `locate` is what a start uses."""
    local = cached(entry, cache)
    if local is None:
        return None
    rank = json.loads((local / "adapter_config.json").read_text()).get("r")
    return rank if isinstance(rank, int) else None


async def locate(entry: dict, launcher: Sequence[str]) -> Located:
    """Where a catalogue LoRA entry is -- downloading it if it is not -- and its rank."""
    local = cached(entry)
    if local is None:
        from vllm_untwisted.templates import HubError, run
        try:
            fetched = await run({"op": "adapter", **{k: entry.get(k) for k in
                                                    ("repo", "path", "revision")}}, launcher)
        except HubError as exc:
            raise AdapterError(str(exc)) from None
        local = Path(fetched["path"])
    rank = json.loads((local / "adapter_config.json").read_text()).get("r")
    if not isinstance(rank, int):
        name = entry["repo"] + (f"/{entry['path']}" if entry.get("path") else "")
        raise AdapterError(f"{name}'s adapter_config.json states no rank")
    return Located(str(local), rank)


def slot_rank(ranks: list[int]) -> int:
    """The smallest `max_lora_rank` vLLM accepts that holds every adapter."""
    need = max(ranks)
    for size in RANKS:
        if size >= need:
            return size
    raise AdapterError(f"a rank of {need} is larger than vLLM supports ({RANKS[-1]})")
