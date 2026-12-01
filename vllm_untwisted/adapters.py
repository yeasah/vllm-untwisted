"""LoRA adapters for an intent's engine: where each is, and how large a slot it needs.

An engine serves the LoRAs of every mode its intent exposes, loaded at start -- runtime
loading is refused at the router (`router.ALLOWED`) and is not needed. Two facts have to be
known before the engine starts, because vLLM fixes both at construction:

- **Where it is.** vLLM takes a Hugging Face repo id and downloads the snapshot itself, but
  only for an adapter at the root of its repo. One in a subfolder (the Anthropos adapter
  lives in `l07`) has to be named by local path, so an adapter already in the cache is
  always named that way -- which also spares a start the network.
- **Its rank.** `max_lora_rank` sizes the LoRA buffers and defaults to 16; an adapter of
  larger rank fails the load. So the rank is the catalogue entry's if it states one, or
  read from the cached `adapter_config.json`, rounded up to a size vLLM accepts. Unknown
  is a refusal with the reason, not a guess -- guessing high wastes VRAM on every engine,
  guessing low fails the start after it has paid for loading the model.
"""

from __future__ import annotations

import json
import os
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


def locate(entry: dict, cache: Path | None = None) -> Located:
    """Where a catalogue LoRA entry is, and its rank."""
    repo, sub = entry["repo"], entry.get("path")
    snap = snapshot(repo, entry.get("revision", "main"), cache)
    local = None if snap is None else (snap / sub if sub else snap)
    if local is not None and not local.is_dir():
        raise AdapterError(f"{repo} has no {sub!r} in its cached snapshot")
    rank = entry.get("rank")
    if rank is None and local is not None:
        config = local / "adapter_config.json"
        if config.is_file():
            rank = json.loads(config.read_text()).get("r")
    if rank is None:
        raise AdapterError(f"the rank of {repo}{'/' + sub if sub else ''} is unknown: it is "
                           f"not cached and its catalogue entry does not say. Download it, "
                           f"or give the entry a rank.")
    if local is None and sub:
        raise AdapterError(f"{repo}/{sub} is in a subfolder, which vLLM can only load from "
                           f"a local copy, and it is not cached. Download it first.")
    return Located(str(local) if local is not None else repo, int(rank))


def slot_rank(ranks: list[int]) -> int:
    """The smallest `max_lora_rank` vLLM accepts that holds every adapter."""
    need = max(ranks)
    for size in RANKS:
        if size >= need:
            return size
    raise AdapterError(f"a rank of {need} is larger than vLLM supports ({RANKS[-1]})")
