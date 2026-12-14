"""One n-gram table for every revision of an engram checkpoint's repo.

turboderp publishes each bit rate of an engram model (Qwen4, Qwen3.8-Flash-Next, Hy4-flash)
with its own n-gram table beside it -- 20 to 60 GiB, read from disk a step at a time, never
in VRAM -- at its own precision, and endorses mixing them: the plugin takes another branch's
table by `EXL3_NGRAM_REVISION` (`engram.py`). So one table is chosen for the repo, the most
precise of those known -- a low-bit table is the doubtful part (the user, 2026-12-14) -- and
every revision downloads without its own and loads that one: one table fetched, however
many bit rates a fit walks through.
"""

from __future__ import annotations

import re

#: The file a quant keeps its tables in, beside the indexed shards.
NGRAM_FILE = "ngram_embedding.safetensors"
#: The plugin's setting: another revision of the same repo to take the tables from.
ENV = "EXL3_NGRAM_REVISION"
#: Tables within this share of the largest are as precise, for choosing.
PEERS = 0.02


def has_tables(config: dict) -> bool:
    """Whether a checkpoint's model reads n-gram tables, by its config: Hy4-flash's
    `engram_*`, Qwen4's `ple_*` (the plugin's `parts._ngram_width`)."""
    c = {**config, **(config.get("text_config") or {})}
    return any(k.startswith(("engram_", "ple_")) for k in c)


def stated_bits(revision: str) -> int | None:
    """The tables' precision a revision's name states: `_ng8`, `_ng4`."""
    m = re.search(r"(?:^|_)ng(\d+)(?:_|$)", revision)
    return int(m[1]) if m else None


def choose(tables: dict[str, int], here: set[str]) -> str | None:
    """The revision whose tables every revision loads, of `tables` (revision: the tables'
    bytes, 0 where its facts say none -- read from a download without them): the most
    precise, by what its name states (`_ng8`) and then by its bytes; of peers, one whose
    tables are downloaded (`here`); then by name."""
    if not tables:
        return None
    bits = {r: stated_bits(r) or 0 for r in tables}
    top = max(bits.values())
    same = [r for r in tables if bits[r] == top]
    most = max(tables[r] for r in same)
    peers = [r for r in same if not tables[r] or tables[r] >= most * (1 - PEERS)]
    return min(peers, key=lambda r: (r not in here, r))
