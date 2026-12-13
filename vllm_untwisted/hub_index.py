"""LoRAs from the hub index: what exists for a base model, and one made real when chosen.

Curating LoRAs by hand stopped being possible, so a scanner (`hub/scan_hub.py`) lists every
adapter published for each catalogue base model and publishes an index of them, apart from
the application, as eval sets are (`docs/design/catalogue.md`, "LoRAs come from an index of
the hub"). Here it is read -- from a local tree when one is set, else from the bucket, at
most every `TTL` seconds and the last copy kept -- and a LoRA chosen from it becomes
catalogue entries: the LoRA pinned to the commit the repo's own record names, its template
if it brings one that is not the base model's, and a mode binding them, origin `hub`. A mode
reference `hub:<org>/<repo>` is what asks for that, so a draft intent can carry one before
anything is stored.

The index summarises a repo by one adapter, its best; the repo's own record, read when the
LoRA is chosen, is what is pinned, so the two cannot disagree about which.
"""

from __future__ import annotations

import gzip
import json
import posixpath
import re
import time
from collections.abc import Sequence
from pathlib import Path

#: What a mode reference that names a repo in the index starts with.
PREFIX = "hub:"

#: How long an index read from the bucket is used before asking whether it has changed --
#: a question, not a download, when it has not.
TTL = 3600.0

#: Words that only say what a mode under a base model already is.
NOISE = re.compile(r"(?:^|[-_.])(?:lora|adapters?|peft|qlora)(?=$|[-_.])", re.I)


class HubIndexError(ValueError):
    """The index, or a repo's record in it, could not be had, and why."""


def repo_of(ref: str) -> str | None:
    """The repo a `hub:` mode reference names, or None for any other reference."""
    if not ref.startswith(PREFIX):
        return None
    repo = ref[len(PREFIX):]
    if repo.count("/") != 1 or not all(repo.split("/")):
        raise HubIndexError(f"{ref!r} names no repo: hub:<org>/<repo>")
    return repo


def record_path(base: str, repo: str) -> str:
    """Where a repo's own record is, under the index's root."""
    return f"{base}/{repo.replace('/', '--')}.json"


def mode_name(base: str, repo: str) -> str:
    """A browsed LoRA's mode name: its repo's, without the org, without the base model's
    name, and without words like `LoRA` that only say what it is -- usable after a colon in
    a model name as it stands."""
    name = repo.split("/", 1)[1]
    # The base's name, and without the instruct suffix, which repos often drop.
    stem = base.split("/", 1)[1]
    stems = "|".join(re.escape(s) for s in {stem, re.sub(r"[-_.](?:it|instruct)$", "", stem,
                                                          flags=re.I)})
    short = re.sub(rf"(?:^|[-_.])(?:{stems})(?=$|[-_.])", "", name, flags=re.I)
    short = NOISE.sub("", short)
    short = re.sub(r"[^A-Za-z0-9._-]+", "-", short).strip("-_.")
    return (short or re.sub(r"[^A-Za-z0-9._-]+", "-", name))[:64]


class HubIndex:
    """The index, as last read, and where it comes from: `loras_dir` if set, a tree laid
    out as the bucket is, else the bucket `loras_bucket`; neither, for none."""

    def __init__(self) -> None:
        self._index: dict | None = None
        self._read_at = 0.0
        self._source: tuple[str, str] | None = None
        #: Why the copy in hand may be out of date: the hub could not be asked.
        self.stale: str | None = None

    async def models(self, settings: dict, launcher: Sequence[str]) -> dict:
        """Every base model's repos with an adapter, as the index has them."""
        source = (str(settings.get("loras_dir") or ""), str(settings.get("loras_bucket") or ""))
        if (self._index is not None and source == self._source
                and (source[0] or time.monotonic() - self._read_at < TTL)):
            return self._index
        local, self.stale = await self._file(source, "lora_index.json.gz", launcher)
        try:
            with gzip.open(local, "rt") as f:
                self._index = json.load(f)
        except (OSError, ValueError) as exc:
            raise HubIndexError(f"the LoRA index at {local} cannot be read: {exc}") from None
        self._read_at, self._source = time.monotonic(), source
        return self._index

    async def record(self, settings: dict, launcher: Sequence[str], base: str,
                     repo: str) -> dict:
        """A repo's own record: every adapter the scanner found in it, best first, and the
        commit it found them at."""
        source = (str(settings.get("loras_dir") or ""), str(settings.get("loras_bucket") or ""))
        local, _ = await self._file(source, record_path(base, repo), launcher)
        try:
            return json.loads(Path(local).read_text())
        except (OSError, ValueError) as exc:
            raise HubIndexError(f"{repo}'s record at {local} cannot be read: {exc}") from None

    async def _file(self, source: tuple[str, str], path: str,
                    launcher: Sequence[str]) -> tuple[Path, str | None]:
        directory, bucket = source
        if directory:
            local = Path(directory) / path
            if not local.is_file():
                raise HubIndexError(f"no {path} in {directory}")
            return local, None
        if not bucket:
            raise HubIndexError("no LoRA index is configured")
        from vllm_untwisted.templates import HubError, run
        try:
            got = await run({"op": "bucket_file", "bucket": bucket, "path": path}, launcher,
                            timeout=120.0)
        except HubError as exc:
            raise HubIndexError(str(exc)) from None
        return Path(got["path"]), got.get("stale")


def entries(store, base_id: str, base: str, repo: str, record: dict,
            embedding_ok: bool = False) -> tuple[str, dict, dict | None]:
    """What choosing `repo` makes: a mode name free in the base model's catalogue, the LoRA
    and the template, from the repo's own record."""
    adapters = record.get("adapters") or []
    if not adapters:
        raise HubIndexError(f"{repo} holds no adapter the scanner could read")
    best = adapters[0]
    if best.get("whole"):
        raise HubIndexError(f"{repo}'s adapter carries modules whole (modules_to_save), "
                            f"which vLLM serves no LoRA of")
    if best.get("embed") and not embedding_ok:
        raise HubIndexError(f"{repo}'s adapter adapts the embeddings or the head, which "
                            f"cannot be served as a LoRA here: vLLM 0.35 can")
    revision = record.get("sha")
    lora = {"type": "hf_repo", "repo": repo, "revision": revision, "standalone": False}
    directory = posixpath.dirname(best["path"])
    if directory:
        lora["path"] = directory
    template = None
    if best.get("chat_template") and not best.get("chat_template_base"):
        template = {"type": "hf_repo", "repo": repo, "path": best["chat_template"],
                    "revision": revision, "standalone": False}
    name = mode_name(base, repo)
    org = re.sub(r"[^A-Za-z0-9._-]+", "-", repo.split("/", 1)[0])
    candidates = [name, f"{org}-{name}"[:64]] + [f"{org}-{name}"[:60] + f"-{n}"
                                                for n in range(2, 100)]
    for candidate in candidates:
        if all(store.find_entry(kind, candidate, base_id) is None
               for kind in ("lora", "chat_template", "mode")):
            return candidate, lora, template
    raise HubIndexError(f"no free name for {repo} under {base}")


async def choose(store, index: HubIndex, settings: dict, launcher: Sequence[str], base,
                 repo: str, embedding_ok: bool = False) -> str:
    """The mode for a LoRA chosen from the index: the one made when it was chosen before,
    else made now. Returns its id."""
    found = store.hub_mode(base.id, repo)
    if found is not None:
        return found.id
    record = await index.record(settings, launcher, base.name, repo)
    name, lora, template = entries(store, base.id, base.name, repo, record, embedding_ok)
    return store.add_hub(base.id, name, lora, template)
