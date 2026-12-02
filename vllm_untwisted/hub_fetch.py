"""Fetch from the Hugging Face hub, in the engine's environment.

Run as a script under the engine's interpreter, as `probe.py` is, because that is where the
means are: `huggingface_hub`, and vLLM's own source tree. The manager's environment has
neither, and should not grow them to read a few files.

What it fetches is never kept by untwisted as a copy (`docs/design.md`, "What the catalogue
is for"): the hub is the authority and its cache is the cache. Each operation answers with
where the thing is and the revision it was read at, which is what callers pin.

    python -I hub_fetch.py '{"op": "template", "type": "hf_repo", "repo": ..., ...}'
    python -I hub_fetch.py '{"op": "adapter", "repo": ..., "path": ..., "revision": ...}'
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: Hugging Face's default name for a repo's chat template. An entry names a path only when
#: the template is not this -- and then must -- since the default name stays put however
#: the repo grows, where "the only template there" stops being true the day one is added.
DEFAULT_TEMPLATE = "chat_template.jinja"

#: What an adapter is made of, relative to its directory: enough for vLLM to load it, and
#: not the rest of a repo that may hold many (one in the seed keeps a dozen trials beside it).
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                 "tokenizer*", "special_tokens_map.json", "added_tokens.json")


def _commit(local: Path, fallback: str | None) -> str | None:
    """The commit a cached file was read at: .../snapshots/<commit>/..."""
    parts = local.parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else fallback


def template(entry: dict) -> dict:
    if entry.get("type") == "vllm":
        import vllm

        package = Path(vllm.__file__).parent
        for root in (package, package.parent):
            if (root / entry["path"]).is_file():
                return {"text": (root / entry["path"]).read_text(),
                        "revision": f"vllm {vllm.__version__}", "path": entry["path"]}
        raise SystemExit(f"vLLM {vllm.__version__} has no {entry['path']} in this installation")
    if entry.get("type") != "hf_repo":
        raise SystemExit(f"no way to fetch a template of type {entry.get('type')!r}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    repo, path = entry["repo"], entry.get("path") or DEFAULT_TEMPLATE
    try:
        local = Path(hf_hub_download(repo, path, revision=entry.get("revision")))
    except LocalEntryNotFoundError as exc:
        # Not "the repo has no such file": it is not in the cache, and the hub could not
        # be asked. Caught first, since it is a kind of EntryNotFoundError.
        raise SystemExit(f"cannot fetch {path} from {repo}: not in the cache, and the hub "
                         f"is not reachable ({exc})") from None
    except EntryNotFoundError:
        if entry.get("path"):
            raise SystemExit(f"{repo} has no {path}") from None
        raise SystemExit(f"{repo} has no {DEFAULT_TEMPLATE} at its root; its catalogue "
                         f"entry has to name the template's path") from None
    except Exception as exc:  # offline and not cached, no such repo, no such revision
        raise SystemExit(f"cannot fetch {path} from {repo}: {exc}") from exc
    return {"text": local.read_text(), "revision": _commit(local, entry.get("revision")),
            "path": path}


def adapter(entry: dict) -> dict:
    """Download an adapter's own files into the cache, and say where they are."""
    from huggingface_hub import snapshot_download

    sub = entry.get("path")
    prefix = f"{sub}/" if sub else ""
    try:
        snap = Path(snapshot_download(entry["repo"], revision=entry.get("revision"),
                                      allow_patterns=[prefix + f for f in ADAPTER_FILES]))
    except Exception as exc:
        raise SystemExit(f"cannot download {entry['repo']}{'/' + sub if sub else ''}: "
                         f"{exc}") from exc
    local = snap / sub if sub else snap
    if not (local / "adapter_config.json").is_file():
        raise SystemExit(f"{entry['repo']}{'/' + sub if sub else ''} has no adapter_config.json")
    return {"path": str(local), "revision": _commit(snap, entry.get("revision"))}


def branches(request: dict) -> dict:
    """A repo's branches, as the hub lists them now. EXL3 repos publish a branch per bit
    rate, so this is the list of what can be chosen."""
    from huggingface_hub import list_repo_refs

    try:
        refs = list_repo_refs(request["repo"])
    except Exception as exc:
        raise SystemExit(f"cannot list {request['repo']}'s branches: {exc}") from exc
    return {"branches": sorted(b.name for b in refs.branches)}


def main(argv: list[str]) -> None:
    request = json.loads(argv[1])
    op = request.pop("op")
    if op == "template":
        out = template(request)
    elif op == "adapter":
        out = adapter(request)
    elif op == "branches":
        out = branches(request)
    else:
        raise SystemExit(f"no operation {op!r}")
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
