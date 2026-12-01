"""Fetch a chat template's text, in the engine's environment.

Run as a script under the engine's interpreter, as `probe.py` is, because that is where the
means are: `huggingface_hub` for a template in a repo, and vLLM's own source tree for one
of its examples. The manager's environment has neither, and should not grow them to read
one file.

Prints one JSON object: the template's `text`, and the `revision` it was read at -- a repo
commit, or the vLLM version -- which is what pins it, so a template cannot change under a
mode that is running.

    python -I fetch_template.py '{"type": "hf_repo", "repo": ..., "path": ...}'
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def from_repo(repo: str, path: str | None, revision: str | None) -> dict:
    from huggingface_hub import hf_hub_download, list_repo_files

    if path is None:
        # Hugging Face's convention: a `chat_template.jinja` at the root is the template.
        # Template repos keep their history beside it (both in the seed archive dozens of
        # versions), so failing that, take one only if it is the only one, and otherwise
        # say which there are.
        try:
            files = list_repo_files(repo, revision=revision)
        except Exception as exc:  # offline, or no such repo
            raise SystemExit(f"cannot list {repo} to find its template: {exc}") from exc
        found = [f for f in files if f.endswith(".jinja")]
        if "chat_template.jinja" in found:
            path = "chat_template.jinja"
        elif len(found) == 1:
            path = found[0]
        else:
            listed = ", ".join(found[:6]) + (", ..." if len(found) > 6 else "")
            raise SystemExit(f"{repo} has {len(found)} templates and none at the root "
                             f"({listed or 'none'}); the catalogue entry has to name one")
    local = Path(hf_hub_download(repo, path, revision=revision))
    # .../snapshots/<commit>/<path>: the commit is what was actually read.
    parts = local.parts
    commit = parts[parts.index("snapshots") + 1] if "snapshots" in parts else revision
    return {"text": local.read_text(), "revision": commit, "path": path}


def from_vllm(path: str) -> dict:
    import vllm

    package = Path(vllm.__file__).parent
    for root in (package, package.parent):
        if (root / path).is_file():
            return {"text": (root / path).read_text(), "revision": f"vllm {vllm.__version__}",
                    "path": path}
    raise SystemExit(f"vLLM {vllm.__version__} has no {path} in this installation")


def main(argv: list[str]) -> None:
    entry = json.loads(argv[1])
    if entry.get("type") == "vllm":
        out = from_vllm(entry["path"])
    elif entry.get("type") == "hf_repo":
        out = from_repo(entry["repo"], entry.get("path"), entry.get("revision"))
    else:
        raise SystemExit(f"no way to fetch a template of type {entry.get('type')!r}")
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
