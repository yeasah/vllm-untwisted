"""What software an engine will run, asked of the engine's own interpreter.

Run as a script under the engine's python, never imported into it. The manager and the
engine live in separate environments (`docs/design/platform.md`, "Two venvs, one container"), so
what the manager can import says nothing about what the engine will run -- in the image
the manager would not see vLLM at all. Standard library only, because it runs where
untwisted is not installed, and run with `-I`, so neither the working directory nor this
file's own directory can shadow what it imports.

A package version is not an identity under an editable install, which is how all three
forks are installed in development: the version is frozen at install time and stays put
while the checkout under it moves, and the plugin's is a constant. So an editable
package also reports the commit its source is at and a hash of its uncommitted changes.
In the image nothing is editable, and the image's build manifest supplies the commits.

Prints one JSON object of flat strings, the shape a fingerprint is stored in.

    python -I probe.py '{"packages": [...], "manifest": "/path/or/null"}'
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlparse


def _git(path: Path, *args: str) -> bytes | None:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                              check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def source_identity(path: Path) -> dict[str, str]:
    """The commit a source tree is at, and a short hash of its uncommitted changes.

    The hash rather than a dirty flag, because two different sets of local edits are two
    different engines, and those are exactly the runs most likely to disagree. Tracked
    files only: a new file nothing has added yet is not seen.
    """
    head = _git(path, "rev-parse", "HEAD")
    if head is None:
        return {}
    out = {"commit": head.decode().strip()}
    diff = _git(path, "diff", "HEAD")
    if diff:
        out["dirty"] = hashlib.sha256(diff).hexdigest()[:12]
    return out


def _editable_source(dist: metadata.Distribution) -> Path | None:
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except ValueError:
        return None
    if not info.get("dir_info", {}).get("editable"):
        return None
    url = urlparse(info.get("url", ""))
    return Path(unquote(url.path)) if url.scheme == "file" else None


def packages(names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        out[f"pkg.{name}"] = dist.version
        source = _editable_source(dist)
        if source is not None:
            out |= {f"pkg.{name}.{k}": v for k, v in source_identity(source).items()}
    return out


def image(manifest: Path) -> dict[str, str]:
    """The commits an image was built from, read from its build manifest.

    The plugin's serve image writes it (`docker/serve/manifest.py` there), because its
    build clones branch heads and nothing else records which commits it got.
    """
    try:
        doc = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return {}
    out = {"image.built": doc.get("built"),
           "image.plugin": (doc.get("plugin") or {}).get("commit")}
    for path, sub in (doc.get("submodules") or {}).items():
        out[f"image.{path}"] = sub.get("commit")
    for name, repo in (doc.get("extra") or {}).items():
        out[f"image.{name}"] = repo.get("commit")
    return {k: v for k, v in out.items() if isinstance(v, str)}


#: What the plugin can do that its version does not say -- it is a constant -- found in its
#: source without importing it (which would import torch): a name, a file, and what having
#: it means. Removed once every supported image has it.
CAPABILITIES = {
    # 2026-12-03, plugin 8ae811c: LoRA on EXL3 MoE models, routed experts excepted.
    "capability.lora_exl3_moe": ("vllm_exl3_plugin", "stock_compat.py", "def _lora_moe_on_exl3"),
    # 2026-12-09, the fork's v0.35 (6089ff6): gpu_memory_utilization below 1.0 is a hard cap
    # on what the process holds -- its CUDA context included, startup capped too.
    "capability.hard_budget": ("vllm", "platforms/interface.py", "def process_device_memory"),
    # vLLM 0.35: LoRA on the input embedding and the head, off by default -- an adapter's
    # weights for them skipped with a warning -- and on with this (docs/features/lora.md).
    "capability.lora_embedding": ("vllm", "engine/arg_utils.py",
                                  "enable_lora_embedding_modules: bool"),
    # 2026-12-20, plugin f4553ba: offload selectors that name a part -- `part:experts`,
    # `part:vision` -- by its `parts.part_of`, not by any architecture's module names.
    "capability.part_selectors": ("vllm_exl3_plugin", "cpu_offload.py",
                                  'pattern.startswith("part:")'),
    # 2026-12-29, the fork: `boundary:0` with no layer native rebalances Q/K norm gains at
    # load (`turboquant.qk_balance`) -- what lets a turboquant cache go unprotected. Without
    # it `boundary:0` only drops protection, which costs ~9 points (docs/kv-formats.md).
    "capability.qk_balance": ("vllm", "model_executor/layers/quantization/turboquant/qk_balance.py",
                              "def balance_qk_norms"),
}

#: Offload selectors that name a part (`render.OFFLOAD_PARAMS`).
PART_SELECTORS = "capability.part_selectors"

#: The capability that lets an adapter of the embedding or the head be served.
LORA_EMBEDDING = "capability.lora_embedding"

#: Q/K rebalancing behind `boundary:0` (`render`, `facts.qk_balanceable`).
QK_BALANCE = "capability.qk_balance"

#: The capability that makes a share's budget all an engine holds (`Manager.hard_budget`).
HARD_BUDGET = "capability.hard_budget"


def capabilities() -> dict[str, str]:
    import importlib.util
    out = {}
    for key, (package, name, marker) in CAPABILITIES.items():
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None
        roots = list(spec.submodule_search_locations or []) if spec else []
        text = next(((Path(r) / name).read_text(errors="replace") for r in roots
                     if (Path(r) / name).is_file()), None)
        if text is not None:
            out[key] = "yes" if marker in text else "no"
    return out


def main(argv: list[str]) -> None:
    request = json.loads(argv[1])
    out = {"python": platform.python_version()} | packages(request["packages"]) | capabilities()
    if request.get("manifest"):
        out |= image(Path(request["manifest"]))
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
