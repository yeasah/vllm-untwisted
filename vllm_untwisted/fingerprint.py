"""What a measurement was taken on.

A stored fit result is a measurement of one machine in one state, and this is the part of
that state we can name. It exists because of a specific finding: the same configuration
on the same card resolved `--max-model-len auto` to 172,032 tokens on some starts and
196,608 on others, and the difference was how much compiling happened in the process.
So a run's provenance is not optional decoration -- it is what lets a stored number be
believed later, or noticed as stale.

**This is not `host_survey.py`'s list, and the difference is the point.** That tool
classifies which host fields can change the *tokens a model emits* -- GPU architecture,
count, driver, VRAM, uncorrected ECC -- because it screens boxes for output-based
benchmarks. Fit asks a different question, so it keeps a different list: VRAM and GPU
count matter to both, driver to both, but the software stack matters far more here and
host CPU or PCIe width matter not at all. What transfers from that tool is its actual
innovation, which is keeping the list explicit and checkable rather than remembered.

It comes in two halves collected in two places. The box -- GPUs, driver, untwisted
itself -- is the manager's to read, once. The software an engine runs is not: the engine
has its own environment, so `probe.py` is run under the engine's interpreter on every
start. Every start, because the forks are editable installs in development and change
under a manager that is still running.

Deliberately partial, and honest about it: `compile_state` belongs to the run rather
than the box, and nothing here can see whether torch's own caches were warm.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from vllm_untwisted import probe

#: Packages in the *engine's* environment whose version can change a measurement. The
#: forks first, since those are the ones that move without a release.
ENGINE_PACKAGES = ("vllm", "vllm-exl3-plugin", "vllm-gguf-plugin", "gigakv", "manifold-kv",
                   "vllm-virtualkv-plugin", "exllamav3", "torch")

#: Where the plugin's serve image records the commits it was built from.
IMAGE_MANIFEST = "/usr/local/share/vllm-exl3-serve/manifest.json"


def _gpus() -> dict[str, str]:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return {}
    rows = [r.strip() for r in out.splitlines() if r.strip()]
    if not rows:
        return {}
    names, memories, drivers = zip(*(r.split(", ") for r in rows), strict=False)
    return {
        "gpu_count": str(len(rows)),
        # Sorted and joined so two boxes with the same cards in a different order agree.
        "gpu_models": ",".join(sorted(names)),
        "gpu_memory_total": ",".join(sorted(memories)),
        "driver_version": drivers[0],
    }


def _untwisted() -> dict[str, str]:
    """untwisted's own identity. It does not run the engine, but it writes its arguments."""
    out: dict[str, str] = {}
    try:
        out["untwisted"] = version("vllm-untwisted")
    except PackageNotFoundError:
        pass
    # Run from a checkout in development, where the version says nothing; an installed
    # copy is not in a repository and reports no commit.
    out |= {f"untwisted.{k}": v
            for k, v in probe.source_identity(Path(__file__).parent).items()}
    return out


def box() -> dict[str, str]:
    """The machine and the manager, as flat strings. Collected once per manager."""
    return _gpus() | _untwisted()


def engine_python(launcher: Sequence[str]) -> str | None:
    """The interpreter a launcher will run under, so the probe asks the same environment.

    Either the launcher is an interpreter itself, or it is a console script whose shebang
    names one -- directly, through `env`, or through the `/bin/sh` trampoline pip writes
    when the interpreter's path is too long for a shebang.
    """
    path = shutil.which(launcher[0]) if launcher else None
    if path is None:
        return None
    if Path(path).name.startswith("python"):
        return path
    try:
        with open(path, "rb") as f:
            head = [f.readline().decode(errors="replace") for _ in range(2)]
    except OSError:
        return None
    if not head[0].startswith("#!"):
        return None
    shebang = head[0][2:].split()
    if not shebang:
        return None
    if Path(shebang[0]).name == "env" and len(shebang) > 1:
        return shutil.which(shebang[1])
    if Path(shebang[0]).name == "sh":
        # The trampoline's second line: '''exec' /long/path/python "$0" "$@"
        try:
            words = shlex.split(head[1])
        except ValueError:
            return None
        return words[1] if len(words) > 1 and words[0] == "exec" else None
    return shebang[0]


async def software(launcher: Sequence[str], packages: Sequence[str] = ENGINE_PACKAGES,
                   manifest: str | None = IMAGE_MANIFEST,
                   timeout: float = 30.0) -> dict[str, str]:
    """What the engine a launcher starts will run, asked of its own interpreter.

    Never raises: a start is not refused because its provenance could not be read. A
    failure lands in `probe.error` instead, so the run says it is unattributed rather
    than looking attributed to nothing.
    """
    python = engine_python(launcher)
    if python is None:
        return {"probe.error": f"no interpreter found for {launcher[0] if launcher else '?'}"}
    request = json.dumps({"packages": list(packages), "manifest": manifest})
    try:
        proc = await asyncio.create_subprocess_exec(
            python, "-I", probe.__file__, request,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except OSError as exc:
        return {"probe.error": str(exc)}
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return {"probe.error": f"timed out after {timeout:g}s"}
    if proc.returncode != 0:
        lines = err.decode(errors="replace").strip().splitlines()
        return {"probe.error": lines[-1] if lines else f"exit {proc.returncode}"}
    try:
        return json.loads(out)
    except ValueError:
        return {"probe.error": "unreadable output"}


def digest(fingerprint: dict[str, str]) -> str:
    """A stable short hash, for grouping runs and for asking "same box?" cheaply."""
    payload = json.dumps(fingerprint, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def differences(a: dict[str, str], b: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Every field the two disagree on, missing counted as a disagreement.

    What makes a stored result stale is a question this cannot answer on its own -- it
    reports, and the fit layer decides which fields it cares about.
    """
    return {k: (a.get(k, "-"), b.get(k, "-"))
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
