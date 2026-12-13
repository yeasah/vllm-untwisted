"""Running a script in the engine's environment.

Several things only the engine's environment can answer -- what software it runs
(`probe.py`), what the hub holds (`hub_fetch.py`), what a checkpoint is (`facts_probe.py`) --
because `huggingface_hub`, vLLM and the plugin's tools are installed there and not in the
manager's, which should not grow them. Each is a script run under the engine's interpreter,
found from the launcher, with `-I` so nothing from the working directory can shadow it; it
takes one JSON argument and prints one JSON object, or fails with one line saying why.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence

from vllm_untwisted.fingerprint import engine_python


class EngineEnvError(ValueError):
    """What the engine's environment could not provide, and why."""


#: Set in the environment of what runs here besides the manager's own: a Hugging Face token
#: given in Settings (`HF_TOKEN`), over one the manager was started with.
EXTRA_ENV: dict[str, str] = {}


async def run(script: str, request: dict, launcher: Sequence[str],
              timeout: float = 600.0) -> dict:
    python = engine_python(launcher)
    if python is None:
        raise EngineEnvError(f"no interpreter found for {launcher[0] if launcher else '?'}")
    proc = await asyncio.create_subprocess_exec(
        python, "-I", script, json.dumps(request),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, **EXTRA_ENV} if EXTRA_ENV else None)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise EngineEnvError(f"no answer within {timeout:g}s") from None
    except asyncio.CancelledError:
        # A download someone gave up on, or a manager going: nothing outlives the asking.
        proc.kill()
        await asyncio.shield(proc.wait())
        raise
    if proc.returncode != 0:
        lines = err.decode(errors="replace").strip().splitlines()
        raise EngineEnvError(lines[-1] if lines else f"exited {proc.returncode}")
    return json.loads(out)
