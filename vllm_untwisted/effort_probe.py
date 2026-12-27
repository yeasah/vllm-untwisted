"""What a configuration's chat rendering does with each reasoning effort, in the engine's
environment.

Run as a script under the engine's interpreter, as `facts_probe.py` is. It starts vLLM's
GPU-less render server (`vllm/entrypoints/launchers/render`) with the configuration an engine
would start with, and asks it to render one conversation per effort -- through the same
request path a chat completion takes, so what comes back is what the engine would be given:
the renderer vLLM picks for the architecture, the plugin's corrections to that choice (an
EXL3 Qwen4 renders with its Jinja template, not Qwen's native encoder), the template the
appliance pins, and vLLM's own mapping of `reasoning_effort` onto `enable_thinking`. Nothing
here reads a template. Rendering costs a tokenizer's load and no weights.

The render server is started as a module rather than as `vllm launch render`: vLLM splices a
`--config` file's arguments in after the first word, which for `launch render` is the wrong
one.

Prints one JSON object: for each template asked about, what each case rendered to -- a hash
of its token ids -- or the error that refused it. `efforts.py` is what interprets them.

    python -I effort_probe.py '{"config": <vLLM config file text>, "env": {...},
                                "templates": {"": null, "<entry id>": <template text>}}'
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

#: The shape of what this prints. A cached result of another shape is read as stale.
SCHEMA = 1

#: vLLM's reasoning efforts, least to most (`vllm.renderers.params.ReasoningEffort`).
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: What is rendered: nothing said about reasoning, each effort, and the template variable
#: most templates switch thinking with -- which reaches some that `none` does not (a Jinja
#: template whose word for it is `off`), and is ignored by others.
CASES = {"": {}, **{level: {"reasoning_effort": level} for level in LEVELS},
         "thinking_off": {"chat_template_kwargs": {"enable_thinking": False}},
         "thinking_on": {"chat_template_kwargs": {"enable_thinking": True}}}

CONVERSATION = [{"role": "user", "content": "Hello."}]

#: The render server's module; a test substitutes its own.
MODULE = "vllm.entrypoints.launchers.render.entry"


def _die_with_parent() -> None:
    """The render server is killed with this script, however this script ends: one killed
    outright -- the manager cancelling it -- runs no cleanup of its own (`PR_SET_PDEATHSIG`)."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)
    except (OSError, AttributeError):
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _call(port: int, path: str, body: dict | None = None, timeout: float = 60.0):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _tail(path: str, lines: int = 1) -> str:
    try:
        with open(path, errors="replace") as f:
            text = [line.strip() for line in f if line.strip()]
    except OSError:
        return ""
    return " | ".join(text[-lines:])


def _render(port: int, model: str, template: str | None, case: dict) -> dict:
    body = {"model": model, "messages": CONVERSATION, **case}
    if template is not None:
        body["chat_template"] = template
    try:
        out = _call(port, "/v1/chat/completions/render", body)
    except urllib.error.HTTPError as exc:
        try:
            message = json.load(exc)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = exc.reason
        return {"rejected": str(message)[:300], "status": exc.code}
    ids = out.get("token_ids")
    if not isinstance(ids, list):
        return {"rejected": "the render server answered without token ids", "status": 0}
    return {"hash": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]}


def probe(request: dict) -> dict:
    timeout = float(request.get("timeout", 300))
    with tempfile.TemporaryDirectory(prefix="effort-probe-") as work:
        config = os.path.join(work, "config.yaml")
        with open(config, "w") as f:
            f.write(request["config"])
        log = os.path.join(work, "render.log")
        port = _free_port()
        # No GPU is touched; hiding them keeps a render server off cards an engine is using.
        env = {**os.environ, **request.get("env", {}), "CUDA_VISIBLE_DEVICES": ""}
        with open(log, "w") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", request.get("module", MODULE), "--config", config,
                 "--host", "127.0.0.1", "--port", str(port), "--trust-request-chat-template"],
                cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                preexec_fn=_die_with_parent)
        try:
            deadline = time.monotonic() + timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"the render server exited ({proc.returncode}): "
                                       f"{_tail(log, 3)}")
                try:
                    models = _call(port, "/v1/models", timeout=5.0)
                    break
                except (OSError, ValueError):
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError(f"the render server was not up within {timeout:g}s")
                time.sleep(0.5)
            model = models["data"][0]["id"]
            renders = {key: {name: _render(port, model, template, case)
                             for name, case in CASES.items()}
                       for key, template in request.get("templates", {"": None}).items()}
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(10)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    return {"schema": SCHEMA, "renders": renders}


def main(argv: list[str]) -> None:
    try:
        out = probe(json.loads(argv[1]))
    except Exception as exc:
        raise SystemExit(f"cannot probe reasoning efforts: {exc}") from exc
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
