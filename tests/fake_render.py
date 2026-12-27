"""A stand-in for vLLM's render server (`vllm/entrypoints/launchers/render`), for
`effort_probe.py`: run as a module, takes the same flags, answers `/v1/models` and
`/v1/chat/completions/render`.

It renders the way an EXL3 Qwen4 does with its Jinja template: `low`, `high` and `xhigh`,
`high` the default, `enable_thinking=false` the only way off, and the rest refused with a
400 -- except under a request template, which takes every effort. `FAKE_RENDER_EXIT` makes
it exit before serving, as a configuration vLLM cannot load does; `FAKE_RENDER_PIDFILE`
names a file to write its pid to, and it then takes a long while to start serving.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ACCEPTED = {"low": [1], "high": [2], "xhigh": [3]}
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def render(body: dict) -> tuple[int, dict]:
    effort = body.get("reasoning_effort")
    kwargs = body.get("chat_template_kwargs") or {}
    if body.get("chat_template"):
        return 200, {"token_ids": [9, LEVELS.index(effort) if effort else -1]}
    if kwargs.get("enable_thinking") is False:
        return 200, {"token_ids": [0]}
    if effort is None:
        return 200, {"token_ids": ACCEPTED["high"]}
    if effort not in ACCEPTED:
        return 400, {"error": {"message": f"Unexpected reasoning effort {effort}.",
                               "type": "BadRequestError", "code": 400}}
    return 200, {"token_ids": ACCEPTED[effort]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, doc: dict) -> None:
        data = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send(200, {"data": [{"id": self.server.model}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == self.server.model
        self._send(*render(body))

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--trust-request-chat-template", action="store_true")
    args = parser.parse_args()
    if os.environ.get("FAKE_RENDER_EXIT"):
        print("ValueError: no such model", file=sys.stderr)
        sys.exit(1)
    if pidfile := os.environ.get("FAKE_RENDER_PIDFILE"):
        with open(pidfile, "w") as f:
            f.write(str(os.getpid()))
        time.sleep(60)
    model = "m"
    with open(args.config) as f:
        for line in f:
            if line.startswith("served_model_name:"):
                model = line.split(":", 1)[1].strip()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.model = model
    server.serve_forever()


if __name__ == "__main__":
    main()
