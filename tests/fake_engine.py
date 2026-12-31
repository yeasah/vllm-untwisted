#!/usr/bin/env python3
"""A stand-in for `vllm serve`, so the whole lifecycle is testable without a GPU.

It exists to exercise the paths that matter and are otherwise only reachable by
breaking a real engine: exiting before health, hanging past the deadline, dying while
serving, and leaving a child process behind.

It also serves just enough of the OpenAI surface to test the router: a chat completion
that streams or answers after a delay, as the request body asks, and `/v1/models`. Each
completion appends `completed` or `aborted` to `--events-file`, which is how a test sees
whether a client hanging up actually reached the engine -- the thing vLLM relies on to
stop generating for nobody.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Real lines, lifted from tests/data/vllm-start-qwen3.8-27b.log so the fake exercises
# the patterns the way an engine actually writes them -- including the (EngineCore pid=)
# prefix, which anything anchored to line start would miss.
BANNER = [
    "(EngineCore pid=1) INFO [gpu_model_runner.py:5515] Model loading took 10.24 GiB "
    "memory and 2.623740 seconds",
    "(EngineCore pid=1) INFO [interface.py:986] Setting attention block size to 3072 "
    "tokens to ensure that attention page size is >= mamba page size.",
    "(EngineCore pid=1) INFO [gpu_worker.py:578] Available KV cache memory: 3.01 GiB",
    "(EngineCore pid=1) INFO [gpu_worker.py:804] Free memory on device (15.28/15.51 GiB) "
    "on startup. Desired GPU memory utilization is (0.92, 14.27 GiB). Actual usage is "
    "10.47 GiB for consumed memory (weights + non-torch), 0.79 GiB for peak activation, "
    "and 0.04 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with "
    "`--kv-cache-memory=3031561913` (2.82 GiB) to fit into requested memory, or "
    "`--kv-cache-memory=4121221120` (3.84 GiB) to fully utilize gpu memory. Current kv "
    "cache memory in use is 3.01 GiB.",
]


EVENTS_FILE: str | None = None
SERVED: str | None = None
#: What `max_model_len: auto` resolves to here, standing in for vLLM's KV-sized answer.
AUTO_LEN = 172032
MAX_LEN = 4096
#: Draft positions of a speculative start, for its /metrics: none without one.
SPEC_TOKENS = 0
#: Replies made: a drafter's counters grow with them.
REPLIES = 0
#: Replies streaming now.
ACTIVE = 0
#: Tokens of KV per token of `auto`'s, by cache dtype: what a smaller cache buys.
KV_SCALE = {"auto": 1.0, "fp8": 2.0, "nvfp4": 3.6, "turboquant_4bit_nc": 3.6,
            "int8_per_token_head": 1.94}


#: With an expert cache: how fast it decodes, and the hit rate it reports (`expert_cache`).
DECODE: dict | None = None
#: KV planned per dtype, as a share of `auto`'s: what a smaller one frees for experts.
KV_SHARE = {"auto": 1.0, "fp8": 0.5, "nvfp4": 0.4, "turboquant_4bit_nc": 0.3}


def expert_cache(allowed: float, tokens: int, dtype: str = "auto",
                 context: int | None = None, drafter: bool = False) -> int:
    """The plugin's expert cache, when FAKE_EXPERTS_GIB says there are experts: VRAM slots
    hold FAKE_EXPERTS_VRAM_GIB of them whatever is allowed; host rows hold what the
    allowance lets them, less a spare GiB; the rest is on disk. FAKE_NO_SPILL=N stands for
    a model the disk tier cannot run: allowed less than N GiB, what the host does not take
    is held resident in VRAM at load, which costs the KV cache. Prints the plugin's lines,
    and returns the KV cache left."""
    total = float(os.environ.get("FAKE_EXPERTS_GIB", 0))
    if not total or not allowed:
        return tokens
    # FAKE_KV_GIB: the KV cache `auto` plans at its reserve for FAKE_KV_CONTEXT tokens
    # (200K); planned for more or fewer as the plugin plans it, in proportion. A smaller
    # dtype plans less, and the slots take the difference -- the trade a fit weighs.
    kv_auto = float(os.environ.get("FAKE_KV_GIB", 0))
    per = (context or 200_000) / float(os.environ.get("FAKE_KV_CONTEXT", 200_000))
    kv = kv_auto * KV_SHARE.get(dtype, 1.0) * per
    vram = min(float(os.environ.get("FAKE_EXPERTS_VRAM_GIB", 0)) + kv_auto - kv, total)
    # FAKE_DRAFT_GIB: what a drafter's weights take from the slots.
    vram -= float(os.environ.get("FAKE_DRAFT_GIB", 0)) if drafter else 0
    per_layer = 256
    # EXL3_EXPERT_SLOTS, a count: the slots fixed, whatever room there is.
    if (fixed := os.environ.get("EXL3_EXPERT_SLOTS", "")).isdigit() and int(fixed):
        vram = min(total * int(fixed) / per_layer, total)
    spare = 1.0
    pinned = min(allowed, total)
    outside = total - vram
    if allowed < float(os.environ.get("FAKE_NO_SPILL", 0)):
        tokens = 1000
    held = min(max(pinned - spare, 0.0), outside)
    disk = outside - held
    idle = max(pinned - held - spare, 0.0)
    pct = lambda x: round(100 * x / total)  # noqa: E731
    hosted = round(per_layer * pinned / total)
    if pinned < total:   # as the plugin: said only when the allowance limits hosting
        print(f"(EngineCore pid=1) WARNING [cpu_offload.py:859] cpu-offload: hosting {hosted} "
              f"of {per_layer} experts per layer, {pinned:.2f} of {total:.2f} GiB; "
              f"{total - pinned:.2f} GiB spill to disk, less what the expert cache's slots "
              f"take: --cpu-offload-gb allows {allowed:.2f} GiB a rank", flush=True)
    print(f"(EngineCore pid=1) INFO [expert_cache.py:1402] expert cache: slots are placed "
          f"after the KV cache is sized; KV is planned at its reserve, {kv:.2f} GiB (1 x "
          f"--max-model-len), and {vram:.2f} GiB stay free for slots", flush=True)
    print(f"(EngineCore pid=1) INFO [expert_cache.py:1471] expert cache: "
          f"{round(per_layer * vram / total)} slots per layer over 40 layers placed after the "
          f"KV cache ({vram * 1024:.0f} MiB), {pct(vram)}% of experts in VRAM; done, 0.50 "
          f"GiB free after.", flush=True)
    print(f"(EngineCore pid=1) INFO [cpu_offload.py:1662] cpu-offload: {pinned:.2f} GiB of "
          f"EXL3 weights in 100 tensors across 40 layers offloaded to host memory", flush=True)
    print(f"(EngineCore pid=1) INFO [expert_cache.py:785] expert placement: VRAM {vram:.2f} "
          f"GiB ({pct(vram)}%), host RAM {held:.2f} GiB ({pct(held)}%) in {pinned:.2f} GiB "
          f"pinned ({spare:.2f} GiB of spare rows to swap through, {idle:.2f} GiB idle), "
          f"disk {disk:.2f} GiB ({pct(disk)}%)", flush=True)
    # Decode as the cost model has it, so a fit's estimate has something true to find:
    # FAKE_T0_MS resident, plus the misses over FAKE_LINK_GBPS (8 of 256 experts a token).
    if os.environ.get("FAKE_T0_MS"):
        global DECODE
        from vllm_untwisted import decode_cost as D
        shape = D.Shape(40, 8, total * D.GiB / (40 * per_layer))
        placement = D.Placement(vram, held, disk)
        link = D.Link(float(os.environ.get("FAKE_LINK_GBPS", 20)), 2.0)
        # FAKE_DTYPE_MS=dtype=ms: a KV dtype whose kernels are that much slower a token.
        slower = dict(kv.split("=") for kv in os.environ.get("FAKE_DTYPE_MS", "").split(",")
                      if "=" in kv)
        # And the cache's format, as it costs on the real thing (`facts.kv_decode_time`).
        from vllm_untwisted.facts import kv_decode_time
        kv_time = 1.0 if os.environ.get("FAKE_KV_TIME_NEUTRAL") else kv_decode_time(dtype)
        DECODE = {"token_ms": float(os.environ["FAKE_T0_MS"]) * kv_time
                  + float(slower.get(dtype, 0)) + D.miss_ms(shape, placement, link),
                  "hit_pct": 100 * D.hit_rate(placement.share)}
    return tokens


def record(event: str) -> None:
    if EVENTS_FILE:
        with open(EVENTS_FILE, "a") as fh:
            fh.write(event + "\n")


class Engine(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path != "/health":
            record(f"request {self.path}")
        if self.path == "/metrics":
            # A drafter's counters, as vLLM's: accepted and verified tokens by position,
            # 100 drafts, each position kept less often than the one before.
            lines = []
            # 100 more with each reply, so a sweep reads a point by their growth.
            n = REPLIES
            for i in range(SPEC_TOKENS):
                lines.append(f'vllm:spec_decode_num_verified_tokens_per_pos_total{{position="{i}"}} '
                             f'{100 * n}.0')
                lines.append(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} '
                             f'{n * int(100 * 0.7 ** (i + 1))}.0')
            raw = ("\n".join(lines) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/v1/models":
            # As vLLM reports it: the context actually in force, `auto` resolved.
            self._json(200, {"object": "list", "data": [
                {"id": SERVED or "a-model", "object": "model", "max_model_len": MAX_LEN}]})
            return
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        record(f"request {self.path}")
        record("body " + json.dumps(body, sort_keys=True))
        for header in ("authorization", "x-api-key"):
            if self.headers.get(header):
                record(f"header {header}")
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found"}})
            return
        # Test controls, riding in the request body the way vLLM's own extras do.
        if not self._wait(body.get("delay", 0.0)):
            return record("aborted")
        global REPLIES
        REPLIES += 1
        if body.get("stream") and body.get("stream_options", {}).get("include_usage"):
            # As vLLM streams a reply asking its usage: a chunk a token, then the usage.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            made = body.get("max_tokens") or 1
            # Faster by what its drafter keeps a step, as its counters say: a speculator
            # that pays. Without one, a millisecond a token at any number of streams.
            gain = 1 + sum(int(100 * 0.7 ** (i + 1)) / 100 for i in range(SPEC_TOKENS))
            # FAKE_SPEC_GAIN: a speculator whose drafting costs more than it keeps.
            if SPEC_TOKENS and os.environ.get("FAKE_SPEC_GAIN"):
                gain = float(os.environ["FAKE_SPEC_GAIN"])
            # FAKE_BATCH_COST: what each other stream at once adds to a token's time, as a
            # share of one stream's -- a batch's verify costing something.
            cost = float(os.environ.get("FAKE_BATCH_COST", 0))
            global ACTIVE
            ACTIVE += 1
            try:
                for i in range(made):
                    chunk = {"object": "chat.completion.chunk", "model": body.get("model"),
                             "choices": [{"delta": {"content": f"t{i}"}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    # A draft's verify priced as that many streams' token: its k + 1 each.
                    load = ACTIVE * (SPEC_TOKENS + 1)
                    time.sleep(0.002 * (1 + cost * (load - 1)) / gain)
            finally:
                ACTIVE -= 1
            usage = {"completion_tokens": made, "prompt_tokens": sum(
                len(str(m.get("content", "")).split()) for m in body.get("messages") or ())}
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return record("completed")
        if not body.get("stream"):
            self._json(200, {"object": "chat.completion", "model": body.get("model"),
                             "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                             "usage": {"completion_tokens": body.get("max_tokens") or 1}})
            return record("completed")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # A decode the expert cache is timed on: as many tokens as asked, at the rate the
        # placement allows, then the hit rate the plugin would report.
        # Without an expert cache, as many at the plain rate a speculating reply is set
        # against: a millisecond or two a token (`measure_decode`, choosing a speculator).
        timed = bool(body.get("ignore_eos")) and (
            DECODE is not None or not float(os.environ.get("FAKE_EXPERTS_GIB", 0)))
        chunks = body.get("max_tokens", 3) if timed else body.get("chunks", 3)
        interval = ((DECODE["token_ms"] / 1000 if DECODE is not None else 0.002) if timed
                    else body.get("interval", 0.0))
        try:
            for i in range(chunks):
                chunk = {"object": "chat.completion.chunk", "model": body.get("model"),
                         "choices": [{"delta": {"content": f"t{i}"}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                if not self._wait(interval):
                    return record("aborted")
            if timed and DECODE is not None and os.environ.get("EXL3_CACHE_STATS"):   # as the plugin: only asked
                print(f"(EngineCore pid=1) INFO [expert_cache.py:378] expert cache: step "
                      f"{chunks}; last {chunks}: VRAM hit {DECODE['hit_pct']:.1f}% of routed, "
                      f"slot hit 50.0% of offloaded, 3 promotions", flush=True)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return record("aborted")
        record("completed")

    def _wait(self, seconds: float) -> bool:
        """Sleep, unless the client goes away first -- which is what vLLM watches for."""
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            readable, _, _ = select.select([self.connection], [], [], min(left, 0.05))
            if readable and self.connection.recv(1, socket.MSG_PEEK) == b"":
                return False
        return True

    def _json(self, code: int, doc: dict) -> None:
        raw = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):  # keep the fake's own logging out of the stream
        pass


def expand_config(argv: list[str]) -> list[str]:
    """Replace `--config FILE` with the flags it holds, as vLLM's loader does: switches for
    true, a run of values for a list, JSON for a map, and config before the command line
    so the command line wins (`FlexibleArgumentParser.load_config_file`)."""
    if "--config" not in argv:
        return argv
    i = argv.index("--config")
    import yaml
    with open(argv[i + 1]) as fh:
        config = yaml.safe_load(fh)
    flags: list[str] = []
    for key, value in config.items():
        opt = "--" + key.replace("_", "-")
        if value is True:
            flags.append(opt)
        elif value is False:
            continue
        elif isinstance(value, list):
            flags += [opt, *map(str, value)]
        elif isinstance(value, dict):
            flags += [opt, json.dumps(value)]
        else:
            flags += [opt, str(value)]
    return flags + argv[:i] + argv[i + 2:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("positional_model", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--events-file")
    ap.add_argument("--served-model-name")
    ap.add_argument("--max-model-len")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--revision")
    ap.add_argument("--speculative-config")
    ap.add_argument("--attention-backend")
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0)
    # From the environment too, for a configuration a test did not write (a fit's).
    ap.add_argument("--fake-kv-tokens", type=int,
                    default=int(os.environ.get("FAKE_KV_TOKENS", AUTO_LEN)),
                    help="the cache an `auto` KV dtype gets; others scale by KV_SCALE")
    ap.add_argument("--fake-refuse-dtype", action="append",
                    default=[d for d in os.environ.get("FAKE_REFUSE_DTYPE", "").split(",")
                             if d],
                    help="fail to start with this KV dtype, as an unsupported backend does")
    ap.add_argument("--spawn-unmarked-child", action="store_true",
                    help="a child the owner mark cannot be seen on, as vLLM's retitled "
                         "EngineCore and workers are")
    ap.add_argument("--spawn-child-own-group", action="store_true",
                    help="a child that leaves the process group, as a data-parallel "
                         "server does with setpgrp")
    ap.add_argument("--ignore-sigterm", action="store_true",
                    help="take the stop's whole grace period, as a slow vLLM exit does")
    ap.add_argument("--ready-delay", type=float,
                    default=float(os.environ.get("FAKE_READY_DELAY", 0.0)))
    ap.add_argument("--exit-before-ready", type=int, default=None)
    ap.add_argument("--emit-oom", action="store_true")
    # A start whose profiling finds free memory moved under it, the first time only: the
    # file says it has been.
    ap.add_argument("--profiling-moved-once")
    ap.add_argument("--hang", action="store_true", help="never serve health")
    ap.add_argument("--die-after-ready", type=float, default=None)
    ap.add_argument("--spawn-child", action="store_true",
                    help="leave a grandchild behind, as vLLM's EngineCore does")
    args, _unknown = ap.parse_known_args(expand_config(sys.argv[1:]))
    if args.revision:
        # Started at the commit its branch is held to, which the suite's caches name
        # `c-<branch>` (test_fit.downloaded): read as the branch it is.
        args.revision = args.revision.removeprefix("c-")
    if not (args.positional_model or args.model):
        print("ValueError: No model specified!", flush=True)
        return 2

    if args.ignore_sigterm:
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    if args.revision and args.revision in os.environ.get("FAKE_WEIGHTS_OOM", "").split(","):
        # Out of memory loading the weights: before vLLM says how long loading took.
        print("(EngineCore pid=1) ERROR torch.OutOfMemoryError: CUDA out of memory. Tried to "
              "allocate 1.00 GiB", flush=True)
        return 1
    for line in BANNER:
        print(line, flush=True)
    # FAKE_DEFAULT_BACKEND=dtype=BACKEND,...: the backend vLLM picks for a KV type -- or the
    # one it was given -- in its table of backends selected. FAKE_REFUSE_BACKEND=BACKEND: one
    # that will not take the configuration, as FLASH_ATTN would not take Gemma's.
    defaults = dict(kv.split("=") for kv in os.environ.get("FAKE_DEFAULT_BACKEND", "").split(",")
                    if "=" in kv)
    chosen = args.attention_backend or defaults.get(args.kv_cache_dtype or "auto")
    if chosen and chosen == os.environ.get("FAKE_REFUSE_BACKEND"):
        print(f"(EngineCore pid=1) ERROR ValueError: Selected backend AttentionBackendEnum."
              f"{chosen} is not valid for this configuration. Reason: ['partial multimodal "
              f"token full attention not supported']", flush=True)
        return 1
    if chosen:
        print("(EngineCore pid=1) INFO [utils.py:415] Backends selected for M (org/m):",
              flush=True)
        print(f"(EngineCore pid=1) INFO [utils.py:415]   attention |    16 | {chosen:<14} "
              f"| model.layers.[0-15].self_attn.attn", flush=True)
    # FAKE_DRAFT_BACKEND=BACKEND: a drafter's own table, after the target's -- and FlashInfer's
    # line, which a drafter on it prints as a target would.
    given = (json.loads(args.speculative_config).get("attention_backend")
             if args.speculative_config else None)
    if given and given == os.environ.get("FAKE_REFUSE_DRAFT_BACKEND"):
        print(f"(EngineCore pid=1) ERROR ValueError: Selected backend AttentionBackendEnum."
              f"{given} is not valid for this configuration. Reason: ['kv_cache_dtype not "
              f"supported']", flush=True)
        return 1
    if args.speculative_config and (draft := given or os.environ.get("FAKE_DRAFT_BACKEND")):
        print("(EngineCore pid=1) INFO [utils.py:415] Backends selected for DFlashQwen3ForCausalLM "
              "(org/m-dflash):", flush=True)
        print(f"(EngineCore pid=1) INFO [utils.py:415]   attention |     5 | {draft:<14} "
              f"| model.layers.[0-4].self_attn.attn", flush=True)
        if draft == "FLASHINFER":
            print("(EngineCore pid=1) INFO [flashinfer.py:1287] FlashInfer resolved query dtypes: "
                  "prefill=torch.bfloat16, decode=torch.bfloat16, decode_backend=xqa", flush=True)
    # FAKE_BACKEND_GIB=dtype=gib: a KV type whose attention backend takes that much past
    # the profile -- the summary above the same, less free after warmup (FlashInfer's
    # workspaces for nvfp4, 2026-12-13).
    if os.environ.get("FAKE_BACKEND_GIB") is not None:
        cost = dict(kv.split("=") for kv in os.environ["FAKE_BACKEND_GIB"].split(",") if "=" in kv)
        # And which backend it got, as vLLM says: FlashInfer, whose workspaces cost; else Triton.
        if float(cost.get(args.kv_cache_dtype or "auto", 0)):
            print("(EngineCore pid=1) INFO [flashinfer.py:1287] FlashInfer resolved query dtypes: "
                  "prefill=torch.bfloat16, decode=torch.bfloat16, decode_backend=xqa", flush=True)
        else:
            print("(EngineCore pid=1) INFO [utils.py:428]   attention |    16 | TRITON_ATTN"
                  "                | model.layers.[0-15].self_attn.attn", flush=True)
        free = 7.46 - float(cost.get(args.kv_cache_dtype or "auto", 0))
        print(f"(EngineCore pid=1) INFO [extensible_kv_cache.py:843] Memory after warmup: "
              f"{free:.2f} GiB free, 0.02 GiB committed to the KV cache, 0.29 GiB kept for "
              f"transient activations (0.24 GiB allocated at peak, 0.29 GiB of torch "
              f"reservation growth); 456 KV cache blocks (0.89 GiB) fit within the requested "
              f"9.39 GiB. Torch may reserve up to 8.05 GiB.", flush=True)
    auto = args.fake_kv_tokens
    # FAKE_EXTRA_GIB=rev=gib,...: a revision whose weights take that much more VRAM than
    # the 3.01 GiB of KV the banner reports leaves, at the banner's bytes a token.
    extra = dict(kv.split("=") for kv in os.environ.get("FAKE_EXTRA_GIB", "").split(",")
                 if kv)
    if args.revision in extra:
        auto = int(auto - float(extra[args.revision]) / 3.01 * auto)
    # FAKE_KV_SCALE=dtype=x,...: a KV dtype that holds other than KV_SCALE says -- as a
    # real one does when its scales and paging cost more than its bytes an element.
    scale = {**KV_SCALE, **{d: float(x) for d, x in (kv.split("=") for kv in
             os.environ.get("FAKE_KV_SCALE", "").split(",") if kv)}}
    tokens = int(auto * scale.get(args.kv_cache_dtype, 1.0))
    if args.revision and args.revision in os.environ.get("FAKE_UNLOADABLE", "").split(","):
        # vLLM's weight loader, meeting a checkpoint the plugin cannot map: one line, with
        # every parameter of the model after it (Qwen3.8-27B's SCP quants, 2026-12-12).
        print("(EngineCore pid=1) ERROR ValueError: There is no module or parameter named "
              "'input_ids' in Qwen3_5ForConditionalGeneration. The available parameters "
              "belonging to  (Qwen3_5ForConditionalGeneration) are: "
              + ", ".join(f"model.layers.{i}.mlp.weight" for i in range(8000)), flush=True)
        return 1
    if os.environ.get("FAKE_OCCUPIED_DTYPE") == args.kv_cache_dtype:
        # vLLM's check of free memory against the budget (v1/worker/utils.py).
        print("(EngineCore pid=1) ERROR ValueError: Free memory on device cuda:0 (9.1/15.5 "
              "GiB) on startup is less than desired GPU memory utilization (0.99, 15.4 GiB). "
              "Decrease GPU memory utilization or reduce GPU memory used by other "
              "processes.", flush=True)
        return 1
    if os.environ.get("FAKE_DISK_FULL_DTYPE") == args.kv_cache_dtype:
        # A compile cache written to a full disk, before it was healthy.
        print("(EngineCore pid=1) ERROR OSError: [Errno 28] No space left on device: "
              "'/root/.cache/vllm/torch_compile_cache/abc/rank_0_0'", flush=True)
        return 1
    if args.kv_cache_dtype in args.fake_refuse_dtype:
        print(f"(EngineCore pid=1) ERROR NotImplementedError: no attention backend takes "
              f"kv_cache_dtype {args.kv_cache_dtype}", flush=True)
        return 1
    wanted = args.max_model_len
    # FAKE_NO_ROOM=dtype:context -- no room for any KV at that context and above: what was
    # left went to activations and a backend's workspaces (Muse-Glimmer, 2026-12-18).
    no_room = os.environ.get("FAKE_NO_ROOM", "")
    if no_room and wanted not in (None, "auto"):
        dtype_, _, from_ = no_room.partition(":")
        if args.kv_cache_dtype == dtype_ and int(wanted) >= int(from_):
            print("(EngineCore pid=1) ERROR ValueError: No available memory for the cache "
                  "blocks. The KV cache gets what is left after the model, its activations, "
                  "CUDA graphs and warmup within `gpu_memory_utilization`=0.973", flush=True)
            return 1
    # FAKE_SCHEDULE_KV_TOKENS: what a batch schedule costs the KV cache, in tokens.
    if args.speculative_config and json.loads(args.speculative_config).get(
            "num_speculative_tokens_per_batch_size"):
        tokens -= int(os.environ.get("FAKE_SCHEDULE_KV_TOKENS", 0))
    if wanted not in (None, "auto") and int(wanted) > tokens:
        # vLLM 0.34's refusal, as kv_cache_planning.py words it.
        print(f"(EngineCore pid=1) ERROR ValueError: To serve at least one request with "
              f"the model's max seq len ({wanted}), (9.00 GiB KV cache is needed, which is "
              f"larger than the available KV cache memory (3.01 GiB). Based on the "
              f"available memory, the estimated maximum model length is {tokens}.",
              flush=True)
        return 1
    tokens = expert_cache(args.cpu_offload_gb, tokens, args.kv_cache_dtype,
                          None if wanted in (None, "auto") else int(wanted),
                          drafter=bool(args.speculative_config))
    if 0 < args.cpu_offload_gb < float(os.environ.get("FAKE_SLOW_BELOW_GB", 0)):
        time.sleep(30)  # a slow start, for only some configurations
    print(f"(EngineCore pid=1) INFO [kv_cache_utils.py:1883] GPU KV cache size: "
          f"{tokens:,} tokens, Maximum concurrency for {tokens:,} tokens per request: "
          f"1.00x", flush=True)
    # FAKE_EXTENDED_GIB: the extensible cache re-sized after warmup, as 0.34 does --
    # smaller than the profile run's figure above.
    if os.environ.get("FAKE_EXTENDED_GIB"):
        print(f"(EngineCore pid=1) INFO [extensible_kv_cache.py:604] Extended KV cache to "
              f"{tokens // 64} blocks ({os.environ['FAKE_EXTENDED_GIB']} GiB).", flush=True)

    if args.spawn_child:
        # Deliberately not tracked by the supervisor: the point is that killing only
        # the parent would strand it, still holding its resources.
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        print("INFO spawned EngineCore child", flush=True)

    if args.spawn_unmarked_child:
        env = {k: v for k, v in os.environ.items() if k != "UNTWISTED_ENGINE_OWNER"}
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                                 env=env)
        print(f"INFO spawned unmarked child pid {child.pid}", flush=True)
    if args.spawn_child_own_group:
        child = subprocess.Popen([sys.executable, "-c",
                                  "import os, time; os.setpgrp(); time.sleep(300)"])
        print(f"INFO spawned own-group child pid {child.pid}", flush=True)

    if args.profiling_moved_once and not os.path.exists(args.profiling_moved_once):
        open(args.profiling_moved_once, "w").close()
        print("RuntimeError: Worker failed with error 'Error in memory profiling. Initial free "
              "memory 13.95 GiB, current free memory 14.3 GiB.'", flush=True)
        return 1
    if args.emit_oom:
        print("ERROR torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to "
              "allocate 2.00 GiB", flush=True)
    if args.exit_before_ready is not None:
        return args.exit_before_ready

    if args.hang:
        while True:
            time.sleep(1)

    time.sleep(args.ready_delay)
    global EVENTS_FILE, SERVED, MAX_LEN, SPEC_TOKENS
    EVENTS_FILE = args.events_file
    SERVED = args.served_model_name
    if args.speculative_config:
        spec = json.loads(args.speculative_config)
        # FAKE_SPEC_FAIL=method,...: a drafter the engine will not load, as many will not.
        if spec.get("method") in os.environ.get("FAKE_SPEC_FAIL", "").split(","):
            print(f"(EngineCore pid=1) ERROR ValueError: speculative method "
                  f"{spec.get('method')!r} is not supported for this model", flush=True)
            return 1
        # FAKE_SCHEDULE_FAILS: a batch schedule this vLLM's MTP drafter fails to warm up with.
        if spec.get("num_speculative_tokens_per_batch_size") and os.environ.get("FAKE_SCHEDULE_FAILS"):
            print("(EngineCore pid=1) ERROR RuntimeError: Worker failed with error "
                  "'TargetDependentARSpeculator._prefill() got an unexpected keyword argument "
                  "'num_speculative_steps''", flush=True)
            return 1
        SPEC_TOKENS = int(spec.get("num_speculative_tokens") or 0)
        # Scheduled to draft nothing at any batch: plain decode, its drafter loaded.
        if (sched := spec.get("num_speculative_tokens_per_batch_size")) and \
                all(k == 0 for _, _, k in sched):
            SPEC_TOKENS = 0
    if args.max_model_len is not None:
        MAX_LEN = AUTO_LEN if args.max_model_len == "auto" else int(args.max_model_len)
    # A backlog for a curve's 32 streams at once, as vLLM's server takes them: the
    # default of 5 reset the rest.
    ThreadingHTTPServer.request_queue_size = 128
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"INFO serving on {args.port}", flush=True)

    if args.die_after_ready is not None:
        time.sleep(args.die_after_ready)
        os._exit(9)

    while True:
        time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())
