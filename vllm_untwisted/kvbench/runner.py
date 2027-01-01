"""One cell of the KV benchmark, run under the interpreter of the stack being measured.

Run as a script, never imported, under any vLLM's python -- a release, the plugin's fork, a
PR's branch -- since which stack serves a format is a dimension of the benchmark, not a fact
about the manager's environment (`probe.py`, which this borrows for the stack's identity).
Standard library, vLLM and `datasets` only, and run with `-I`.

One engine per process: a cell's capacity and memory are what that engine took from an
otherwise empty card, which a second engine in the same process would not show. The engine
runs in this process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), so its log lines are read here and
a patch made here reaches the code it patches. Not its tensor-parallel workers, which are
processes of their own: split across cards, a cell's KV tokens are read (the engine core
reports them) but not its cache's GiB or its backend; and the runner's own `qk_balance` and
`native_layers` patches are untested there (`apply_model` is meant to reach every rank, the
boundary patch reaches this process's config) -- split models have so far used the fork's
own options.

    python -I runner.py '{"instrument": "niah", "model": ..., "kv": "fp8", ...}' OUT.json

Writes one JSON object to OUT.json: the request, the stack's identity, what the engine
resolved (KV dtype, native layers, blocks, tokens, backend), the instrument's result. An
engine that fails writes `error` instead, so a sweep records it rather than retrying.

**Paired by construction.** Quality runs are greedy, with `eager` by default because that
makes them bit-reproducible -- the same items, the same outputs, a flip is the KV format's --
and every cell of one instrument sees the same items from a fixed seed, so per-item results
pair across formats (`report.py`). Speed runs need CUDA graphs on, since that is how anything
is served, and a backend's graph path is its own code.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import random
import re
import runpy
import sys
import time
import traceback
from pathlib import Path

SCHEMA = 1

#: What an engine's log says that its configuration objects do not, in every vLLM this has
#: run on (0.30, 0.35): the attention backend it chose, and where its memory went. Both size
#: the KV cache twice -- an estimate from the profile, then blocks committed after warmup and
#: graph capture (the extensible cache) -- so the committed figure is the one kept, and the
#: estimate only beside it. The last report of each wins.
LOG_FACTS = {
    "kv_gib_estimate": re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB"),
    "kv_gib": re.compile(r"Extended KV cache to \d+ blocks \(([\d.]+) GiB\)"),
    "kv_tokens": re.compile(r"KV cache size:\s*([\d,]+)\s*tokens"),
    # What is not KV: weights and memory outside torch's allocator, the profiled activation
    # peak, and graph capture -- where a backend's own buffers show up.
    "consumed_gib": re.compile(r"Actual usage is ([\d.]+) GiB for consumed memory"),
    "activation_gib": re.compile(r"([\d.]+) GiB for peak activation"),
    "cudagraph_gib": re.compile(r"([\d.]+) GiB for CUDAGraph"),
    "weights_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "backend": re.compile(r"Using (\w+) (?:attention )?backend"),
}
#: The table of layer kinds both print, one row per backend: turboquant's boundary layers
#: are another backend's (`attention | 4 | FLASH_ATTN`, `attention | 32 | TURBOQUANT`).
BACKEND_ROW = re.compile(r"^\s*attention\s*\|\s*(\d+)\s*\|\s*(\w+)", re.M)


class LogFacts:
    """Reads every log record as it is made. A record factory rather than a handler, because
    vLLM configures its loggers lazily, during the engine's construction, and drops handlers
    it did not install."""

    def __init__(self) -> None:
        self.facts: dict[str, str] = {}
        self.backends: dict[str, int] = {}
        self._make = logging.getLogRecordFactory()
        logging.setLogRecordFactory(self._record)

    def _record(self, *args, **kwargs) -> logging.LogRecord:
        record = self._make(*args, **kwargs)
        try:
            line = record.getMessage()
        except Exception:  # a record that will not format says nothing to us
            return record
        rows = BACKEND_ROW.findall(line)
        if rows:
            self.backends.update({name: int(n) for n, name in rows})
        for key, pat in LOG_FACTS.items():
            m = pat.search(line)
            if m:
                self.facts[key] = m.group(1).replace(",", "")
        return record

    def resolved(self) -> dict:
        """The facts, typed; the backend the table's, most layers first, where there is one."""
        out = {k: (v if k == "backend" else int(v) if k == "kv_tokens" else float(v))
               for k, v in self.facts.items()}
        if self.backends:
            out["backend"] = "+".join(sorted(self.backends, key=lambda b: -self.backends[b]))
            out["backend_layers"] = dict(self.backends)
        return out


def identity() -> dict:
    """The stack, as `probe.py` reports an engine's, and the card it ran on."""
    probe = runpy.run_path(str(Path(__file__).resolve().parent.parent / "probe.py"))
    out = {"python": platform.python_version()}
    out |= probe["packages"](["vllm", "vllm-exl3-plugin", "gigakv", "manifold-kv", "torch",
                              "flashinfer-python"])
    # A plain install's version says nothing of its commit -- manifold-kv was 2.0.0 at every
    # commit -- so its installed sources are hashed: two builds of it are two stacks. GigaKV
    # is its renamed successor (2027-01-01), whose `manifold_kv` is a shim of it.
    out |= _source_hash("gigakv", "pkg.gigakv.sources") or \
        _source_hash("manifold_kv", "pkg.manifold-kv.sources")
    import torch

    props = torch.cuda.get_device_properties(0)
    out["gpu"] = props.name
    out["gpu.capability"] = f"{props.major}.{props.minor}"
    out["gpu.total_gib"] = round(props.total_memory / 2**30, 3)
    return out


def _source_hash(module: str, key: str) -> dict:
    import hashlib
    import importlib.util

    spec = importlib.util.find_spec(module)
    if spec is None or not spec.submodule_search_locations:
        return {}
    h = hashlib.sha256()
    for root in spec.submodule_search_locations:
        for f in sorted(Path(root).rglob("*.py")):
            h.update(f.relative_to(root).as_posix().encode())
            h.update(f.read_bytes())
    return {key: h.hexdigest()[:12]}


def native_layers(layers: list[int] | None) -> None:
    """Hold exactly these layers native, for every format; None leaves each its own default.

    TurboQuant adds its boundary layers in `get_boundary_skip_layers`, which
    `create_engine_config` calls in this process, so replacing it lands on the real path; the
    skip list itself is the engine option every format reads.
    """
    if layers is None:
        return
    try:
        from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
    except ImportError:
        return
    forced = [str(x) for x in layers]
    TurboQuantConfig.get_boundary_skip_layers = staticmethod(lambda mc, n=2, _l=forced: list(_l))


def qk_balance(model, clamp: float = 4.0) -> list:
    """Move each RoPE pair's magnitude between Q and K so K's channels are flat, q.k unchanged.

    A QK-norm layer's K is RMS-normalized and then multiplied by `k_norm`'s gain, so a channel
    the gain makes large is large on every token -- Qwen3-4B's layer 0, gain 44 against a
    median of 2, which is all turboquant's boundary protection buys there (docs/kv-formats.md).
    Scaling Q's gain by `d` and K's by `1/d` leaves every q.k as it was; `d = sqrt(k_gain /
    q_gain)` makes the two equal. Uniform within a RoPE pair, so it commutes with the rotation:
    ManifoldKV's `compute_postrope_cs_precond`, folded into the weights instead, which serves
    every KV format with no kernel and no runtime cost.

    In place, on any module tree with `q_norm`/`k_norm` beside each other (vLLM's, after load,
    through `LLM.apply_model`; transformers' too). Gemma-style norms (Qwen3.5's) hold their gain
    as `1 + weight`. A module with no `rotary_emb` of its own is taken as fully rotary, NeoX
    pairs. Returns, per layer changed, K's gain max/median before and after.
    """
    import torch

    out = []
    for name, mod in model.named_modules():
        qn, kn = getattr(mod, "q_norm", None), getattr(mod, "k_norm", None)
        qw, kw = getattr(qn, "weight", None), getattr(kn, "weight", None)
        if qw is None or kw is None or qw.numel() != kw.numel():
            continue
        dim = kw.numel()
        offset = 1.0 if "Gemma" in type(kn).__name__ else 0.0
        rope = getattr(mod, "rotary_emb", None)
        rot = int(getattr(rope, "rotary_dim", dim) or dim)
        neox = bool(getattr(rope, "is_neox_style", True))
        gq, gk = qw.detach().float() + offset, kw.detach().float() + offset
        # A pair's two channels rotate into each other, so they share one factor.
        idx = torch.arange(rot, device=gk.device)
        mate = (idx + rot // 2) % rot if neox else idx ^ 1

        def pair(g):
            p = g.abs().clone()
            p[:rot] = torch.sqrt(0.5 * (g[:rot] ** 2 + g[mate] ** 2))
            return p

        d = torch.sqrt(pair(gk).clamp_min(1e-6) / pair(gq).clamp_min(1e-6)).clamp(1 / clamp, clamp)
        before = float(gk.abs().max() / gk.abs().median())
        with torch.no_grad():
            qw.copy_((gq * d - offset).to(qw.dtype))
            kw.copy_((gk / d - offset).to(kw.dtype))
        after = (gk / d).abs()
        out.append([name, round(before, 2), round(float(after.max() / after.median()), 2)])
    return out


def build(req: dict):
    from vllm import LLM

    kw = dict(
        model=req["model"],
        revision=req.get("revision") or "main",
        max_model_len=int(req["max_model_len"]),
        enforce_eager=bool(req.get("eager", True)),
        enable_prefix_caching=bool(req.get("prefix_caching", True)),
        trust_remote_code=False,
    )
    # vLLM's default when unset (0.9); the plan sets it, since a 16-bit cache at 32K beside
    # Qwen3-4B's 7.5 GiB fits a 16 GiB card only near the whole of it.
    if req.get("util") is not None:
        kw["gpu_memory_utilization"] = float(req["util"])
    if req.get("kv", "auto") != "auto":
        kw["kv_cache_dtype"] = req["kv"]
    if req.get("native_layers") is not None:
        kw["kv_cache_dtype_skip_layers"] = [str(x) for x in req["native_layers"]]
    kw |= req.get("engine") or {}
    native_layers(req.get("native_layers"))
    llm = LLM(**kw)
    cfg = llm.llm_engine.vllm_config
    resolved = {
        "kv_cache_dtype": cfg.cache_config.cache_dtype,
        # Indices and attention type names (`sliding_window`): indices in order, names after.
        "native_layers": sorted(cfg.cache_config.kv_cache_dtype_skip_layers or [],
                                key=lambda x: (not str(x).isdigit(), int(x) if str(x).isdigit() else 0, str(x))),
        "block_size": cfg.cache_config.block_size,
        "num_gpu_blocks": cfg.cache_config.num_gpu_blocks,
        "max_model_len": cfg.model_config.max_model_len,
        "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
        "max_num_seqs": cfg.scheduler_config.max_num_seqs,
        "eager": cfg.model_config.enforce_eager,
    }
    return llm, resolved


def correct(text: str, gold: str, first: bool = False) -> int:
    """GSM8K's scoring: the last number after `####`, or in the text when there is none.
    `first`: the first number after the first `####` -- for a model that runs on past its
    answer (Laguna writes its end-of-turn marker as text and keeps going), whose later
    numbers are not its answer."""
    if first and "####" in text:
        found = re.findall(r"-?\d[\d,]*\.?\d*", text.split("####", 1)[1].replace(",", ""))
        pred = found[0].rstrip(".") if found else None
        try:
            return int(pred is not None and abs(float(pred) - float(gold)) < 1e-4)
        except ValueError:
            return 0
    tail = text.split("####")[-1] if "####" in text else text
    found = re.findall(r"-?\d[\d,]*\.?\d*", tail.replace(",", ""))
    pred = found[-1].rstrip(".") if found else None
    try:
        return int(pred is not None and abs(float(pred) - float(gold)) < 1e-4)
    except ValueError:
        return 0


def _samples(outs, n: int = 3) -> list[dict]:
    """The first few outputs as text, so a score of zero can be read rather than guessed at."""
    return [{"text": o.outputs[0].text[:600], "finish": o.outputs[0].finish_reason}
            for o in outs[:n]]


def gsm8k(req: dict, llm) -> dict:
    """Many-shot GSM8K: shot count is the context knob, task and scoring fixed (the plugin's
    docs/kv-formats.md). ~192 tokens a shot: 5 ~ 0.7K, 42 ~ 8K, 175 ~ 32K. Every item shares
    the prefix, so it prefills once."""
    from datasets import load_dataset
    from vllm import SamplingParams

    n, n_shots = int(req["n"]), int(req.get("shots", 5))
    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    shots = "".join(f"Question: {train[i]['question']}\nAnswer: {train[i]['answer']}\n\n"
                    for i in range(n_shots))
    gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in test]
    if req.get("chat"):
        # A reasoning model, asked as served: completing "Answer:" it gives "#### 3" and
        # runs on into prose, whose numbers the scorer reads. The shots as one user turn,
        # thinking off, and the format asked for (the plugin's gsm8k_kv.py chat mode).
        outs = llm.chat([[{"role": "user", "content": shots + f"Question: {r['question']}\n\n"
                           "Solve step by step, then give the final numeric answer on its own "
                           "line after ####."}] for r in test],
                        SamplingParams(max_tokens=int(req.get("max_tokens", 512)), temperature=0),
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    else:
        outs = llm.generate([shots + f"Question: {r['question']}\nAnswer:" for r in test],
                            SamplingParams(max_tokens=320, temperature=0,
                                           stop=["Question:", "\n\n\n"]))
    items = [correct(o.outputs[0].text, g, first=bool(req.get("chat")))
             for o, g in zip(outs, gold, strict=True)]
    return {"items": items, "samples": _samples(outs), "correct": sum(items), "n": n, "acc": sum(items) / n,
            "shot_tokens": len(llm.get_tokenizer().encode(shots)) if n_shots else 0}


NEEDLE = "The special magic {key} number is: {value}."
QUESTION_SAME = ("\n\nThe text above states \"The special magic {key} number is: <number>\" "
                 "{k} times, each with a different number. List all {k} of those numbers, "
                 "separated by commas.\nAnswer:")
KEYS = ["Denver", "Osaka", "Lisbon", "Nairobi", "Quito", "Bergen", "Perth",
        "Halifax", "Cordoba", "Tromso", "Dunedin", "Salvador"]


def niah(req: dict, llm) -> dict:
    """Same-key multi-needle retrieval: K values under one key at random depths, list them
    all, scored per needle. The plugin's stronger instrument (docs/kv-formats.md): distinct
    keys and single needles saturate. Same seed, same trials, in every cell."""
    from datasets import load_dataset
    from vllm import SamplingParams

    ctx, trials, k = int(req["ctx"]), int(req["trials"]), int(req.get("needles", 16))
    tok = llm.get_tokenizer()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    hay, i = "", 0
    while len(hay) < (ctx + 2000) * 4:
        hay += ds[i]["text"]
        i += 1
    hay_ids = tok.encode(hay)[:ctx]
    rng = random.Random(int(req.get("seed", 20260830)))
    prompts, golds, depths = [], [], []
    for _ in range(trials):
        key = rng.choice(KEYS)
        picks = sorted((rng.random(), rng.randrange(100000, 999999)) for _ in range(k))
        text, prev = "", 0
        for depth, value in picks:
            cut = int(depth * len(hay_ids))
            text += tok.decode(hay_ids[prev:cut]) + "\n" + NEEDLE.format(key=key, value=value) + "\n"
            prev = cut
        prompts.append(text + tok.decode(hay_ids[prev:]) + QUESTION_SAME.format(k=k, key=key))
        golds.append([str(v) for _, v in picks])
        depths.append([d for d, _ in picks])
    if req.get("chat"):
        # A chat-tuned thinking model, asked as it is served: its template, thinking off, and
        # no stop strings -- it may say a sentence first, or list each value on its own line.
        # Scored the same way, by which values appear.
        outs = llm.chat([[{"role": "user", "content": p.removesuffix("\nAnswer:")}] for p in prompts],
                        SamplingParams(max_tokens=24 * k + 128, temperature=0),
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    else:
        outs = llm.generate(prompts, SamplingParams(max_tokens=16 * k + 64, temperature=0,
                                                    stop=["\n\n", "\nThe special magic"]))
    items = [int(g in o.outputs[0].text) for o, gs in zip(outs, golds, strict=True) for g in gs]
    return {"items": items, "correct": sum(items), "n": len(items), "acc": sum(items) / len(items),
            "depths": [d for ds in depths for d in ds], "samples": _samples(outs),
            "prompt_tokens": len(tok.encode(prompts[0]))}


def kld(req: dict, llm, outp: Path) -> dict:
    """Each position's next-token distribution over a fixed long text, for KL divergence from
    16-bit's (`report.kld`): where task scores saturate -- a format all but lossless scores as
    16-bit does on GSM8K and needles alike -- the distributions still differ, and by how much
    is what orders the formats near the top.

    `n` windows of `ctx` tokens of wikitext-103, the same in every cell; prefilled in chunks
    of the engine's `max_num_batched_tokens`, so nearly every position attends to history
    already in the cache, as a long prompt is served. From every `stride`th position past
    `skip`, its top-`k` logprobs and the actual next token's, kept beside the result as
    `<result>.npz` -- too many numbers for the JSON, and needed only against 16-bit's.
    """
    import numpy as np
    from datasets import load_dataset
    from vllm import SamplingParams

    ctx, n = int(req["ctx"]), int(req.get("windows", 8))
    k, stride, skip = int(req.get("topk", 16)), int(req.get("stride", 8)), int(req.get("skip", 2048))
    tok = llm.get_tokenizer()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    stream: list[int] = []
    i = 0
    while len(stream) < n * ctx:
        stream += tok.encode(ds[i]["text"], add_special_tokens=False) if ds[i]["text"].strip() else []
        i += 1
    windows = [stream[w * ctx:(w + 1) * ctx] for w in range(n)]
    outs = llm.generate([{"prompt_token_ids": w} for w in windows],
                        SamplingParams(max_tokens=1, prompt_logprobs=k, temperature=0),
                        use_tqdm=False)
    positions = list(range(skip, ctx, stride))
    ids = np.zeros((n, len(positions), k), dtype=np.int32)
    lps = np.full((n, len(positions), k), -np.inf, dtype=np.float32)
    actual = np.zeros((n, len(positions)), dtype=np.float32)
    for w, (o, win) in enumerate(zip(outs, windows, strict=True)):
        for j, pos in enumerate(positions):
            got = o.prompt_logprobs[pos]          # this position's distribution, over token pos
            actual[w, j] = got[win[pos]].logprob
            top = sorted(got.items(), key=lambda kv: kv[1].rank or 0)[:k]
            for c, (t, lp) in enumerate(top):
                ids[w, j, c], lps[w, j, c] = t, lp.logprob
    side = outp.with_suffix(".npz")
    np.savez_compressed(side, ids=ids, logprobs=lps, actual=actual,
                        positions=np.asarray(positions, dtype=np.int32))
    return {"windows": n, "ctx": ctx, "positions": len(positions), "topk": k,
            "nll": float(-actual.mean()), "sidecar": side.name}


def _ids(rng: random.Random, vocab: int, n: int) -> list[int]:
    return [rng.randrange(1000, vocab - 1000) for _ in range(n)]


def capacity(req: dict, llm) -> dict:
    """What the cache costs beyond its blocks: one sequence prefilled to the context limit and
    decoded, then the device's use against the budget the engine was given.

    The tokens a format holds at a fixed budget are read for every cell (`resolved`); this
    asks the other question -- whether the engine stays inside that budget once it has
    actually run a full-length chunked prefill, since a backend's buffers allocated on first
    use (a dequantization scratch sized to the context, say) are not in the profile.
    """
    import torch
    from vllm import SamplingParams

    mml = llm.llm_engine.vllm_config.model_config.max_model_len
    ids = _ids(random.Random(1), llm.get_tokenizer().vocab_size, mml - 64)
    t = time.perf_counter()
    llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=32, ignore_eos=True),
                 use_tqdm=False)
    free, total = torch.cuda.mem_get_info()
    return {"prefill_tokens": len(ids), "seconds": time.perf_counter() - t,
            "device_used_gib": (total - free) / 2**30,
            "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def speed(req: dict, llm, kv_tokens: int | None) -> dict:
    """Prefill and decode against depth, for one sequence and for several.

    At each depth and batch: fresh random prompts timed to their first token (prefill, chunked
    as the engine chunks it), then the same prompts, now cached, timed over `decode` tokens --
    only the last partial block re-prefills, so that is decode. Best of `repeats`. A batch the
    cache cannot hold is skipped and says so.
    """
    from vllm import SamplingParams

    vocab = llm.get_tokenizer().vocab_size
    n_out, repeats = int(req.get("decode", 256)), int(req.get("repeats", 2))
    block = llm.llm_engine.vllm_config.cache_config.block_size
    rows = []
    for d in req["depths"]:
        for b in req.get("batches", [1]):
            need = b * (d + n_out + block)
            if kv_tokens is not None and need > kv_tokens:
                rows.append({"depth": d, "batch": b, "skipped": f"needs {need} KV tokens"})
                continue
            rng = random.Random(d * 1000 + b)
            reqs = [{"prompt_token_ids": _ids(rng, vocab, d)} for _ in range(b)]
            t = time.perf_counter()
            llm.generate(reqs, SamplingParams(max_tokens=1), use_tqdm=False)
            prefill = time.perf_counter() - t
            best = math.inf
            for _ in range(repeats):
                t = time.perf_counter()
                outs = llm.generate(reqs, SamplingParams(max_tokens=n_out, ignore_eos=True,
                                                         temperature=0), use_tqdm=False)
                best = min(best, time.perf_counter() - t)
                assert all(len(o.outputs[0].token_ids) == n_out for o in outs)
            rows.append({"depth": d, "batch": b, "prefill_tok_s": b * d / prefill,
                         "decode_ms_per_step": 1000 * best / n_out,
                         "decode_tok_s": b * n_out / best})
            print(f"SPEED {req['kv']} depth {d} batch {b}: prefill {b * d / prefill:.0f} tok/s, "
                  f"decode {1000 * best / n_out:.2f} ms/step", flush=True)
    return {"rows": rows}


def hard_exit(code: int) -> None:
    """Exit without interpreter shutdown, which vLLM can hang; the result is on disk.
    Children first, or an engine process can outlive us holding the card (the plugin's
    `gsm8k_kv.hard_exit`)."""
    try:
        import psutil

        for child in psutil.Process().children(recursive=True):
            child.kill()
    except ImportError:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(argv: list[str]) -> None:
    req, outp = json.loads(argv[1]), Path(argv[2])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    logs = LogFacts()
    doc: dict = {"schema": SCHEMA, "request": req}
    start = time.time()
    code = 0
    try:
        doc["identity"] = identity()
        llm, resolved = build(req)
        resolved |= logs.resolved()
        if req.get("qk_balance"):
            # `true` is ManifoldKV's clamp; a number is the clamp. Q is not cached, so it can
            # take more of a pair's magnitude than ManifoldKV lets it.
            clamp = 4.0 if req["qk_balance"] is True else float(req["qk_balance"])
            resolved["qk_balance"] = llm.apply_model(lambda m: qk_balance(m, clamp))[0]
            if not resolved["qk_balance"]:
                raise ValueError("qk_balance asked of a model with no QK-norm layers")
        doc["resolved"] = resolved
        print("RESOLVED", json.dumps(resolved), flush=True)
        which = req["instrument"]
        if which == "gsm8k":
            doc["result"] = gsm8k(req, llm)
        elif which == "niah":
            doc["result"] = niah(req, llm)
        elif which == "capacity":
            doc["result"] = capacity(req, llm)
        elif which == "kld":
            doc["result"] = kld(req, llm, outp)
        elif which == "speed":
            doc["result"] = speed(req, llm, resolved.get("kv_tokens"))
        else:
            raise ValueError(f"no instrument {which!r}")
    except Exception as e:
        traceback.print_exc()
        doc["error"] = f"{type(e).__name__}: {e}".splitlines()[0][:500]
        code = 1
    doc["seconds"] = time.time() - start
    tmp = outp.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(outp)
    summary = {k: v for k, v in (doc.get("result") or {}).items()
               if k not in ("items", "depths", "samples")}
    print("RESULT", json.dumps(summary or doc.get("error")), flush=True)
    hard_exit(code)


if __name__ == "__main__":
    main(sys.argv)
