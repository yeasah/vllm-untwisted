"""Running a plan's cells: one engine at a time per card, results kept, a stopped sweep
resumed where it stopped.

A cell's result file is its record. One whose request matches the plan's is done (or failed:
`error` in it, retried only when asked); one whose request differs is stale -- the plan moved
under it -- and is neither reused nor overwritten unless asked, since it may be the only copy
of an hour's needles. A runner that dies without writing (an OOM kill, a segfault) still
leaves a failed record, so a sweep never spins on it.

A worker is a card, or several (`0+1`) for a model split across them: a cell goes to a worker
with as many cards as its `tensor_parallel_size` asks (`Cell.cards`), and the model's own
environment rides along (`Model.env`: the plugin's expert cache, for one).

Sweeps may overlap -- one per card over the same directory -- so a cell is claimed before it
runs (`<key>.lock`, made exclusively, holding the sweep's pid) and its status is read again at
that moment rather than when the sweep was planned: another sweep may have run it since.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from vllm_untwisted.kvbench.plan import Cell, same_request

RUNNER = str(Path(__file__).with_name("runner.py"))

DONE, FAILED, STALE, PENDING = "done", "failed", "stale", "pending"


def status(cell: Cell, out: Path) -> str:
    path = out / f"{cell.key}.json"
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return PENDING
    if not same_request(doc.get("request") or {}, cell.request()):
        return STALE
    return FAILED if "error" in doc else DONE


@dataclass
class Options:
    stacks: dict[str, str]
    out: Path
    gpus: tuple[str, ...] = ("0",)
    retry_failed: bool = False
    rerun_stale: bool = False
    env: dict[str, str] | None = None
    timeout: float | None = None
    runner: str = RUNNER


def todo(cells: list[Cell], opts: Options) -> list[Cell]:
    run = {PENDING} | ({FAILED} if opts.retry_failed else set()) | ({STALE} if opts.rerun_stale else set())
    return [c for c in cells if status(c, opts.out) in run]


def claim(cell: Cell, out: Path) -> bool:
    """Take a cell for this sweep, unless a live one holds it; a dead holder's claim is taken."""
    lock = out / f"{cell.key}.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock.read_text() or 0)
                os.kill(holder, 0)
                return False
            except (ValueError, ProcessLookupError, FileNotFoundError):
                lock.unlink(missing_ok=True)
                continue
            except PermissionError:
                return False
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    return False


def run_cell(cell: Cell, gpu: str, opts: Options) -> str | None:
    """Run one cell, or None when another sweep holds it or has finished it since."""
    if not claim(cell, opts.out):
        return None
    try:
        if cell not in todo([cell], opts):
            return None
        return _run(cell, gpu, opts)
    finally:
        (opts.out / f"{cell.key}.lock").unlink(missing_ok=True)


def _run(cell: Cell, gpu: str, opts: Options) -> str:
    path = opts.out / f"{cell.key}.json"
    if status(cell, opts.out) == STALE:
        path.replace(path.with_suffix(f".stale-{int(time.time())}.json.old"))
    log = opts.out / "logs" / f"{cell.key}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **cell.model.env, **(opts.env or {}),
           "CUDA_VISIBLE_DEVICES": gpu.replace("+", ",")}
    request = cell.request()
    start = time.time()
    with open(log, "w") as fh:
        try:
            rc = subprocess.run([opts.stacks[cell.stack], "-I", opts.runner, json.dumps(request),
                                 str(path)], stdout=fh, stderr=subprocess.STDOUT, env=env,
                                timeout=opts.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = None
    if status(cell, opts.out) in (PENDING, STALE):
        why = "timed out" if rc is None else f"exited {rc}"
        path.write_text(json.dumps({"request": request, "seconds": time.time() - start,
                                    "error": f"runner {why} without a result; see {log.name}"}))
    return status(cell, opts.out)


def sweep(cells: list[Cell], opts: Options, say=print) -> dict[str, int]:
    opts.out.mkdir(parents=True, exist_ok=True)
    missing = sorted({c.stack for c in cells} - set(opts.stacks))
    if missing:
        raise ValueError(f"no interpreter given for stack {', '.join(missing)} (--stack NAME=PYTHON)")
    work = todo(cells, opts)
    widths = {len(g.split("+")) for g in opts.gpus}
    unplaceable = [c for c in work if c.cards not in widths]
    if unplaceable:
        raise ValueError(f"{len(unplaceable)} cells need {sorted({c.cards for c in unplaceable})} "
                         f"cards at once and no worker has as many (--gpus 0+1 for two)")
    total, counts, lock = len(work), {DONE: 0, FAILED: 0}, threading.Lock()
    say(f"{total} cells to run on GPU {','.join(opts.gpus)}")

    def take(width: int) -> Cell | None:
        with lock:
            for i, c in enumerate(work):
                if c.cards == width:
                    return work.pop(i)
        return None

    def worker(gpu: str) -> None:
        width = len(gpu.split("+"))
        while True:
            cell = take(width)
            if cell is None:
                return
            say(f"[gpu {gpu}] {cell.key} ...")
            t = time.time()
            got = run_cell(cell, gpu, opts)
            if got is None:
                say(f"[gpu {gpu}] {cell.key}: taken by another sweep")
                continue
            with lock:
                counts[got] = counts.get(got, 0) + 1
                n = sum(counts.values())
            say(f"[gpu {gpu}] {cell.key}: {got} in {time.time() - t:.0f}s ({n}/{total})")

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in opts.gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return counts
