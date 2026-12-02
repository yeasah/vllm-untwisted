"""How fast this box moves expert weights to a GPU: the two rates an expert-cache miss costs.

Run under the engine's interpreter, as `probe.py` is, since it needs torch and vLLM's UVA
helper. Each figure is measured the way the plugin moves bytes, because that is the only
way it predicts anything:

- **link**: a kernel reading pinned host memory through a UVA view -- how a decode miss on
  a host row is served (docs/expert-cache.md, "The link"; int32 loads, which measure the
  link rather than PCIe transaction size). Pinned DMA is measured beside it, for reference.
- **disk**: aligned reads of expert-sized spans with O_DIRECT, eight at once, from the
  checkpoint's own files -- how the disk tier reads (`expert_store.py`), past the page
  cache, which neither helps nor costs it.

Prints one JSON object.

    python -I bandwidth_probe.py '{"gpu": 0, "files": [...], "span_bytes": 1600000}'
"""

from __future__ import annotations

import json
import mmap
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

LINK_BYTES = 512 << 20
ALIGN = 4096


def link(gpu: int) -> dict:
    import torch
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    torch.cuda.set_device(gpu)
    host = torch.empty(LINK_BYTES // 4, dtype=torch.int32, pin_memory=True)
    host.fill_(1)
    view = get_accelerator_view_from_cpu_tensor(host)

    def best(fn) -> float:
        times = []
        for _ in range(4):
            torch.cuda.synchronize()
            began = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - began)
        return LINK_BYTES / min(times[1:]) / 1e9   # the first warms up

    uva = best(lambda: view.sum(dtype=torch.int64))
    device = torch.empty_like(host, device=f"cuda:{gpu}")
    dma = best(lambda: device.copy_(host, non_blocking=True))
    return {"gpu": gpu, "gpu_name": torch.cuda.get_device_name(gpu),
            "uva_gbps": round(uva, 2), "dma_gbps": round(dma, 2)}


def disk(files: list[str], span: int, budget_bytes: int = 2 << 30,
         budget_seconds: float = 6.0) -> dict:
    span = -(-span // ALIGN) * ALIGN
    sized = [(f, os.path.getsize(f)) for f in files if os.path.getsize(f) > 2 * span]
    if not sized:
        raise SystemExit("no file large enough to read spans from")
    direct = True
    fds = {}
    for f, _ in sized:
        try:
            fds[f] = os.open(f, os.O_RDONLY | os.O_DIRECT)
        except OSError:
            fds[f] = os.open(f, os.O_RDONLY)
            direct = False
    rng = random.Random(0)

    def one(_) -> int:
        buf = mmap.mmap(-1, span)          # anonymous: page-aligned, as O_DIRECT needs
        f, size = rng.choice(sized)
        offset = rng.randrange(0, (size - span) // ALIGN) * ALIGN
        got = os.preadv(fds[f], [buf], offset)
        buf.close()
        return got

    total, began = 0, time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        while total < budget_bytes and time.perf_counter() - began < budget_seconds:
            total += sum(pool.map(one, range(64)))
    elapsed = time.perf_counter() - began
    for fd in fds.values():
        os.close(fd)
    return {"gbps": round(total / elapsed / 1e9, 2), "direct": direct,
            "device": os.stat(sized[0][0]).st_dev, "read_bytes": total}


def main(argv: list[str]) -> None:
    request = json.loads(argv[1])
    # GPUs as nvidia-smi and the slots number them, not CUDA's fastest-first order.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    out = {}
    try:
        if request.get("gpu") is not None:
            out["link"] = link(int(request["gpu"]))
        if request.get("files"):
            out["disk"] = disk(request["files"], int(request.get("span_bytes", 1 << 20)))
    except Exception as exc:
        raise SystemExit(f"bandwidth probe failed: {exc}") from exc
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
