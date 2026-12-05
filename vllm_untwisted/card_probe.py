"""Each card's total memory as vLLM will read it: CUDA's, not NVML's.

vLLM multiplies `gpu_memory_utilization` by the total `torch.cuda.mem_get_info` reports,
which is less than NVML's by what the driver keeps for itself (15.52 GiB against 15.93 on
a 5060 Ti). A slot budgeted against NVML's figure is 0.4 GiB larger than any engine in it
gets. A start reports CUDA's figure, and the manager learns it from there; this reads it
without one -- a CUDA context on each card, a moment, and nothing else -- so a box can
know it before its first start.

Run under the engine's interpreter, as `bandwidth_probe.py` is, since it needs torch.
Prints one JSON object: {"cards": {uuid: total_gib}}.

    python -I card_probe.py '{}'
"""

from __future__ import annotations

import json
import os
import sys

GiB = 2**30


def main() -> None:
    # The order an engine is started in, so the indices are nvidia-smi's -- though the UUID,
    # not the index, is what the answer is keyed by.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    import torch

    cards = {}
    for i in range(torch.cuda.device_count()):
        uuid = str(torch.cuda.get_device_properties(i).uuid)
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        _, total = torch.cuda.mem_get_info(i)
        cards[uuid] = round(total / GiB, 2)
    json.dump({"cards": cards}, sys.stdout)


if __name__ == "__main__":
    main()
