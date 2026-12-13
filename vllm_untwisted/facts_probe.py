"""What a checkpoint is, read from its headers, in the engine's environment.

Run as a script under the engine's interpreter, as `probe.py` is, because the plugin's
screening tools are installed there (`exl3-checkpoint-survey`, `exl3-tp-preflight`). They read
safetensors headers only -- from the cache if the revision is there, from the hub's metadata
API if not -- so this costs kilobytes, never a download.

The snapshot is resolved **by revision** here rather than by the tools' own helper, which
picks whichever cached snapshot holds the most weights: in a repo with a branch per bit rate,
that is often not the one asked for.

Prints one JSON object of facts; `facts.py` is what interprets them.

    python -I facts_probe.py '{"repo": ..., "revision": ..., "degrees": [1, 2]}'
"""

from __future__ import annotations

import json
import os
import re
import sys
from importlib import metadata


#: The shape of what this prints. A cached result of another shape is read as stale.
#: 3: the token embedding's bytes.
#: 4: an engram table's bytes, and parameter counts.
SCHEMA = 5

#: Where an engram checkpoint keeps its n-gram table: outside the indexed shards, read from
#: disk a step at a time and never loaded (the plugin's engram.py, hy4_engram.py).
NGRAM_FILE = "ngram_embedding.safetensors"
NGRAM = "ngram_embedding"
#: An n-gram table's tensors, by family: Qwen4's `ngram_embedding`, Hy4-flash's
#: `engram_layer.multi_head_embedding` -- 63.4B parameters in the base, 60 GiB in each EXL3
#: quant's separate file, which the plugin's readers list with the shards. Unrecognized,
#: Hy4-flash read as 76B active and 100 GiB of weights at 2.00bpw (2026-12-13).
ENGRAM_TENSORS = (NGRAM, "engram_layer.multi_head_embedding")


def complete(d: str) -> bool:
    """Whether a snapshot holds all its weights: every shard its index names, or -- with no
    index -- a weights file. Not merely some: a download stopped part way (a disk filled)
    left Qwen4-35B-A3B's 3.17bpw with its 19.4 GiB engram table and little else, and the
    headers read from that said 0.28 GiB of experts where there are some 11 (2026-12-11)."""
    index = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index) as f:
                files = set(json.load(f)["weight_map"].values())
        except (ValueError, KeyError, TypeError):
            return False
        return bool(files) and all(os.path.isfile(os.path.join(d, n)) for n in files)
    # Without an index: model.safetensors, or every numbered shard -- not any safetensors
    # file, which exllamav3's calibration trace beside the weights is too (as
    # `adapters.weights_without_index`; this runs where untwisted cannot be imported).
    names = os.listdir(d)
    named = [m for n in names
             if (m := re.fullmatch(r"model(?:-(\d+)-of-(\d+))?\.safetensors", n))]
    if not named:
        return any(n.endswith(".safetensors")
                   and not re.fullmatch(r"(?:cal_trace|ngram_embedding|mtp\d*)\.safetensors", n)
                   for n in names)
    if any(m.group(1) is None for m in named):
        return True
    return len({int(m.group(1)) for m in named}) == int(named[0].group(2))


def snapshot(repo: str, revision: str) -> tuple[str | None, str | None]:
    """The cached snapshot for exactly this revision, and its commit, if it holds all its
    weights -- else None, and the hub is read instead."""
    from huggingface_hub import constants

    root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    ref = os.path.join(root, "refs", revision)
    commit = open(ref).read().strip() if os.path.isfile(ref) else revision
    d = os.path.join(root, "snapshots", commit)
    has_weights = os.path.isdir(d) and complete(d)
    return (d if has_weights else None), (commit if os.path.isdir(d) else None)


def _json_file(d: str | None, repo: str, revision: str, name: str) -> dict:
    if d is not None and os.path.isfile(os.path.join(d, name)):
        with open(os.path.join(d, name)) as f:
            return json.load(f)
    try:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo, name, revision=revision)) as f:
            return json.load(f)
    except Exception:
        return {}


def gather(repo: str, revision: str, degrees: list[int]) -> dict:
    from vllm_exl3_plugin.tools import _checkpoint, checkpoint_survey, tp_preflight

    local, commit = snapshot(repo, revision)
    if local is not None:
        tensors, config, source = (_checkpoint.local_tensors(local),
                                   _checkpoint.load_config(local), "cache")
    else:
        from huggingface_hub import HfApi
        tensors = _checkpoint.remote_tensors(repo, revision)
        config = _checkpoint.remote_config(repo, revision)
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        commit = info.sha
        source = "hub"
        # The index never names the engram file, so its headers are never read remotely:
        # its size, from the hub's listing, is what there is to go on.
        remote_engram = sum(s.size or 0 for s in info.siblings or []
                            if s.rfilename == NGRAM_FILE)

    # What serving text never loads -- the plugin's own list, so "without vision" here means
    # what `language_model_only` means to it.
    never = checkpoint_survey.NEVER_LOADED
    vision = tuple(n for n in never if n != "mtp")
    shapes = tp_preflight.trellis_shapes(tensors)
    text_shapes = {k: v for k, v in shapes.items() if not any(n in k for n in never)}
    tp = {}
    if shapes:
        whole = tp_preflight.preflight(shapes, degrees, config)["degrees"]
        text = tp_preflight.preflight(text_shapes, degrees, config)["degrees"]
        for d in degrees:
            tp[str(d)] = {"usable": whole[d]["usable"],
                          "usable_without_vision": text[d]["usable"],
                          "blocked": whole[d]["blocked"],
                          "uneven": whole[d]["uneven"], "busiest": whole[d]["busiest"],
                          "provisional": whole[d]["provisional"]}

    def bytes_where(names) -> int:
        return sum(b for n, (_s, _d, b) in tensors.items() if any(m in n for m in names))

    survey = checkpoint_survey.summarize(tensors, config)
    # In the shards' own headers -- a base model indexes its table, and the shards' sum
    # holds it already -- or, read remotely, the separate file a quant's index never names:
    # one or the other. Both, Qwen4-35B-A3B's base read 144 GiB for some 106 (2026-12-11).
    indexed = bytes_where(ENGRAM_TENSORS)
    separate = remote_engram if local is None and not indexed else 0
    engram = indexed + separate

    def params_where(names=None, but=()) -> int:
        n = 0
        for name, (shape, _d, _b) in tensors.items():
            if (names is None or any(m in name for m in names)) and not any(m in name for m in but):
                count = 1
                for x in shape:
                    count *= x
                n += count
        return n
    return {
        "schema": SCHEMA,
        "repo": repo, "revision": revision, "commit": commit, "source": source,
        # Read from a snapshot holding every shard, or from the hub's headers: whole.
        "complete": True,
        # An indexed engram table counted once in the bytes (`facts._still_good`).
        "engram_once": True,
        "plugin": metadata.version("vllm-exl3-plugin"),
        "config": config,
        "generation": _json_file(local, repo, revision, "generation_config.json"),
        "bytes": {"total": survey["bytes"] + separate,
                  "vision": bytes_where(vision),
                  # Read from disk a step at a time, never into VRAM or host RAM.
                  "engram": engram,
                  "mtp": bytes_where(("mtp",)),
                  # The text model's token embedding, which the plugin keeps in host RAM.
                  "embedding": sum(b for n, (_s, _d, b) in tensors.items()
                                   if "embed_tokens." in n
                                   and not any(m in n for m in never)),
                  # Routed experts: what offloading experts to host RAM can free.
                  "experts": bytes_where((".experts.",)),
                  "buckets": {k: v["bytes"] for k, v in survey["buckets"].items()}},
        # As stored: true parameter counts only for an unquantized checkpoint -- a quant's
        # tensors are packed -- which is why they are read from a catalogue's base model.
        "params": {"total": params_where(but=ENGRAM_TENSORS),
                   "vision": params_where(vision, ENGRAM_TENSORS),
                   "experts": params_where((".experts.",)), "engram": params_where(ENGRAM_TENSORS)},
        "clean": survey["clean"],
        "unrecognized": survey["unrecognized_families"],
        # Empty when nothing is EXL3: the splitting rules judged here are EXL3's.
        "tp": tp,
    }


def main(argv: list[str]) -> None:
    request = json.loads(argv[1])
    try:
        out = gather(request["repo"], request["revision"], request.get("degrees", [1, 2, 4]))
    except Exception as exc:
        raise SystemExit(f"cannot read {request['repo']}@{request['revision']}: {exc}") from exc
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
