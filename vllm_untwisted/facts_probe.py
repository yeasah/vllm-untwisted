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
#: 5: parts as the plugin classifies them (`parts`), and the head's bytes.
#: 6: its processor -- the image processor's type and settings, video and audio (`inputs`).
#: 7: whether its text model's attention has QK-norm gains (`facts.qk_norm`).
SCHEMA = 7

#: What each tensor is -- experts, vision tower, drafter, engram table -- is the plugin's to
#: say (`vllm_exl3_plugin.parts`): publishers' names drift (Hy4-flash's `vit.`, `dfly_layers.`,
#: `engram_layer.multi_head_embedding.`), and one list kept here was wrong for Hy4-flash in
#: four ways at once (2026-12-13).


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


def _processor(d: str | None, repo: str, revision: str) -> dict:
    """What the checkpoint's processor takes, from its configs: the image processor's type
    and its settings -- what an image's size is limited in (`inputs.py`) -- and whether it
    takes video or audio at all."""
    pre = _json_file(d, repo, revision, "preprocessor_config.json")
    proc = _json_file(d, repo, revision, "processor_config.json")
    video = _json_file(d, repo, revision, "video_preprocessor_config.json")
    image = pre or proc.get("image_processor") or {}
    return {"image": {k: v for k, v in image.items() if not isinstance(v, (list, dict))
                      or k == "size"},
            "video": bool(video or proc.get("video_processor")),
            "audio": bool(proc.get("feature_extractor") or pre.get("feature_extractor_type"))}


def gather(repo: str, revision: str, degrees: list[int]) -> dict:
    from vllm_exl3_plugin import parts
    from vllm_exl3_plugin.parts import Part
    from vllm_exl3_plugin.tools import _checkpoint, checkpoint_survey, tp_preflight

    local, commit = snapshot(repo, revision)
    if local is not None:
        tensors, config, source = (_checkpoint.local_tensors(local),
                                   _checkpoint.load_config(local), "cache")
    else:
        from huggingface_hub import HfApi
        # The shards' headers and the n-gram tables' file beside them, which no index names.
        tensors = _checkpoint.remote_tensors(repo, revision)
        config = _checkpoint.remote_config(repo, revision)
        commit = HfApi().model_info(repo, revision=revision).sha
        source = "hub"

    # What serving text never loads -- the plugin's own parts, so "without vision" here means
    # what `language_model_only` means to it.
    never = checkpoint_survey.NEVER_LOADED
    shapes = tp_preflight.trellis_shapes(tensors)
    text_shapes = {k: v for k, v in shapes.items() if parts.part_of(k, config) not in never}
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

    survey = checkpoint_survey.summarize(tensors, config)
    census = {part.value: list(v) for part, v in parts.parts_of(tensors, config).items()}

    def stored(*which: Part) -> int:
        return sum(census.get(w.value, (0, 0))[0] for w in which)

    def weights(*which: Part) -> int:
        return sum(census.get(w.value, (0, 0))[1] for w in which)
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
        "processor": _processor(local, repo, revision),
        # {part: [stored bytes, params]}, as the plugin says; the fields below are read from it.
        "parts": census,
        "bytes": {"total": sum(b for b, _p in census.values()),
                  # Both towers: neither loads under `language_model_only`.
                  "vision": stored(Part.VISION, Part.AUDIO),
                  # Read from disk a step at a time, never into VRAM or host RAM.
                  "engram": stored(Part.ENGRAM),
                  # A drafter: an MTP head, or Hy4-flash's DFly -- loaded only to draft.
                  "mtp": stored(Part.DRAFTER),
                  # The text model's token embedding, which the plugin keeps in host RAM.
                  "embedding": stored(Part.EMBED),
                  # None where tied: the head is the embedding (`facts.weight_bytes`).
                  "head": stored(Part.HEAD),
                  # Routed experts: what offloading experts to host RAM can free.
                  "experts": stored(Part.EXPERTS),
                  "buckets": {k: v["bytes"] for k, v in survey["buckets"].items()}},
        # Weights, not stored elements: an EXL3 quant counts as its base does, give or take
        # the plugin's padding -- though a catalogue's base model is still where they are read.
        "params": {"total": sum(p for _b, p in census.values()) - weights(Part.ENGRAM),
                   "vision": weights(Part.VISION, Part.AUDIO),
                   "drafter": weights(Part.DRAFTER),
                   "experts": weights(Part.EXPERTS), "engram": weights(Part.ENGRAM)},
        # Q/K norm gains in the text model: what Q/K rebalancing rescales (`facts.qk_norm`).
        "qk_norm": any(k.endswith("k_norm.weight") and parts.part_of(k, config) not in never
                       for k in tensors),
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
