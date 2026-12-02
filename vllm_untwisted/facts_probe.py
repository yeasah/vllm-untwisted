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
import sys
from importlib import metadata


#: The shape of what this prints. A cached result of another shape is read as stale.
#: 3: the token embedding's bytes.
SCHEMA = 3


def snapshot(repo: str, revision: str) -> tuple[str | None, str | None]:
    """The cached snapshot for exactly this revision, and its commit, if it holds weights."""
    from huggingface_hub import constants

    root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    ref = os.path.join(root, "refs", revision)
    commit = open(ref).read().strip() if os.path.isfile(ref) else revision
    d = os.path.join(root, "snapshots", commit)
    has_weights = os.path.isdir(d) and any(f.endswith(".safetensors") for f in os.listdir(d))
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
        commit = HfApi().model_info(repo, revision=revision).sha
        source = "hub"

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
    return {
        "schema": SCHEMA,
        "repo": repo, "revision": revision, "commit": commit, "source": source,
        "plugin": metadata.version("vllm-exl3-plugin"),
        "config": config,
        "generation": _json_file(local, repo, revision, "generation_config.json"),
        "bytes": {"total": survey["bytes"], "vision": bytes_where(vision),
                  "mtp": bytes_where(("mtp",)),
                  # The text model's token embedding, which the plugin keeps in host RAM.
                  "embedding": sum(b for n, (_s, _d, b) in tensors.items()
                                   if "embed_tokens." in n
                                   and not any(m in n for m in never)),
                  # Routed experts: what offloading experts to host RAM can free.
                  "experts": bytes_where((".experts.",)),
                  "buckets": {k: v["bytes"] for k, v in survey["buckets"].items()}},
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
