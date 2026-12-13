"""LoRA adapters for an intent's engine: where each is, and how large a slot it needs.

An engine serves the LoRAs of every mode its intent exposes, loaded at start -- runtime
loading is refused at the router (`router.ALLOWED`) and is not needed. Two facts have to be
known before the engine starts, because vLLM fixes both at construction:

- **Where it is.** vLLM takes a Hugging Face repo id and downloads the snapshot itself, but
  only for an adapter at the root of its repo. One in a subfolder (the Anthropos adapter
  lives in `l07`) has to be named by local path, so an adapter already in the cache is
  always named that way -- which also spares a start the network.
- **Its rank.** `max_lora_rank` sizes the LoRA buffers and defaults to 16; an adapter of
  larger rank fails the load. The rank is read from the adapter's `adapter_config.json`,
  rounded up to a size vLLM accepts -- never stated in the catalogue, which would be a
  second copy of something the hub holds (`docs/design/catalogue.md`, "What the catalogue is for").

An adapter not yet in the cache is downloaded -- its own files, not the rest of its repo --
since it has to be local to serve anyway. A download that fails refuses the start with the
reason, before anything is spawned.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

#: The ranks vLLM accepts for `max_lora_rank` (`vllm.config.lora.MaxLoRARanks`).
RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


class AdapterError(ValueError):
    """An adapter the engine cannot be started with, and why."""


@dataclass(frozen=True, slots=True)
class Located:
    #: What vLLM is given: a local directory, or a repo id it will download.
    path: str
    rank: int
    #: Whether it adapts the input embedding or the head (`adapts_embedding`).
    embed: bool = False
    #: Modules it carries whole, not as a delta (`saves_whole`).
    whole: tuple[str, ...] = ()


#: What PEFT names the input embedding and the head.
_EMBEDDINGS = re.compile(r"lm_head|embed_tokens", re.I)


def max_rank(config: dict) -> int | None:
    """An adapter's largest rank: `r` is its base rank, and `rank_pattern` may raise it
    for some modules -- ZelligeAI/Tessera-27B-B-CJK-LoRA says r 32 and one module at 96
    (2026-12-12). What `max_lora_rank` has to hold. None where it states none."""
    base = config.get("r")
    ranks = [base] if isinstance(base, int) else []
    pattern = config.get("rank_pattern") or {}
    if isinstance(pattern, dict):
        ranks += [v for v in pattern.values() if isinstance(v, int)]
    return max(ranks) if ranks else None


def _targets(config: dict) -> list[str]:
    targets = config.get("target_modules") or []
    targets = [targets] if isinstance(targets, str) else list(targets)
    return targets + list(config.get("target_parameters") or [])


def adapts_embedding(config: dict) -> bool:
    """Whether an adapter's deltas include the input embedding or the head: served by vLLM
    0.35 with `enable_lora_embedding_modules` (`probe.LORA_EMBEDDING`), skipped without it."""
    return any(_EMBEDDINGS.search(str(t)) for t in _targets(config))


def saves_whole(config: dict) -> list[str]:
    """Modules an adapter carries whole (`modules_to_save`) rather than as a low-rank delta
    -- an embedding saved entire, say. vLLM serves none of these as a LoRA (but a
    classifier's, for sequence classification, which nothing here serves)."""
    saved = config.get("modules_to_save") or []
    return [saved] if isinstance(saved, str) else [str(m) for m in saved]


#: Why an adapter carrying modules whole cannot be served.
WHOLE_REFUSED = ("it carries {} whole (modules_to_save), not as a low-rank delta: vLLM serves "
                 "no such module as a LoRA")
#: Why an adapter of the embedding or the head cannot be served, on software before it.
EMBEDDING_REFUSED = ("it adapts the embeddings or the head, which this vLLM cannot serve as a "
                     "LoRA: 0.35 can, with enable_lora_embedding_modules")
#: What serving one costs besides VRAM, where it adapts the head.
HEAD_NOTE = ("adapting the head turns off prompt logprobs for its engine -- requests that ask "
             "for them are refused, base-model ones too")


def hub_cache() -> Path:
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    if home := os.environ.get("HF_HOME"):
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot(repo: str, revision: str = "main", cache: Path | None = None) -> Path | None:
    """The cached snapshot of a repo at a revision, if it has been downloaded."""
    root = (cache or hub_cache()) / f"models--{repo.replace('/', '--')}"
    ref = root / "refs" / revision
    commit = ref.read_text().strip() if ref.is_file() else revision
    found = root / "snapshots" / commit
    return found if found.is_dir() else None


def weights_cached(repo: str, revision: str = "main", cache: Path | None = None) -> bool:
    """Whether a revision's weights are downloaded, all of them -- not just a ref, which
    reading one file for the facts leaves, nor a download stopped part way: every file its
    weight index names, or a single weights file where there is no index."""
    snap = snapshot(repo, revision, cache)
    if snap is None:
        return False
    index = snap / "model.safetensors.index.json"
    if index.is_file():
        try:
            files = set(json.loads(index.read_text())["weight_map"].values())
        except (ValueError, KeyError, TypeError):
            return False
        return bool(files) and all((snap / f).is_file() for f in files)
    return weights_without_index([f.name for f in snap.iterdir() if f.is_file()])


#: What a checkpoint's weights are called without an index: one file, or numbered shards.
#: Not every safetensors file beside them is weights: exllamav3 publishes its calibration
#: trace, n-gram tables and alternative MTP heads so (the plugin's `stock_compat.
#: _exl3_sidecar_safetensors`, 2026-12-12).
WEIGHT_FILE = re.compile(r"model(?:-(\d+)-of-(\d+))?\.safetensors")
#: exllamav3's files beside the weights: never weights, whatever else is there.
SIDECAR = re.compile(r"(?:cal_trace|ngram_embedding|mtp\d*)\.safetensors")


def weights_without_index(names: list[str]) -> bool:
    """Whether a snapshot with no index holds its weights, by its files' names: model
    .safetensors, or every one of its numbered shards -- or, with none named so, any
    safetensors file at all, as vLLM takes them."""
    named = [m for n in names if (m := WEIGHT_FILE.fullmatch(n))]
    if not named:
        return any(n.endswith(".safetensors") and not SIDECAR.fullmatch(n) for n in names)
    if any(m.group(1) is None for m in named):
        return True
    want = int(named[0].group(2))
    return len({int(m.group(1)) for m in named}) == want


#: An adapter's weights, under either name PEFT saves them.
WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")


def _dir(entry: dict, cache: Path | None) -> Path | None:
    snap = snapshot(entry["repo"], entry.get("revision") or "main", cache)
    if snap is None:
        return None
    return snap / entry["path"] if entry.get("path") else snap


def cached(entry: dict, cache: Path | None = None) -> Path | None:
    """The adapter's directory in the cache, if its weights are there -- not only its
    config, which reading it ahead (`config`) leaves on its own."""
    local = _dir(entry, cache)
    if local is None or not (local / "adapter_config.json").is_file():
        return None
    return local if any((local / w).is_file() for w in WEIGHTS) else None


def cached_config(entry: dict, cache: Path | None = None) -> dict | None:
    """The adapter's `adapter_config.json`, if it is in the cache -- with its weights, or
    read ahead alone."""
    local = _dir(entry, cache)
    if local is None or not (local / "adapter_config.json").is_file():
        return None
    return json.loads((local / "adapter_config.json").read_text())


def cached_rank(entry: dict, cache: Path | None = None) -> int | None:
    """The adapter's rank, if its config is in the cache; None if it is not yet. For
    judging a fit before anything starts -- `locate` is what a start uses."""
    rank = max_rank(cached_config(entry, cache) or {})
    return rank if isinstance(rank, int) else None


async def config(entry: dict, launcher: Sequence[str]) -> dict:
    """The adapter's `adapter_config.json`: from the cache, or fetched alone -- a small
    file, read to show its rank before anyone chooses it."""
    found = cached_config(entry)
    if found is not None:
        return found
    from vllm_untwisted.templates import HubError, run
    try:
        fetched = await run({"op": "adapter_config", **{k: entry.get(k) for k in
                                                         ("repo", "path", "revision")}},
                            launcher, timeout=60.0)
    except HubError as exc:
        raise AdapterError(str(exc)) from None
    return fetched["config"]


async def locate(entry: dict, launcher: Sequence[str]) -> Located:
    """Where a catalogue LoRA entry is -- downloading it if it is not -- and its rank."""
    local = cached(entry)
    if local is None:
        from vllm_untwisted.templates import HubError, run
        try:
            fetched = await run({"op": "adapter", **{k: entry.get(k) for k in
                                                    ("repo", "path", "revision")}}, launcher)
        except HubError as exc:
            raise AdapterError(str(exc)) from None
        local = Path(fetched["path"])
    found = json.loads((local / "adapter_config.json").read_text())
    rank = max_rank(found)
    if not isinstance(rank, int):
        name = entry["repo"] + (f"/{entry['path']}" if entry.get("path") else "")
        raise AdapterError(f"{name}'s adapter_config.json states no rank")
    return Located(str(local), rank, adapts_embedding(found), tuple(saves_whole(found)))


def slot_rank(ranks: list[int]) -> int:
    """The smallest `max_lora_rank` vLLM accepts that holds every adapter."""
    need = max(ranks)
    for size in RANKS:
        if size >= need:
            return size
    raise AdapterError(f"a rank of {need} is larger than vLLM supports ({RANKS[-1]})")


def buffer_elements(config: dict, kinds: dict[str, int] | None = None) -> dict[str, int]:
    """What vLLM's LoRA buffers hold for one adapter slot at rank 1, in elements: an
    estimate from the model's text config, to show before a fit measures it.

    vLLM 0.34 wraps every layer LoRA can apply to, not only those an adapter targets, and
    gives each `max_loras` slots of `max_lora_rank`: A is rank x in, B is out x rank, per
    packed slice (`lora/layers/base_linear.py`). So a layer costs rank x (slices x in +
    out). Full attention is q, k, v packed -- q twice as wide with an output gate -- and o;
    a linear-attention layer (`kinds`, GatedDeltaNet as Qwen3.5 names it) is q, k, v, z
    packed in four slices, b and a in two, and out. Experts are wrapped too, each one's own
    (`lora/layers/fused_moe.py`): rank x 3 x (hidden + its intermediate) an expert. The
    embedding and the head are wrapped whatever the adapter targets: vocab x rank and
    hidden x rank each. Tensor parallelism, which splits some of it, is not counted: the
    figure is the whole engine's. Checked on Qwen3.8-27B with a rank-32 adapter: 0.49 GiB
    estimated, 0.52 measured in vLLM's model load (2026-12-03).

    On EXL3 the experts never are: the plugin refuses LoRA on an EXL3 MoE model outright,
    since its expert kernel does not fit vLLM's LoRA interface (`EXL3_MOE_REFUSED`)."""
    h = int(config.get("hidden_size") or 0)
    layers = int(config.get("num_hidden_layers") or 0)
    heads = int(config.get("num_attention_heads") or 0)
    kv = int(config.get("num_key_value_heads") or heads)
    hd = int(config.get("head_dim") or (h // heads if heads else 0))
    q = heads * hd * (2 if config.get("attn_output_gate") else 1)
    attention = (3 * h + q + 2 * kv * hd) + (heads * hd + h)
    linear_layers = (kinds or {}).get("linear", 0)
    nk, dk = int(config.get("linear_num_key_heads") or 0), int(config.get("linear_key_head_dim") or 0)
    nv, dv = (int(config.get("linear_num_value_heads") or 0),
              int(config.get("linear_value_head_dim") or 0))
    if linear_layers and nk and nv:
        linear = ((4 * h + 2 * nk * dk + 2 * nv * dv) + (2 * h + 2 * nv) + (nv * dv + h))
    else:
        linear = attention                      # of a like size, where not described
    experts = next((config[k] for k in ("num_experts", "n_routed_experts", "num_local_experts")
                    if isinstance(config.get(k), int)), 0)
    mlp = expert = 0
    if experts:
        mi = int(config.get("moe_intermediate_size") or config.get("intermediate_size") or 0)
        expert = experts * 3 * (h + mi)
        shared = int(config.get("shared_expert_intermediate_size") or 0)
        mlp = (2 * h + 2 * shared) + (shared + h) if shared else 0
    else:
        i = int(config.get("intermediate_size") or 0)
        mlp = (2 * h + 2 * i) + (i + h)
    vocab = int(config.get("vocab_size") or 0)
    return {"attention": (layers - linear_layers) * attention + linear_layers * linear,
            "mlp": layers * mlp, "experts": layers * expert,
            "embedding_head": 2 * (vocab + h)}


#: Bytes an element of the LoRA buffers: the model's dtype, 16-bit for everything served.
BUFFER_BYTES = 2


#: Why an EXL3 MoE model cannot take an adapter, with a plugin from before 8ae811c
#: (`probe.CAPABILITIES`): vLLM wraps the experts whatever an adapter targets.
EXL3_MOE_REFUSED = ("LoRA is refused on EXL3 MoE models by this plugin build: its expert kernel "
                    "does not fit vLLM's LoRA interface, and vLLM wraps the experts whatever an "
                    "adapter targets. A plugin from 2026-12-03 on serves adapters everywhere but "
                    "the routed experts")
#: Why one adapter cannot be served on an EXL3 MoE model by a plugin that serves the rest.
EXL3_ROUTED_REFUSED = ("it adapts the routed experts, which EXL3 cannot take a LoRA on; the "
                       "plugin refuses it rather than drop those deltas")

_ROUTED = re.compile(r"(?<!shared_)(?<!shared\.)experts", re.I)


def routed_experts(config: dict) -> bool:
    """Whether an adapter adapts an MoE model's routed experts, from its config: per-expert
    modules in `target_modules`, or fused 3D expert parameters in `target_parameters` (how
    PEFT reaches transformers 5's Qwen3.5-family experts). A shared expert is not routed."""
    targets = config.get("target_modules") or []
    targets = [targets] if isinstance(targets, str) else list(targets)
    targets += list(config.get("target_parameters") or [])
    return any(_ROUTED.search(str(t)) for t in targets)
