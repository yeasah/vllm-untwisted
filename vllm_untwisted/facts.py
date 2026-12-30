"""Model facts: what a checkpoint is, looked up -- never catalogued -- and what follows.

The first step of fitting (`docs/design/fitting.md`, "Fitting, decomposed"). Everything here is read
mechanically from the checkpoint's own files, through the plugin's screening tools in the
engine's environment (`facts_probe.py`), so it is never a second source: what is kept is a
**cache**, by repo and revision, reused only while the commit and the plugin that judged it
are the same -- the tools' splitting rules change with the plugin.

The arithmetic below is for ranking candidates, never for deciding. In particular the KV
cost per token is an **estimate** from the config's layer structure; tier 2 measures the
real figure from the engine's own report, and that is what a fit stands on.
"""

from __future__ import annotations

import math

import json
import time
from collections.abc import Sequence

from vllm_untwisted import engine_env, facts_probe
from vllm_untwisted.adapters import hub_cache

#: Bytes per element of a KV cache dtype, for the estimate: what a token costs in the cache
#: and nothing else. What a backend keeps out of the cache is priced apart, by backend
#: (`fit.backend_costs`, `fit.COSTLY_BACKENDS`), and turboquant's 16-bit boundary layers by
#: `protected_layers`. Measured as tokens a GiB of cache against 16-bit's (docs/kv-formats.md,
#: "Capacity"; Qwen3-4B, vLLM 0.30 and 0.35 alike): nvfp4 3.56x, its nominal 4 bits and an
#: fp8 scale a block of 16; turboquant 3.83x with no layer native, 4 bits and 6 bytes a head
#: (0.52 at head_dim 128, 0.51 at 256). The 0.8 and 0.6 these were came from tokens at a
#: budget (Qwen3.8-27B, 2026-12-02), FlashInfer's workspace and the boundary layers in them,
#: which counted both twice once they were priced.
KV_DTYPE_BYTES = {"auto": 2.0, "bfloat16": 2.0, "fp8": 1.0, "fp8_e4m3": 1.0,
                  "fp8_e5m2": 1.0, "turboquant_4bit_nc": 0.525, "nvfp4": 0.5625,
                  # ManifoldKV 4b4b: 140 bytes a head a token, K and V, at head_dim 128 (276 at
                  # 256); 3.66x 16-bit's tokens a GiB of cache, measured.
                  "manifold_4b4b": 0.547}

#: Layers turboquant keeps 16-bit at each end of a dense model -- none on a hybrid, the fork's
#: rule (`TurboQuantConfig.get_boundary_skip_layers`) -- unless protection is given up for
#: Q/K rebalancing (`boundary:0`, `qk_balanceable`).
TQ_BOUNDARY = 2

#: A token's decode time with each KV type, against fp8's: turboquant ~0.8x fp8's speed at
#: any depth with the grouped decode kernel (vllm#68834), nvfp4 and bf16 about fp8's
#: (the plugin's docs/kv-formats.md, Ornith-1.5-9B on a 5060 Ti, 2026-12-17). Without the
#: grouped kernel turboquant falls to ~0.5x by 128K; that is the software's, not priced here.
#: ManifoldKV 4b4b 1.01-1.09 of fp8 to 32K on Qwen3-4B, 0.96-1.17 to 128K on Ornith-1.5-9B
#: (docs/kv-formats.md, "Speed").
KV_DECODE_TIME = {"turboquant_4bit_nc": 1.25, "manifold_4b4b": 1.05}


def kv_decode_time(dtype: str) -> float:
    return KV_DECODE_TIME.get(dtype, 1.0)


def kv_slowdown(dtype: str) -> float:
    """The share of a token's time a KV type loses against the fastest: performance lost to
    the cache's format, counted against the slowdown allowed as misses are."""
    return 1.0 - 1.0 / kv_decode_time(dtype)


async def gather(store, repo: str, revision: str, launcher: Sequence[str],
                 degrees: Sequence[int] = (1, 2, 4), plugin: str | None = None,
                 refresh: bool = False) -> dict:
    """A checkpoint's facts: from the cache if still good, else read afresh and cached.

    `plugin` names the plugin that would judge them now (its version, and commit if
    editable); a cached entry judged by another is stale.
    """
    if not refresh:
        cached = store.model_facts(repo, revision)
        if cached is not None and _still_good(cached, repo, revision, plugin):
            return cached["facts"]
    facts = await engine_env.run(facts_probe.__file__,
                                 {"repo": repo, "revision": revision,
                                  "degrees": list(degrees)}, launcher, timeout=120.0)
    store.put_model_facts(repo, revision, facts, plugin)
    return facts


def _still_good(cached: dict, repo: str, revision: str, plugin: str | None) -> bool:
    if cached["facts"].get("schema") != facts_probe.SCHEMA:
        return False  # read by an older probe, missing what this one reports
    if plugin is not None and cached["plugin"] != plugin:
        return False
    if cached["facts"].get("source") == "cache" and not cached["facts"].get("complete"):
        return False  # read from a snapshot that may have been part of a download
    f = cached["facts"]
    if f.get("source") == "hub" and (f.get("params") or {}).get("engram") \
            and not f.get("engram_once"):
        return False  # its indexed engram table counted twice in the bytes (facts_probe)
    ref = hub_cache() / f"models--{repo.replace('/', '--')}" / "refs" / revision
    # A revision the cache knows has moved on; one it does not know cannot be checked
    # here, and is trusted until refreshed.
    return not ref.is_file() or ref.read_text().strip() == cached["facts"].get("commit")


def text_config(facts: dict) -> dict:
    config = facts.get("config") or {}
    return {**config, **(config.get("text_config") or {})}


#: Layer types that carry constant state, not a KV a token: linear attention, and a short
#: convolution -- LFM3's 13 `conv` layers were counted as full attention, its KV a token
#: thrice what it is, and every prediction of its tokens 40% short (2026-12-25).
LINEAR_LAYER_WORDS = ("linear", "conv", "mamba", "ssm", "recurrent")


def layer_kinds(facts: dict) -> dict[str, int]:
    """How many layers of each attention kind: full, sliding, linear."""
    c = text_config(facts)
    n = int(c.get("num_hidden_layers") or 0)
    if c.get("layer_types"):
        kinds = {"full": 0, "sliding": 0, "linear": 0}
        for t in c["layer_types"]:
            kinds["linear" if any(w in t for w in LINEAR_LAYER_WORDS)
                  else "sliding" if "sliding" in t else "full"] += 1
        return kinds
    if c.get("full_attention_interval"):
        full = n // int(c["full_attention_interval"])
        return {"full": full, "sliding": 0, "linear": n - full}
    return {"full": n, "sliding": 0, "linear": 0}


#: Tokens a sliding-window layer holds past its window: two steps in flight at vLLM's
#: default for a card under 70 GiB, and a block (`fit.default_batched_tokens`). Gemma 4 26B
#: held 5.2K tokens a sliding layer at 8K on a 16 GB card, where the window alone said 1K
#: and the estimate let every expert stay in VRAM that then had no room for KV.
SLIDING_IN_FLIGHT = 2 * 2048 + 128


#: A DeepSeek sparse-attention layer's indexer key a token: fp8, and a scale a block of
#: 128 -- what vLLM caches beside the latent for the indexer to choose tokens by.
INDEXER_SCALE_BYTES = 4


def mla(facts: dict) -> bool:
    """Whether its attention caches a compressed latent a token (MLA: DeepSeek, Hy4) rather
    than keys and values a head."""
    return bool(text_config(facts).get("kv_lora_rank"))


def kv_replicated(facts: dict) -> bool:
    """Whether each rank of a tensor-parallel engine holds all of the KV, not its share: an
    MLA latent belongs to no head, so it does not split."""
    return mla(facts)


def layer_bytes(facts: dict, dtype: str = "auto") -> tuple[float, float]:
    """KV bytes a token of one full-attention layer and of one sliding layer, at a dtype.

    Keys and values a head, each layer kind at its own width (Gemma 4's full layers have
    their own heads and head dimension). An MLA layer caches its latent and the rope part
    of its key, once, not per head -- Hy4-flash's 512 + 64 against 2 x 32 x 64 -- and a
    DeepSeek sparse-attention layer an fp8 indexer key beside it. Measured: Hy4-flash at
    32K in fp8, 0.34 GiB planned (the plugin's expert cache, 2026-12)."""
    c = text_config(facts)
    per = KV_DTYPE_BYTES.get(dtype, 2.0)
    if mla(facts):
        latent = (int(c["kv_lora_rank"]) + int(c.get("qk_rope_head_dim") or 0)) * per
        index = int(c.get("index_head_dim") or 0)
        indexer = index + INDEXER_SCALE_BYTES if index else 0
        return latent + indexer, latent
    head = int(c.get("head_dim") or (c.get("hidden_size", 0) // max(c.get("num_attention_heads", 1), 1)))
    kv_heads = int(c.get("num_key_value_heads") or c.get("num_attention_heads") or 0)
    full_head = int(c.get("global_head_dim") or head)
    full_kv = int(c.get("num_global_key_value_heads") or kv_heads)
    return 2 * full_kv * full_head * per, 2 * kv_heads * head * per


#: KV types whose backend dequantizes a continuation's whole cached context into bf16
#: scratch, reserved at startup for `max_model_len` (`manifold_kv`'s `_reserve_workspace`:
#: K and V, a buffer each per head shape, every layer of the shape sharing it).
SCRATCH_KV_PREFIXES = ("manifold_",)
#: The plugin's allocation granule for it, tokens: at least one, rounded up to whole ones.
SCRATCH_GRANULE = 8192


def kv_scratch_bytes(facts: dict, dtype: str, context: int, degree: int = 1) -> float:
    """What a KV type's backend reserves beside its cache, a rank, at `context`: for
    ManifoldKV, a bf16 K and V of the whole context at each head shape its layers have --
    4 bytes x context x KV heads (a rank's) x head size. Not a fixed workspace: learned as
    one, Laguna-S's 1M context priced it 2.03 GiB at every length, where it is 2 KB a token
    (the user, 2026-12-30). 0 for any other type, and for MLA, whose latent it does not take."""
    if not dtype.startswith(SCRATCH_KV_PREFIXES) or mla(facts) or context <= 0:
        return 0.0
    c = text_config(facts)
    head = int(c.get("head_dim") or (c.get("hidden_size", 0) // max(c.get("num_attention_heads", 1), 1)))
    kv_heads = int(c.get("num_key_value_heads") or c.get("num_attention_heads") or 0)
    shapes = {(int(c.get("num_global_key_value_heads") or kv_heads), int(c.get("global_head_dim") or head))}
    if layer_kinds(facts)["sliding"]:
        shapes.add((kv_heads, head))
    tokens = -(-max(context, SCRATCH_GRANULE) // SCRATCH_GRANULE) * SCRATCH_GRANULE
    return float(sum(4 * tokens * max(h // max(degree, 1), 1) * d for h, d in shapes))


def qk_norm(facts: dict) -> bool:
    """Whether its attention normalizes Q and K with gains of their own (`facts_probe`)."""
    return facts.get("qk_norm") is True


def qk_balanceable(facts: dict) -> bool:
    """Whether a turboquant cache can give up its boundary layers for Q/K rebalancing
    (the fork's `boundary:0`): it needs QK-norm gains to rebalance. Not MLA: no per-head K.
    Sliding layers do not matter: they stay 16-bit either way (`turboquant_native_sliding`)."""
    return qk_norm(facts) and not mla(facts)


def turboquant_native_sliding(facts: dict, dtype: str) -> bool:
    """Whether a turboquant cache leaves the model's sliding layers 16-bit: turboquant cannot
    serve a sliding window, so they are listed native (`sliding_window` among the skip
    layers, render's) -- verified on Laguna and Muse-Glimmer (the user, 2026-12-29)."""
    return dtype.startswith("turboquant_") and layer_kinds(facts)["sliding"] > 0


def protected_layers(facts: dict, dtype: str, balanced: bool = False) -> int:
    """Full-attention layers a turboquant cache keeps at 16-bit for protection: those among
    the first and last `TQ_BOUNDARY` layer indices of a non-hybrid model -- a boundary
    layer that is sliding is 16-bit anyway -- none of a hybrid's, none once rebalanced."""
    kinds = layer_kinds(facts)
    if not dtype.startswith("turboquant_") or balanced or kinds["linear"]:
        return 0
    n = int(text_config(facts).get("num_hidden_layers") or 0)
    k = min(TQ_BOUNDARY, n // 2)
    ends = set(range(k)) | set(range(n - k, n))
    types = text_config(facts).get("layer_types")
    if types:
        return sum(1 for i in ends if i < len(types) and "sliding" not in types[i])
    return min(len(ends), kinds["full"])


def kv_bytes(facts: dict, context: int, dtype: str = "auto", balanced: bool = False) -> float:
    """Estimated KV bytes for one sequence of `context` tokens.

    Full-attention layers cost per token at their own head width (Gemma 4 gives them their
    own KV heads and head dimension); sliding-window layers cost only up to their window;
    linear-attention layers carry constant state and cost nothing per token. Sliding
    layers hold the tokens in flight too (`SLIDING_IN_FLIGHT`). An estimate:
    vLLM's paging, its block sizes and models that share K and V all move the real figure,
    which tier 2 reads from the engine.
    """
    c = text_config(facts)
    kinds = layer_kinds(facts)
    full_layer, sliding_layer = layer_bytes(facts, dtype)
    full = kinds["full"] * full_layer * context
    # turboquant's boundary layers, at 16-bit (`protected_layers`).
    full += protected_layers(facts, dtype, balanced) * (layer_bytes(facts)[0] - full_layer) * context
    window = int(c.get("sliding_window") or context)
    reach = window - 1 + SLIDING_IN_FLIGHT if c.get("sliding_window") else context
    if turboquant_native_sliding(facts, dtype):
        sliding_layer = layer_bytes(facts)[1]          # listed native: 16-bit, over its window
    sliding = kinds["sliding"] * sliding_layer * min(context, reach)
    return full + sliding


def head_layers(facts: dict) -> int:
    """Layers a model's own draft head has (MTP): what its config says, else one."""
    c = text_config(facts)
    for key in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers",
                "mtp_num_layers"):
        if isinstance(c.get(key), int) and c[key] > 0:
            return c[key]
    return 1


def draft_kv_bytes(facts: dict, drafter: dict | None, context: int,
                   dtype: str = "auto") -> float:
    """A speculator's KV for one sequence of `context` tokens, beside its target's: a
    drafter's own by its config -- DFlash2's sliding layers hold their window, not the
    context -- or a head of the model's own, each layer a full-attention layer of the
    target's shape."""
    if drafter is not None:
        return kv_bytes(drafter, context, dtype)
    return head_layers(facts) * layer_bytes(facts, dtype)[0] * context


def draft_token_bytes(facts: dict, drafter: dict | None, dtype: str = "auto") -> float:
    """What a token more of context costs a speculator in KV: its full-attention layers only,
    sliding ones being held to their window."""
    if drafter is not None:
        return layer_kinds(drafter)["full"] * layer_bytes(drafter, dtype)[0]
    return head_layers(facts) * layer_bytes(facts, dtype)[0]


def _request_window(facts: dict) -> dict[str, float] | None:
    out = {}
    for dtype in ("auto", "fp8"):
        shape = sliding_shape(facts, dtype)
        if shape is None:
            return None
        _, sliding, window = shape
        out[dtype] = round(sliding * (window - 1 + SLIDING_IN_FLIGHT) / 2**30, 2)
    return out


def window_share(full: float, sliding: float, reach: int, context: int) -> float:
    """Of one request at `context`, the share its sliding layers take: their reach, beside
    the full-attention layers' whole context."""
    held = sliding * min(context, reach)
    whole = full * context + held
    return held / whole if whole else 0.0


def effective_reserve(reserve: float, sequences: int, share: float) -> float:
    """The KV an intent's promise takes, in requests at its context: `reserve` contexts'
    worth of tokens in the full-attention layers, and a sliding share for each request that
    may run at once -- its sequences, and at least as many as the reserve rounds up to.
    Without sliding layers (`share` 0) it is the reserve. With them, the tokens of one
    request are not what it costs: each costs its window too, whatever its length, so four
    sequences at a reserve of 1 on Gemma 4 left four requests about 9K each beside one of
    256K (the user, 2026-12-13). As much as promised, honestly: or the fit says it cannot."""
    n = max(int(sequences), math.ceil(reserve))
    return reserve * (1 - share) + n * share


def sliding_reserve(facts: dict, dtype: str, context: int, reserve: float, sequences: int,
                    in_flight: int = SLIDING_IN_FLIGHT) -> float:
    """`effective_reserve` from a checkpoint's headers, with vLLM's default tokens in
    flight: the reserve itself for a model without sliding layers."""
    return shaped_reserve(sliding_shape(facts, dtype), context, reserve, sequences, in_flight)


def shaped_reserve(shape: tuple[float, float, int] | None, context: int, reserve: float,
                   sequences: int, in_flight: int = SLIDING_IN_FLIGHT) -> float:
    """`effective_reserve` by a shape as `sliding_shape` or `drafted_shape` gives it: the
    reserve itself without sliding layers. What the expert cache is told to plan for
    (`EXL3_KV_RESERVE`) must be this, the shape the promise is judged by: told 1.0 for
    Qwen3.6-35B-A3B with DFlash2's five sliding layers, it kept 8,355 tokens at every quant
    for a need of 19,959, the rest given to experts (the user, 2026-12-27)."""
    if shape is None:
        return reserve
    full, sliding, window = shape
    return effective_reserve(reserve, sequences,
                             window_share(full, sliding, window - 1 + in_flight, context))


def sliding_shape(facts: dict, dtype: str = "auto") -> tuple[float, float, int] | None:
    """How a model with sliding-window layers grows its KV, as vLLM pages it: bytes a token
    of its full-attention layers, of its sliding ones, and the window -- or None without
    sliding layers, whose KV grows with every token.

    Each kind at its own bytes a token -- vLLM evens out page sizes by giving the smaller
    kind a larger block, not by padding it (Gemma 4's 5 full layers, 2 heads of 512, in
    128-token blocks beside its sliding ones' 64; measured 2026-12-04) -- but the layers
    padded to uniform groups: the smaller kind's count where it divides the larger, else
    the larger's (8 full and 9 sliding are paged as 9 and 9)."""
    kinds = layer_kinds(facts)
    if not kinds["sliding"]:
        return None
    c = text_config(facts)
    full_layer, sliding_layer = layer_bytes(facts, dtype)
    full, sliding = kinds["full"], kinds["sliding"]
    small, big = min(full, sliding), max(full, sliding)
    size = small if small and big % small == 0 else big

    def padded(n: int) -> int:
        return -(-n // size) * size if n else 0
    window = int(c.get("sliding_window") or 0)
    return padded(full) * full_layer, padded(sliding) * sliding_layer, window


def drafted_shape(facts: dict, drafter: dict | None, dtype: str = "auto",
                  own_head: bool = False) -> tuple[float, float, int] | None:
    """`sliding_shape` with a speculator's KV beside the target's: its full-attention layers
    added to the target's, and its sliding layers to the target's at the target's window --
    scaled to cover what its own window holds -- or, where the target has none, at its own.
    A head of the model's own is full-attention layers of the target's shape. Qwen3.5-2B's
    DFlash2 drafter is five sliding layers: unmodelled, its tokens at 256K were predicted
    as many as at 32K, and were 43% more (the user, 2026-12-25)."""
    shape = sliding_shape(facts, dtype)
    if drafter is None and not own_head:
        return shape
    if drafter is not None:
        kinds = layer_kinds(drafter)
        d_full_layer, d_sliding_layer = layer_bytes(drafter, dtype)
        d_full, d_sliding = kinds["full"] * d_full_layer, kinds["sliding"] * d_sliding_layer
        d_window = int(text_config(drafter).get("sliding_window") or 0)
    else:
        d_full, d_sliding, d_window = head_layers(facts) * layer_bytes(facts, dtype)[0], 0.0, 0
    if shape is None:
        if not d_sliding:
            return None
        return layer_kinds(facts)["full"] * layer_bytes(facts, dtype)[0] + d_full, \
            d_sliding, d_window
    full, sliding, window = shape
    scale = d_window / window if window and d_window else 1.0
    return full + d_full, sliding + d_sliding * scale, window


def weight_bytes(facts: dict, *, vision: bool = True, mtp: bool = False,
                 embedding: bool = True) -> int:
    """Bytes of weights an engine loads into VRAM: all of them, less the vision tower when
    serving text only, less the MTP head unless it drafts, and less the token embedding
    where it lives in host RAM instead -- unless the head is tied to it, and the head, which
    a tied checkpoint does not store apart, is the embedding on the card."""
    b = facts["bytes"]
    # Unsaid in the config, transformers' default is tied: the checkpoint says, by storing no head.
    tied = bool(text_config(facts).get("tie_word_embeddings", b.get("head", 1) == 0))
    return (b["total"] - (0 if vision else b["vision"]) - (0 if mtp else b["mtp"])
            - (0 if embedding or tied else b.get("embedding", 0))
            # An engram table is read from disk a step at a time: never in VRAM.
            - b.get("engram", 0))


def top_k(facts: dict) -> int | None:
    """Experts routed a token per MoE layer, under whichever name the model uses."""
    c = text_config(facts)
    for key in ("num_experts_per_tok", "top_k_experts", "moe_topk", "num_experts_per_token"):
        if isinstance(c.get(key), int):
            return c[key]
    return None


def routed_experts(facts: dict) -> int | None:
    """Routed experts per MoE layer, under whichever name the model uses."""
    c = text_config(facts)
    for key in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
        if isinstance(c.get(key), int):
            return c[key]
    return None


def exl3(facts: dict) -> bool:
    return (facts["config"].get("quantization_config") or {}).get("quant_method") == "exl3"


def multimodal(facts: dict) -> bool:
    return facts["bytes"]["vision"] > 0


def splittable(facts: dict, degree: int, *, vision: bool = True) -> bool | None:
    """Whether the checkpoint can be split across `degree` ranks -- None where nothing was
    judged (not EXL3, whose rules these are). A checkpoint whose vision tower cannot split
    may still be usable at that degree serving text only."""
    if degree == 1:
        return True
    verdict = facts.get("tp", {}).get(str(degree))
    if verdict is None:
        return None
    return verdict["usable"] if vision else verdict["usable_without_vision"]


def sampling_defaults(facts: dict) -> dict:
    """The model's own sampling defaults, from `generation_config.json`: what a mode that
    merely restates them would differ from in nothing (`TODO: redundant-modes`)."""
    keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
            "presence_penalty", "frequency_penalty")
    return {k: v for k, v in (facts.get("generation") or {}).items() if k in keys}


def _params(facts: dict, c: dict) -> dict | None:
    """Total and active parameters, from an unquantized checkpoint's own shapes: the language
    model, with what a token routes through -- every expert-free tensor, and top-k of each
    layer's experts. The vision tower, a drafter and an engram table are counted apart."""
    p = facts.get("params")
    if not p or not p.get("total"):
        return None
    language = p["total"] - p.get("vision", 0) - p.get("drafter", 0)
    experts, k, n = p.get("experts", 0), top_k(facts), routed_experts(facts)
    active = language - experts * (1 - k / n) if experts and k and n else language
    return {"total": language, "active": int(active), "vision": p.get("vision", 0),
            "engram": p.get("engram", 0), "drafter": p.get("drafter", 0)}


def summary(facts: dict, context: int = 32768) -> dict:
    """The facts a person choosing would look at, in one flat view."""
    c = text_config(facts)
    return {
        "repo": facts["repo"], "revision": facts["revision"], "commit": facts["commit"],
        "architecture": (facts["config"].get("architectures") or ["?"])[0],
        "layers": layer_kinds(facts),
        # Under whichever name (Hy4-flash: `n_routed_experts`, read as dense until 2026-12-13).
        "experts": routed_experts(facts),
        # Named differently by different families (Gemma 4: `top_k_experts`).
        "experts_per_token": next((c[k] for k in ("num_experts_per_tok", "top_k_experts",
                                                   "moe_top_k") if c.get(k)), None),
        "max_position_embeddings": c.get("max_position_embeddings"),
        "quant": facts["config"].get("quantization_config", {}).get("bits"),
        "weights_gib": round((facts["bytes"]["total"] - facts["bytes"].get("engram", 0))
                             / 2**30, 2),
        # What serving text puts on the GPU: no vision tower, no MTP head, no engram table,
        # and -- for an EXL3 checkpoint -- no token embedding, which the plugin keeps in host
        # RAM however it is stored: bf16 (re-quantized to blockq as it loads), blockq or
        # trellis. The same bit rate stored two ways comes to the same figure here.
        "vram_gib": round(weight_bytes(facts, vision=False, embedding=not exl3(facts))
                          / 2**30, 2),
        "embedding_gib": round(facts["bytes"].get("embedding", 0) / 2**30, 2),
        "embedding_on_host": exl3(facts),
        "engram_gib": round(facts["bytes"].get("engram", 0) / 2**30, 2),
        "params": _params(facts, c),
        "vision_gib": round(facts["bytes"]["vision"] / 2**30, 2),
        # What its processor takes besides text, and the image processor (`inputs.py`).
        "processor": facts.get("processor"),
        "kv_gib_estimate": {d: round(kv_bytes(facts, context, d) / 2**30, 2)
                            for d in ("auto", "fp8")},
        "kv_context": context,
        # With sliding layers, what each request at once holds besides its tokens: its
        # window and the tokens in flight, whatever its length (`effective_reserve`).
        "request_window_gib": _request_window(facts),
        "tp": facts.get("tp", {}),
        "sampling_defaults": sampling_defaults(facts),
        "clean": facts["clean"],
    }
