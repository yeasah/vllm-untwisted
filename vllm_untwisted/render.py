"""Render an intent to candidate configurations for a slot (tier 1).

Step 3 of fitting (`docs/design/fitting.md`, "Fitting, decomposed"): the intent's requirements, the
catalogue's entries for its model and quant, the checkpoint's facts and a slot's budget give
the configurations worth starting, each with an estimate of what it needs and the reasons for
what it chose. Pure: everything comes in as arguments, nothing is fetched or started here.

**The arithmetic ranks; it never decides.** Whether a configuration fits is what starting it
answers (tier 2) -- the KV figure is an estimate from layer structure, the overhead a round
number, and the facts that actually decide a fit are invisible to arithmetic by construction.
So every candidate is returned, the ones the estimate says fit first, and a candidate the
estimate rejects still says by how much.

The first knobs, deliberately few:

- context, concurrency and **KV reserve** -- the reserve as `EXL3_KV_RESERVE` for an EXL3
  checkpoint, whose expert cache sizes itself from it, and as the KV the estimate counts;
- KV dtype, as precise as fits: `auto` first, `fp8` where `auto` does not;
- offload within the intent's allowance, only as much as the estimate says is needed;
- the catalogue's parsers, for tools and reasoning;
- `language_model_only` when a multimodal checkpoint is wanted for text, and the image-size
  limit when it is wanted for images;
- `performance_mode: throughput` past four sequences, where the expert cache otherwise
  scales poorly.

Speculative decoding, graph capture sizes, batched tokens and the rest are what a
configuration may set by hand. Several of the choices above are system knowledge written as
code until that layer exists (`TODO: system-knowledge`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from vllm_untwisted import facts as F
from vllm_untwisted import inputs, ngram_share
from vllm_untwisted.engine.config import EngineConfig
from vllm_untwisted.placement import WHOLE_BOX, Gpu
from vllm_untwisted.requirements import KV_DTYPES as _ALL_KV_DTYPES, PLUGIN_KV, PRECISION
from vllm_untwisted.requirements import Requirements, speculator_entry, speculator_name
from vllm_untwisted.store import CatalogueEntry, Slot

GiB = 2**30

#: What an engine holds per card beyond weights and KV: CUDA context, peak activation, graph
#: memory. A round number from what this box has measured (0.4 to 0.8 GiB of activation,
#: ~0.4 GiB of context, graphs negligible), for ranking only.
OVERHEAD_PER_GPU = 1.2 * GiB
#: What each card of a tensor-parallel engine holds beyond its share of the weights, as
#: loaded: 0.97 GiB on Qwen3.6-35B-A3B and 1.46 on Qwen3.8-27B at TP=2, 4.00bpw, on 5060 Tis
#: (2026-12-05) -- the larger taken. Without it a 6.00bpw 35B-A3B estimated a fit on two
#: cards with nothing offloaded, and ran out of memory on the first while profiling.
TP_EXTRA_PER_GPU = 1.5 * GiB
#: Within this share of the budget, a fit by the estimate is not counted on where the expert
#: cache can be had: an estimate is not good to the last percent, the cache keeps in VRAM
#: every expert that fits after KV -- so offloading to it when all of them would have fitted
#: costs nearly nothing -- and a fit gives back the host RAM it did not use.
EXPERT_CACHE_MARGIN = 0.10

#: KV dtypes tried, most precise first (`requirements.KV_DTYPES`). Which a model and backend
#: take is system knowledge the estimate does not have -- Gemma 4's mixed head dimensions
#: force a backend that takes fp8 and little else -- so tier 2 is where an unsupported
#: pairing is found out.
KV_DTYPES = _ALL_KV_DTYPES

#: Past this many sequences, `performance_mode: throughput` -- beyond vLLM's own behaviour
#: it changes an expert-cache behaviour that otherwise scales poorly past four requests.
THROUGHPUT_PAST = 4

#: Offload families as the intent names them, and as the plugin's offload selectors do: a part
#: of the model (`parts.Part`), by what a tensor is -- Hy4-flash's tower is `vit`, Pixtral's
#: `vision_tower`, Gemma's `embed_vision` -- not where it lives. Before the plugin took parts
#: (`probe.PART_SELECTORS`), module name segments, which only some architectures' match.
OFFLOAD_PARAMS = {"experts": "part:experts", "vision": "part:vision"}
OFFLOAD_SEGMENTS = {"experts": "experts", "vision": "visual"}


@dataclass(frozen=True, slots=True)
class Estimate:
    weights: float
    kv: float
    overhead: float
    offloaded: float
    budget: float
    #: Experts the expert cache leaves on disk: what neither the VRAM nor the host allowance
    #: holds, read from the checkpoint as they are routed to -- slow, which is the decode
    #: estimate's to say (`fit.predicted_slowdown`), not a reason the slot cannot hold it.
    on_disk: float = 0.0

    @property
    def resident(self) -> float:
        """Weights that must be on the GPU."""
        return self.weights - self.offloaded - self.on_disk

    @property
    def needed(self) -> float:
        return self.resident + self.kv + self.overhead

    @property
    def headroom(self) -> float:
        return self.budget - self.needed

    @property
    def fits(self) -> bool:
        return self.headroom >= 0


@dataclass
class Candidate:
    slot: Slot
    config: EngineConfig
    estimate: Estimate
    #: Why it is what it is, and anything a person should know before starting it.
    notes: list[str] = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return self.estimate.fits


def out_of_reach(candidates: Sequence[Candidate], what: str = "") -> str | None:
    """Why no start in this slot could hold -- or None if one might. Only the obvious case:
    the weights that must be on the GPU, at the least of the candidates and with as much
    offloaded as the intent allows, are more than the slot has. The KV cache and the
    overhead are estimates, and the fit is what settles those; this is not one -- a start
    here would only spend minutes saying so (a 27B fitted to half a 16 GiB card)."""
    if not candidates:
        return None
    least = min(candidates, key=lambda c: c.estimate.resident)
    e = least.estimate
    if e.resident <= e.budget:
        return None
    return (f"its weights alone need {e.resident / GiB:.1f} GiB on the GPU"
            + (f" at the least ({what})" if what else "")
            + f", with as much offloaded as allowed -- more than the slot's "
            f"{e.budget / GiB:.1f} GiB")


#: KV types never rendered with a speculator: turboquant with one gave dramatically wrong
#: output, a correctness fault, banned until it is understood (the user, 2026-12-23).
SPECULATOR_BANNED_KV = ("turboquant_4bit_nc",)
#: KV types rendered with a speculator of these methods only. ManifoldKV is correct under every
#: speculator that starts, but only its model's own head keeps its capacity: a drafter's own
#: cache needs another dtype and backend set apart (its backend refuses their non-causal
#: attention), and beside a hybrid's state pages costs 3-4x the tokens whatever the drafter's
#: dtype (docs/kv-formats.md, "ManifoldKV under speculation"; the user, 2027-01-01).
SPECULATOR_KV_METHODS = {"manifold_5b5b_fp16": ("mtp",), "manifold_4b4b": ("mtp",),
                         "manifold_2b2b": ("mtp",)}

#: turboquant's skip layers with protection given up: the fork rebalances Q/K norms instead
#: (`probe.QK_BALANCE`).
UNPROTECTED = ("boundary:0",)
#: turboquant's skip layers for a model with sliding layers, which it cannot serve: they stay
#: 16-bit (`facts.turboquant_native_sliding`). An attention type, not protection: with
#: `boundary:0` beside it the fork still rebalances.
NATIVE_SLIDING = ("sliding_window",)


#: Attention backends whose multi-token verify collapses at depth: FA2's paged path splits
#: the KV across thread blocks only for one-token queries, so a verify of 1 + K tokens runs a
#: few blocks over the whole context -- ~18 GB/s at any length, Qwen3.6-35B-A3B's MTP 0.45x
#: at 64K where it was 1.23x at none. Every FA2 card: consumer Blackwell, Ada, Ampere
#: (the user's analysis, 2026-12-23).
VERIFY_COLLAPSES = ("FLASH_ATTN",)
#: What a speculator runs on in their place: Triton's verify holds up for drafts that fit its
#: 3D path, and costs none of FlashInfer's ~0.7 GiB of workspace -- a slower prefill, ~15%.
SPECULATOR_BACKEND = "TRITON_ATTN"
#: Triton's 3D path takes at most 8 query tokens: a longer draft's verify falls to its 2D
#: kernel and collapses the same way (2.2 ms a layer at 60K, FlashInfer 0.19).
TRITON_MAX_DRAFT = 7
#: Where Triton will not take the configuration: FlashInfer, whose verify holds at any draft.
SPECULATOR_FALLBACK = "FLASHINFER"


#: Where a drafter of its own is put instead of FlashInfer: Qwen3.6's DFlash2 kept 2.66 tokens
#: a step at 32K on Triton (fp8 KV) or FA2 (bf16), 2.43 on FlashInfer, the same 2.25 at none --
#: and no ~0.76 GiB of workspace. Gemma's DFlash on nvfp4 showed no such loss, and Triton will
#: not take nvfp4: there it stays (the user's sweeps, 2026-12-24).
DRAFTER_AVOIDS = "FLASHINFER"


def speculation_backend(config, known: dict[str, str],
                        refused: frozenset[str] | set[str] = frozenset(),
                        draft_known: str | None = None, draft_refused: bool = False):
    """A configuration with a speculator, its attention backend made one whose verify holds
    up: in place of FA2 -- as `known` says its KV type gets -- Triton, or FlashInfer where
    Triton is `refused`; on Triton, a draft it can verify (`TRITON_MAX_DRAFT`). FlashInfer is
    left alone: its workspace is priced like any backend's. Returns the configuration, and
    what was changed and why, or None."""
    spec = config.option("speculative_config")
    if not isinstance(spec, dict):
        return config, None
    forced = config.option("attention_backend")
    backend = forced or known.get(config.option("kv_cache_dtype") or "auto")
    said = []
    if backend in VERIFY_COLLAPSES and not forced:
        backend = SPECULATOR_FALLBACK if SPECULATOR_BACKEND in refused else SPECULATOR_BACKEND
        config = config.with_options(attention_backend=backend)
        said.append(f"on {backend}, not {known.get(config.option('kv_cache_dtype') or 'auto')}: "
                    f"its verify of a draft collapses at long context")
    tokens = int(spec.get("num_speculative_tokens") or 0)
    if backend == SPECULATOR_BACKEND and tokens > TRITON_MAX_DRAFT:
        spec = {**spec, "num_speculative_tokens": TRITON_MAX_DRAFT}
        config = config.with_options(speculative_config=spec)
        said.append(f"drafts {TRITON_MAX_DRAFT} tokens, not {tokens}: Triton verifies at "
                    f"most {TRITON_MAX_DRAFT + 1} at once without collapsing at depth")
    # A drafter of its own, put on FlashInfer by vLLM: on Triton, unless Triton refused it.
    if spec.get("model") and not spec.get("attention_backend") \
            and draft_known == DRAFTER_AVOIDS and not draft_refused:
        spec = {**spec, "attention_backend": SPECULATOR_BACKEND}
        config = config.with_options(speculative_config=spec)
        said.append(f"its drafter on {SPECULATOR_BACKEND}, not {DRAFTER_AVOIDS}: it drafted "
                    f"worse at depth there, and costs a workspace besides")
    return config, "; ".join(said) or None


def speculative_config(req: Requirements, model: CatalogueEntry,
                       drafter: dict | None = None) -> dict | None:
    """The intent's speculator as vLLM's `speculative_config`: the catalogue's entry, its
    draft length if the intent asks another. A head inside the checkpoint (MTP, DFly) is read
    at the target's revision, which vLLM does not take from the target by itself: from a repo
    with a branch per bit rate it would load another's (the user, 2026-12-20)."""
    entry = speculator_entry(req.speculator, model.doc.get("spec_models"))
    if entry is None:
        return None
    out = {k: v for k, v in entry.items() if v is not None}
    if req.speculator.get("tokens"):
        out["num_speculative_tokens"] = req.speculator["tokens"]
    elif not out.get("num_speculative_tokens"):
        # What the drafter declares -- the catalogue gives a length only where there is a
        # reason to run below it -- else enough to choose among.
        from vllm_untwisted.speculation import UNDECLARED_DRAFT, declared_draft
        out["num_speculative_tokens"] = declared_draft(
            (drafter or {}).get("config") if out.get("model") else None,
            out.get("method")) or UNDECLARED_DRAFT
    if not out.get("model") and req.revision != "main":
        out["revision"] = req.revision
    # A drafter's own context longer than its target's is refused, not capped.
    if int(out.get("max_model_len") or 0) > req.context:
        out["max_model_len"] = req.context
    return out


class Unrenderable(ValueError):
    """Nothing can be rendered for this slot at all, and why."""


def render(name: str, req: Requirements, model: CatalogueEntry, quant: CatalogueEntry,
           facts: dict, slot: Slot, gpus: Sequence[Gpu],
           ngram_revision: str | None = None,
           processor: dict | None = None, parts: bool = False,
           drafter: dict | None = None, qk_balance: bool = False,
           plugins: Sequence[str] = ()) -> list[Candidate]:
    """The candidates for one slot, ranked: those the estimate says fit first, the most
    precise KV first, then the least offload. `ngram_revision`: another revision of the
    quant's repo whose n-gram tables it loads instead of its own (`ngram_share`).
    `processor`: the model's, where the quant's facts have none (`inputs.py`). `parts`:
    the plugin's offload selectors take parts (`probe.PART_SELECTORS`). `drafter`: the facts
    of the intent's speculator's own checkpoint, where it has one -- its weights and KV
    counted beside the target's; a head of the model's own is in the target's. `qk_balance`:
    the engine rebalances Q/K norms when turboquant gives up its boundary layers
    (`probe.QK_BALANCE`), so a model that can take it (`facts.qk_balanceable`) is rendered
    with none (`UNPROTECTED`) -- better retrieval and GSM8K than the stock four on Qwen3-4B,
    at 32% more tokens (docs/kv-formats.md, "Boundary layers"). `plugins`: the packages the
    engines have that bring KV types of their own (`requirements.PLUGIN_KV`)."""
    cards = _cards(slot, gpus)
    degree = len(cards)
    vision = req.vision and F.multimodal(facts)
    if req.vision and not F.multimodal(facts):
        raise Unrenderable(f"{quant.doc['repo']}@{req.revision} has no vision tower")
    split = F.splittable(facts, degree, vision=vision)
    if split is False:
        if vision and F.splittable(facts, degree, vision=False):
            raise Unrenderable(f"it splits across {degree} GPUs only without vision: its "
                               f"vision tower cannot")
        raise Unrenderable(f"it cannot be split across {degree} GPUs")
    context_limit = F.text_config(facts).get("max_position_embeddings")
    if context_limit and req.context > context_limit:
        raise Unrenderable(f"it takes at most {context_limit:,} tokens of context, not "
                           f"{req.context:,}")

    budget = sum(min(slot.vram_gib * GiB, g.total_gib * GiB) for g in cards) if cards \
        else slot.vram_gib * GiB * max(degree, 1)
    overhead = (OVERHEAD_PER_GPU + (TP_EXTRA_PER_GPU if degree > 1 else 0)) * max(degree, 1)
    # The plugin keeps an EXL3 checkpoint's token embedding in host RAM (re-quantized,
    # `EXL3_EMBED_HOST`, on by default): bf16 in the file, next to nothing in VRAM.
    entry = speculator_entry(req.speculator, model.doc.get("spec_models"))
    own_head = entry is not None and not entry.get("model")
    weights = F.weight_bytes(facts, vision=vision, embedding=not F.exl3(facts), mtp=own_head)
    if entry is not None and entry.get("model") and drafter is not None:
        # A drafter's weights as stored: an EXL3 one at its quantized size; DFlash shares
        # its target's embedding and head, and stores none.
        weights += F.weight_bytes(drafter, embedding=True)
    offloadable = _offloadable(req, facts, vision)

    if req.speculator and speculator_entry(req.speculator, model.doc.get("spec_models")) is None:
        raise Unrenderable(f"the catalogue no longer lists the speculator "
                           f"{speculator_name(req.speculator)}")
    candidates = []
    for dtype in KV_DTYPES:
        if not req.allows("kv_cache_dtype", dtype):
            continue   # ruled out by the intent, whatever it would win
        if req.speculator and dtype in SPECULATOR_BANNED_KV:
            continue   # wrong output, not slow (`SPECULATOR_BANNED_KV`)
        if entry is not None and entry.get("method") not in \
                SPECULATOR_KV_METHODS.get(dtype, (entry.get("method"),)):
            continue   # not with this method (`SPECULATOR_KV_METHODS`)
        if PLUGIN_KV.get(dtype, "") not in ("", *plugins):
            continue   # its package is not in the engines' environment
        # The reserve as the promise takes it: with sliding layers, a window a request on
        # top of the tokens (`facts.effective_reserve`).
        reserve = F.sliding_reserve(facts, dtype, req.context, req.kv_reserve, req.concurrency)
        balanced = qk_balance and dtype.startswith("turboquant_") and F.qk_balanceable(facts)
        kv = F.kv_bytes(facts, req.context, dtype, balanced=balanced) * reserve
        if entry is not None and (own_head or drafter is not None):
            kv += F.draft_kv_bytes(facts, drafter if not own_head else None, req.context,
                                   dtype) * reserve
        if degree > 1 and F.kv_replicated(facts):
            kv *= degree            # an MLA latent is every rank's whole, not its share
        # Beside the cache, what its backend reserves for the whole context: ManifoldKV's
        # bf16 scratch, every rank's own (`facts.kv_scratch_bytes`).
        beside = overhead + F.kv_scratch_bytes(facts, dtype, req.context, max(degree, 1)) * max(degree, 1)
        short = weights + kv + beside - budget
        offloaded = 0.0
        cache = _expert_cache(req, facts)
        if (short > 0 or (cache and short > -EXPERT_CACHE_MARGIN * budget)) and offloadable > 0:
            if cache:
                # The whole allowance. The plugin's expert cache keeps in VRAM what fits
                # there however much the host is allowed, so a smaller allowance keeps no
                # more in VRAM -- it only leaves the rest on disk. A fit then gives back
                # what the host did not use (`fit.trimmed_allowance`).
                offloaded = min(math.floor(req.offload_gib) * GiB, offloadable)
            else:
                # As much as is needed, in whole GiB, within both the allowance and what
                # can actually be moved.
                offloaded = min(math.ceil(short / GiB) * GiB, req.offload_gib * GiB,
                                offloadable)
        on_disk = 0.0
        if cache and short > offloaded:
            # Past the host allowance, the expert cache leaves experts on disk -- all but a
            # token's worth a layer, its working set in VRAM. Hy4-flash at 2.00bpw on one
            # 16 GiB card: 35 GiB of experts, 16 allowed the host, said out of reach while
            # it serves (2026-12-13).
            experts = facts["bytes"].get("experts", 0)
            hosted = max(offloaded - (facts["bytes"]["vision"] if "vision" in req.offload
                                      and vision else 0), 0)
            k, n = F.top_k(facts), F.routed_experts(facts)
            working = experts * k / n if k and n else experts
            on_disk = min(short - offloaded, max(experts - hosted - working, 0.0))
        est = Estimate(weights, kv, beside, offloaded, budget, on_disk)
        config, notes = _config(name, req, model, quant, facts, slot, degree, vision,
                                dtype, offloaded, ngram_revision,
                                processor or facts.get("processor"), parts, drafter,
                                unprotected=balanced)
        if on_disk:
            notes.append(f"leaves {on_disk / GiB:.1f} GiB of experts on disk, read as they "
                         f"are routed to: the decode estimate says how much slower")
        if dtype != "auto":
            notes.append(f"KV as {dtype}: " + _beside(dtype, candidates))
        if not est.fits:
            notes.append(f"estimated {-est.headroom / GiB:.1f} GiB over the slot's budget")
        candidates.append(Candidate(slot, config, est, notes))
    return sorted(candidates, key=lambda c: (not c.fits, KV_DTYPES.index(
        c.config.option("kv_cache_dtype") or "auto"), c.estimate.offloaded))


def kv_shape(facts: dict, entry: dict | None, drafter: dict | None,
             dtype: str) -> tuple[float, float, int] | None:
    """How the KV grows that a start is judged by: the target's sliding layers, and a
    speculator's beside them -- a drafter of its own, or a head of the model's
    (`facts.drafted_shape`, as `api.app._kv_shape` gives the fit)."""
    if entry is None:
        return F.sliding_shape(facts, dtype)
    own_head = not entry.get("model")
    if not own_head and drafter is None:
        return F.sliding_shape(facts, dtype)
    return F.drafted_shape(facts, None if own_head else drafter, dtype, own_head=own_head)


def _beside(dtype: str, earlier: list[Candidate]) -> str:
    """How a KV dtype stands against the candidates before it that fit: a more precise one
    that also fits is the better choice."""
    fitting = [(c.config.option("kv_cache_dtype") or "auto") for c in earlier if c.fits]
    better = [d for d in fitting if PRECISION[d] > PRECISION[dtype]]
    if better:
        return f"less precise than {better[0]}, which also fits"
    tied = [d for d in fitting if PRECISION[d] == PRECISION[dtype]]
    if tied:
        return f"as precise as {tied[0]}, which also fits"
    return "nothing more precise fits by the estimate"


def _cards(slot: Slot, gpus: Sequence[Gpu]) -> list[Gpu]:
    """The cards an engine of the slot runs on: all of them, or one of like ones."""
    known = {g.index: g for g in gpus}
    cards = [known[i] for i in slot.gpus if i in known]
    return cards[:1] if slot.any_of else cards


def _expert_cache(req: Requirements, facts: dict) -> bool:
    """Whether offloaded experts go to the plugin's expert cache: EXL3 experts, offloaded."""
    return F.exl3(facts) and "experts" in req.offload and facts["bytes"].get("experts", 0) > 0


def _offloadable(req: Requirements, facts: dict, vision: bool) -> float:
    if req.offload_gib <= 0:
        return 0.0
    b = facts["bytes"]
    total = 0.0
    if "experts" in req.offload:
        total += b.get("experts", 0)
    if "vision" in req.offload and vision:
        total += b["vision"]
    return total


def _config(name: str, req: Requirements, model: CatalogueEntry, quant: CatalogueEntry,
            facts: dict, slot: Slot, degree: int, vision: bool, dtype: str,
            offloaded: float, ngram_revision: str | None = None,
            processor: dict | None = None, parts: bool = False,
            drafter: dict | None = None,
            unprotected: bool = False) -> tuple[EngineConfig, list[str]]:
    notes: list[str] = []
    options: dict = {"model": quant.doc["repo"]}
    if req.revision != "main":
        options["revision"] = req.revision
    options["max_model_len"] = req.context
    options["max_num_seqs"] = req.concurrency
    if degree > 1:
        options["tensor_parallel_size"] = degree
    if dtype != "auto":
        options["kv_cache_dtype"] = dtype
    skip = [*(NATIVE_SLIDING if F.turboquant_native_sliding(facts, dtype) else ()),
            *(UNPROTECTED if unprotected else ())]
    if skip:
        options["kv_cache_dtype_skip_layers"] = skip
    if unprotected:
        notes.append("turboquant with no layer protected at 16-bit, its Q/K norms rebalanced "
                     "instead")
    if req.tools and model.doc.get("tool_parser"):
        options["enable_auto_tool_choice"] = True
        options["tool_call_parser"] = model.doc["tool_parser"]
    elif req.tools:
        notes.append("tools wanted, but the catalogue names no tool parser for this model")
    if req.reasoning and model.doc.get("reasoning_parser"):
        options["reasoning_parser"] = model.doc["reasoning_parser"]
    elif req.reasoning:
        notes.append("reasoning wanted, but the catalogue names no reasoning parser")
    if F.multimodal(facts) and not vision:
        options["language_model_only"] = True
    if vision:
        # Images held to a size the profiler reserves for, in the processor's own terms;
        # video and audio off, so images are what it profiles and serves (`inputs.py`).
        pixels = req.max_pixels or inputs.IMAGE_PIXELS
        limit = inputs.image_limit(processor, pixels)
        if limit:
            options["mm_processor_kwargs"] = limit
            notes.append(f"images held to about {pixels / 1e6:.1f} MP "
                         f"({', '.join(f'{k} {v}' for k, v in limit.items())})")
        else:
            notes.append("images at the model's own largest size: its image processor takes "
                         "no limit known here")
        if off := inputs.others_off(processor):
            options["limit_mm_per_prompt"] = off
        options["mm_processor_cache_gb"] = inputs.PROCESSOR_CACHE_GIB
    if offloaded > 0:
        # Per rank, as vLLM takes it: the allowance is the intent's for the whole engine,
        # and a TP=2 start given all of it on each rank pinned twice that (2026-12-11).
        options["cpu_offload_gb"] = max(1, math.floor(offloaded / GiB / max(degree, 1) + 1e-9))
        names = OFFLOAD_PARAMS if parts else OFFLOAD_SEGMENTS
        options["cpu_offload_params"] = [names[f] for f in req.offload
                                         if f != "vision" or vision]
        notes.append(f"offloads {offloaded / GiB:.0f} GiB to host RAM, of the "
                     f"{req.offload_gib:g} allowed"
                     + ("; the expert cache keeps in VRAM what fits, and a fit gives back "
                        "what the host does not use" if _expert_cache(req, facts) else ""))
    if req.concurrency > THROUGHPUT_PAST:
        options["performance_mode"] = "throughput"
    if spec := speculative_config(req, model, drafter):
        options["speculative_config"] = spec
        notes.append(f"drafts {spec.get('num_speculative_tokens')} tokens with "
                     f"{speculator_name(req.speculator)}")
    env = {}
    if F.exl3(facts):
        # The expert cache sizes itself from the KV it must leave room for.
        # With sliding layers, the window a request too: the plugin plans whole requests,
        # a drafter's layers among them (`kv_shape`).
        reserve = F.shaped_reserve(
            kv_shape(facts, speculator_entry(req.speculator, model.doc.get("spec_models")),
                     drafter, dtype), req.context, req.kv_reserve, req.concurrency)
        env["EXL3_KV_RESERVE"] = f"{round(reserve, 3):g}"
        if ngram_revision:
            env[ngram_share.ENV] = ngram_revision
            notes.append(f"n-gram tables from {ngram_revision}, as every revision of the repo")
    budget = "whole box" if slot.id == WHOLE_BOX else slot.name
    return EngineConfig(name=f"{name} @ {budget}", options=options, env=env), notes
