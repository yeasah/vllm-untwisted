"""What the KV benchmark runs: stacks, models, instruments, and the plans that cross them.

A cell is one engine start (`runner.py`): a stack, a model, a KV dtype, an instrument. A plan
is a list of cells, chosen rather than gridded -- the needle cells take the better part of an
hour each, and the second model gets only the cells that answer something the first cannot.

**The schedule is held fixed across formats.** A greedy run reproduces only under an identical
configuration, and batch shape is part of it: formats of different sizes, left to the
scheduler, run different batches, and the flips that causes are charged to the format. So
every quality instrument pins `max_num_seqs` to what the largest cache (16-bit) holds at that
context on the model's smallest card, and every format runs the same batches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

#: KV dtypes by family. vLLM's own first, in `requirements.KV_DTYPES`' order, then the
#: candidates. `int*_per_token_head` are vLLM's; `manifold_*` are vllm#72859's
#: (ManifoldKV-v2, on 0.30 only, the branch the PR is on).
LADDER = ("auto", "fp8", "turboquant_4bit_nc", "nvfp4")
INT = ("int8_per_token_head",)
#: s4d_2b2b codes four values at once against a 16-shape codebook; 2b2b codes each alone
#: (Lloyd-Max), at the same 2.00 bits -- cheaper to decode, presumably less exact.
MANIFOLD = ("manifold_4b4b", "manifold_s4d_2b2b", "manifold_2b2b")
ALL = LADDER + INT + MANIFOLD


@dataclass(frozen=True)
class Model:
    name: str
    model: str
    revision: str = "main"
    #: Engine options every cell of this model takes -- `tensor_parallel_size` among them,
    #: which takes as many cards at once (`Cell.cards`).
    engine: dict = field(default_factory=dict)
    #: Environment every cell of this model's runner gets: the plugin's expert cache
    #: settings (`EXL3_*`), for a model offloaded rather than split.
    env: dict = field(default_factory=dict)
    #: Depths speed is measured at; the longest is also the context capacity is run at.
    depths: tuple[int, ...] = (4096, 16384, 32768)
    #: `max_num_seqs` by quality instrument: what a 16-bit cache holds at that context.
    seqs: dict = field(default_factory=dict)
    #: The budget capacity is measured at, and its context, where the deepest speed depth
    #: does not fit every format's cache under that budget.
    capacity_util: float = 0.90
    capacity_context: int | None = None
    #: Sequences a capacity cell is configured for: what the appliance sets, a few, rather
    #: than vLLM's 256 -- a backend's per-sequence buffers are part of what it costs.
    capacity_seqs: int = 8
    #: Quality asked through the chat template with thinking off, for a chat-tuned reasoning
    #: model: completing "Answer:" it opens a think block, or a sentence, that the completion
    #: form's stop at a blank line ends before any value is given (Ornith's needles), or it
    #: answers and runs on into prose whose numbers the GSM8K scorer reads (Laguna).
    chat: bool = False


#: Qwen3-4B, bf16: the plugin's history is on it (docs/kv-formats.md there). 7.5 GiB of
#: weights leave a 16 GiB card ~47K tokens of 16-bit cache, so one sequence at 32K.
QWEN3_4B = Model("qwen3-4b", "Qwen/Qwen3-4B",
                 seqs={"gsm8k-0.7k": 64, "gsm8k-8k": 32, "gsm8k-33k": 16,
                       "niah-8k": 4, "niah-32k": 1},
                 capacity_util=0.95, capacity_context=16384)
#: Ornith-1.5-9B at 4.00bpw: hybrid, 8 of its 32 layers full attention, head_dim 256 (a
#: kernel shape Qwen3-4B does not reach), served as the appliance serves -- EXL3, text only.
#: A 16-bit token is 32 KiB, so ~9 GiB of cache holds 8 sequences at 32K.
ORNITH_9B = Model("ornith-9b-4bpw", "yeasah/Ornith-1.5-9B-exl3", revision="4.00bpw",
                  engine={"language_model_only": True},
                  chat=True,
                  depths=(4096, 16384, 32768, 65536, 131072),
                  seqs={"niah-8k": 16, "niah-32k": 8})
#: Laguna-XS-2.1 at 3.00bpw, split across two cards: a sliding-window model (three sliding
#: layers to a full one, window 512) with QK-norm -- whether the rebalancing holds beyond
#: Qwen3-4B, and with sliding layers listed native beside it. A reasoning model, asked in
#: its chat template (completing "Answer:" it runs on past its answer).
LAGUNA_XS = Model("laguna-xs-3bpw", "turboderp/Laguna-XS-2.1-exl3", revision="3.00bpw",
                  engine={"tensor_parallel_size": 2}, chat=True,
                  seqs={"gsm8k-0.7k": 64, "niah-8k": 8, "niah-32k": 8},
                  capacity_util=0.95, capacity_context=32768)
MODELS = {m.name: m for m in (QWEN3_4B, ORNITH_9B, LAGUNA_XS)}

#: Instruments, cheapest first. Quality ones are eager unless a cell says otherwise.
INSTRUMENTS: dict[str, dict] = {
    "capacity": {"instrument": "capacity", "eager": False},
    "speed": {"instrument": "speed", "eager": False, "batches": [1, 4], "decode": 256},
    "gsm8k-0.7k": {"instrument": "gsm8k", "shots": 5, "n": 500, "max_model_len": 2048},
    "gsm8k-8k": {"instrument": "gsm8k", "shots": 42, "n": 500, "max_model_len": 9216},
    "niah-8k": {"instrument": "niah", "ctx": 8192, "trials": 100, "needles": 16,
                "max_model_len": 8704},
    "gsm8k-33k": {"instrument": "gsm8k", "shots": 175, "n": 500, "max_model_len": 34000},
    "niah-32k": {"instrument": "niah", "ctx": 32768, "trials": 100, "needles": 16,
                 "max_model_len": 33280},
    # KL from 16-bit over 8 windows of 24K tokens (`runner.kld`): prefill only, prefix caching
    # off (a cached prefix computes no logprobs), chunks of 1024 so nearly every position reads
    # its history from the cache, and room left beside the cache for a chunk's vocab-wide
    # logprobs, which the profile does not see.
    "kld-24k": {"instrument": "kld", "ctx": 24576, "windows": 8, "topk": 16, "stride": 8,
                "skip": 2048, "max_model_len": 24832, "prefix_caching": False, "util": 0.9,
                "engine": {"max_num_seqs": 1, "max_num_batched_tokens": 1024}},
}
#: Variants that are engine options rather than the runner's.
ENGINE_VARIANTS = ("max_num_seqs", "kv_cache_dtype_skip_layers", "attention_backend")
QUALITY = tuple(k for k, v in INSTRUMENTS.items() if v["instrument"] in ("gsm8k", "niah", "kld"))


@dataclass(frozen=True)
class Cell:
    stack: str
    model: Model
    kv: str
    instrument: str
    #: Variants of the instrument's defaults: `eager`, `native_layers`, or an engine option
    #: (`ENGINE_VARIANTS`).
    variant: tuple = ()

    @property
    def cards(self) -> int:
        return int(self.model.engine.get("tensor_parallel_size") or 1)

    @property
    def key(self) -> str:
        """The cell's name, and its result file's: readable, and unique within a plan."""
        tail = "".join(f"+{k}={_short(v)}" for k, v in self.variant)
        return f"{self.stack}__{self.model.name}__{self.kv}__{self.instrument}{tail}"

    def request(self) -> dict:
        m, spec = self.model, dict(INSTRUMENTS[self.instrument])
        own_engine = spec.pop("engine", {})
        req = {"model": m.model, "revision": m.revision, "kv": self.kv, **spec}
        engine = {**m.engine, **own_engine}
        if self.instrument in m.seqs:
            engine["max_num_seqs"] = m.seqs[self.instrument]
        if spec["instrument"] == "speed":
            req["depths"] = list(m.depths)
            req["max_model_len"] = max(m.depths) + 512
        if spec["instrument"] == "capacity":
            engine["max_num_seqs"] = m.capacity_seqs
            req["util"] = m.capacity_util
            req["max_model_len"] = m.capacity_context or max(m.depths)
        else:
            # The whole card, as the plugin's sweeps ran: vLLM's default of 0.9 leaves
            # Qwen3-4B too little 16-bit cache for one sequence at 32K.
            req.setdefault("util", 1.0)
        for k, v in self.variant:
            if k in ENGINE_VARIANTS:
                engine[k] = v
            else:
                req[k] = v
        if m.chat and spec["instrument"] in ("gsm8k", "niah"):
            req["chat"] = True
        req["engine"] = engine
        return req


def _short(v) -> str:
    if isinstance(v, (list, tuple)):
        return "-".join(map(str, v)) or "none"
    return str(v).lower()


def cells(stack: str, models, kvs, instruments, variant: tuple = ()) -> list[Cell]:
    return [Cell(stack, m, kv, i, variant) for i in instruments for m in models for kv in kvs]


def _order(cs: list[Cell]) -> list[Cell]:
    """Cheapest instrument first, so an early stop leaves a cross-section, not one corner."""
    rank = {k: n for n, k in enumerate(INSTRUMENTS)}
    return sorted(cs, key=lambda c: rank[c.instrument])


def manifold(stack: str = "m030") -> list[Cell]:
    """ManifoldKV against vLLM's formats, on the PR's own stack so every pair is in one build.

    Qwen3-4B gets the whole grid. Ornith-1.5-9B gets what Qwen3-4B cannot say: capacity and
    speed out to 128K, head_dim 256, the strongest needle context, and EXL3 weights -- which
    have moved formats' standings before. Graphs-on GSM8K checks that the eager quality
    figures hold for a backend whose graph path is its own code.
    """
    q, o = [QWEN3_4B], [ORNITH_9B]
    return _order(
        cells(stack, q, ALL, INSTRUMENTS)
        # What a backend's overhead owes to the sequences it is configured for.
        + cells(stack, q, ("auto",) + MANIFOLD, ["capacity"], (("max_num_seqs", 256),))
        + cells(stack, q, ("auto",) + MANIFOLD, ["gsm8k-0.7k", "niah-32k"], (("eager", False),))
        + cells(stack, o, ALL, ["capacity", "speed", "niah-32k"]))


def reference(stack: str = "v035") -> list[Cell]:
    """vLLM's formats on the current stack: what 0.30's capacity and speed figures for them
    are worth today. Quality the plugin's grid already has, on this stack."""
    return _order(cells(stack, [QWEN3_4B, ORNITH_9B], LADDER + INT, ["capacity", "speed"]))


def gate(stack: str = "candidate") -> list[Cell]:
    """The ladder's assumptions on a candidate stack: each rung's capacity and speed (the
    constants in `facts`) and its retrieval where the rungs separate (needles at 32K)."""
    return _order(cells(stack, [QWEN3_4B], LADDER, ["capacity", "speed", "niah-32k"]))


def qkbal(stack: str = "v035") -> list[Cell]:
    """Does folding ManifoldKV's Q/K rebalancing into the norm weights buy what boundary
    protection buys (docs/kv-formats.md, "Boundary layers")? On the current stack, where
    turboquant and nvfp4 are what the appliance serves.

    tq4 with no layers native, with and without it, beside {0} and its stock four; nvfp4 and
    fp8 with and without; `auto` with it, which must change nothing (q.k is preserved) -- the
    check that the rebalancing reached the engine intact. Clamp 4 is ManifoldKV's; 16 lets Q
    take more, since Q is not cached.
    """
    q, none, bal, bal16 = [QWEN3_4B], (("native_layers", []),), (("qk_balance", True),), (("qk_balance", 16),)
    inst = ["gsm8k-0.7k", "niah-32k"]
    tq = "turboquant_4bit_nc"
    return _order(
        cells(stack, q, ("auto", "fp8", "nvfp4", tq), inst)
        + cells(stack, q, ("auto", "fp8", "nvfp4", tq), inst, bal)
        + cells(stack, q, ("nvfp4",), inst, bal16)
        + cells(stack, q, (tq,), inst, none)
        + cells(stack, q, (tq,), inst, none + bal)
        + cells(stack, q, (tq,), inst, none + bal16)
        + cells(stack, q, (tq,), inst, (("native_layers", [0]),))
        # What dropping the boundary layers buys in tokens (the rebalancing changes none).
        + cells(stack, q, (tq,), ["capacity"], none))


def qkrep(stack: str = "v035") -> list[Cell]:
    """`qkbal`'s results that change what the appliance does, replicated before adopting them:
    needles at 32K on a fresh trial draw and with CUDA graphs on -- as served -- and GSM8K's
    whole test set (1319; 500-item cells mislead at p~0.05, the plugin found). nvfp4 with and
    without the rebalancing (needles and GSM8K disagreed), tq4 with no layer native with and
    without it against stock protection, fp8 with and without (the loss nobody can explain),
    and `auto` with it, the check that graphs read the rewritten weights.
    """
    q, tq = [QWEN3_4B], "turboquant_4bit_nc"
    arms = [("auto", ()), ("auto", (("qk_balance", True),)),
            ("fp8", ()), ("fp8", (("qk_balance", True),)),
            ("nvfp4", ()), ("nvfp4", (("qk_balance", True),)),
            (tq, ()), (tq, (("native_layers", []),)),
            (tq, (("native_layers", []), ("qk_balance", True)))]
    draws = {"niah-32k": (("eager", False), ("seed", 20261229)), "gsm8k-0.7k": (("n", 1319),)}
    return _order([Cell(stack, QWEN3_4B, kv, inst, extra + v)
                   for inst, extra in draws.items() for kv, v in arms]
                  # The fork's own rebalancing, engaged by giving up protection: the same
                  # weights as the runner's, so eager it must match that cell item for item.
                  + [Cell(stack, QWEN3_4B, tq, "gsm8k-0.7k",
                          (("n", 1319), ("kv_cache_dtype_skip_layers", ["boundary:0"])))])


def laguna(stack: str = "v035") -> list[Cell]:
    """The rebalancing on a sliding-window model, as the appliance would serve it: turboquant
    with its sliding layers native and stock protection, against the same with protection
    given up (`boundary:0`, the fork's rebalancing at load), and 16-bit. Sparse: the whole
    GSM8K set, needles at 32K, and what each holds.

    And fp8 with its sliding layers quantized or native: vLLM's advice is to keep a hybrid's
    sliding layers native even with fp8, whose per-layer overhead does not amortize over a
    small window -- a speed claim, measured here with capacity beside it, since mixing a
    native group with quantized ones pads pages (turboquant's 0.94x here)."""
    tq, sw = "turboquant_4bit_nc", (("kv_cache_dtype_skip_layers", ["sliding_window"]),)
    unprotected = (("kv_cache_dtype_skip_layers", ["sliding_window", "boundary:0"]),)
    arms = [("auto", ()), (tq, sw), (tq, unprotected)]
    fp8 = [("fp8", ()), ("fp8", sw)]
    extra = {"gsm8k-0.7k": (("n", 1319),), "niah-32k": (), "capacity": ()}
    return _order([Cell(stack, LAGUNA_XS, kv, inst, extra[inst] + v)
                   for inst in extra for kv, v in arms]
                  + [Cell(stack, LAGUNA_XS, kv, "capacity", v) for kv, v in fp8]
                  + [Cell(stack, LAGUNA_XS, kv, "speed", v) for kv, v in arms + fp8])


def mkvplug(stack: str = "mkv035") -> list[Cell]:
    """ManifoldKV as its author's out-of-tree plugin (riceharvest/manifold-kv), on the fork's
    0.35 with nothing patched -- the form it would be carried in. `auto` beside it, which must
    match `v035`'s item for item (the plugin touches nothing but its own dtypes); the three
    presets on GSM8K and on 32K needles with CUDA graphs on, as served (2-bit lost 2.6-3.4 to
    graphs on the PR's 0.30 branch, whose store path differs); capacity and speed."""
    q, graphs = [QWEN3_4B], (("eager", False),)
    return _order(cells(stack, q, ("auto",) + MANIFOLD, ["gsm8k-0.7k"])
                  + cells(stack, q, ("auto",) + MANIFOLD, ["niah-32k"], graphs)
                  + cells(stack, q, MANIFOLD, ["capacity", "speed"]))


#: ManifoldKV's other presets (a00f55d): the recommended 4b_s4d2b; the asymmetric modes,
#: three of them at one size (108 bytes a head a token at head_dim 128: 4b2b, 4b_s4d2b, 3b3b)
#: so asymmetry and S4D are measured at equal cost; the step between and below; the 5-bit top.
#: The 1-bit pair has no backend of its own in the plugin: whether it starts at all.
MANIFOLD_LADDER = ("manifold_4b_s4d2b", "manifold_4b2b", "manifold_3b3b", "manifold_4b3b",
                   "manifold_3b2b", "manifold_5b4b_fp16", "manifold_5b5b_fp16")
MANIFOLD_1BIT = ("manifold_1b1b", "manifold_2b1b")


def mkvladder(stack: str = "mkv5") -> list[Cell]:
    """Which of ManifoldKV's presets earn a rung, and where (docs/kv-formats.md). On the
    pinned plugin's stack, so `auto` and 4b4b pair with what `mkvplug` measured there."""
    q, graphs = [QWEN3_4B], (("eager", False),)
    return _order(cells(stack, q, MANIFOLD_LADDER, ["capacity", "speed", "gsm8k-0.7k"])
                  + cells(stack, q, MANIFOLD_LADDER, ["niah-32k"], graphs)
                  + cells(stack, q, MANIFOLD_1BIT, ["gsm8k-0.7k"]))


def kldplan(stack: str = "mkv5") -> list[Cell]:
    """KL from 16-bit for every format the ladder has or might: vLLM's, and all of
    ManifoldKV's servable presets -- the resolving power task scores lack near the top. On
    Qwen3-4B bf16, and on Ornith-1.5-9B as served (EXL3 4.00bpw): weight quantization has
    moved formats' standings before. Beside them, 16-bit on other kernels (the floor kernels
    alone leave), fp8 off FlashInfer, and the FlashInfer formats with Q/K rebalancing --
    whether layer 0's outlier K channel is part of fp8's divergence, which e4m3's relative
    error says it should not be."""
    every = ("auto", "fp8", "int8_per_token_head", "turboquant_4bit_nc", "nvfp4", *MANIFOLD,
             *MANIFOLD_LADDER)
    extra = [("auto", (("attention_backend", "TRITON_ATTN"),)),
             ("auto", (("attention_backend", "FLASHINFER"),)),
             ("fp8", (("attention_backend", "TRITON_ATTN"),)),
             ("fp8", (("qk_balance", True),)),
             ("fp8", (("qk_balance", True), ("attention_backend", "TRITON_ATTN"))),
             ("nvfp4", (("qk_balance", True),))]
    out = []
    for m in (QWEN3_4B, ORNITH_9B):
        out += cells(stack, [m], every, ["kld-24k"])
        out += [Cell(stack, m, kv, "kld-24k", v) for kv, v in extra]
    return out


#: GigaKV, ManifoldKV renamed (riceharvest/gigakv, 2027-01-01), whose `giga_*` dtypes came
#: with new 4- and 5-bit codebooks: the presets `mkvplug` measured, and 5b5b -- each
#: rung's, then -- beside `auto` on the pinned stack, and KL for the rungs on both models.
GIGA = ("giga_4b4b", "giga_s4d_2b2b", "giga_2b2b")


def gigaplan(stack: str = "giga1") -> list[Cell]:
    q, graphs = [QWEN3_4B], (("eager", False),)
    top = GIGA + ("giga_5b5b",)
    return _order(cells(stack, q, ("auto",) + top, ["gsm8k-0.7k"])
                  + cells(stack, q, ("auto",) + top, ["niah-32k"], graphs)
                  + cells(stack, q, top, ["capacity", "speed"])
                  + cells(stack, [QWEN3_4B, ORNITH_9B],
                          ("auto", "giga_5b5b", "giga_4b4b", "giga_2b2b"), ["kld-24k"]))


PLANS = {"giga": gigaplan, "manifold": manifold, "mkvplug": mkvplug, "mkvladder": mkvladder, "kld": kldplan, "reference": reference, "gate": gate, "qkbal": qkbal,
         "qkrep": qkrep, "laguna": laguna}


def plan(name: str, stack: str | None = None) -> list[Cell]:
    fn = PLANS[name]
    cs = fn(stack) if stack else fn()
    keys = [c.key for c in cs]
    assert len(keys) == len(set(keys)), "a plan names each cell once"
    return cs


def same_request(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
