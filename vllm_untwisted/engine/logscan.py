"""Read vLLM's startup log for two things: why it failed, and what it measured.

The failure half is not optional. vLLM reports its interesting failures rather than
raising them, so an exit code alone cannot separate an OOM at profile time from a
checkpoint that was never there. It also logs `[ERROR]` for things that are not errors
at all -- undocumented processor kwargs, absent ROCm modules -- so classification has to
be specific patterns rather than a search for the word.

The measurement half is the more valuable one and easy to miss. An engine start costs a
whole process launch, and while it starts vLLM prints numbers no amount of `config.json`
arithmetic can produce: free versus total memory, where the memory actually went, the
KV cache it got, and how long each phase took. Harvesting those makes every launch a
tier-2 measurement instead of only a launch.

Patterns carry their provenance. Most are now `attested` against a real capture
(Qwen3.8-27B EXL3 3.00bpw, turboquant KV, fork v0.28.0, 2026-09-07; and the fork's 0.34
with its extensible KV cache, 2026-12-02) kept as `tests/data/`. vLLM's log text is not an API, so `python -m vllm_untwisted.calibrate <log>`
re-checks the table against any capture and reports what stopped matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from vllm_untwisted.engine.state import FailureKind

ATTESTED = "attested"   # matched against a real capture kept in tests/data/
LIKELY = "likely"       # standard library or framework text, not seen here
GUESSED = "guessed"     # plausible shape, never checked


@dataclass(frozen=True, slots=True)
class Pattern:
    #: One key per capture group, in order.
    keys: tuple[str, ...]
    regex: re.Pattern[str]
    provenance: str


def _p(keys: str, pattern: str, provenance: str = ATTESTED) -> Pattern:
    return Pattern(tuple(keys.split()), re.compile(pattern), provenance)


#: The startup summary. One line carries most of the memory story, which is why several
#: patterns read the same sentence:
#:
#:   Free memory on device (15.28/15.51 GiB) on startup. Desired GPU memory utilization
#:   is (0.92, 14.27 GiB). Actual usage is 10.47 GiB for consumed memory (weights +
#:   non-torch), 0.79 GiB for peak activation, and 0.04 GiB for CUDAGraph memory.
#:   Replace gpu_memory_utilization config with `--kv-cache-memory=3031561913` (2.82
#:   GiB) to fit into requested memory, or `--kv-cache-memory=4121221120` (3.84 GiB) to
#:   fully utilize gpu memory. Current kv cache memory in use is 3.01 GiB.
FACTS: tuple[Pattern, ...] = (
    # The ceiling on --gpu-memory-utilization is the ratio of these two: a fraction of
    # *total* that must fit within *free*. The gap is driver and context overhead.
    _p("memory_free_gib memory_total_gib",
       r"Free memory on device \(([\d.]+)/([\d.]+)\s*GiB\)"),
    _p("gpu_memory_utilization gpu_memory_budget_gib",
       r"Desired GPU memory utilization is \(([\d.]+),\s*([\d.]+)\s*GiB\)"),
    _p("consumed_memory_gib", r"Actual usage is ([\d.]+)\s*GiB for consumed memory"),
    # The transient the profiler *does* see. It does not vary with cached context, which
    # is why a config can pass here and still OOM mid-session.
    _p("peak_activation_gib", r"([\d.]+)\s*GiB for peak activation"),
    _p("cudagraph_memory_gib", r"([\d.]+)\s*GiB for CUDAGraph memory"),
    # Two suggestions, not one, and they bracket what is actually running. Neither is
    # safe to apply blindly -- see docs/design.md.
    _p("kv_cache_memory_requested kv_cache_requested_gib",
       r"--kv-cache-memory=(\d+)`?\s*\(([\d.]+)\s*GiB\) to fit into requested"),
    _p("kv_cache_memory_full kv_cache_full_gib",
       r"--kv-cache-memory=(\d+)`?\s*\(([\d.]+)\s*GiB\) to fully utilize"),
    _p("kv_cache_in_use_gib", r"Current kv cache memory in use is ([\d.]+)\s*GiB"),

    _p("available_kv_cache_gib", r"Available KV cache memory:\s*([\d.]+)\s*GiB"),
    _p("kv_cache_size_tokens", r"GPU KV cache size:\s*([\d,]+)\s*tokens"),
    # What a sliding-window layer holds beyond its window: the tokens in flight
    # (`SlidingWindowSpec.max_admission_blocks_per_request`). vLLM's own text
    # (`config/scheduler.py`), but in none of the captures here: the fitter takes vLLM's
    # default for the card without it (`fit.default_batched_tokens`).
    _p("max_num_batched_tokens", r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)",
       LIKELY),
    # Lazy, not [^\d]*: the label and value are separated by the request size --
    # "Maximum concurrency for 172,032 tokens per request: 1.00x".
    _p("maximum_concurrency", r"Maximum concurrency.*?([\d.]+)x"),
    # `--max-model-len auto` in action. When this fires, max_model_len was set *to* the
    # KV capacity, which makes a reported concurrency of 1.00x a tautology.
    _p("auto_fit_from auto_fit_to",
       r"Auto-fit max_model_len: reduced from (\d+) to (\d+)"),
    # 0.34 settles the length after warmup and says what it settled on either way.
    _p("auto_fit_len", r"Auto-fit max_model_len: using max_model_len=(\d+)"),
    # With that refusal, what would have fitted instead.
    _p("estimated_max_model_len",
       r"the estimated maximum model length is (\d+)", LIKELY),
    # 0.34's extensible KV cache: the profile run gives a first figure, then the cache is
    # re-sized from what is free *after* graph capture and warmup, keeping back what warmup
    # showed transients actually take. These are the numbers the final cache came from;
    # `available_kv_cache_gib` above is only the profile run's.
    _p("warmup_free_gib kv_committed_gib transient_kept_gib warmup_peak_gib",
       r"Memory after warmup: ([\d.]+)\s*GiB free, ([\d.]+)\s*GiB committed to the KV "
       r"cache, ([\d.]+)\s*GiB kept for transient activations \(([\d.]+)\s*GiB allocated "
       r"at peak"),
    _p("kv_extended_blocks kv_extended_gib",
       r"Extended KV cache to (\d+) blocks \(([\d.]+)\s*GiB\)"),
    # Hybrid models force a large attention block so the mamba page size matches. This
    # is the floor on granularity for anything that works in blocks.
    _p("attention_block_size", r"Setting attention block size to (\d+)\s*tokens"),

    # Phase timings. Startup cost is the appliance's dominant UX cost with one engine,
    # and vLLM already breaks it down -- no instrumentation needed, just reading.
    _p("weights_gib weight_load_seconds",
       r"Model loading took ([\d.]+)\s*GiB memory and ([\d.]+)\s*seconds"),
    _p("dynamo_seconds", r"Dynamo bytecode transform time:\s*([\d.]+)\s*s"),
    _p("compile_warmup_seconds",
       r"torch\.compile and initial profiling/warmup run together took ([\d.]+)\s*s"),
    # With the cache enabled these are reported separately; disabled, they are merged
    # into the line above. A comparison across states has to handle both shapes.
    _p("compile_seconds", r"torch\.compile took ([\d.]+)\s*s in total"),
    _p("profiling_warmup_seconds", r"Initial profiling/warmup run took ([\d.]+)\s*s"),
    _p("graph_compile_seconds",
       r"Compiling a graph for compile range \([^)]*\) takes ([\d.]+)\s*s"),
    # Without the compilation figure when nothing compiled.
    _p("init_engine_seconds compilation_seconds",
       r"init engine .*?took ([\d.]+)\s*s(?: \(compilation: ([\d.]+)\s*s\))?"),
    _p("graph_capture_seconds graph_capture_gib",
       r"Graph capturing finished in (\d+)\s*secs, took ([\d.]+)\s*GiB"),
    _p("checkpoint_gib", r"Checkpoint size:\s*([\d.]+)\s*GiB"),
)

#: Which of the three compile-cache states a start was in. vLLM says so explicitly, and
#: it matters because the profiling run that sizes the KV cache shares a process with
#: compilation -- see docs/design.md. A start that *populates* the cache also collects
#: AOT artifacts during the warmup run and profiles a larger transient.
FLAGS: tuple[Pattern, ...] = (
    # Nothing compiles: the configuration turned it off, or the model does not support it
    # (0.34's breakable CUDA graphs turn it off for Qwen3.5-family models by default).
    _p("compile_off", r"(`torch\.compile` is turned on, but the model|"
       r"'mode': <CompilationMode\.NONE)"),
    _p("compile_cache_disabled", r"(vLLM's torch\.compile cache is disabled)"),
    _p("compile_cache_populating", r"Using cache directory: (\S+) for vLLM's torch\.compile"),
    _p("compile_cache_hit", r"Directly load AOT compilation from path (\S+)"),
    _p("compile_artifacts_bytes", r"collected artifacts: .*?([\d]+) bytes total"),
)

#: The plugin's expert cache, on whenever experts are offloaded (`cpu_offload_params`
#: experts with `cpu_offload_gb`). Experts end up in three tiers -- VRAM slots, pinned host
#: rows, and the checkpoint on disk, read on use -- and how they split is the larger part
#: of how such an engine performs, settled only once the KV cache is sized. Attested
#: against two starts of Qwen3.6-35B-A3B EXL3 on one 16 GiB card (plugin 2026-12-02): one
#: whose host rows end up holding everything VRAM does not, one that spills to disk.
EXPERTS: tuple[Pattern, ...] = (
    # Where they all ended up: the near-final line, and the one worth most.
    _p("experts_vram_gib experts_vram_pct experts_host_gib experts_host_pct "
       "experts_pinned_gib experts_spare_gib experts_idle_gib experts_disk_gib experts_disk_pct",
       r"expert placement: VRAM ([\d.]+)\s*GiB \((\d+)%\), host RAM ([\d.]+)\s*GiB "
       r"\((\d+)%\) in ([\d.]+)\s*GiB pinned \(([\d.]+)\s*GiB of spare rows to swap "
       r"through, ([\d.]+)\s*GiB idle\), disk ([\d.]+)\s*GiB \((\d+)%\)"),
    # The VRAM slots: placed after the KV cache when it is extensible, before it otherwise.
    _p("expert_slots_per_layer moe_layers expert_slots_mib experts_in_vram_pct",
       r"expert cache: (\d+) slots per layer over (\d+) layers (?:placed after the KV "
       r"cache )?\((\d+) MiB\), (\d+)% of experts in VRAM"),
    # What KV was planned at before the slots took the rest -- the reserve at work.
    _p("expert_kv_planned_gib expert_slot_room_gib",
       r"expert cache: slots are placed after the KV cache is sized; (?:KV is planned at "
       r"its reserve,|--max-model-len auto plans KV at) ([\d.]+)\s*GiB.*?([\d.]+)\s*GiB "
       r"stay free for slots"),
    # Host rows: as many experts a layer as --cpu-offload-gb allows, and what that leaves
    # for disk (or, with the disk tier off, VRAM) before the slots take their share.
    _p("experts_hosted_per_layer experts_per_layer experts_hosted_gib experts_offloadable_gib "
       "experts_left_gib",
       r"cpu-offload: hosting (\d+) of (\d+) experts per layer[^,]*, ([\d.]+) of "
       r"([\d.]+)\s*GiB; ([\d.]+)\s*GiB"),
    _p("offloaded_gib offloaded_tensors",
       r"cpu-offload: ([\d.]+)\s*GiB of EXL3 weights in (\d+) tensors across \d+ layers "
       r"offloaded"),
    # Dense weights the allowance hosted first -- a vision tower, say -- which the expert
    # layers' own lines never count: part of what the allowance is spent on (`fit.trim`).
    # The plugin's text; in no capture here, whose models offload experts alone.
    _p("offloaded_dense_gib",
       r"offloaded to host memory, after ([\d.]+)\s*GiB of non-EXL3 weights", LIKELY),
    _p("staging_window_mib", r"cpu-offload: (?:\d+ x )?(\d+) MiB prefill staging window"),
    _p("embedding_host_gib", r"Token embedding \S+ on host: ([\d.]+)\s*GiB pinned"),
    # Never seen here: what the plugin says when offload turned out unnecessary, and when
    # the reserve left no room for slots at all.
    _p("experts_all_in_vram",
       r"expert cache: every offloaded expert fits in VRAM \((\d+) slots per layer", LIKELY),
    _p("expert_cache_no_slots", r"expert cache: (no VRAM left for slots)", LIKELY),
)

#: The attention backend a start's language model got, as vLLM's table of backends says --
#: "attention |    30 | TRITON_ATTN [kv_cache=fp8] | language_model.model.layers..." -- not
#: its vision tower's (Qwen3.6's "visual.blocks" rows). And FlashInfer's own line, which a
#: start that took it prints whatever the table said: what a KV type's workspace cost belongs
#: to (`fit.backend_costs`), observed per start rather than known -- the next vLLM may give a
#: KV type another backend (the user, 2026-12-20).
ATTENTION_ROW = re.compile(r"\battention\s*\|\s*\d+\s*\|\s*([A-Z][A-Z0-9_]*)[^|]*\|\s*(.+?)\s*$")
FLASHINFER_RESOLVED = re.compile(r"FlashInfer resolved query dtypes")
#: The head of a model's table of backends selected: one for the target, one for a drafter.
BACKENDS_TABLE = re.compile(r"Backends selected for ")
VISION_MODULES = re.compile(r"visual|vision|vit\.", re.I)
def vision_only(modules: str) -> bool:
    """Whether a row of backends selected is a vision tower's alone: one backend's row lists
    every module on it -- Qwen3.6's FLASH_ATTN row its tower first, then its language
    model's attention layers, and the row was passed over as the tower's (2026-12-24)."""
    return all(VISION_MODULES.search(m) for m in re.split(r",\s*(?![^\[]*\])", modules) if m)


#: A hybrid's linear layers' backends: no KV cache, so not what a KV type's cost is of --
#: and listed first, ahead of its attention layers' (Qwen3.6's GDN, LFM3's short convs).
LINEAR_BACKENDS = re.compile(r"GDN|SHORT_CONV|MAMBA|LINEAR|CONV", re.I)


#: Failure signatures, most specific first -- the first match wins.
FAILURES: tuple[tuple[Pattern, FailureKind], ...] = (
    # A write to a full disk -- vLLM's compile cache, Triton's, a download -- before it was
    # healthy: gemma-4-31B's fp8 and nvfp4 starts exited "with code 1", and were learned
    # refused, where the box's disk had filled (the user, 2026-12-14). First: whatever else
    # it set off is not what failed.
    (_p("disk_full", r"No space left on device|\[Errno 28\]|ENOSPC", LIKELY),
     FailureKind.DISK_FULL),
    # vLLM choosing an attention backend: "Selected backend AttentionBackendEnum.TRITON_ATTN
    # is not valid for this configuration. Reason: ['kv_cache_dtype not supported']" --
    # gemma-4-26B-A4B with turboquant on a 3060 (the user's log, 2026-12-12) -- and the
    # plugin's own word for it.
    # And the backend's own refusal, by the card: "FP8 KV cache is not supported by the
    # Triton attention backend on NVIDIA GeForce RTX 3060 (compute capability 8.6); native
    # FP8 (fp8e4nv) requires SM89+" -- gemma-4-26B on a 3060, where Qwen4's backend takes
    # fp8 (the user, 2026-12-12): what a refusal is learned against, model and card.
    # And vLLM's config validation, before any backend is chosen: "nvfp4 KV cache is not
    # supported with MLA (Multi-head Latent Attention) backends" -- mistral-small-4
    # (the user, 2026-12-16).
    (_p("kv_unsupported", r"kv_cache_dtype not supported|no attention backend takes "
        r"kv_cache_dtype|KV cache is not supported (?:by the \S+ attention backend|with \S+)",
        LIKELY), FailureKind.KV_UNSUPPORTED),
    # vLLM's check of free memory against the budget before it loads anything
    # (`v1/worker/utils.py`): not the configuration's fault. Read from its source.
    (_p("occupied", r"reduce GPU memory used by other processes", LIKELY),
     FailureKind.OCCUPIED),
    # And its profiling, finding the cards' free memory moved under it: "Error in memory
    # profiling. Initial free memory 13.95 GiB, current free memory 14.3 GiB" -- memory let
    # go mid-profile, a stopped engine's as often as not; LFM3-1.7B on dual, learned as its
    # 16-bit KV refused (the user, 2026-12-28). The cards' state then, not the configuration.
    (_p("profiling_moved", r"Error in memory profiling", LIKELY), FailureKind.OCCUPIED),
    # vLLM's weight loader, finding a tensor it has no place for or missing one it needs:
    # a download stopped part way read as whole said only "exited with code 1" (2026-12-12).
    # Its messages, not the traceback's frames: an out-of-memory error raised while loading
    # passes through load_weights too, and the first failure seen is the one kept.
    (_p("weights", r"There is no module or parameter named|Following weights were not "
        r"initialized from checkpoint", LIKELY), FailureKind.WEIGHTS),
    (_p("cuda_oom", r"torch\.(?:cuda\.)?OutOfMemoryError|CUDA out of memory", LIKELY),
     FailureKind.OOM),
    # vLLM checks an explicit max_model_len against the cache it got -- in 0.34 again
    # after warmup -- and refuses to start rather than serve less. Read from its source;
    # the capital T is the one an earlier guess missed.
    (_p("no_kv_cache", r"No available memory for the cache blocks|"
        r"To serve at least one request|Cannot auto-fit max_model_len", LIKELY),
     FailureKind.NO_KV_CACHE),
    (_p("port_in_use", r"[Aa]ddress already in use|EADDRINUSE", LIKELY),
     FailureKind.PORT_IN_USE),
    (_p("model_not_found",
        r"RepositoryNotFoundError|does not appear to have a file named|"
        r"No such file or directory.*?config\.json", LIKELY), FailureKind.MODEL_NOT_FOUND),
)

#: For calibration only. Deliberately broad, and deliberately not a classifier: vLLM
#: emits [ERROR] for benign things, so this exists to show a human what a table did not
#: claim, never to decide that a start failed.
INTERESTING = re.compile(r"error|traceback|exception|fail|out of memory", re.I)


#: What a failure's line is cut to, said as a start's outcome.
SAID_CHARS = 400
#: Where vLLM's own messages go on past what is worth saying: its weight loader lists every
#: parameter of the model after "The available parameters ... are:", on the same line.
_PAST = re.compile(r"\s*The available parameters\b")


def said(line: str) -> str:
    """A failure's line as a start's outcome says it: up to where vLLM goes on listing,
    and no longer than `SAID_CHARS` -- one named every parameter of Qwen3_5 on its line."""
    text = _PAST.split(line.strip(), maxsplit=1)[0]
    return text if len(text) <= SAID_CHARS else text[:SAID_CHARS - 1] + "…"


class LogScanner:
    """Fed one line at a time as the engine runs. Cheap enough to leave on always."""

    def __init__(self) -> None:
        self.facts: dict[str, str] = {}
        self.failure_kind: FailureKind | None = None
        self.failure_line: str | None = None
        #: Tables of backends selected seen so far: the target's, then a drafter's.
        self._tables = 0

    @property
    def compile_state(self) -> str:
        """`off`, `hit`, `populating`, `disabled`, or `unknown`.

        Reported rather than judged. A populating start is known to profile a larger
        transient, but `disabled` is **not** therefore safe: a disabled start on a box
        where torch's own caches were also cold profiled the same inflated value. What
        the state cannot tell us is how much compiling happened below vLLM, so this
        identifies the one case we can name and leaves the rest to the measurement
        protocol. `off` is the one state with nothing to contaminate the profile.
        """
        if "compile_off" in self.facts:
            return "off"
        if "compile_cache_hit" in self.facts:
            return "hit"
        if "compile_cache_populating" in self.facts:
            return "populating"
        if "compile_cache_disabled" in self.facts:
            return "disabled"
        return "unknown"

    def _backend(self, line: str) -> None:
        # One table of backends selected a model: the target's first, a drafter's after it.
        # Gemma's on TRITON_ATTN, its DFlash drafter's on FlashInfer -- whose line said the
        # whole start was FlashInfer's (the user, 2026-12-23).
        if BACKENDS_TABLE.search(line):
            self._tables += 1
            return
        if FLASHINFER_RESOLVED.search(line):
            # FlashInfer's own word: the target's where its table named nothing of its
            # language model, else a drafter's, which its table says.
            self.facts.setdefault("attention_backend", "FLASHINFER")
        elif (m := ATTENTION_ROW.search(line)) and not vision_only(m.group(2)) \
                and not LINEAR_BACKENDS.search(m.group(1)):
            key = "attention_backend" if self._tables <= 1 else "draft_attention_backend"
            self.facts.setdefault(key, m.group(1))

    def feed(self, line: str) -> None:
        self._backend(line)
        for pat in (*FACTS, *FLAGS, *EXPERTS):
            if pat.keys[0] in self.facts:
                continue  # first occurrence wins; a restart makes a new scanner
            if m := pat.regex.search(line):
                for key, value in zip(pat.keys, m.groups(), strict=False):
                    if value is not None:
                        self.facts[key] = value
        if self.failure_kind is None:
            for pat, kind in FAILURES:
                if pat.regex.search(line):
                    self.failure_kind, self.failure_line = kind, said(line)
                    break
