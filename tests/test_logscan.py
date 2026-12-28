"""Patterns are checked twice: against single lines, and against a real capture.

The capture is the one that matters. vLLM's log text is not an API, so a bump can
silently stop a pattern matching, and a fact that quietly goes missing is worse than one
that was never harvested.
"""

from pathlib import Path

from vllm_untwisted.engine.logscan import ATTESTED, EXPERTS, FACTS, FLAGS, LogScanner
from vllm_untwisted.engine.state import FailureKind

CAPTURE = Path(__file__).parent / "data" / "vllm-start-qwen3.8-27b.log"

# The startup summary: most of the memory story arrives on one line.
SUMMARY = (
    "(EngineCore pid=1) INFO [gpu_worker.py:804] Free memory on device (15.28/15.51 GiB) "
    "on startup. Desired GPU memory utilization is (0.92, 14.27 GiB). Actual usage is "
    "10.47 GiB for consumed memory (weights + non-torch), 0.79 GiB for peak activation, "
    "and 0.04 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with "
    "`--kv-cache-memory=3031561913` (2.82 GiB) to fit into requested memory, or "
    "`--kv-cache-memory=4121221120` (3.84 GiB) to fully utilize gpu memory. Current kv "
    "cache memory in use is 3.01 GiB."
)


def scan(*lines: str) -> LogScanner:
    s = LogScanner()
    for line in lines:
        s.feed(line)
    return s


def scan_capture() -> LogScanner:
    s = LogScanner()
    with CAPTURE.open() as fh:
        for line in fh:
            s.feed(line)
    return s


def test_the_utilization_ceiling_is_a_ratio_of_two_logged_numbers():
    # A fraction of *total* that must fit within *free*: 15.28/15.51 = 0.985.
    f = scan(SUMMARY).facts
    assert (f["memory_free_gib"], f["memory_total_gib"]) == ("15.28", "15.51")


def test_both_kv_cache_suggestions_are_kept_separately():
    # There are two, they differ, and they bracket what is actually running.
    f = scan(SUMMARY).facts
    assert f["kv_cache_memory_requested"] == "3031561913"
    assert f["kv_cache_memory_full"] == "4121221120"
    assert float(f["kv_cache_requested_gib"]) < float(f["kv_cache_in_use_gib"])
    assert float(f["kv_cache_full_gib"]) > float(f["kv_cache_in_use_gib"])


def test_memory_breakdown_is_harvested():
    f = scan(SUMMARY).facts
    assert f["consumed_memory_gib"] == "10.47"
    assert f["peak_activation_gib"] == "0.79"
    assert f["cudagraph_memory_gib"] == "0.04"


def test_concurrency_and_cache_size_share_one_line():
    f = scan("INFO [kv_cache_utils.py:1883] GPU KV cache size: 172,032 tokens, "
             "Maximum concurrency for 172,032 tokens per request: 1.00x").facts
    assert f["kv_cache_size_tokens"] == "172,032"
    assert f["maximum_concurrency"] == "1.00"


def test_auto_fit_is_visible_so_the_tautology_can_be_detected():
    # --max-model-len auto sets max_model_len *to* the KV capacity, which is what makes
    # a reported 1.00x concurrency a tautology rather than an observation.
    f = scan("INFO Auto-fit max_model_len: reduced from 262144 to 172032 to fit in "
             "available GPU memory (3.01 GiB available for KV cache)").facts
    assert (f["auto_fit_from"], f["auto_fit_to"]) == ("262144", "172032")


def test_every_pattern_fires_across_the_compile_states():
    """No single capture can fire every pattern -- the states are mutually exclusive and
    vLLM reports different lines in each, and two vLLM versions are kept -- so coverage is
    checked against their union. A pattern matching none of them has stopped working."""
    seen: set[str] = set()
    states = set()
    for path in sorted(CAPTURE.parent.glob("vllm-start-*.log")):
        s = LogScanner()
        with path.open() as fh:
            for line in fh:
                s.feed(line)
        seen |= set(s.facts)
        states.add(s.compile_state)

    assert states == {"off", "hit", "populating", "disabled"}, states
    unmatched = [p.keys for p in (*FACTS, *FLAGS, *EXPERTS)
                 if p.provenance == ATTESTED and not any(k in seen for k in p.keys)]
    assert not unmatched, f"patterns stopped matching a real log: {unmatched}"


def test_the_capture_is_a_clean_start():
    # vLLM logs [ERROR] for undocumented processor kwargs and absent ROCm modules, so a
    # classifier that searched for the word would call this successful start a failure.
    assert scan_capture().failure_kind is None


def test_classifies_oom_rather_than_reporting_an_exit_code():
    assert scan("ERROR torch.cuda.OutOfMemoryError: CUDA out of memory.").failure_kind is FailureKind.OOM


def test_classifies_a_busy_port():
    assert scan("OSError: [Errno 98] Address already in use").failure_kind is FailureKind.PORT_IN_USE


def test_first_failure_wins():
    s = scan("ERROR CUDA out of memory", "OSError: Address already in use")
    assert s.failure_kind is FailureKind.OOM


def test_every_pattern_declares_its_provenance():
    assert all(p.provenance in {"attested", "likely", "guessed"}
               for p in (*FACTS, *FLAGS, *EXPERTS))


def test_compile_state_is_read_from_the_log():
    hit = LogScanner()
    with (CAPTURE.parent / "vllm-start-warm-cache.log").open() as fh:
        for line in fh:
            hit.feed(line)
    assert hit.compile_state == "hit"
    assert scan_capture().compile_state == "disabled"
    assert scan("INFO [backends.py:1094] Using cache directory: /c/rank_0_0/backbone "
                "for vLLM's torch.compile").compile_state == "populating"


def test_a_disabled_cache_is_not_evidence_of_a_clean_measurement():
    """The counterintuitive half, and the reason contamination is framed as compilation
    volume rather than as a cache rule.

    This capture has vLLM's compile cache *disabled* and still profiles the inflated
    0.79 GiB, because torch's own caches -- which vLLM does not report on -- were cold at
    the same time. A rule of "trust a start unless it was populating" would have accepted
    it.
    """
    s = scan_capture()
    assert s.compile_state == "disabled"
    assert s.facts["peak_activation_gib"] == "0.79"
    assert float(s.facts["graph_compile_seconds"]) > 8  # a lot of compiling happened


def test_the_two_captures_disagree_about_capacity():
    """Same configuration and card, 14% apart in resolved context.

    The pair is kept because it is the evidence for sizing being contaminated by
    compilation: heavy compiling in one, almost none in the other.
    """
    early = scan_capture().facts
    late = LogScanner()
    with (CAPTURE.parent / "vllm-start-warm-cache.log").open() as fh:
        for line in fh:
            late.feed(line)
    late = late.facts

    assert early["peak_activation_gib"] == "0.79" and late["peak_activation_gib"] == "0.4"
    assert int(late["auto_fit_to"]) > int(early["auto_fit_to"])
    # Same card, same weights: the difference is not the configuration.
    assert early["memory_total_gib"] == late["memory_total_gib"]
    assert early["weights_gib"] == late["weights_gib"]


def scan_file(name: str) -> LogScanner:
    s = LogScanner()
    with (CAPTURE.parent / name).open() as fh:
        for line in fh:
            s.feed(line)
    return s


def test_a_model_that_does_not_compile_is_reported_as_off():
    # The same Qwen3.8 configuration as the 0.28 captures: in 0.34 it does not compile at
    # all, so it has nothing to contaminate its profile with.
    s = scan_file("vllm-start-0.34-uncompiled.log")
    assert s.compile_state == "off"
    assert s.facts["init_engine_seconds"] == "26.67"
    assert "compilation_seconds" not in s.facts
    assert scan("INFO ... compilation_config={'mode': <CompilationMode.NONE: 0>, "
                "'debug_dump_path': None}").compile_state == "off"


def test_the_extensible_cache_is_sized_after_warmup():
    """In 0.34 the profile run's figure is a first guess; the cache is re-sized from what
    is free after graph capture and warmup. Both are kept, and the final one is what the
    token count comes from."""
    f = scan_file("vllm-start-0.34-uncompiled.log").facts
    assert f["available_kv_cache_gib"] == "5.47"          # the profile run's figure
    assert f["kv_extended_gib"] == "4.75"                 # what it was extended to
    assert f["transient_kept_gib"] == "0.45" and f["warmup_peak_gib"] == "0.34"
    assert f["auto_fit_len"] == "262144"


def test_compiling_still_costs_a_cold_start_a_little_cache():
    """The 0.28 contamination, re-measured on 0.34 (2026-12-02): a start that compiles
    still keeps back more for transients than one that loads its compilation, but the
    re-sizing after warmup leaves it under 1% of the cache rather than 14%. Cold is the
    smaller, so a fit measured cold stays true warm."""
    cold = scan_file("vllm-start-0.34-populating.log")
    warm = scan_file("vllm-start-0.34-hit.log")
    assert (cold.compile_state, warm.compile_state) == ("populating", "hit")
    assert float(cold.facts["warmup_peak_gib"]) > float(warm.facts["warmup_peak_gib"])
    c, w = (int(x.facts["kv_cache_size_tokens"].replace(",", "")) for x in (cold, warm))
    assert c < w and (w - c) / w < 0.01


def test_the_expert_cache_reports_where_its_experts_ended_up():
    """The residency line is the one worth most: three tiers, each in GiB and as a share
    of all routed experts, read once placement is final. Host rows the slots emptied stay
    pinned, so a generous --cpu-offload-gb shows up as idle pinned memory."""
    host = scan_file("vllm-start-0.34-experts-host.log").facts
    assert (host["experts_vram_pct"], host["experts_host_pct"], host["experts_disk_pct"]) \
        == ("74", "26", "0")
    assert host["experts_idle_gib"] == "5.04"   # half of the 10 GiB allowed sits unused

    disk = scan_file("vllm-start-0.34-experts-disk.log").facts
    assert (disk["experts_vram_pct"], disk["experts_host_pct"], disk["experts_disk_pct"]) \
        == ("46", "29", "25")
    assert disk["experts_disk_gib"] == "5.62" and disk["experts_idle_gib"] == "0.00"
    # The slots are what VRAM holds, so the two lines agree.
    assert disk["experts_in_vram_pct"] == disk["experts_vram_pct"]
    assert disk["expert_kv_planned_gib"] == "0.85"
    assert (disk["experts_hosted_per_layer"], disk["experts_per_layer"]) == ("90", "256")


def test_a_kv_type_refused_by_the_backend_on_this_card_is_a_kv_refusal():
    from vllm_untwisted.engine.logscan import LogScanner
    from vllm_untwisted.engine.state import FailureKind
    for line in (
        "(EngineCore pid=654) ERROR 12-12 07:59:50 [core.py:1757] ValueError: Selected backend "
        "AttentionBackendEnum.TRITON_ATTN is not valid for this configuration. Reason: "
        "['kv_cache_dtype not supported']",
        "(EngineCore pid=901) ERROR ValueError: FP8 KV cache is not supported by the Triton "
        "attention backend on NVIDIA GeForce RTX 3060 (compute capability 8.6); native FP8 "
        "(fp8e4nv) requires SM89+. Re-run with --kv-cache-dtype bfloat16.",
        # mistral-small-4, refused by vLLM's config validation (the user, 2026-12-16).
        "  Value error, nvfp4 KV cache is not supported with MLA (Multi-head Latent Attention) "
        "backends. Please use a different --kv-cache-dtype (e.g., 'fp8', 'auto', or "
        "'nvfp4_ds_mla' with a sparse MLA backend) for MLA models such as DeepSeek. "
        "[type=value_error, input_value=ArgsKwargs((), {'model_co... 'shutdown_timeout': 0}), "
        "input_type=ArgsKwargs]"):
        s = LogScanner()
        s.feed(line)
        assert s.failure_kind == FailureKind.KV_UNSUPPORTED, line


def test_weights_that_will_not_load_are_said_so():
    from vllm_untwisted.engine.logscan import LogScanner
    from vllm_untwisted.engine.state import FailureKind
    s = LogScanner()
    s.feed('(EngineCore pid=2032) ERROR 12-12 19:05:20 [core.py:1808]   File "/root/.venv/lib/'
           'python3.12/site-packages/vllm/model_executor/models/utils.py", line 485, in load_weights')
    assert s.failure_kind is None                 # a frame: an OOM passes through it too
    s.feed("(EngineCore pid=2032) ERROR 12-12 19:05:20 [core.py:1808] ValueError: There is no "
           "module or parameter named 'model.layers.0.mlp' in Qwen3_5ForCausalLM")
    assert s.failure_kind == FailureKind.WEIGHTS
    oom = LogScanner()
    oom.feed('  File "/x/vllm/model_executor/models/utils.py", line 485, in load_weights')
    oom.feed("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB")
    assert oom.failure_kind == FailureKind.OOM


def test_a_failure_s_line_is_said_without_what_vllm_lists_after_it():
    from vllm_untwisted.engine.logscan import SAID_CHARS, LogScanner
    from vllm_untwisted.engine.state import FailureKind
    s = LogScanner()
    s.feed("(EngineCore pid=1) ERROR ValueError: There is no module or parameter named "
           "'input_ids' in Qwen3_5ForConditionalGeneration. The available parameters belonging "
           "to  (Qwen3_5ForConditionalGeneration) are: " + ", ".join(f"p{i}" for i in range(5000)))
    assert s.failure_kind == FailureKind.WEIGHTS
    assert s.failure_line.endswith("'input_ids' in Qwen3_5ForConditionalGeneration.")
    long = LogScanner()
    long.feed("ERROR ValueError: There is no module or parameter named " + "x" * 5000)
    assert len(long.failure_line) == SAID_CHARS


def test_a_start_s_attention_backend_is_its_language_model_s():
    """What a KV type's workspace cost belongs to, observed per start (the user,
    2026-12-20): the table row of the language model's attention -- not the vision tower's --
    and FlashInfer's own line, whatever the table said."""
    from vllm_untwisted.engine.logscan import LogScanner
    for lines, want in (
        (["(EngineCore pid=1) INFO [utils.py:428]   attention |    30 | TRITON_ATTN "
          "[kv_cache=fp8] | language_model.model.layers.[0-29].self_attn.attn"], "TRITON_ATTN"),
        (["(EngineCore pid=1) INFO [utils.py:428]   attention |    27 | FLASH_ATTN  "
          "              | visual.blocks.[0-26].attn.attn",
          "(EngineCore pid=1) INFO [flashinfer.py:1287] FlashInfer resolved query dtypes: "
          "prefill=torch.bfloat16, decode=torch.bfloat16, decode_backend=xqa, "
          "kv_cache_dtype=torch.uint8, arch=sm120"], "FLASHINFER"),
        (["(EngineCore pid=1) INFO [utils.py:428]   attention |    27 | FLASH_ATTN  "
          "              | visual.blocks.[0-26].attn.attn"], None),
        # The tower and the language model in one backend's row: the row is the model's.
        (["(EngineCore pid=1) INFO [utils.py:415] Backends selected for Qwen3_5MoeForConditionalGeneration (x):",
          "(EngineCore pid=1) INFO [utils.py:415]   attention |    37 | FLASH_ATTN                "
          "| visual.blocks.[0-26].attn.attn, language_model.model.layers.[3-39 (10)].self_attn.attn",
          "(EngineCore pid=1) INFO [utils.py:415]   attention |    30 | GDN_ATTN                  "
          "| language_model.model.layers.[0-38 (30)].linear_attn"], "FLASH_ATTN"),
        # A hybrid's linear layers come first, and have no KV cache: its attention layers'.
        (["(EngineCore pid=1) INFO [utils.py:415]   attention |    30 | GDN_ATTN "
          "| model.layers.[0-38].linear_attn",
          "(EngineCore pid=1) INFO [utils.py:415]   attention |    10 | FLASH_ATTN "
          "| model.layers.[3-39].self_attn.attn"], "FLASH_ATTN"),
        # A drafter's table after the target's, and its FlashInfer line: the target's still
        # (Gemma on Triton, its DFlash drafter on FlashInfer, the user, 2026-12-23).
        (["(EngineCore pid=1) INFO [utils.py:415] Backends selected for Gemma4ForConditionalGeneration (x):",
          "(EngineCore pid=1) INFO [utils.py:415]   attention |    30 | TRITON_ATTN [kv_cache=fp8] "
          "| language_model.model.layers.[0-29].self_attn.attn",
          "(EngineCore pid=1) INFO [utils.py:415] Backends selected for DFlashQwen3ForCausalLM (z):",
          "(EngineCore pid=1) INFO [utils.py:415]   attention |     5 | FLASHINFER [kv_cache=fp8] "
          "| model.layers.[0-4].self_attn.attn",
          "(EngineCore pid=1) INFO [flashinfer.py:1287] FlashInfer resolved query dtypes: "
          "prefill=torch.bfloat16, decode=torch.bfloat16"], "TRITON_ATTN")):
        s = LogScanner()
        for line in lines:
            s.feed(line)
        assert s.facts.get("attention_backend") == want, lines
        if any("DFlash" in line for line in lines):
            assert s.facts.get("draft_attention_backend") == "FLASHINFER"


def test_free_memory_moving_while_vllm_profiles_is_the_cards_not_the_configuration():
    """LFM3-1.7B on dual, its first start: memory let go mid-profile, learned as its 16-bit
    KV refused (the user, 2026-12-28)."""
    line = ("RuntimeError: Worker failed with error 'Error in memory profiling. Initial free "
            "memory 13.95 GiB, current free memory 14.3 GiB. This happens when other processes "
            "sharing the same container release GPU memory while vLLM is profiling'")
    assert scan(line).failure_kind is FailureKind.OCCUPIED
