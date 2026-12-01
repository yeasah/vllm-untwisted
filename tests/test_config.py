"""The storage shape has to survive the invocations it is replacing."""

import pytest
import yaml

from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.engine.config import options_from_args

# Straight out of ~/ckpt/run-qwen3.8-27b.sh: a JSON value with embedded quotes, which is
# the case that breaks any scheme storing the invocation as a string and re-splitting it.
KV_TRANSFER = '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both"}'


def cfg(*args: str, **kw) -> EngineConfig:
    return EngineConfig(name="t", options={"model": "Qwen3.8-27B-exl3-3.00bpw-bq",
                                           **options_from_args(list(args))}, **kw)


def test_json_values_become_maps():
    assert cfg("--kv-transfer-config", KV_TRANSFER).option("kv_transfer_config") == {
        "kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}


def test_multi_valued_flags_become_lists():
    assert cfg("--cudagraph-capture-sizes", "1", "2", "4").option(
        "cudagraph_capture_sizes") == [1, 2, 4]
    assert cfg("--kv-cache-dtype-skip-layers", "sliding_window", "boundary:0").option(
        "kv_cache_dtype_skip_layers") == ["sliding_window", "boundary:0"]


def test_values_are_typed_only_where_that_is_lossless():
    c = cfg("--max-num-seqs", "4", "--gpu-memory-utilization", "0.97",
            "--revision", "3.00", "--max-model-len", "auto")
    assert c.option("max_num_seqs") == 4
    assert c.option("gpu_memory_utilization") == 0.97
    # As a float this would render 3.0 and name a different branch.
    assert c.option("revision") == "3.00"
    assert c.option("max_model_len") == "auto"


def test_both_value_syntaxes_read_the_same():
    # Both appear in the same script, which is why editing rendered text was never safe.
    assert cfg("--kv-cache-memory=1323302912").options == cfg(
        "--kv-cache-memory", "1323302912").options


def test_switches_and_negations():
    c = cfg("--enable-prefix-caching", "--no-enable-chunked-prefill")
    assert c.option("enable_prefix_caching") is True
    assert c.option("enable_chunked_prefill") is False


def test_a_negative_number_is_a_value_not_a_flag():
    assert cfg("--seed", "-1").option("seed") == -1


def test_a_value_with_no_option_is_refused():
    with pytest.raises(ValueError):
        options_from_args(["stray", "--max-num-seqs", "1"])


def test_with_options_sets_and_removes_in_either_spelling():
    c = cfg("--gpu-memory-utilization", "0.88", "--max-model-len", "auto")
    out = c.with_options(**{"gpu-memory-utilization": 0.97}, max_model_len=None)
    assert out.option("gpu_memory_utilization") == 0.97
    assert out.option("max_model_len") is None
    assert "gpu-memory-utilization" not in out.options  # one key, not two spellings


def test_render_is_a_vllm_config_file_and_reads_back():
    c = cfg("--kv-transfer-config", KV_TRANSFER, "--cudagraph-capture-sizes", "1", "2",
            "--revision", "3.00",
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            launcher=("python", "-m", "vllm.entrypoints.openai.api_server"))
    text = c.render()
    # What vLLM reads: header comments are invisible to it.
    assert yaml.safe_load(text) == c.options
    assert text.splitlines()[0] == "# env: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    back = EngineConfig.from_yaml("t", text)
    assert (back.options, back.env, back.launcher) == (c.options, c.env, c.launcher)


def test_a_recipe_reads_as_written():
    """The form configurations are shared in now: a plugin recipe, pasted."""
    recipe = """\
model: 'turboderp/gemma-4-26B-A4B-it-exl3'
revision: '4.10bpw'
max_model_len: auto
max_num_seqs: 4
enable_auto_tool_choice: yes
kv_cache_dtype: fp8
cpu_offload_params:
 - visual
 - experts
mm_processor_kwargs: '{"max_pixels": 1048576}'
"""
    c = EngineConfig.from_yaml("gemma", recipe)
    assert c.model == "turboderp/gemma-4-26B-A4B-it-exl3"
    assert c.option("enable_auto_tool_choice") is True
    assert c.option("cpu_offload_params") == ["visual", "experts"]
    assert yaml.safe_load(c.render()) == yaml.safe_load(recipe)


def test_a_configuration_names_a_model():
    with pytest.raises(ValueError):
        EngineConfig(name="t", options={"max_num_seqs": 1})


def test_port_is_the_supervisors_to_assign():
    with pytest.raises(ValueError):
        cfg("--port", "8000")


def test_the_engine_is_handed_the_file_loopback_and_a_port_and_nothing_else():
    assert cfg("--max-num-seqs", "1").argv(8000, "/run/c.yaml") == [
        "vllm", "serve", "--config", "/run/c.yaml", "--host", "127.0.0.1", "--port", "8000"]


def test_a_stored_host_cannot_expose_the_engine():
    """vLLM ranks the command line above the config file, and the loopback bind is on
    the command line -- so a config asking for every interface does not get it."""
    argv = cfg("--host", "0.0.0.0").argv(8000, "/run/c.yaml")
    assert argv[argv.index("--config") + 2:] == ["--host", "127.0.0.1", "--port", "8000"]


def test_env_is_part_of_the_configuration():
    # PYTORCH_CUDA_ALLOC_CONF has to be set before the torch import, so it belongs to
    # the config rather than to whatever the manager happened to inherit.
    c = cfg(env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    assert EngineConfig.from_doc("t", c.to_doc()).env == c.env
