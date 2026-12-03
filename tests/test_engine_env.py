"""What engines inherit: the ambient environment, less what tunes the stack -- unless the
environment declares it meant it."""

from vllm_untwisted.engine.runtime import declared_env


def test_ambient_tuning_is_dropped_and_said():
    base, dropped = declared_env({"PATH": "/bin", "VLLM_DISABLE_COMPILE_CACHE": "1",
                                  "TRITON_CACHE_DIR": "/x", "HF_HOME": "/hf"})
    assert base == {"PATH": "/bin", "HF_HOME": "/hf"}
    assert dropped == ["TRITON_CACHE_DIR", "VLLM_DISABLE_COMPILE_CACHE"]


def test_what_the_environment_declares_passes():
    """The image means its WSL2 pinning and its cache locations; a shell that happens to
    have something else set does not get it through."""
    base, dropped = declared_env({
        "UNTWISTED_ENGINE_ENV": "VLLM_WSL2_ENABLE_PIN_MEMORY, TRITON_CACHE_DIR",
        "VLLM_WSL2_ENABLE_PIN_MEMORY": "1", "TRITON_CACHE_DIR": "/root/.cache/triton",
        "VLLM_DISABLE_COMPILE_CACHE": "1"})
    assert base["VLLM_WSL2_ENABLE_PIN_MEMORY"] == "1"
    assert base["TRITON_CACHE_DIR"] == "/root/.cache/triton"
    assert dropped == ["VLLM_DISABLE_COMPILE_CACHE"]
