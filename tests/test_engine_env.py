"""What engines inherit: the ambient environment, less what tunes the stack -- unless the
environment declares it meant it."""

from vllm_untwisted.engine.runtime import declared_env


def test_ambient_tuning_is_dropped_and_said():
    base, dropped = declared_env({"PATH": "/bin", "VLLM_DISABLE_COMPILE_CACHE": "1",
                                  "TRITON_CACHE_DIR": "/x", "HF_HOME": "/hf"}, wsl=False)
    assert base == {"PATH": "/bin", "HF_HOME": "/hf"}
    assert dropped == ["TRITON_CACHE_DIR", "VLLM_DISABLE_COMPILE_CACHE"]


def test_what_the_environment_declares_passes():
    """The image means its WSL2 pinning and its cache locations; a shell that happens to
    have something else set does not get it through."""
    base, dropped = declared_env({
        "UNTWISTED_ENGINE_ENV": "VLLM_WSL2_ENABLE_PIN_MEMORY, TRITON_CACHE_DIR",
        "VLLM_WSL2_ENABLE_PIN_MEMORY": "1", "TRITON_CACHE_DIR": "/root/.cache/triton",
        "VLLM_DISABLE_COMPILE_CACHE": "1"}, wsl=False)
    assert base["VLLM_WSL2_ENABLE_PIN_MEMORY"] == "1"
    assert base["TRITON_CACHE_DIR"] == "/root/.cache/triton"
    assert dropped == ["VLLM_DISABLE_COMPILE_CACHE"]


def test_under_wsl_host_ram_can_be_pinned_whatever_the_environment_says():
    """Not a tuning but what the platform needs: a shell that never declared it -- or set
    it otherwise -- still gives engines pinning under WSL, and only there."""
    base, dropped = declared_env({"PATH": "/bin", "VLLM_WSL2_ENABLE_PIN_MEMORY": "0"}, wsl=True)
    assert base["VLLM_WSL2_ENABLE_PIN_MEMORY"] == "1" and dropped == []
    base, _ = declared_env({"PATH": "/bin"}, wsl=True)
    assert base["VLLM_WSL2_ENABLE_PIN_MEMORY"] == "1"
    base, _ = declared_env({"PATH": "/bin"}, wsl=False)
    assert "VLLM_WSL2_ENABLE_PIN_MEMORY" not in base
