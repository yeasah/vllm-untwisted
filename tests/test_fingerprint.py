"""What a run was taken on: the box from the manager, the software from the engine's side."""

import json
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from vllm_untwisted import fingerprint as fp


def script(tmp_path: Path, text: str) -> str:
    path = tmp_path / "launcher"
    path.write_text(text)
    path.chmod(0o755)
    return str(path)


def test_a_python_launcher_is_its_own_interpreter():
    assert fp.engine_python((sys.executable, "fake_engine.py")) == sys.executable


def test_a_console_script_names_its_interpreter_in_the_shebang(tmp_path):
    assert fp.engine_python((script(tmp_path, "#!/opt/engine/bin/python\n"), "serve")) \
        == "/opt/engine/bin/python"


def test_a_shebang_through_env_resolves_on_path(tmp_path):
    assert fp.engine_python((script(tmp_path, "#!/usr/bin/env python3\n"),)) \
        == shutil.which("python3")


def test_pips_long_path_trampoline_is_followed(tmp_path):
    """pip writes this instead of a shebang when the interpreter path is too long."""
    text = "#!/bin/sh\n'''exec' '/a/very/long/path/bin/python' \"$0\" \"$@\"\n' '''\n"
    assert fp.engine_python((script(tmp_path, text),)) == "/a/very/long/path/bin/python"


async def test_a_launcher_that_cannot_be_found_is_recorded_not_raised():
    out = await fp.software(("no-such-launcher-anywhere",))
    assert "probe.error" in out


@pytest.fixture
def engine_env(tmp_path):
    """A separate environment with an editable install of a package from a git checkout --
    the shape all three forks have in development."""
    source = tmp_path / "src"
    source.mkdir()
    (source / "mod.py").write_text("x = 1\n")
    git = ["git", "-C", str(source), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)

    env_dir = tmp_path / "engine-venv"
    venv.create(env_dir, with_pip=False, symlinks=True)
    site = env_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    for name, editable in (("fakefork", True), ("fakerelease", False)):
        info = site / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        if editable:
            (info / "direct_url.json").write_text(json.dumps(
                {"url": source.as_uri(), "dir_info": {"editable": True}}))

    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    return env_dir / "bin" / "python", source, head


async def test_the_engines_environment_is_asked_not_the_managers(engine_env):
    python, _, _ = engine_env
    out = await fp.software((str(python),), packages=["fakefork", "fakerelease"], manifest=None)
    # Neither is installed where this test runs; only the engine's interpreter sees them.
    assert out["pkg.fakefork"] == "1.0"
    assert out["pkg.fakerelease"] == "1.0"


async def test_an_editable_install_reports_its_commit_not_just_its_frozen_version(engine_env):
    python, _, head = engine_env
    out = await fp.software((str(python),), packages=["fakefork", "fakerelease"], manifest=None)
    assert out["pkg.fakefork.commit"] == head
    assert "pkg.fakefork.dirty" not in out
    assert "pkg.fakerelease.commit" not in out


async def test_different_uncommitted_edits_are_different_engines(engine_env):
    python, source, _ = engine_env
    seen = []
    for edit in ("x = 2\n", "x = 3\n"):
        (source / "mod.py").write_text(edit)
        out = await fp.software((str(python),), packages=["fakefork"], manifest=None)
        seen.append(out["pkg.fakefork.dirty"])
    assert seen[0] != seen[1]


async def test_an_images_build_manifest_supplies_the_commits(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "built": "2026-12-01T00:00:00+00:00",
        "plugin": {"commit": "aaa"},
        "submodules": {"deps/vllm": {"commit": "bbb"}, "deps/exllamav3": {"commit": "ccc"}},
        "extra": {"Spark-plugin": {"commit": "ddd"}},
    }))
    out = await fp.software((sys.executable,), packages=[], manifest=str(manifest))
    assert out["image.plugin"] == "aaa"
    assert out["image.deps/vllm"] == "bbb"
    assert out["image.deps/exllamav3"] == "ccc"
    assert out["image.Spark-plugin"] == "ddd"
    assert out["python"]


async def test_no_manifest_is_not_an_error(tmp_path):
    out = await fp.software((sys.executable,), packages=[], manifest=str(tmp_path / "absent"))
    assert "probe.error" not in out
    assert not any(k.startswith("image.") for k in out)
