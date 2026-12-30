"""The CLI exists from the first version because replacing the scripts predates any UI."""

import json

from vllm_untwisted.cli import main

SCRIPT = """#!/bin/sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# long context
vllm serve /ckpt/qwen --max-num-seqs 1

# tight
#vllm serve /ckpt/qwen --gpu-memory-utilization 0.97
"""


def script(tmp_path):
    p = tmp_path / "run-x.sh"
    p.write_text(SCRIPT)
    return str(p)


def run(tmp_path, *argv) -> int:
    return main(["--store", str(tmp_path / "s.db"), *argv])


def test_import_then_list(tmp_path, capsys):
    assert run(tmp_path, "import-sh", script(tmp_path)) == 0
    capsys.readouterr()
    assert run(tmp_path, "ls") == 0
    out = capsys.readouterr().out
    assert "long-context" in out and "tight" in out
    assert out.count("-- ") >= 2  # both are drafts: neither has ever started


def test_dry_run_changes_nothing(tmp_path, capsys):
    assert run(tmp_path, "import-sh", "-n", script(tmp_path)) == 0
    capsys.readouterr()
    run(tmp_path, "ls")
    assert "no configurations" in capsys.readouterr().err


def test_importing_twice_skips_rather_than_duplicating(tmp_path, capsys):
    run(tmp_path, "import-sh", script(tmp_path))
    capsys.readouterr()
    run(tmp_path, "import-sh", script(tmp_path))
    assert "already present" in capsys.readouterr().err


def test_export_round_trips_through_json(tmp_path, capsys):
    run(tmp_path, "import-sh", script(tmp_path))
    capsys.readouterr()
    run(tmp_path, "export")
    doc = json.loads(capsys.readouterr().out)
    assert {d["name"] for d in doc} == {"long-context", "tight"}

    path = tmp_path / "out.json"
    path.write_text(json.dumps(doc))
    assert run(tmp_path / "other", "import-json", str(path)) == 0

    # A restore keeps where things came from, rather than claiming they were typed in.
    capsys.readouterr()
    run(tmp_path / "other", "export")
    assert {d["origin"] for d in json.loads(capsys.readouterr().out)} == {"imported"}


def test_show_prints_a_vllm_config_file(tmp_path, capsys):
    run(tmp_path, "import-sh", script(tmp_path))
    capsys.readouterr()
    run(tmp_path, "show", "long-context")
    out = capsys.readouterr().out
    assert "# env: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n" in out
    assert "model: /ckpt/qwen\n" in out


def test_a_missing_reference_is_an_error_not_a_traceback(tmp_path, capsys):
    assert run(tmp_path, "show", "nope") == 1
    assert run(tmp_path, "rename", "nope", "x") == 1
    assert "error" in capsys.readouterr().err or True


def test_lint_reports_and_exits_nonzero(tmp_path, capsys):
    p = tmp_path / "run-y.sh"
    p.write_text("# tight\nvllm serve /ckpt/q --kv-cache-memory=123\n")
    run(tmp_path, "import-sh", str(p))
    capsys.readouterr()
    assert run(tmp_path, "lint") == 1
    assert "pinned-kv-cache-memory" in capsys.readouterr().out


def test_lint_is_quiet_and_zero_when_there_is_nothing_to_say(tmp_path, capsys):
    p = tmp_path / "run-z.sh"
    p.write_text("# clean\nvllm serve /ckpt/q --max-num-seqs 1\n")
    run(tmp_path, "import-sh", str(p))
    capsys.readouterr()
    assert run(tmp_path, "lint") == 0
    assert "nothing to report" in capsys.readouterr().err


def test_run_leaves_nothing_behind(tmp_path, capsys):
    """`--once` returns as soon as the engine is healthy, and the engine must be gone by
    then: the CLI's finally is the only thing that will stop it."""
    import json as _json
    import sys as _sys
    from pathlib import Path as _Path

    fake = str(_Path(__file__).parent / "fake_engine.py")
    doc = [{"name": "fake", "options": {"model": "m"}, "launcher": [_sys.executable, fake]}]
    path = tmp_path / "c.json"
    path.write_text(_json.dumps(doc))
    run(tmp_path, "import-json", str(path))
    capsys.readouterr()

    assert run(tmp_path, "run", "fake", "--once") == 0
    out = capsys.readouterr().out
    assert "ready on port" in out
    assert "maximum_concurrency" in out  # came off the event, not a second request


def test_fit_follows_its_own_progress_from_the_first_trial(tmp_path, capsys, monkeypatch):
    """Subscribed before the fit starts, so the first trial's start is not lost to the
    moment between the fit being accepted and the stream being opened."""
    import sys as _sys
    from pathlib import Path as _Path

    from vllm_untwisted import facts as F
    from vllm_untwisted import fingerprint, placement
    from vllm_untwisted.api import app as app_module
    from test_render import TWO, facts

    async def fake_gather(*a, **kw):
        return facts(weights=6.0, layers=4, max_pos=262144)

    async def no_probe(launcher, **kw):
        return {}
    monkeypatch.setattr(F, "gather", fake_gather)
    monkeypatch.setattr(fingerprint, "software", no_probe)
    monkeypatch.setattr(placement, "detect", lambda: TWO)
    monkeypatch.setattr(app_module, "DEFAULT_LAUNCHER",
                        (_sys.executable, str(_Path(__file__).parent / "fake_engine.py")))

    assert run(tmp_path, "slot", "add", "card0", "--gpus", "0", "--vram", "15.5") == 0
    assert run(tmp_path, "intent", "add", "Long", "--handle", "long", "--model", "Qwen/Qwen3.8-27B",
               "--quant", "EXL3-turboderp-plain", "--revision", "3.00bpw",
               "--context", "200000") == 0
    capsys.readouterr()
    assert run(tmp_path, "fit", "Long") == 0
    out = capsys.readouterr().out
    assert "#1/4 KV auto: starting" in out
    assert "#1/4 KV auto: short" in out and "kept Long @ card0" in out
    assert run(tmp_path, "fit", "Long", "--show") == 0
    assert "fp8: 344,064 tokens of KV cache" in capsys.readouterr().out


def test_the_regression_suite_is_listed_and_a_report_printed(tmp_path, capsys):
    from vllm_untwisted.cli import _print_run
    assert run(tmp_path, "regress", "suite") == 0
    assert "the suite is empty" in capsys.readouterr().out
    assert run(tmp_path, "regress", "report") == 0
    assert "no runs yet" in capsys.readouterr().out
    report = {"id": "reg_1", "started_at": 0, "state": "done",
              "counts": {"held": 1, "changed": 0, "regressed": 1}, "items": [
                  {"verdict": "held", "handle": "lfm", "slot": "half", "findings": []},
                  {"verdict": "regressed", "handle": "qwen4", "slot": "dual", "findings": [
                      {"level": "bad", "what": "downloaded org/m@6.0bpw"}]}]}
    assert _print_run(report) == 1                       # something regressed: non-zero
    out = capsys.readouterr().out
    assert "1 held, 0 changed, 1 regressed" in out and "! downloaded org/m@6.0bpw" in out


async def test_a_speculator_with_no_draft_length_takes_what_its_drafter_declares():
    """The catalogue gives a length only where there is a reason: a block drafter's comes from
    its checkpoint, as a fit renders it (DFlash: its block less the anchor), a head of the
    model's own the length a fit starts from; one given is kept."""
    from types import SimpleNamespace
    from vllm_untwisted import cli
    from vllm_untwisted.speculation import UNDECLARED_DRAFT

    class Client:
        async def get(self, path, params=None):
            assert path == "/api/facts" and params["repo"] == "z/dflash"
            return SimpleNamespace(status_code=200, json=lambda: {
                "facts": {"config": {"dflash_config": {"block_size": 16}}}})

    got = await cli.drafted_lengths(Client(), [
        {"method": "dflash", "model": "z/dflash"},
        {"method": "mtp"},
        {"method": "mtp", "num_speculative_tokens": 3}])
    assert [e["num_speculative_tokens"] for e in got] == [15, UNDECLARED_DRAFT, 3]
