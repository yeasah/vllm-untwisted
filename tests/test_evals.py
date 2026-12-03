"""Quality evals: read from qbench's own output, tied to the catalogue's quants, and stale when
the revision scored has moved on."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import evals

SCRIPT = Path(__file__).parent.parent / "scripts" / "evalset_from_work.py"


def slice_rows(floor, klds):
    rows = [{"label": "HF BF16", "group": "reference", "ppl": 1.0, "vram_gb": 50},
            {"label": "Noise floor", "group": "noise_floor", "kld": floor, "vram_gb": 50}]
    for label, (group, kld, vram) in klds.items():
        rows.append({"label": label, "group": group, "kld": kld, "vram_gb": vram})
    rows.append({"label": "baseline:4.00bpw", "group": "EXL3", "kld": 0.5, "vram_gb": 1})
    return rows


@pytest.fixture
def evalset(tmp_path) -> Path:
    d = tmp_path / "evals" / "Org__M"
    d.mkdir(parents=True)
    arms = {"ref:org/m-exl3@4.0bpw": ("EXL3", 0.011, 12.0),
            "ref:org/m-exl3@SC_4.0bpw_H5": ("EXL3", 0.012, 12.1),
            "ref:other/M-GGUF@Q4_K_M": ("GGUF", 0.013, 13.0),
            "thr:Org/M-fp8": ("threshold", 0.002, 25.0)}
    (d / "qb_wild.json").write_text(json.dumps(slice_rows(0.001, arms)))
    (d / "qb_swe.json").write_text(json.dumps(slice_rows(0.002, {
        k: (g, kld * 2, v) for k, (g, kld, v) in arms.items()})))
    (d / "qb_recall.json").write_text(json.dumps([
        {"label": "ref:org/m-exl3@4.0bpw", "group": "EXL3", "recall_kept": 0.95,
         "recall_confident_errors": 0.01, "recall_known_rows": 3000},
        {"label": "ref:other/M-GGUF@Q4_K_M", "group": "GGUF", "recall_kept": 0.94,
         "recall_confident_errors": 0.02, "recall_known_rows": 3000}]))
    (d / "manifest.json").write_text(json.dumps({
        "ref:org/m-exl3@4.0bpw": {"repo": "org/m-exl3", "revision": "4.0bpw", "commit": "a" * 40},
        "thr:Org/M-fp8": {"repo": "Org/M-fp8", "revision": None, "commit": "f" * 40}}))
    return d


def test_kld_is_over_the_floor_and_mixed_for_a_use(evalset):
    e = evals.load(evalset)
    s = e.find("ref:org/m-exl3@4.0bpw")
    assert s.excess == pytest.approx({"wild": 0.010, "swe": 0.020})
    assert s.kld("chat") == pytest.approx(0.8 * 0.010 + 0.2 * 0.020)
    assert s.kld("agentic") == pytest.approx(0.3 * 0.010 + 0.7 * 0.020)
    assert (s.retention, s.confident_errors, s.recall_n) == (0.95, 0.01, 3000)
    low, high = s.interval("retention")
    assert low < 0.95 < high and high - low < 0.02


def test_every_checkpoint_is_named_for_where_it_came_from(evalset):
    e = evals.load(evalset)
    labels = {s.label for s in e.scored}
    # The reference, the floor and the baselines set things; they are not checkpoints.
    assert labels == {"ref:org/m-exl3@4.0bpw", "ref:org/m-exl3@SC_4.0bpw_H5",
                      "ref:other/M-GGUF@Q4_K_M", "thr:Org/M-fp8"}
    sc = e.find("ref:org/m-exl3@SC_4.0bpw_H5")
    assert (sc.repo, sc.revision, sc.commit) == ("org/m-exl3", "SC_4.0bpw_H5", None)
    assert e.find("thr:Org/M-fp8").commit == "f" * 40


def test_an_eval_of_an_earlier_commit_is_stale(evalset):
    s = evals.load(evalset).find("ref:org/m-exl3@4.0bpw")
    assert not evals.stale(s, "a" * 40) and evals.stale(s, "b" * 40)
    assert not evals.stale(s, None)                     # unknown is not stale


def test_a_job_converts_to_an_eval_set(tmp_path, monkeypatch):
    """The plugin's work/<job>/main: the card's bare rungs become references to the repo they
    were published to, and each arm's source gives the commit it was scored at."""
    main = tmp_path / "main"
    main.mkdir()
    hub = tmp_path / "hub"
    (hub / "models--me--M-exl3" / "refs").mkdir(parents=True)
    (hub / "models--me--M-exl3" / "refs" / "3.00bpw").write_text("c" * 40)
    snap = f"{hub}/models--org--m-exl3/snapshots/{'a' * 40}"
    (main / "qbench-wild.yaml").write_text(textwrap.dedent(f"""\
        models:
        - {{label: HF BF16, group: reference, repo: Org/M, revision: {'e' * 40}}}
        - {{label: 3.00bpw, group: EXL3, source: /work/M/3.00bpw}}
        - {{label: 'ref:org/m-exl3@4.0bpw', group: EXL3, source: {snap}}}
        - {{label: 'thr:Org/M-fp8', group: threshold, repo: Org/M-fp8, revision: {'f' * 40}}}
        """))
    (main / "qb_wild.json").write_text(json.dumps(slice_rows(0.001, {
        "3.00bpw": ("EXL3", 0.02, 9.0), "ref:org/m-exl3@4.0bpw": ("EXL3", 0.01, 12.0),
        "thr:Org/M-fp8": ("threshold", 0.002, 25.0)})))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(SCRIPT), str(main), str(out), "--own-repo",
                        "me/M-exl3"], capture_output=True, text=True,
                       env={"HF_HUB_CACHE": str(hub), "PATH": "/usr/bin"})
    assert r.returncode == 0, r.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["ref:me/M-exl3@3.00bpw"] == {"repo": "me/M-exl3", "revision": "3.00bpw",
                                                 "commit": "c" * 40}
    assert manifest["ref:org/m-exl3@4.0bpw"]["commit"] == "a" * 40
    assert manifest["thr:Org/M-fp8"]["commit"] == "f" * 40
    assert {s.label for s in evals.load(out).scored} == set(manifest)


async def test_the_api_ties_checkpoints_to_catalogue_quants_and_their_family(evalset, tmp_path,
                                                                            monkeypatch):
    from vllm_untwisted import facts, templates
    from vllm_untwisted.api import create_app
    from vllm_untwisted.catalogue import load_shipped
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store

    async def fake_facts(store, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        method = "fp8" if "fp8" in repo.lower() else "exl3"
        return {"config": {"quantization_config": {"quant_method": method}}}

    async def fake_hub(request, launcher, timeout=0):
        return {"branches": ["4.0bpw"], "commits": {"4.0bpw": "b" * 40}}
    monkeypatch.setattr(facts, "gather", fake_facts)
    monkeypatch.setattr(templates, "run", fake_hub)
    store = Store(tmp_path / "s.db")
    (tmp_path / "models.yaml").write_text(textwrap.dedent("""\
        models:
        - model: 'Org/M'
          quants:
          - {name: 'EXL3', repo: 'org/m-exl3', revisions: '[0-9.]+bpw'}
          - {name: 'EXL3-SC', repo: 'org/m-exl3', revisions: 'SC_[0-9.]+bpw_H[0-9]'}
          - {name: 'FP8', repo: 'Org/M-FP8'}
        """))
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]))
    # After the app, whose start reloads the shipped catalogue and withdraws what it lacks.
    load_shipped(store, tmp_path / "models.yaml")
    store.set_setting("evals_dir", str(evalset.parent))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        d = (await c.get("/api/evals", params={"model": "Org/M"})).json()
        none = (await c.get("/api/evals", params={"model": "Org/M"})).json()
    by = {x["label"]: x for x in d["checkpoints"]}
    # Two quants share a repo, told apart by revision pattern; names on the hub ignore case.
    assert by["ref:org/m-exl3@4.0bpw"]["quant"]["name"] == "EXL3"
    assert by["ref:org/m-exl3@SC_4.0bpw_H5"]["quant"]["name"] == "EXL3-SC"
    assert (by["thr:Org/M-fp8"]["quant"]["name"], by["thr:Org/M-fp8"]["family"]) == ("FP8", "fp8")
    assert by["ref:other/M-GGUF@Q4_K_M"]["quant"] is None        # a reference only
    assert by["ref:org/m-exl3@4.0bpw"]["family"] == "exl3"
    assert by["ref:org/m-exl3@4.0bpw"]["stale"] is True           # scored at a, b now
    assert none["available"] and d["mixes"]["agentic"] == {"wild": 0.3, "swe": 0.7}
    store.close()
