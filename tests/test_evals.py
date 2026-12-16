"""Quality evals: read as yeasah/exl3-evals publishes them (the plugin's docs/evalset.md),
tied to the catalogue's quants, and stale only when the weights scored are gone."""

import json
import textwrap
from pathlib import Path

import httpx
import pytest

from vllm_untwisted import evals

GiB = 2**30


def slice_rows(floor, klds):
    rows = [{"label": "HF BF16", "group": "reference", "ppl": 1.0, "vram_gb": 50},
            {"label": "Noise floor", "group": "noise_floor", "kld": floor, "vram_gb": 50}]
    rows += [{"label": label, "group": "EXL3", "kld": kld, "vram_gb": 99.0}
             for label, kld in klds.items()]
    return rows


def member(repo, revision, commit, engine="exllamav3", weights=None, total=13.0, **extra):
    return {"repo": repo, "revision": revision, "commit": commit, "engine": engine,
            "weights_commit": weights or commit,
            "sizes": {"total": int(total * GiB), "embed": int(0.6 * GiB),
                      "encoder": int(0.9 * GiB), "mtp": int(0.2 * GiB), "head": 1, "bits": 4},
            **extra}


@pytest.fixture
def tree(tmp_path) -> Path:
    """A repo laid out as published: <org>/<model>/ under a root with index.json."""
    root = tmp_path / "evals"
    d = root / "Org" / "M"
    d.mkdir(parents=True)
    (root / "index.json").write_text(json.dumps({"models": {"Org/M": {"evalset_version": 1}}}))
    (d / "eval.json").write_text(json.dumps({"evalset_version": 1,
                                             "base": {"repo": "Org/M", "revision": "e" * 40}}))
    members = {
        "ref:org/m-exl3@4.0bpw": member("org/m-exl3", "4.0bpw", "a" * 40, weights="w" * 40),
        "ref:org/m-exl3@SC_4.0bpw_H5": member("org/m-exl3", "SC_4.0bpw_H5", "s" * 40),
        "ref:other/M-GGUF@Q4_K_M": member("other/M-GGUF", "Q4_K_M", "g" * 40, "llamacpp",
                                          files=["M-Q4_K_M.gguf"]),
        "ref:Org/M-fp8@main": member("Org/M-fp8", "main", "f" * 40, "transformers", total=26.0),
        "baseline:4.0bpw": member("org/m-exl3", "4.0bpw", "a" * 40),
    }
    (d / "members.json").write_text(json.dumps({"members": members}))
    klds = {label: 0.011 + i / 1000 for i, label in enumerate(members)}
    (d / "qb_wild.json").write_text(json.dumps(slice_rows(0.001, klds)))
    (d / "qb_swe.json").write_text(json.dumps(slice_rows(0.002, {k: 2 * v for k, v in klds.items()})))
    (d / "qb_recall.json").write_text(json.dumps([
        {"label": "ref:org/m-exl3@4.0bpw", "group": "EXL3", "recall_kept": 0.95,
         "recall_confident_errors": 0.01, "recall_known_rows": 3000}]))
    return root


def test_kld_is_over_the_floor_and_mixed_for_a_use(tree):
    s = evals.load(evals.where(tree, "Org/M")).find("ref:org/m-exl3@4.0bpw")
    assert s.excess == pytest.approx({"wild": 0.010, "swe": 0.020})
    assert s.kld("chat") == pytest.approx(0.8 * 0.010 + 0.2 * 0.020)
    assert s.kld("agentic") == pytest.approx(0.3 * 0.010 + 0.7 * 0.020)
    assert (s.retention, s.confident_errors, s.recall_n) == (0.95, 0.01, 3000)
    low, high = s.interval("retention")
    assert low < 0.95 < high and high - low < 0.02


def test_members_are_described_by_the_set_not_guessed_from_labels(tree):
    e = evals.load(evals.where(tree, "Org/M"))
    assert {s.label for s in e.scored} == {
        "ref:org/m-exl3@4.0bpw", "ref:org/m-exl3@SC_4.0bpw_H5", "ref:other/M-GGUF@Q4_K_M",
        "ref:Org/M-fp8@main"}                          # baselines are not members to choose
    s = e.find("ref:org/m-exl3@4.0bpw")
    assert (s.commit, s.weights_commit, s.engine) == ("a" * 40, "w" * 40, "exllamav3")
    # The cards' size axis: the language model, without embedding, encoder or MTP head.
    assert s.vram_gib == pytest.approx(13.0 - 0.6 - 0.9 - 0.2, abs=0.01)
    assert e.find("ref:other/M-GGUF@Q4_K_M").files == ("M-Q4_K_M.gguf",)
    assert (e.version, e.base_revision) == (1, "e" * 40)


def test_a_version_this_does_not_read_is_refused_not_misread(tree):
    d = evals.where(tree, "Org/M")
    (d / "eval.json").write_text(json.dumps({"evalset_version": 2}))
    with pytest.raises(evals.EvalSetError, match="version 2"):
        evals.load(d)


@pytest.fixture
async def api(tree, tmp_path, monkeypatch):
    from vllm_untwisted import facts, templates
    from vllm_untwisted.api import create_app
    from vllm_untwisted.catalogue import load_shipped
    from vllm_untwisted.manager import Manager
    from vllm_untwisted.store import Store

    async def fake_facts(store, repo, revision, launcher, degrees=(), plugin=None, refresh=False):
        return {"config": {"quantization_config": {
            "quant_method": "fp8" if "fp8" in repo.lower() else "exl3"}}}

    hub = {"branches": {"org/m-exl3": {"4.0bpw": "b" * 40, "SC_4.0bpw_H5": "s" * 40},
                        "other/M-GGUF": {"main": "g" * 40}, "Org/M-fp8": {"main": "f" * 40}},
           "weights": {}}

    async def fake_hub(request, launcher, timeout=0):
        if request["op"] == "branches":
            return {"commits": hub["branches"].get(request["repo"], {})}
        assert request["op"] == "weights_commit"
        return {"commit": hub["weights"].get((request["repo"], request["revision"]))}
    monkeypatch.setattr(facts, "gather", fake_facts)
    monkeypatch.setattr(templates, "run", fake_hub)
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]), require_login=False)
    # After the app, whose start reloads the shipped catalogue and withdraws what it lacks.
    (tmp_path / "models.yaml").write_text(textwrap.dedent("""\
        models:
        - model: 'Org/M'
          quants:
          - {name: 'EXL3', repo: 'org/m-exl3', revisions: '[0-9.]+bpw'}
          - {name: 'EXL3-SC', repo: 'org/m-exl3', revisions: 'SC_[0-9.]+bpw_H[0-9]'}
          - {name: 'FP8', repo: 'Org/M-FP8'}
        """))
    load_shipped(store, tmp_path / "models.yaml")
    store.set_setting("evals_dir", str(tree))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c, hub
    store.close()


async def get(c):
    d = (await c.get("/api/evals", params={"model": "Org/M"})).json()
    return d, {x["label"]: x for x in d.get("checkpoints", [])}


async def test_members_are_tied_to_the_catalogue_quants_they_are(api):
    c, hub = api
    d, by = await get(c)
    # Two quants share a repo, told apart by revision pattern; names on the hub ignore case.
    assert by["ref:org/m-exl3@4.0bpw"]["quant"]["name"] == "EXL3"
    assert by["ref:org/m-exl3@SC_4.0bpw_H5"]["quant"]["name"] == "EXL3-SC"
    assert (by["ref:Org/M-fp8@main"]["quant"]["name"], by["ref:Org/M-fp8@main"]["family"]) \
        == ("FP8", "fp8")
    assert by["ref:other/M-GGUF@Q4_K_M"]["quant"] is None          # a reference only
    assert by["ref:org/m-exl3@4.0bpw"]["family"] == "exl3"
    assert (d["version"], d["mixes"]["agentic"]) == (1, {"wild": 0.3, "swe": 0.7})


async def test_stale_means_the_weights_moved_not_the_branch(api):
    c, hub = api
    # 4.0bpw is at b now, scored at a: a README since, the same weights -- not stale.
    hub["weights"][("org/m-exl3", "4.0bpw")] = "w" * 40
    _, by = await get(c)
    assert by["ref:org/m-exl3@4.0bpw"]["stale"] is False
    assert by["ref:org/m-exl3@SC_4.0bpw_H5"]["stale"] is False    # unmoved
    # New weights on the branch: stale.
    hub["weights"][("org/m-exl3", "4.0bpw")] = "n" * 40
    _, by = await get(c)
    assert by["ref:org/m-exl3@4.0bpw"]["stale"] is True
    # A GGUF quant is its files on main.
    hub["branches"]["other/M-GGUF"]["main"] = "h" * 40
    hub["weights"][("other/M-GGUF", "main")] = "x" * 40
    _, by = await get(c)
    assert by["ref:other/M-GGUF@Q4_K_M"]["stale"] is True


async def test_no_set_says_why(api, tmp_path):
    c, hub = api
    r = (await c.get("/api/evals", params={"model": "Org/M"})).json()
    assert r["available"]
    (tmp_path / "evals" / "Org" / "M" / "eval.json").unlink()
    r = (await c.get("/api/evals", params={"model": "Org/M"})).json()
    assert not r["available"] and "no eval set for Org/M" in r["why"]


async def test_a_rule_by_evals_says_what_it_allows_and_what_it_left_out(api):
    c, hub = api
    rule = {"by": "evals", "family": "exl3", "use": "agentic", "rank_by": "kld",
            "limits": [{"metric": "kld", "no_worse_than": "ref:other/M-GGUF@Q4_K_M"}]}
    r = (await c.post("/api/quants/select", json={"model": "Org/M", "select": rule})).json()
    assert [(q["quant"], q["revision"]) for q in r["choices"]] == \
        [("EXL3", "4.0bpw"), ("EXL3-SC", "SC_4.0bpw_H5")]       # fp8: another family
    rule["limits"] = [{"metric": "kld", "at_most": 0.0165}]
    r = (await c.post("/api/quants/select", json={"model": "Org/M", "select": rule})).json()
    assert [q["revision"] for q in r["choices"]] == ["4.0bpw"]
    assert [x["label"] for x in r["left"]] == ["ref:org/m-exl3@SC_4.0bpw_H5"]


def test_a_tied_member_s_embedding_is_its_head_on_the_card():
    """LFM3-1.7B: its EXL3 quants store a quantized head, its GGUFs none -- the embedding is
    their head. Leaving the embedding out of both read the GGUFs as serving with no head
    (the user, 2026-12-15)."""
    G = 2**30
    exl3 = {"total": 1066457148, "embed": 133124096, "encoder": 0, "head": 196868100, "mtp": 0}
    gguf = {"total": 989056256, "embed": 180224000, "encoder": 0, "head": 0, "mtp": 0}
    assert evals.served_gib(exl3) == pytest.approx((1066457148 - 133124096) / G)
    assert evals.served_gib(gguf) == pytest.approx(989056256 / G)
    # A set from before heads were counted says nothing of one: as it was.
    old = {k: v for k, v in gguf.items() if k != "head"}
    assert evals.served_gib(old) == pytest.approx((989056256 - 180224000) / G)
