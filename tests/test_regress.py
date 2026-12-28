"""The regression suite: refits judged against what they replace."""

import dataclasses
from types import SimpleNamespace

import pytest

from vllm_untwisted import regress as R
from test_fit import box, by_bits, choosing, downloaded, run_fit, undownloaded  # noqa: F401


def fit(fitted_at="t1", config="cfg", **doc):
    base = {"requirements": {"context": 1}, "kept": {
        "quant": {"quant": "EXL3", "revision": "4.0bpw"}, "kv_cache_dtype": "fp8",
        "context": 200_000, "slowdown": 0.2, "tokens": 210_000},
        "attempts": [{"n": 1, "run_id": "r1"}, {"n": 2, "run_id": "r2"}],
        "downloaded": [], "seconds": 100.0,
        "anchor": {"quant": "EXL3@4.0bpw", "kv_cache_dtype": "fp8"}}
    for k, v in doc.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and k == "kept" else v
    return SimpleNamespace(fitted_at=fitted_at, config_id=config, doc=base)


def levels(before, after, **kw):
    return [(f.level, f.what) for f in R.compare(R.summary(before), R.summary(after), **kw)]


def test_a_refit_that_changed_nothing_holds():
    found = R.compare(R.summary(fit()), R.summary(fit("t2")))
    assert found == [] and R.verdict(found) == "held"


def test_a_download_for_an_unchanged_refit_is_a_regression():
    out = levels(fit(), fit("t2", downloaded=["org/m@6.0bpw"]))
    assert out == [(R.BAD, "downloaded org/m@6.0bpw")]
    # With the bounds changed, a download may be what the change asks for.
    out = levels(fit(), fit("t2", downloaded=["org/m@6.0bpw"], requirements={"context": 2}))
    assert out[0][0] == R.NOTE and "the bounds changed" in out[0][1]


def test_what_a_refit_should_not_have_changed_is_said():
    other = {"quant": {"quant": "EXL3", "revision": "3.0bpw"}, "context": 100_000,
             "slowdown": 0.3}
    out = dict((w, l) for l, w in levels(fit(), fit("t2", kept=other, attempts=[
        {"n": i, "run_id": f"r{i}"} for i in range(1, 6)], seconds=400.0,
        anchor={"quant": "EXL3@3.0bpw", "kv_cache_dtype": "fp8"})))
    assert out["chose EXL3@3.0bpw fp8 KV at 97K, ~70% of base, not EXL3@4.0bpw fp8 KV at "
               "195K, ~80% of base"] == R.BAD
    assert out["context fell from 200,000 to 100,000"] == R.BAD
    assert out["performance fell to ~70% of base, from ~80%"] == R.NOTE
    assert out["5 starts, against 2"] == R.NOTE and out["took 400 s, against 100 s"] == R.NOTE
    assert "anchor moved from EXL3@4.0bpw fp8 KV to EXL3@3.0bpw fp8 KV" in out


def test_a_slot_not_fitted_again_or_fitting_nothing_now_is_a_regression():
    assert levels(fit(), fit())[0][0] == R.BAD                     # the same fit: not refitted
    assert levels(fit(), fit("t2", config=None))[0] == (
        R.BAD, "nothing fits now; it was EXL3@4.0bpw fp8 KV at 195K, ~80% of base")
    assert levels(fit(), fit("t2"), stale=["x"]) == [(R.BAD, "stale straight after fitting: x")]


def test_a_measurement_far_from_its_prediction_is_said():
    after = fit("t2", attempts=[{"n": 2, "run_id": "r", "quant": "EXL3@4.0bpw",
                                 "kv_cache_dtype": "fp8", "tokens": 150_000, "slowdown": 0.45,
                                 "predicted": {"kv_tokens": 200_000, "slowdown": 0.30}}])
    out = [w for _, w in levels(fit(), after)]
    assert "start 2 (EXL3@4.0bpw fp8): predicted ~70% of base, measured ~55%" in out
    assert "start 2 (EXL3@4.0bpw fp8): predicted 200,000 tokens of KV, measured 150,000" in out


# -- over the API -------------------------------------------------------------------------

async def regress_run(c, app):
    r = await c.post("/api/regress/runs")
    assert r.status_code == 202, r.text
    await app.state.regress
    return (await c.get(f"/api/regress/runs/{r.json()['id']}")).json()


@pytest.fixture
def quick(monkeypatch):
    from vllm_untwisted.api import app as app_module
    monkeypatch.setattr(app_module, "REGRESS_POLL_S", 0.05)


async def test_an_unchanged_refit_of_the_suite_holds(box, quick):
    c, store, app = box
    await run_fit(c, app, slot="card0")
    r = await c.put("/api/regress/suite", json={"items": [{"intent": "coder", "slots": ["card0"]}]})
    assert r.status_code == 200 and r.json()["suite"][0]["handle"] == "coder"
    run = await regress_run(c, app)
    [item] = run["items"]
    assert (run["state"], item["slot"], item["verdict"]) == ("done", "card0", "held"), item
    assert item["after"]["downloaded"] == [] and item["after"]["seconds"] is not None
    listed = (await c.get("/api/regress")).json()["runs"]
    assert listed[0]["id"] == run["id"] and listed[0]["counts"]["held"] == 1


async def test_a_refit_that_downloads_again_is_a_regression(undownloaded, quick, tmp_path):
    """6.0bpw fitted, then gone from the cache: the refit fetches it again -- the bar."""
    import shutil
    c, store, app, asked, hub = undownloaded
    by_bits(store, context=160_000, prefer=("quality", "kv_precision"))
    await run_fit(c, app, slot="card0")
    assert store.get("Coder @ card0").config.option("revision") == "6.0bpw"
    await c.put("/api/regress/suite", json={"items": [{"intent": "Coder", "slots": ["card0"]}]})
    shutil.rmtree(tmp_path / "hub" / "models--org--m-exl3" / "snapshots" / "c-6.0bpw")
    run = await regress_run(c, app)
    [item] = run["items"]
    assert item["verdict"] == "regressed"
    assert {"level": "bad", "what": "downloaded org/m-exl3@6.0bpw"} in item["findings"]


async def test_the_suite_takes_only_what_can_be_fitted(box, quick):
    c, store, app = box
    assert (await c.post("/api/regress/runs")).status_code == 422          # empty
    r = await c.put("/api/regress/suite", json={"items": [{"intent": "nobody"}]})
    assert r.status_code == 404
    r = await c.put("/api/regress/suite", json={"items": [{"intent": "coder", "slots": ["nope"]}]})
    assert r.status_code == 404
