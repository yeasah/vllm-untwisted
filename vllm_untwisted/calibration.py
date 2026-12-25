"""How well the fitter predicts: every prediction a fit made of a start it then measured, and
how far off it was, across every fit kept -- a record no one has to keep by hand.

What a fit predicts it mostly measures straight after: a confirming start's KV tokens and
slowdown, a speculator's speedup alone. Each such pair is kept on its attempt (`predicted`
beside what it measured); here they are read back, by kind, so a drift shows as a drift and
not as a person's sense that a result looks wrong (the user, 2026-12-25). The regression
suite says when one run strays (`regress.py`); this says how the predictions run in all.

Pure: fit documents in, a summary out.
"""

from __future__ import annotations

from statistics import median

#: What is predicted, what of an attempt measures it, and how an error is said: KV tokens
#: and a speedup as a share of the prediction, a slowdown in points.
KINDS = {"kv_tokens": ("tokens", "share"), "slowdown": ("slowdown", "points"),
         "speedup": ("speedup", "share"),
         # A slowdown "measured" on a start with a speculator is its experts' placement costed
         # by the model, its decode not being timed: a prediction of placement, kept apart from
         # one judged by a timed decode (the user, 2026-12-25).
         "placement": ("slowdown", "points")}


def pairs(fits) -> list[dict]:
    """Each prediction a fit made and what its start measured, most recent fit first."""
    out = []
    for f in sorted(fits, key=lambda f: f.get("fitted_at") or "", reverse=True):
        for a in f.get("attempts") or []:
            said = a.get("predicted") or {}
            for kind, (field, _) in KINDS.items():
                if kind == "placement":
                    continue
                if said.get(kind) is not None and a.get(field) is not None:
                    alone = ((a.get("plan") or {}).get("by_batch") or {})
                    alone = alone.get("1") or alone.get(1)
                    if kind == "speedup" and alone is not None and not alone.get("k"):
                        continue    # scheduled off: its probe was plain decode
                    if kind == "slowdown" and a.get("speculating"):
                        kind = "placement"
                    out.append({"kind": kind, "predicted": said[kind if kind != "placement"
                                                                 else "slowdown"],
                                "measured": a[field],
                                "model": f.get("model"), "slot": f.get("slot"),
                                "fitted_at": f.get("fitted_at"), "n": a.get("n"),
                                "quant": a.get("quant"), "kv_cache_dtype": a.get("kv_cache_dtype")})
    return out


def error(kind: str, predicted: float, measured: float) -> float | None:
    """How far a measurement fell from its prediction: a share of it, or points."""
    if KINDS[kind][1] == "points":
        return measured - predicted
    return (measured - predicted) / predicted if predicted else None


def summary(found: list[dict]) -> dict:
    """By kind: how many, the median error and its spread -- the median of how far each
    strayed either way -- and how many strayed past a tenth."""
    out = {}
    for kind in KINDS:
        errs = [e for p in found if p["kind"] == kind
                if (e := error(kind, p["predicted"], p["measured"])) is not None]
        if errs:
            out[kind] = {"n": len(errs), "median": round(median(errs), 3),
                         "spread": round(median(abs(e) for e in errs), 3),
                         "off": sum(1 for e in errs if abs(e) > 0.10),
                         "unit": KINDS[kind][1]}
    return out
