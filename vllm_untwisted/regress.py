"""The regression suite: refits of a chosen set of intents, each new fit judged against the
one it replaced (`docs/design/fitting.md`, "The regression suite").

Fitting is the appliance's most expensive and least predictable work, and the person had
been refitting by hand after every change to see whether it still did right. A run here
does it for them: records each fit as it stands, refits through the ordinary queue, and
says what changed -- above all what should not have. The bar first: a refit with nothing
changed downloads nothing (the user's, 2026-12-11).

Pure: fit records in, findings out. The app runs the refits and keeps the reports.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Findings: what breaks the bar or a promise of the last fit, and what is worth a look.
BAD, NOTE = "bad", "note"

#: How far a measurement may stray from its prediction before it is said: slowdown in
#: points, KV tokens as a share.
SLOWDOWN_OFF = 0.10
TOKENS_OFF = 0.15
#: A speculator's speedup, as a share of what was predicted.
SPEEDUP_OFF = 0.15
#: Context the kept configuration provides, lost, beyond which it is a regression.
CONTEXT_LOST = 0.05
#: Slowdown gained, in points, beyond which it is a regression.
SLOWER = 0.05
#: A fit taking this much longer than the last, or more starts, is worth a look.
LONGER = 1.5


@dataclass(frozen=True, slots=True)
class Finding:
    level: str
    what: str

    def to_doc(self) -> dict:
        return {"level": self.level, "what": self.what}


def summary(fit) -> dict | None:
    """What a slot's fit came to, as a run compares it: None for no fit."""
    if fit is None:
        return None
    doc = fit.doc
    kept = doc.get("kept") or {}
    q = kept.get("quant") or {}
    attempts = doc.get("attempts") or []
    return {
        "fitted_at": fit.fitted_at,
        "kept": bool(fit.config_id),
        "quant": f"{q['quant']}@{q['revision']}" if q.get("quant") else None,
        "kv_cache_dtype": kept.get("kv_cache_dtype"),
        "context": kept.get("context"),
        "offload_gib": kept.get("offload_gib"),
        "slowdown": kept.get("slowdown"),
        "tokens": kept.get("tokens"),
        "anchor": doc.get("anchor"),
        "requirements": doc.get("requirements"),
        # Starts an engine was given: not a note, a download refused, a start hindered.
        "starts": sum(1 for a in attempts if a.get("n", 0) > 0 and a.get("run_id")),
        "downloaded": doc.get("downloaded"),
        "hindered": doc.get("hindered") or [],
        "seconds": doc.get("seconds"),
        "predictions": [
            {"n": a["n"], "quant": a.get("quant"), "kv_cache_dtype": a.get("kv_cache_dtype"),
             "context": a.get("context"), "predicted": a["predicted"],
             "kv_tokens": a.get("tokens"), "slowdown": a.get("slowdown"),
             "speedup": a.get("speedup")}
            for a in attempts if a.get("predicted")],
    }


def choice(s: dict | None) -> str:
    """A fit's choice in a few words."""
    if s is None:
        return "no fit"
    if not s["kept"]:
        return "nothing fits"
    what = " ".join(filter(None, (s["quant"], s["kv_cache_dtype"] and f"{s['kv_cache_dtype']} KV")))
    ctx = f" at {s['context'] // 1024}K" if s.get("context") else ""
    slow = f", ~{1 - s['slowdown']:.0%} of base" if s.get("slowdown") else ""
    return f"{what or 'its configuration'}{ctx}{slow}"


def compare(before: dict | None, after: dict | None, *, stale: list[str] | None = None,
            degraded: list[str] | None = None) -> list[Finding]:
    """What a refit changed, judged: `before` and `after` are `summary`s -- `after` the
    slot's fit once the run's refits ended, the same as `before` if it was not fitted
    again -- and `stale`, `degraded` how the new fit assesses straight after fitting."""
    out: list[Finding] = []
    if after is None or (before is not None and after["fitted_at"] == before["fitted_at"]):
        return [Finding(BAD, "not fitted again: the refit was interrupted, or kept nothing "
                             "it could stand by")]
    same_bounds = before is not None and before.get("requirements") == after.get("requirements")
    # The bar: nothing downloaded for a refit of what was fitted before, bounds unchanged.
    # A fit from before downloads were recorded says nothing either way.
    if after.get("downloaded"):
        level = BAD if same_bounds else NOTE
        out.append(Finding(level, f"downloaded {', '.join(after['downloaded'])}"
                                  + ("" if same_bounds else " (the bounds changed)")))
    for why in after.get("hindered") or []:
        out.append(Finding(BAD, f"hindered: {why}"))
    for why in stale or []:
        out.append(Finding(BAD, f"stale straight after fitting: {why}"))
    for why in degraded or []:
        out.append(Finding(NOTE, f"degraded: {why}"))
    if before is not None:
        if before["kept"] and not after["kept"]:
            out.append(Finding(BAD, f"nothing fits now; it was {choice(before)}"))
        elif not before["kept"] and after["kept"]:
            out.append(Finding(NOTE, f"fits now: {choice(after)}"))
        elif before["kept"] and after["kept"]:
            moved = (before["quant"], before["kv_cache_dtype"]) != \
                (after["quant"], after["kv_cache_dtype"])
            if moved:
                out.append(Finding(BAD if same_bounds else NOTE,
                                   f"chose {choice(after)}, not {choice(before)}"
                                   + ("" if same_bounds else " (the bounds changed)")))
            if before.get("context") and after.get("context") and \
                    after["context"] < before["context"] * (1 - CONTEXT_LOST):
                out.append(Finding(BAD if same_bounds else NOTE,
                                   f"context fell from {before['context']:,} to "
                                   f"{after['context']:,}"))
            if before.get("slowdown") is not None and after.get("slowdown") is not None \
                    and after["slowdown"] > before["slowdown"] + SLOWER:
                out.append(Finding(NOTE, f"performance fell to ~{1 - after['slowdown']:.0%} "
                                         f"of base, from ~{1 - before['slowdown']:.0%}"))
        if before.get("anchor") and after.get("anchor") and before["anchor"] != after["anchor"] \
                and same_bounds:
            out.append(Finding(NOTE, f"anchor moved from {_anchor(before['anchor'])} to "
                                     f"{_anchor(after['anchor'])}"))
        if before.get("starts") and after["starts"] > before["starts"]:
            out.append(Finding(NOTE, f"{after['starts']} starts, against {before['starts']}"))
        if before.get("seconds") and after.get("seconds") and \
                after["seconds"] > before["seconds"] * LONGER:
            out.append(Finding(NOTE, f"took {after['seconds']:.0f} s, against "
                                     f"{before['seconds']:.0f} s"))
    for p in after.get("predictions") or []:
        said, got = p["predicted"].get("slowdown"), p.get("slowdown")
        if said is not None and got is not None and abs(got - said) > SLOWDOWN_OFF:
            out.append(Finding(NOTE, f"start {p['n']} ({p['quant'] or ''} {p['kv_cache_dtype']}): "
                                     f"predicted ~{1 - said:.0%} of base, measured ~{1 - got:.0%}"))
        said, got = p["predicted"].get("kv_tokens"), p.get("kv_tokens")
        if said and got and abs(got - said) > TOKENS_OFF * said:
            out.append(Finding(NOTE, f"start {p['n']} ({p['quant'] or ''} {p['kv_cache_dtype']}): "
                                     f"predicted {said:,} tokens of KV, measured {got:,}"))
        said, got = p["predicted"].get("speedup"), p.get("speedup")
        if said and got and abs(got - said) > SPEEDUP_OFF * said:
            out.append(Finding(NOTE, f"start {p['n']} ({p['quant'] or ''} {p['kv_cache_dtype']}): "
                                     f"its speculator predicted {said:g}x alone, measured {got:g}x"))
    return out


def _anchor(a: dict) -> str:
    return " ".join(filter(None, (a.get("quant"), a.get("kv_cache_dtype") and
                                  f"{a['kv_cache_dtype']} KV")))


def verdict(findings: list[Finding]) -> str:
    """One word for a slot: what a person reading the report looks at first."""
    if any(f.level == BAD for f in findings):
        return "regressed"
    return "changed" if findings else "held"
