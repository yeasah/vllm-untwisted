"""Quality evals of a base model's quants: what choosing one by quality is chosen from.

An eval set is one base model's qbench results (the plugin's `quantization/`, published beside
its model cards), kept apart from the catalogue: every checkpoint scored, each labelled for
where it came from -- `ref:<repo>@<revision>` -- with a manifest of the exact commit each was
scored at, so an eval of a revision since replaced reads as stale. One directory a base model:

    qb_wild.json  qb_swe.json  qb_recall.json ...   qbench's own output, unchanged
    manifest.json                                    {label: {repo, revision, commit}}

What is read from it, per checkpoint:

- **KLD in excess of the noise floor**, per slice: each slice's floor (bf16 rounding noise) taken
  off, so slices add up. Scored for a use case by weighting the slices: **chat** with the
  qbench defaults (real user prompts 0.8, agent sessions 0.2), **agentic** as the cards weight
  agent-first models (0.3, 0.7). The cards pick one mix per model; here the person says
  what they use it for.
- **Fact retention** (`recall_kept`: of the facts the unquantized model knows, the share the
  quant keeps) and the **confident error rate** (`recall_confident_errors`: answers it gives
  wrong with confidence), with the number of questions behind them, for an interval.
- **Size as served** (qbench's measured VRAM), for plotting against.

Lower is better for KLD and confident errors, higher for retention (`BETTER`).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

#: Slice weights for a use case. qbench's default mix leans to chat; the cards weight a model
#: its publisher positions for agent work 0.3 / 0.7 (quantization/composite/*.json).
MIXES = {
    "chat": {"wild": 0.8, "swe": 0.2},
    "agentic": {"wild": 0.3, "swe": 0.7},
}

#: The metrics a choice can be made by, and which way is better.
METRICS = ("kld", "retention", "confident_errors")
BETTER = {"kld": "lower", "retention": "higher", "confident_errors": "lower"}

LABEL = re.compile(r"^(?:ref:|thr:)?(?P<repo>[^@\s]+/[^@\s]+)(?:@(?P<revision>\S+))?$")


@dataclass(frozen=True, slots=True)
class Scored:
    label: str
    repo: str
    revision: str | None
    #: What it was scored at, from the manifest; None if the set does not say.
    commit: str | None
    #: qbench's group: EXL3, GGUF, ... -- the serving family, roughly.
    group: str
    vram_gib: float | None
    #: KLD over the noise floor, by slice.
    excess: dict[str, float] = field(default_factory=dict)
    retention: float | None = None
    confident_errors: float | None = None
    #: How many questions the recall figures rest on.
    recall_n: int | None = None

    def kld(self, use: str) -> float | None:
        """Scored KLD for a use case, or None if a slice it weights was not scored."""
        mix = MIXES[use]
        if any(s not in self.excess for s in mix):
            return None
        return sum(w * self.excess[s] for s, w in mix.items())

    def metric(self, name: str, use: str = "agentic") -> float | None:
        if name == "kld":
            return self.kld(use)
        return getattr(self, name)

    def interval(self, name: str) -> tuple[float, float] | None:
        """A 95% Wilson interval around a recall figure, for comparing two within noise."""
        p, n = self.metric(name), self.recall_n
        if p is None or not n or name == "kld":
            return None
        z = 1.96
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True, slots=True)
class EvalSet:
    base: str
    scored: tuple[Scored, ...]
    slices: tuple[str, ...]

    def of(self, repo: str, revision: str | None = None) -> list[Scored]:
        return [s for s in self.scored
                if s.repo == repo and (revision is None or s.revision == revision)]

    def find(self, label: str) -> Scored | None:
        return next((s for s in self.scored if s.label == label), None)


def load(directory: Path | str, base: str = "") -> EvalSet:
    """An eval set from its directory. Rows that are not a scored checkpoint -- the
    unquantized reference, the noise floor, baselines -- are read for what they set (the
    floors) and not listed."""
    d = Path(directory)
    manifest = {}
    if (d / "manifest.json").is_file():
        manifest = json.loads((d / "manifest.json").read_text())
    rows: dict[str, dict] = {}
    floors: dict[str, float] = {}
    slices = []
    for path in sorted(d.glob("qb_*.json")):
        sl = path.stem.removeprefix("qb_")
        data = json.loads(path.read_text())
        if sl == "recall" or sl.startswith("recall_"):
            for r in data:
                if "recall_kept" in r:
                    row = rows.setdefault(r["label"], {"group": r.get("group")})
                    row.update(retention=r["recall_kept"],
                               confident_errors=r.get("recall_confident_errors"),
                               recall_n=r.get("recall_known_rows"),
                               vram=row.get("vram") or r.get("vram_gb"))
            continue
        floor = next((r["kld"] for r in data if r.get("group") == "noise_floor"
                      or r["label"] == "Noise floor"), None)
        if floor is None:
            continue
        slices.append(sl)
        floors[sl] = floor
        for r in data:
            if "kld" not in r:
                continue
            row = rows.setdefault(r["label"], {"group": r.get("group")})
            row.setdefault("excess", {})[sl] = r["kld"] - floor
            row["vram"] = row.get("vram") or r.get("vram_gb")
    scored = []
    for label, row in rows.items():
        if row.get("group") in ("reference", "noise_floor") or label.startswith("baseline:"):
            continue
        where = manifest.get(label) or {}
        m = LABEL.match(label)
        repo = where.get("repo") or (m["repo"] if m else None)
        if repo is None:
            continue   # a rung named only for a card's own ladder: nothing to find it by
        scored.append(Scored(
            label=label, repo=repo,
            revision=where.get("revision") or (m["revision"] if m else None),
            commit=where.get("commit"), group=row.get("group") or "?",
            vram_gib=row.get("vram"), excess=row.get("excess", {}),
            retention=row.get("retention"), confident_errors=row.get("confident_errors"),
            recall_n=row.get("recall_n")))
    return EvalSet(base=base, scored=tuple(scored), slices=tuple(slices))


def stale(s: Scored, commit: str | None) -> bool:
    """Whether an eval was of an earlier commit of its revision than the one there now."""
    return bool(s.commit and commit and s.commit != commit)
