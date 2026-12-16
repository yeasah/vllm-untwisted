"""Quality evals of a base model's quants: what choosing one by quality is chosen from.

Eval sets are published apart from the application (`yeasah/exl3-evals`; the plugin's
docs/evalset.md), so they can be kept current without a release: a directory per base model,
`<org>/<model>/`, and an `index.json` of every set at the root. A set is one evaluation --
qbench's own output, `qb_<slice>.json`, with every checkpoint scored labelled for where it
came from, `ref:<repo>@<revision>`, and described in `members.json`: the commit it was scored
at, the last commit that touched its weights, its sizes, the engine that scored it.
`eval.json` says which version of the set's structure it is; a version this reader does not
know is refused rather than misread.

What is read, per member:

- **KLD in excess of the noise floor**, per slice: each slice's floor (bf16 rounding noise)
  taken off, so slices add up. A set carries no weights for combining them -- that is the
  reader's decision -- so it is scored for the use a person names: **chat** with qbench's
  defaults (real user prompts 0.8, agent sessions 0.2), **agentic** as the cards weight an
  agent-first model (0.3, 0.7).
- **Fact retention** (`recall_kept`: of the facts the unquantized model knows, the share kept)
  and the **confident error rate** (`recall_confident_errors`: wrong answers given with
  confidence), with the questions behind them, for an interval.
- **Size as served**, as the cards plot it: the language model's weights without the input
  embedding, a vision encoder or the MTP head.

Lower is better for KLD and confident errors, higher for retention (`BETTER`).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

#: The structures of `eval.json` this reader understands (docs/evalset.md, "Fingerprint").
VERSIONS = (1,)

#: Slice weights for a use case. qbench's default mix leans to chat; the cards weight a model
#: its publisher positions for agent work 0.3 / 0.7 (the plugin's quantization/composite/).
MIXES = {
    "chat": {"wild": 0.8, "swe": 0.2},
    "agentic": {"wild": 0.3, "swe": 0.7},
}

#: The metrics a choice can be made by, and which way is better.
METRICS = ("kld", "retention", "confident_errors")
BETTER = {"kld": "lower", "retention": "higher", "confident_errors": "lower"}

LABEL = re.compile(r"^(?:ref:|thr:)?(?P<repo>[^@\s]+/[^@\s]+)(?:@(?P<revision>\S+))?$")
GiB = 2**30


class EvalSetError(ValueError):
    """An eval set that cannot be read as what it says it is."""


@dataclass(frozen=True, slots=True)
class Scored:
    label: str
    repo: str
    #: An EXL3 branch, a GGUF quant type, or a checkpoint's revision (`main`).
    revision: str | None
    #: What was scored, and the last commit that touched its weights there.
    commit: str | None
    weights_commit: str | None
    #: exllamav3, llamacpp or transformers -- what scored it, and how it is served.
    engine: str
    vram_gib: float | None
    #: A GGUF member's own files: what its weights are, within a repo of many.
    files: tuple[str, ...] = ()
    #: KLD over the noise floor, by slice.
    excess: dict[str, float] = field(default_factory=dict)
    retention: float | None = None
    confident_errors: float | None = None
    #: How many questions the recall figures rest on.
    recall_n: int | None = None
    #: The bit rate its sizes record.
    bits: float | None = None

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

    def band(self, name: str, use: str = "agentic") -> float:
        """How far from this score another counts as tied with it: 10% of a KLD, a recall
        figure's own interval (half of it), nothing for bits."""
        value = self.metric(name, use)
        if value is None:
            return 0.0
        if name == "kld":
            return 0.10 * value
        iv = self.interval(name)
        return (iv[1] - iv[0]) / 2 if iv else 0.0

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
    version: int
    base_revision: str | None
    scored: tuple[Scored, ...]
    slices: tuple[str, ...]

    def find(self, label: str) -> Scored | None:
        return next((s for s in self.scored if s.label == label), None)


def served_gib(sizes: dict | None) -> float | None:
    """The cards' size axis: language-model weights, without the input embedding, a vision
    encoder or the MTP head -- unless the member stores no head of its own (`head` 0): a
    tied checkpoint's head is its embedding, on the card all the same. LFM3-1.7B's GGUFs
    store none, its EXL3 quants a quantized one; without the embedding the GGUFs read as if
    they served with no head at all (the user, 2026-12-15)."""
    if not sizes or not sizes.get("total"):
        return None
    tied = "head" in sizes and not sizes["head"]
    return (sizes["total"] - (0 if tied else sizes.get("embed", 0)) - sizes.get("encoder", 0)
            - sizes.get("mtp", 0)) / GiB


def load(directory: Path | str, base: str = "") -> EvalSet:
    """An eval set from its directory. Rows that are not a member -- the unquantized
    reference, the noise floor, uncalibrated baselines -- are read for what they set (the
    floors) and not listed."""
    d = Path(directory)
    info = json.loads((d / "eval.json").read_text()) if (d / "eval.json").is_file() else {}
    version = info.get("evalset_version")
    if version not in VERSIONS:
        raise EvalSetError(f"{d.name}: eval set version {version} is not one this reads "
                           f"({', '.join(map(str, VERSIONS))})")
    members = {}
    if (d / "members.json").is_file():
        members = json.loads((d / "members.json").read_text()).get("members", {})
    rows: dict[str, dict] = {}
    slices = []
    for path in sorted(d.glob("qb_*.json")):
        sl = path.stem.removeprefix("qb_")
        data = json.loads(path.read_text())
        if sl == "recall" or sl.startswith("recall_"):
            for r in data:
                if "recall_kept" in r:
                    rows.setdefault(r["label"], {}).update(
                        retention=r["recall_kept"],
                        confident_errors=r.get("recall_confident_errors"),
                        recall_n=r.get("recall_known_rows"))
            continue
        floor = next((r["kld"] for r in data if r.get("group") == "noise_floor"
                      or r["label"] == "Noise floor"), None)
        if floor is None:
            continue
        slices.append(sl)
        for r in data:
            if "kld" in r:
                row = rows.setdefault(r["label"], {})
                row.setdefault("excess", {})[sl] = r["kld"] - floor
                row.setdefault("vram", r.get("vram_gb"))
    scored = []
    for label, member in members.items():
        if label.startswith("baseline:"):
            continue
        row = rows.get(label, {})
        m = LABEL.match(label)
        repo = member.get("repo") or (m["repo"] if m else None)
        if repo is None:
            continue
        scored.append(Scored(
            label=label, repo=repo,
            revision=member.get("revision") or (m["revision"] if m else None),
            commit=member.get("commit"), weights_commit=member.get("weights_commit"),
            engine=member.get("engine") or "?",
            vram_gib=served_gib(member.get("sizes")) or row.get("vram"),
            files=tuple(member.get("files") or ()), excess=row.get("excess", {}),
            retention=row.get("retention"), confident_errors=row.get("confident_errors"),
            recall_n=row.get("recall_n"), bits=(member.get("sizes") or {}).get("bits")))
    return EvalSet(base=base, version=version,
                   base_revision=(info.get("base") or {}).get("revision"),
                   scored=tuple(scored), slices=tuple(slices))


def where(root: Path | str, base: str) -> Path:
    """A base model's set within a tree laid out as the repo is: `<org>/<model>/`."""
    return Path(root) / base
