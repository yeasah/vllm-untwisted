"""A quant chosen by a rule rather than exactly: the candidates it resolves to, each with its
score on what "quality" means for the intent (docs/design/quality.md, "Choosing a quant by
quality").

Pure: what the hub and the eval set say comes in as arguments.

- **By bits**: one quant's revisions at a bit rate or more. The rate is read from the revision's
  name -- EXL3 names every branch for it -- and quality is the rate itself.
- **By evals**: every evaluated member of one family within the limits, ranked by one metric.
  A limit holds within a band, since the figures are measurements: a KLD up to 10% over its
  threshold, a recall figure whose 95% interval reaches it. A limit can be a value or another
  member's own score -- "no worse than" FP8, or a GGUF quant. A member whose eval is stale
  stays a candidate, its old scores flagged: quants are rarely republished worse, and leaving
  it out would most likely leave out the one that wins.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from vllm_untwisted import evals

BITS = re.compile(r"(\d+(?:\.\d+)?)bpw")
#: Revisions of one quant within this many bits count as the same rate.
BITS_BAND = 0.0


@dataclass(frozen=True, slots=True)
class Choice:
    """One candidate: a catalogue quant at a revision, and how good it is."""
    quant_id: str
    quant_name: str
    revision: str
    #: The ranking metric's value, which way is better, and how near counts as tied.
    quality: float | None
    higher_is_better: bool
    band: float = 0.0
    #: Every score known for it.
    scores: dict = field(default_factory=dict)
    #: Whether its eval is of weights its revision no longer holds; None if not evaluated.
    stale: bool | None = None

    @property
    def key(self) -> str:
        return f"{self.quant_name}@{self.revision}"

    def to_doc(self) -> dict:
        return {"quant_id": self.quant_id, "quant": self.quant_name, "revision": self.revision,
                "quality": self.quality, "higher_is_better": self.higher_is_better,
                "band": self.band, "scores": self.scores, "stale": self.stale}


def bits_of(revision: str) -> float | None:
    m = BITS.search(revision)
    return float(m.group(1)) if m else None


def by_bits(quant_id: str, quant_name: str, revisions: Iterable[str],
            min_bits: float) -> list[Choice]:
    """A quant's revisions at `min_bits` or more, the highest rate first."""
    out = []
    for r in revisions:
        bits = bits_of(r)
        if bits is not None and bits >= min_bits:
            out.append(Choice(quant_id, quant_name, r, bits, True, BITS_BAND, {"bits": bits}))
    return sorted(out, key=lambda c: -c.quality)


@dataclass(frozen=True, slots=True)
class Member:
    """An eval-set member with what the catalogue makes of it."""
    scored: evals.Scored
    quant_id: str | None
    quant_name: str | None
    family: str | None
    stale: bool | None = None


def meets(s: evals.Scored, limit: dict, use: str,
          reference: evals.Scored | None) -> str | None:
    """Why a member misses a limit, within its band -- or None if it meets it."""
    metric = limit["metric"]
    value = s.metric(metric, use)
    if value is None:
        return f"not scored for {metric}"
    if "no_worse_than" in limit:
        if reference is None:
            return f"no member {limit['no_worse_than']!r} to compare with"
        target = reference.metric(metric, use)
        if target is None:
            return f"{limit['no_worse_than']} is not scored for {metric}"
        lower = evals.BETTER[metric] == "lower"
    else:
        lower = "at_most" in limit
        target = limit["at_most"] if lower else limit["at_least"]
    if metric == "kld":
        ok = value <= target * 1.10 if lower else value >= target * 0.90
    else:
        low, high = s.interval(metric) or (value, value)
        ok = low <= target if lower else high >= target
    if ok:
        return None
    return f"{metric} {value:.4g} against {target:.4g}"


def scores_of(s: evals.Scored, use: str) -> dict:
    """What a fit records of a candidate's scores: enough to judge limits again
    (`from_scores`), and its KLD for the use, to read."""
    return {"label": s.label, "kld": s.kld(use), "excess": dict(s.excess),
            "retention": s.retention, "confident_errors": s.confident_errors,
            "recall_n": s.recall_n, "bits": s.bits}


def from_scores(scores: dict) -> evals.Scored:
    return evals.Scored(scores.get("label", ""), "", None, None, None, "", None,
                        excess=scores.get("excess") or {}, retention=scores.get("retention"),
                        confident_errors=scores.get("confident_errors"),
                        recall_n=scores.get("recall_n"), bits=scores.get("bits"))


def by_evals(members: Sequence[Member], *, family: str, use: str, limits: Sequence[dict],
             rank_by: str, references: dict[str, evals.Scored]
             ) -> tuple[list[Choice], list[tuple[str, str]]]:
    """The family's members within every limit, best first by `rank_by`; and those left out,
    with why. References are found by label among every member, of any family."""
    chosen, left = [], []
    for m in members:
        if m.family != family or m.quant_id is None or not m.scored.revision:
            continue
        why = next((w for limit in limits
                    if (w := meets(m.scored, limit, use,
                                   references.get(limit.get("no_worse_than", "")))) is not None),
                   None)
        if why is not None:
            left.append((m.scored.label, why))
            continue
        s = m.scored
        quality = s.bits if rank_by == "bits" else s.metric(rank_by, use)
        higher = rank_by == "bits" or evals.BETTER.get(rank_by) == "higher"
        chosen.append(Choice(
            m.quant_id, m.quant_name, s.revision, quality, higher,
            0.0 if rank_by == "bits" else s.band(rank_by, use),
            scores_of(s, use), m.stale))
    chosen.sort(key=lambda c: (c.quality is None,
                               -(c.quality or 0) if c.higher_is_better else (c.quality or 0)))
    return chosen, left
