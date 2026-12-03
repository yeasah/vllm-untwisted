"""A quant chosen by a rule: which candidates it resolves to, and how good each is --
pure, with the eval set and the hub's branches handed in."""

import pytest

from vllm_untwisted import evals
from vllm_untwisted import selection as S


def test_by_bits_takes_the_revisions_at_the_rate_or_more_highest_first():
    found = S.by_bits("q1", "EXL3", ["2.0bpw", "4.0bpw", "6.0bpw", "3.5bpw", "main"], 3.5)
    assert [c.revision for c in found] == ["6.0bpw", "4.0bpw", "3.5bpw"]
    assert found[0].quality == 6.0 and found[0].higher_is_better
    assert found[0].key == "EXL3@6.0bpw"


def scored(label, *, kld=None, retention=None, errors=None, n=3000, bits=4.0):
    # Agentic weights wild 0.3, swe 0.7: equal excess on both is the KLD itself.
    excess = {"wild": kld, "swe": kld} if kld is not None else {}
    return evals.Scored(label, "org/m", label.split("@")[-1], None, None, "exllamav3", None,
                        excess=excess, retention=retention, confident_errors=errors,
                        recall_n=n, bits=bits)


def member(label, family="exl3", stale=False, **kw):
    return S.Member(scored(label, **kw), "q-" + family, family.upper(), family, stale)


def test_a_kld_limit_holds_within_ten_percent():
    limit = {"metric": "kld", "at_most": 0.010}
    assert S.meets(scored("a", kld=0.0109), limit, "agentic", None) is None
    assert "kld" in S.meets(scored("a", kld=0.0111), limit, "agentic", None)


def test_a_recall_limit_holds_if_its_interval_reaches_it():
    limit = {"metric": "retention", "at_least": 0.95}
    assert S.meets(scored("a", retention=0.945, n=3000), limit, "agentic", None) is None
    # The same figure on fewer questions has a wider interval: still within.
    assert S.meets(scored("a", retention=0.93, n=300), limit, "agentic", None) is None
    assert S.meets(scored("a", retention=0.93, n=3000), limit, "agentic", None) is not None
    errors = {"metric": "confident_errors", "at_most": 0.02}
    assert S.meets(scored("a", errors=0.021), errors, "agentic", None) is None
    assert S.meets(scored("a", errors=0.05), errors, "agentic", None) is not None


def test_no_worse_than_compares_with_another_members_score():
    ref = scored("ref:other/M-GGUF@Q4_K_M", kld=0.020)
    limit = {"metric": "kld", "no_worse_than": "ref:other/M-GGUF@Q4_K_M"}
    assert S.meets(scored("a", kld=0.021), limit, "agentic", ref) is None
    assert S.meets(scored("a", kld=0.030), limit, "agentic", ref) is not None
    assert "no member" in S.meets(scored("a", kld=0.01), limit, "agentic", None)


def test_by_evals_stays_in_the_family_keeps_stale_evals_and_ranks_by_the_metric():
    gguf = S.Member(scored("ref:other/M-GGUF@Q4_K_M", kld=0.020), None, None, None)
    members = [
        member("ref:org/m@3.0bpw", kld=0.030, bits=3.0),
        member("ref:org/m@4.0bpw", kld=0.015, bits=4.0, stale=True),
        member("ref:org/m@5.0bpw", kld=0.008, bits=5.0),
        member("ref:org/m-fp8@main", family="fp8", kld=0.001),
        gguf,
    ]
    found, left = S.by_evals(
        members, family="exl3", use="agentic", rank_by="kld",
        limits=[{"metric": "kld", "no_worse_than": "ref:other/M-GGUF@Q4_K_M"}],
        references={m.scored.label: m.scored for m in members})
    assert [c.revision for c in found] == ["5.0bpw", "4.0bpw"]     # fp8: another family
    assert found[1].stale is True                                  # kept, and flagged
    assert not found[0].higher_is_better and found[0].band == pytest.approx(0.0008)
    assert [label for label, _ in left] == ["ref:org/m@3.0bpw"]
    # Ranked by bits instead: the rate, highest first.
    by_bits, _ = S.by_evals(members, family="exl3", use="agentic", rank_by="bits",
                            limits=[], references={})
    assert [c.quality for c in by_bits] == [5.0, 4.0, 3.0]


def test_recorded_scores_judge_a_limit_again():
    s = scored("ref:org/m@4.0bpw", kld=0.015, retention=0.95)
    again = S.from_scores(S.scores_of(s, "agentic"))
    assert again.kld("agentic") == pytest.approx(0.015)
    assert S.meets(again, {"metric": "kld", "at_most": 0.01}, "agentic", None) is not None
