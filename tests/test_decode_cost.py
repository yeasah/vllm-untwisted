"""The expert cache's cost to decode, estimated -- checked against what the plugin measured,
since a model of this is only worth what it predicts."""

import pytest

from vllm_untwisted import decode_cost as D

#: Qwen3.6-35B-A3B 4.00bpw: 40 MoE layers, 8 of 256 experts a token, 15.15 GiB of them.
QWEN36 = D.Shape(layers=40, top_k=8, expert_bytes=15.15 * D.GiB / (40 * 256))
#: The 3060 in the plugin's WSL2 series: its link, as the plugin measured it.
GODEL = D.Link(host_gbps=23.7)


def at(share: float, total: float = 15.15) -> D.Placement:
    return D.Placement(vram=share * total, host=(1 - share) * total, disk=0.0)


def test_the_hit_curve_is_the_recorded_one_and_monotone():
    assert D.hit_rate(0.4) == pytest.approx(0.85)
    assert D.hit_rate(0.45) == pytest.approx(0.875)
    assert D.hit_rate(0.0) == 0.0 and D.hit_rate(1.0) == 1.0
    shares = [i / 100 for i in range(101)]
    assert all(D.hit_rate(a) <= D.hit_rate(b) for a, b in zip(shares, shares[1:]))


def test_it_predicts_the_plugins_3060_series_from_one_point():
    """docs/expert-cache.md, "Residency against throughput under WSL2 + Docker": 36, 33 and
    31 t/s at 45%, 31% and 23% in VRAM. Calibrated on the first, the others within 2%."""
    base = D.from_measurement(QWEN36, at(0.45), GODEL, token_ms=1000 / 36)
    assert 20 < base.resident_ms < 27   # overhead, mostly: bandwidth alone says ~11 ms
    for share, measured_tps in ((0.31, 33), (0.23, 31)):
        predicted = D.predict(base, QWEN36, at(share), GODEL)
        assert predicted.token_ms == pytest.approx(1000 / measured_tps, rel=0.02)


def test_the_slowdown_is_the_share_of_a_token_spent_waiting_on_experts():
    base = D.from_measurement(QWEN36, at(0.45), GODEL, token_ms=1000 / 36)
    assert base.slowdown == pytest.approx(base.miss_ms / base.token_ms)
    resident = D.predict(base, QWEN36, at(1.0), GODEL)
    assert resident.slowdown == 0.0 and resident.token_ms == base.resident_ms
    assert D.predict(base, QWEN36, at(0.23), GODEL).slowdown > base.slowdown


def test_disk_costs_its_own_rate():
    split = D.Placement(vram=5.0, host=5.0, disk=5.15)
    fast = D.miss_ms(QWEN36, split, D.Link(23.7, disk_gbps=23.7))
    slow = D.miss_ms(QWEN36, split, D.Link(23.7, disk_gbps=5.0))
    assert slow > fast * 1.5
    # Unmeasured disk is assumed slow, never free.
    assert D.miss_ms(QWEN36, split, D.Link(23.7)) > slow


def test_a_measured_hit_rate_moves_the_share_the_curve_is_read_at():
    p = at(0.40)   # the curve says 85%
    assert D.calibrate(p, 0.85) == pytest.approx(1.0)
    assert D.share_for(D.hit_rate(0.37)) == pytest.approx(0.37)
    worse = D.calibrate(p, 0.70)          # hits as the curve does at 0.24 of the experts
    assert worse == pytest.approx(D.share_for(0.70) / 0.40)
    assert D.miss_ms(QWEN36, p, GODEL, scale=worse) == pytest.approx(D.miss_ms(QWEN36, at(0.40 * worse), GODEL))
    assert D.calibrate(p, None) == 1.0


def test_one_measurement_carries_to_another_share_as_a_share_not_as_misses():
    """Gemma 4 26B on a 5060 Ti (2026-12-05): 99.4% hits at 71% resident; then 86.6% at 35%.
    Calibrated on the first, the second is predicted within two points -- where a multiplier
    on the misses said 97%."""
    gemma = D.Placement(vram=8.25, host=3.35, disk=0.0)
    k = D.calibrate(gemma, 0.994)
    predicted = D.hit_rate(min(0.3517 * k, 1.0))
    assert predicted == pytest.approx(0.866, abs=0.02)
    assert 1 - (1 - D.hit_rate(0.3517)) * ((1 - 0.994) / (1 - D.hit_rate(0.7112))) > 0.96


def test_freed_vram_becomes_slots_and_comes_off_disk_first():
    p = D.Placement(vram=10.37, host=6.50, disk=5.62)   # the 6.00bpw capture
    q = D.moved(p, freed_gib=2.0, host_rows_gib=6.50)
    assert (q.vram, q.host) == pytest.approx((12.37, 6.50))
    assert q.disk == pytest.approx(3.62) and q.total == pytest.approx(p.total)
    assert D.moved(p, freed_gib=50, host_rows_gib=6.5).share == 1.0


def test_a_step_of_tokens_reads_experts_of_its_own_and_bounds_the_depth_that_pays():
    """Each token verified routes to experts of its own: on a cached MoE a step's cost
    climbs with its tokens, and with few experts in VRAM, past a few no draft pays."""
    assert D.distinct(256, 8, 1) == pytest.approx(8)
    assert 8 < D.distinct(256, 8, 4) < 32                       # some read twice
    shape, link = D.Shape(40, 8, 1.2e6), D.Link(24.0, 4.0)
    few = D.Placement(2.0, 13.0, 0.0)
    ratio = lambda n: D.step_ratio(shape, few, link, 10.0, 256, n)     # noqa: E731
    assert ratio(1) == pytest.approx(1.0) and ratio(8) > 3.0
    assert D.useful_depth(ratio, acceptance=0.5) <= 2
    resident = D.Placement(15.0, 0.0, 0.0)
    assert D.step_ratio(shape, resident, link, 10.0, 256, 8) == 1.0
    assert D.useful_depth(lambda n: 1.0, acceptance=0.5) == 16
