"""Unit tests for analysis/density.py (PCU weights, oversaturation, thresholds, history)."""

from __future__ import annotations

import pytest

from traffic_streamliner.analysis.density import DensityAnalyzer
from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import (
    CongestionLevel,
    LaneObservation,
    LaneRole,
    MetricPrecision,
    SourceType,
    VehicleType,
)


def _obs(
    lane_id: str,
    *,
    counts: dict,
    queued: dict | None = None,
    discharged: int = 0,
    capacity: float = 10.0,
    ts: float = 30.0,
    est_wait: float = 0.0,
) -> LaneObservation:
    occ_total = sum(counts.values())
    q_dict = queued or {}
    q_total = sum(q_dict.values())
    return LaneObservation(
        lane_id=lane_id,
        approach=lane_id,
        timestamp_sec=ts,
        source_type=SourceType.VIDEO,
        metric_precision=MetricPrecision.ESTIMATED,
        current_occupancy_count=occ_total,
        queued_count=q_total,
        cumulative_count=occ_total + discharged,
        discharged_count=discharged,
        vehicle_counts_by_type=counts,
        queued_counts_by_type=q_dict,
        estimated_wait_sec=est_wait,
        capacity_pcu=capacity,
    )


def test_pcu_weights_and_oversaturation_preserved() -> None:
    cfg = load_config().density
    analyzer = DensityAnalyzer(cfg)

    # 2 cars (2*1.0=2.0) + 2 motorcycles (2*0.5=1.0) + 1 bus (2.5) + 2 trucks (2*3.0=6.0) = 11.5 PCU
    obs_high = _obs(
        "N",
        counts={
            VehicleType.CAR: 2,
            VehicleType.MOTORCYCLE: 2,
            VehicleType.BUS: 1,
            VehicleType.TRUCK: 2,
        },
        queued={VehicleType.CAR: 1, VehicleType.TRUCK: 1},  # queued PCU = 4.0
        discharged=6,
        capacity=10.0,
        ts=30.0,
        est_wait=12.5,
    )
    snap = analyzer.analyze_observations([obs_high])
    st = snap.lane_states["N"]
    assert st.pcu_load == pytest.approx(11.5)
    assert st.queued_pcu == pytest.approx(4.0)
    assert st.density_score == pytest.approx(1.15)  # > 1.0 preserved for oversaturated lane
    assert st.congestion_level == CongestionLevel.HIGH
    assert st.throughput_vpm == pytest.approx(12.0)  # 6 vehicles in 30s = 12 vpm
    assert st.queued_wait_time_sec == pytest.approx(12.5)
    assert st.source_type == SourceType.VIDEO
    assert st.metric_precision == MetricPrecision.ESTIMATED
    assert snap.most_congested_lane == "N"


def test_congestion_threshold_boundaries() -> None:
    cfg = load_config().density  # low_max=0.35, moderate_max=0.70
    analyzer = DensityAnalyzer(cfg)

    # capacity=10.0 -> 3.4 PCU => 0.34 (<0.35 LOW), 3.5 PCU => 0.35 (MODERATE), 7.0 PCU => 0.70 (HIGH)
    assert analyzer.classify_congestion(0.349) == CongestionLevel.LOW
    assert analyzer.classify_congestion(0.35) == CongestionLevel.MODERATE
    assert analyzer.classify_congestion(0.699) == CongestionLevel.MODERATE
    assert analyzer.classify_congestion(0.70) == CongestionLevel.HIGH


def test_empty_lanes_and_most_congested_selection() -> None:
    cfg = load_config().density
    analyzer = DensityAnalyzer(cfg)

    empty_obs = [
        _obs(lid, counts={VehicleType.CAR: 0}, capacity=12.0, ts=10.0)
        for lid in ("N", "S", "E", "W")
    ]
    snap_empty = analyzer.analyze_observations(empty_obs)
    assert snap_empty.most_congested_lane is None
    assert snap_empty.max_density_score == 0.0
    assert snap_empty.avg_density_score == 0.0
    for st in snap_empty.lane_states.values():
        assert st.congestion_level == CongestionLevel.LOW

    mixed_obs = [
        _obs("N", counts={VehicleType.CAR: 3}, capacity=10.0, ts=20.0),         # 0.30 LOW
        _obs("S", counts={VehicleType.BUS: 2}, capacity=10.0, ts=20.0),         # 0.50 MODERATE
        _obs("E", counts={VehicleType.TRUCK: 3}, capacity=10.0, ts=20.0),       # 0.90 HIGH
        _obs("W", counts={VehicleType.MOTORCYCLE: 2}, capacity=10.0, ts=20.0),  # 0.10 LOW
    ]
    snap_mixed = analyzer.analyze_observations(mixed_obs)
    assert snap_mixed.most_congested_lane == "E"
    assert snap_mixed.max_density_score == pytest.approx(0.90)
    assert snap_mixed.avg_density_score == pytest.approx((0.30 + 0.50 + 0.90 + 0.10) / 4.0)


def test_rolling_history_window_retention() -> None:
    cfg = load_config().density
    analyzer = DensityAnalyzer(cfg)
    limit = cfg.history_window_size

    for step in range(limit + 15):
        obs = _obs("N", counts={VehicleType.CAR: step % 5}, capacity=10.0, ts=float(step))
        analyzer.analyze_observations([obs])

    hist = analyzer.get_history("N")
    assert len(hist) == limit
    assert hist[0].timestamp_sec == 15.0
    assert hist[-1].timestamp_sec == float(limit + 14)


def test_full_session_peak_preserved_after_rolling_history_expiry() -> None:
    cfg = load_config().density
    analyzer = DensityAnalyzer(cfg)
    limit = cfg.history_window_size

    # Early spike at t=0.0: 3 trucks = 9.0 PCU -> density 0.90
    early_spike = _obs("N", counts={VehicleType.TRUCK: 3}, capacity=10.0, ts=0.0)
    analyzer.analyze_observations([early_spike])

    # Push spike out of rolling history with low-density frames (1 car = 1.0 PCU -> density 0.10)
    for step in range(1, limit + 25):
        low = _obs("N", counts={VehicleType.CAR: 1}, capacity=10.0, ts=float(step))
        snap = analyzer.analyze_observations([low])

    hist = analyzer.get_history("N")
    assert len(hist) == limit
    assert max(h.density_score for h in hist) == pytest.approx(0.10)

    # Full-session peak remains 0.90 / 9.0 PCU @ t=0.0
    peak = analyzer.get_session_peak("N")
    assert peak.peak_pcu_load == pytest.approx(9.0)
    assert peak.peak_density_score == pytest.approx(0.90)
    assert peak.peak_timestamp_sec == pytest.approx(0.0)
    assert snap.session_peaks["N"].peak_density_score == pytest.approx(0.90)

    # Reset clears both rolling history and full-session peaks
    analyzer.reset()
    assert analyzer.get_history("N") == []
    assert analyzer.get_session_peak("N").peak_density_score == 0.0


def test_lane_roles_and_unavailable_observations() -> None:
    cfg = load_config().density
    analyzer = DensityAnalyzer(cfg)

    obs_in = _obs("N", counts={VehicleType.CAR: 3}, capacity=10.0, ts=5.0)
    obs_out = LaneObservation(
        lane_id="S_OUT",
        approach="S",
        timestamp_sec=5.0,
        source_type=SourceType.VIDEO,
        metric_precision=MetricPrecision.ESTIMATED,
        current_occupancy_count=4,
        vehicle_counts_by_type={VehicleType.TRUCK: 3},
        capacity_pcu=10.0,
        lane_role=LaneRole.OUTGOING,
        scheduling_eligible=True,  # forced False by LaneObservation invariant
    )
    obs_unavail = LaneObservation(
        lane_id="W_MON",
        approach="W",
        timestamp_sec=5.0,
        source_type=SourceType.VIDEO,
        metric_precision=MetricPrecision.ESTIMATED,
        lane_role=LaneRole.MONITORING_ONLY,
        observation_available=False,
        capacity_pcu=10.0,
    )
    snap = analyzer.analyze_observations([obs_in, obs_out, obs_unavail])
    assert snap.lane_states["S_OUT"].scheduling_eligible is False
    assert snap.lane_states["W_MON"].observation_available is False
    assert snap.most_congested_lane == "S_OUT"
    assert snap.most_congested_eligible_lane == "N"
    # Average density considers only available lanes (N=0.30, S_OUT=0.90 -> 0.60), ignoring W_MON
    assert snap.avg_density_score == pytest.approx(0.60)

