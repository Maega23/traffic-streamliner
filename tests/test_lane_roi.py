"""Deterministic unit tests for vision/lane_roi.py (ROI validation, queues, stop lines, expiry)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import (
    AnchorPoint,
    LaneRole,
    MetricPrecision,
    SourceType,
    VehicleDetection,
    VehicleType,
)
from traffic_streamliner.vision.lane_roi import (
    LaneAnalyzer,
    LaneConfigError,
    annotate_lane_analysis,
    load_lane_roi_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_det(
    track_id,
    cx: float,
    cy: float,
    *,
    w: float = 40.0,
    h: float = 30.0,
    vtype: VehicleType = VehicleType.CAR,
    conf: float = 0.85,
) -> VehicleDetection:
    x1 = int(round(cx - w / 2.0))
    y1 = int(round(cy - h / 2.0))
    x2 = int(round(cx + w / 2.0))
    y2 = int(round(cy + h / 2.0))
    return VehicleDetection(
        track_id=track_id,
        vehicle_type=vtype,
        confidence=conf,
        bbox_xyxy=(x1, y1, x2, y2),
        center_xy=(cx, cy),
    )


def test_load_sample_and_intersection_lane_configs() -> None:
    sample_roi = load_lane_roi_config(
        PROJECT_ROOT / "configs" / "lanes_sample.json",
        expected_width=640,
        expected_height=360,
    )
    assert set(sample_roi.lanes.keys()) == {"N", "S", "E", "W"}

    cm_roi = load_lane_roi_config(
        PROJECT_ROOT / "configs" / "lanes_intersection_chiangmai.json",
        expected_width=640,
        expected_height=360,
    )
    assert set(cm_roi.lanes.keys()) == {"NORTH_IN", "EAST_IN", "SOUTH_OUT", "WEST_SIDE"}


def test_lane_roi_validation_rejects_bad_geometry_and_overlaps(tmp_path: Path) -> None:
    base = {
        "frame_width": 640,
        "frame_height": 360,
        "lanes": {
            "N": {
                "approach": "N",
                "capacity_pcu": 10.0,
                "polygon": [[100, 10], [200, 10], [200, 150], [100, 150]],
                "stop_line": [[100, 145], [200, 145]],
            }
        },
    }

    def _write_and_load(payload: dict, **kwargs):
        p = tmp_path / "lanes.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return load_lane_roi_config(p, **kwargs)

    # Frame dimension mismatch
    with pytest.raises(LaneConfigError):
        _write_and_load(base, expected_width=800)

    # Invalid approach
    bad_app = json.loads(json.dumps(base))
    bad_app["lanes"]["N"]["approach"] = "X"
    with pytest.raises(LaneConfigError):
        _write_and_load(bad_app)

    # Out-of-bounds polygon point
    oob = json.loads(json.dumps(base))
    oob["lanes"]["N"]["polygon"][1] = [700, 10]
    with pytest.raises(LaneConfigError):
        _write_and_load(oob)

    # Degenerate zero-area collinear polygon
    collinear = json.loads(json.dumps(base))
    collinear["lanes"]["N"]["polygon"] = [[10, 10], [50, 10], [100, 10]]
    with pytest.raises(LaneConfigError):
        _write_and_load(collinear)

    # Overlapping lanes rejected when max_overlap_ratio == 0.0
    overlap = json.loads(json.dumps(base))
    overlap["lanes"]["S"] = {
        "approach": "S",
        "capacity_pcu": 10.0,
        "polygon": [[150, 50], [250, 50], [250, 200], [150, 200]],
        "stop_line": [[150, 195], [250, 195]],
    }
    with pytest.raises(LaneConfigError, match="overlapping"):
        _write_and_load(overlap, max_overlap_ratio=0.0)

    # Same overlap succeeds when explicitly allowed, and assigns deterministically to at most 1 lane
    roi_allowed = _write_and_load(overlap, max_overlap_ratio=1.0)
    cfg = load_config().vision.lane_analysis
    analyzer = LaneAnalyzer(roi_allowed, cfg)
    # Point (160, 80) is inside both N (centroid 150,80 -> dist=10) and S (centroid 200,125 -> dist=60)
    assigned = analyzer.assign_lane((160.0, 80.0))
    assert assigned == "N"


def test_anchor_point_bottom_center_vs_center() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = load_config().vision.lane_analysis

    # Lane N covers x=[250,330], y=[10,150].
    # Vehicle bbox y=[135..175], x=[270..310]: center=(290, 155) OUTSIDE N, bottom_center=(290, 175) ALSO outside.
    # Vehicle bbox y=[110..160], x=[270..310]: center=(290, 135) INSIDE N, bottom_center=(290, 160) OUTSIDE N.
    det = VehicleDetection(
        track_id=1,
        vehicle_type=VehicleType.CAR,
        confidence=0.9,
        bbox_xyxy=(270, 110, 310, 160),
        center_xy=(290.0, 135.0),
    )
    a_bottom = LaneAnalyzer(roi, replace(cfg, anchor_point=AnchorPoint.BOTTOM_CENTER))
    a_center = LaneAnalyzer(roi, replace(cfg, anchor_point=AnchorPoint.CENTER))
    assert a_bottom.update([det], 0.0).observations["N"].current_occupancy_count == 0
    assert a_center.update([det], 0.0).observations["N"].current_occupancy_count == 1


def test_stationary_queue_vs_moving_and_duplicate_track_ids() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = replace(
        load_config().vision.lane_analysis,
        anchor_point=AnchorPoint.CENTER,
        stationary_speed_px_per_sec=10.0,
        min_stationary_sec=1.5,
    )
    analyzer = LaneAnalyzer(roi, cfg)

    # t=0.0: Track 1 (stationary in N at (290, 60)), Track 2 (moving fast in W at (40, 185))
    # Plus a duplicate Track 1 detection in same frame (must not double-count)
    d1 = _make_det(1, 290, 60)
    d1_dup = _make_det(1, 291, 60)
    d2 = _make_det(2, 40, 185)
    out0 = analyzer.update([d1, d1_dup, d2], timestamp_sec=0.0)
    assert out0.observations["N"].current_occupancy_count == 1
    assert out0.observations["N"].queued_count == 0  # min_stationary_sec=1.5 not yet elapsed
    assert out0.observations["N"].source_type == SourceType.VIDEO
    assert out0.observations["N"].metric_precision == MetricPrecision.ESTIMATED

    # t=1.0: Track 1 barely moved (2 px -> 2 px/s <= 10), Track 2 moved 60 px (60 px/s > 10)
    out1 = analyzer.update([_make_det(1, 292, 60), _make_det(2, 100, 185)], timestamp_sec=1.0)
    assert out1.observations["N"].queued_count == 0  # still < 1.5s

    # t=1.6: Track 1 stationary >= 1.5s -> queued! Track 2 moved another 50 px -> NOT queued!
    out2 = analyzer.update([_make_det(1, 292, 61), _make_det(2, 150, 185)], timestamp_sec=1.6)
    assert out2.observations["N"].queued_count == 1
    assert out2.observations["N"].estimated_wait_sec == pytest.approx(1.6, abs=1e-6)
    assert out2.observations["N"].oldest_queued_arrival_sec == pytest.approx(0.0, abs=1e-6)
    assert out2.observations["W"].current_occupancy_count == 1
    assert out2.observations["W"].queued_count == 0  # moving vehicle never marked queued


def test_directional_stop_line_crossing_and_jitter_guard() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = replace(load_config().vision.lane_analysis, anchor_point=AnchorPoint.CENTER)
    analyzer = LaneAnalyzer(roi, cfg)

    # Lane N stop_line is y=145, forward_unit=(0, +1) (moving South into intersection).
    # t=0.0: Track 10 inside N at (290, 130)
    analyzer.update([_make_det(10, 290, 130)], timestamp_sec=0.0)
    # t=0.5: Reverse jitter backward to (290, 120) -> must NOT trigger crossing
    out_rev = analyzer.update([_make_det(10, 290, 120)], timestamp_sec=0.5)
    assert out_rev.observations["N"].discharged_count == 0

    # t=1.0: Forward across stop line to (290, 160) -> discharges once
    out_fwd = analyzer.update([_make_det(10, 290, 160)], timestamp_sec=1.0)
    assert out_fwd.observations["N"].discharged_count == 1
    assert out_fwd.observations["N"].cumulative_count == 1

    # t=1.5 & 2.0: Jitter back behind and forward across stop line again -> must NOT recount ID 10
    analyzer.update([_make_det(10, 290, 140)], timestamp_sec=1.5)
    out_repeat = analyzer.update([_make_det(10, 290, 165)], timestamp_sec=2.0)
    assert out_repeat.observations["N"].discharged_count == 1


def test_lane_transition_untracked_and_track_expiry() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = replace(
        load_config().vision.lane_analysis,
        anchor_point=AnchorPoint.CENTER,
        min_stationary_sec=1.0,
        track_expiry_sec=2.0,
    )
    analyzer = LaneAnalyzer(roi, cfg)

    # t=0.0: Track 5 in W (120, 185) + 1 untracked car in W (80, 185)
    out0 = analyzer.update([_make_det(5, 120, 185), _make_det(None, 80, 185)], timestamp_sec=0.0)
    assert out0.observations["W"].current_occupancy_count == 2  # includes untracked
    assert out0.observations["W"].cumulative_count == 1        # excludes untracked
    assert out0.observations["W"].queued_count == 0

    # t=1.2: Track 5 temporarily occluded (missing), untracked gone
    out1 = analyzer.update([], timestamp_sec=1.2)
    assert out1.observations["W"].current_occupancy_count == 0
    assert out1.expired_track_ids == []  # 1.2s <= track_expiry_sec=2.0

    # t=1.8: Track 5 reappears after 1.8s gap (> max_occlusion_gap_sec=1.0s): unobserved time
    # must NOT count as continuously verified stationary time!
    out2 = analyzer.update([_make_det(5, 121, 185)], timestamp_sec=1.8)
    assert out2.observations["W"].queued_count == 0
    assert out2.observations["W"].current_occupancy_count == 1

    # t=2.2: Track 5 transitions to N (290, 80) well above W's stop line (y=150..220) -> no false discharge on W
    out3 = analyzer.update([_make_det(5, 290, 80)], timestamp_sec=2.2)
    assert out3.observations["W"].discharged_count == 0
    assert out3.observations["N"].cumulative_count == 1

    # t=5.0: Missing for > 2.0s -> Track 5 expired
    out4 = analyzer.update([], timestamp_sec=5.0)
    assert out4.expired_track_ids == [5]


def test_empty_lanes_and_annotation_output() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = load_config().vision.lane_analysis
    analyzer = LaneAnalyzer(roi, cfg)

    out = analyzer.update([], timestamp_sec=0.0)
    for lid in ("N", "S", "E", "W"):
        assert out.observations[lid].current_occupancy_count == 0
        assert out.observations[lid].queued_count == 0
        assert out.observations[lid].cumulative_count == 0
        assert out.observations[lid].discharged_count == 0

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    annotated = annotate_lane_analysis(frame, roi, out)
    assert annotated.shape == frame.shape
    assert np.any(annotated != frame)
    assert np.all(frame == 0)


def test_lane_roles_and_chiangmai_config_eligibility(tmp_path: Path) -> None:
    cm_roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_intersection_chiangmai.json")
    assert cm_roi.lanes["NORTH_IN"].lane_role == LaneRole.INCOMING
    assert cm_roi.lanes["NORTH_IN"].scheduling_eligible is True
    assert cm_roi.lanes["SOUTH_OUT"].lane_role == LaneRole.OUTGOING
    assert cm_roi.lanes["SOUTH_OUT"].scheduling_eligible is False
    assert cm_roi.lanes["WEST_SIDE"].lane_role == LaneRole.MONITORING_ONLY
    assert cm_roi.lanes["WEST_SIDE"].scheduling_eligible is False
    assert cm_roi.lanes["WEST_SIDE"].observation_available is False

    # Reject scheduling_eligible=True on outgoing lane
    bad_json = {
        "frame_width": 640,
        "frame_height": 360,
        "lanes": {
            "OUT_LANE": {
                "approach": "S",
                "lane_role": "outgoing",
                "scheduling_eligible": True,
                "capacity_pcu": 10.0,
                "polygon": [[330, 210], [410, 210], [410, 350], [330, 350]],
                "stop_line": [[330, 215], [410, 215]],
            }
        },
    }
    p = tmp_path / "bad_role.json"
    p.write_text(json.dumps(bad_json), encoding="utf-8")
    with pytest.raises(LaneConfigError, match="scheduling_eligible"):
        load_lane_roi_config(p)


def test_extended_queue_far_from_stop_line_and_queue_polygon(tmp_path: Path) -> None:
    # Lane N in lanes_sample.json is y=[10..150], stop_line y=145.
    # Vehicle at y=25 is 120 px upstream from stop line (extended queue!).
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = replace(
        load_config().vision.lane_analysis,
        anchor_point=AnchorPoint.CENTER,
        min_stationary_sec=1.0,
        queue_max_distance_px=None,  # Entire lane polygon eligible for queue
    )
    analyzer = LaneAnalyzer(roi, cfg)
    analyzer.update([_make_det(1, 290, 25)], 0.0)
    analyzer.update([_make_det(1, 290, 25)], 0.5)
    out = analyzer.update([_make_det(1, 290, 25)], 1.0)
    assert out.observations["N"].queued_count == 1

    # Restricting queue_max_distance_px=40.0 excludes y=25 (120px away) while keeping y=120 (25px away)
    analyzer_near = LaneAnalyzer(roi, replace(cfg, queue_max_distance_px=40.0))
    analyzer_near.update([_make_det(1, 290, 25), _make_det(2, 290, 120)], 0.0)
    analyzer_near.update([_make_det(1, 290, 25), _make_det(2, 290, 120)], 0.5)
    out_near = analyzer_near.update([_make_det(1, 290, 25), _make_det(2, 290, 120)], 1.0)
    assert out_near.observations["N"].current_occupancy_count == 2
    assert out_near.observations["N"].queued_count == 1  # only track 2 within 40 px


def test_short_and_long_observation_gaps_for_queue_continuity() -> None:
    roi = load_lane_roi_config(PROJECT_ROOT / "configs" / "lanes_sample.json")
    cfg = replace(
        load_config().vision.lane_analysis,
        anchor_point=AnchorPoint.CENTER,
        stationary_speed_px_per_sec=10.0,
        min_stationary_sec=1.5,
        max_occlusion_gap_sec=1.0,
        track_expiry_sec=3.0,
    )
    analyzer = LaneAnalyzer(roi, cfg)

    # Observed stationary t=0.0 -> 0.5 -> 1.0 => verified_stationary_sec = 1.0s (< 1.5s)
    analyzer.update([_make_det(7, 290, 80)], 0.0)
    analyzer.update([_make_det(7, 290, 80)], 0.5)
    out_1 = analyzer.update([_make_det(7, 290, 80)], 1.0)
    assert out_1.observations["N"].queued_count == 0

    # Short observation gap: missing at t=1.4, returns stationary at t=1.8 (gap=0.8s <= 1.0s)
    analyzer.update([], 1.4)
    out_short_gap = analyzer.update([_make_det(7, 290, 80)], 1.8)
    # Unobserved 0.8s MUST NOT count toward verified_stationary_sec (stays 1.0s < 1.5s)
    assert out_short_gap.observations["N"].queued_count == 0

    # Next observed step at t=2.3 adds 0.5s -> 1.5s >= min_stationary_sec -> now queued!
    out_queued = analyzer.update([_make_det(7, 290, 80)], 2.3)
    assert out_queued.observations["N"].queued_count == 1

    # Long observation gap: missing at t=2.8, returns at t=3.8 (gap=1.5s > max_occlusion_gap_sec=1.0s)
    analyzer.update([], 2.8)
    out_long_gap = analyzer.update([_make_det(7, 290, 80)], 3.8)
    assert out_long_gap.expired_track_ids == []  # 1.5s <= track_expiry_sec=3.0s
    assert out_long_gap.observations["N"].queued_count == 0  # dwell continuity reset!

