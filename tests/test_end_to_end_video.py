"""Regression tests for Phase 13 causal offline video-driven adaptive signal bridge."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import (
    LaneObservation,
    LaneRole,
    MetricPrecision,
    SchedulingAlgorithm,
    SignalLight,
    SourceType,
    VehicleType,
)
from traffic_streamliner.vision.video_signal_bridge import (
    DEPLOYMENT_DISCLAIMER,
    VideoSignalBridge,
)


def _video_obs(
    t: float,
    *,
    north_cars: int,
    east_cars: int,
    east_queued: int = 0,
    east_wait: float | None = None,
) -> list[LaneObservation]:
    return [
        LaneObservation(
            lane_id="NORTH_IN",
            approach="N",
            timestamp_sec=t,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            current_occupancy_count=north_cars,
            queued_count=max(0, north_cars - 1),
            vehicle_counts_by_type={VehicleType.CAR: north_cars} if north_cars > 0 else {},
            queued_counts_by_type={VehicleType.CAR: max(0, north_cars - 1)} if north_cars > 1 else {},
            capacity_pcu=10.0,
            estimated_wait_sec=2.0 if north_cars > 1 else 0.0,
            estimated_max_queued_wait_sec=5.0 if north_cars > 1 else None,
            lane_role=LaneRole.INCOMING,
            scheduling_eligible=True,
            observation_available=True,
        ),
        LaneObservation(
            lane_id="EAST_IN",
            approach="E",
            timestamp_sec=t,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            current_occupancy_count=east_cars,
            queued_count=east_queued,
            vehicle_counts_by_type={VehicleType.CAR: east_cars} if east_cars > 0 else {},
            queued_counts_by_type={VehicleType.CAR: east_queued} if east_queued > 0 else {},
            capacity_pcu=8.0,
            estimated_wait_sec=east_wait or 0.0,
            estimated_max_queued_wait_sec=east_wait,
            lane_role=LaneRole.INCOMING,
            scheduling_eligible=True,
            observation_available=True,
        ),
        LaneObservation(
            lane_id="SOUTH_OUT",
            approach="S",
            timestamp_sec=t,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            current_occupancy_count=4,
            queued_count=0,
            vehicle_counts_by_type={VehicleType.CAR: 4},
            capacity_pcu=10.0,
            lane_role=LaneRole.OUTGOING,
            scheduling_eligible=False,
            observation_available=True,
        ),
        LaneObservation(
            lane_id="WEST_SIDE",
            approach="W",
            timestamp_sec=t,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            current_occupancy_count=0,
            queued_count=0,
            capacity_pcu=6.0,
            lane_role=LaneRole.MONITORING_ONLY,
            scheduling_eligible=False,
            observation_available=False,
        ),
    ]


class TestEndToEndVideoSignalBridge(unittest.TestCase):
    """Verify causal invariance, VIDEO/ESTIMATED provenance, unavailable handling, and FSM safety."""

    def test_causal_no_future_leakage_provenance_and_fsm_safety(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")

        # Full 17-second causal stream where North dominates early, then East surges past t=10s
        full_trace = []
        for idx in range(35):
            t = idx * 0.5
            if t < 10.0:
                full_trace.append((t, _video_obs(t, north_cars=5, east_cars=1, east_queued=0)))
            else:
                full_trace.append((t, _video_obs(t, north_cars=1, east_cars=6, east_queued=5, east_wait=12.0)))

        b_full = VideoSignalBridge(cfg, algorithm=SchedulingAlgorithm.HYBRID, adaptive_decision_interval_sec=2.0)
        full_steps = [b_full.process_observations(obs, timestamp_sec=t) for t, obs in full_trace]

        # Prefix trace stopping at t=9.5s (20 steps) must yield IDENTICAL steps (zero future leakage)
        b_prefix = VideoSignalBridge(cfg, algorithm=SchedulingAlgorithm.HYBRID, adaptive_decision_interval_sec=2.0)
        prefix_steps = [b_prefix.process_observations(obs, timestamp_sec=t) for t, obs in full_trace[:20]]
        self.assertEqual([asdict(s) for s in prefix_steps], [asdict(s) for s in full_steps[:20]])

        # Verify VIDEO / ESTIMATED provenance, unavailable lane protection, and FSM transitions
        summary = b_full.build_summary(source_label="synthetic_chiangmai_trace", unique_track_ids=14)
        self.assertTrue(summary["is_offline_research_demo"])
        self.assertEqual(summary["source_type"], "video")
        self.assertEqual(summary["metric_precision"], "estimated")
        self.assertEqual(summary["disclaimer"], DEPLOYMENT_DISCLAIMER)

        # Startup ALL_RED -> GREEN(PHASE_N) at t=2.0s; East surges at t=10.0s, min_green holds until t=12.0s,
        # then YELLOW (12.0->15.0) -> ALL_RED (15.0->17.0)
        transitions = summary["transitions"]
        states_seen = [tr["next_state"] for tr in transitions]
        self.assertIn(SignalLight.GREEN.value, states_seen)
        self.assertIn(SignalLight.YELLOW.value, states_seen)
        self.assertIn(SignalLight.ALL_RED.value, states_seen)

        # Ineligible/unavailable SOUTH_OUT and WEST_SIDE must never be chosen
        chosen_phases = {d["selected_phase_id"] for d in summary["decisions"]}
        self.assertTrue(chosen_phases.issubset({"PHASE_N", "PHASE_E"}))
        self.assertIn("WEST_SIDE(monitoring_only,obs=unavail)", full_steps[0].unavailable_or_ineligible_lanes)
        self.assertIn("SOUTH_OUT(outgoing,obs=avail)", full_steps[0].unavailable_or_ineligible_lanes)

        # Non-monotonic timestamps rejected cleanly
        with self.assertRaises(ValueError):
            b_full.process_observations(full_trace[-1][1], timestamp_sec=5.0)


if __name__ == "__main__":
    unittest.main()
