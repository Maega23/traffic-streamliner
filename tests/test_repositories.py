"""Phase 10 unit tests for TrafficRepository idempotency, cascade, filtering, and provenance."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.control.signal_controller import SignalTransitionEvent
from traffic_streamliner.core.models import (
    LaneObservation,
    LaneRole,
    MetricPrecision,
    SignalLight,
    SourceType,
)
from traffic_streamliner.storage.database import DatabaseManager
from traffic_streamliner.storage.repositories import TrafficRepository
from traffic_streamliner.web.serialization import transitions_to_db_rows


class TestTrafficRepository(unittest.TestCase):
    """Deterministic persistence verification for TrafficRepository."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self._tmp.name) / "repo.db")
        self.repo = TrafficRepository(self.db)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_sample_run(self, run_id: str = "run_test_1") -> None:
        self.repo.create_run(
            run_id=run_id,
            run_type="multi_intersection",
            status="CREATED",
            algorithm="hybrid",
            scenario="spillback",
            seed=42,
            duration_sec=120.0,
            tick_dt_sec=0.5,
            adaptive_decision_interval_sec=1.0,
            phase_plan="4_approach",
            starvation_enabled=True,
            coordination_enabled=True,
            spillback_aware=True,
            green_wave_enabled=True,
            saturation_flow_pcu_per_sec=0.60,
            source_type="simulation",
            metric_precision="measured",
            arrival_trace_id=None,
            arrival_trace_hash="abc123",
            app_version="0.1.0",
            effective_config={"seed": 42},
            starvation_config={"enabled": True},
            coordination_config={"enabled": True},
            lane_capacities={"default_lane_capacity_pcu": 12.0},
            pcu_weights={"car": 1.0},
            intersections=[
                {"intersection_id": "I1", "label": "NW", "grid_x": 0, "grid_y": 0, "arrival_rates_vpm": {}},
                {"intersection_id": "I2", "label": "NE", "grid_x": 1, "grid_y": 0, "arrival_rates_vpm": {}},
            ],
            links=[
                {
                    "link_id": "I1:W->I2:W",
                    "from_id": "I1",
                    "from_approach": "W",
                    "to_id": "I2",
                    "to_approach": "W",
                    "transit_time_sec": 6.0,
                    "capacity_pcu": 12.0,
                }
            ],
        )

    def test_trace_deduplication_idempotent_events_and_cascade_delete(self) -> None:
        tid1, th1 = self.repo.save_arrival_trace(
            trace_id="tr_1",
            trace_type="single_intersection",
            scenario="balanced",
            seed=7,
            duration_sec=60.0,
            vehicle_count=1,
            trace_payload={"arrivals": [{"id": "V1"}]},
        )
        tid2, th2 = self.repo.save_arrival_trace(
            trace_id="tr_dup",
            trace_type="single_intersection",
            scenario="balanced",
            seed=7,
            duration_sec=60.0,
            vehicle_count=1,
            trace_payload={"arrivals": [{"id": "V1"}]},
        )
        self.assertEqual(tid1, tid2)
        self.assertEqual(th1, th2)

        self._create_sample_run("run_a")
        ev = SignalTransitionEvent(
            sequence_id=1,
            timestamp_sec=2.0,
            previous_state=SignalLight.ALL_RED,
            next_state=SignalLight.GREEN,
            previous_phase_id=None,
            next_phase_id="PHASE_W",
            transition_reason="initial_all_red_elapsed",
            original_recommendation=None,
            executed_green_sec=22.0,
            recommended_green_sec=22.0,
            initial_committed_green_sec=22.0,
            committed_green_sec=22.0,
            revised_green_target_sec=22.0,
            actual_green_sec=None,
            controller_override=False,
        )
        rows = transitions_to_db_rows("run_a", "I1", [ev])
        # Duplicate inserts MUST be idempotent
        self.repo.record_signal_transitions_batch(rows)
        self.repo.record_signal_transitions_batch(rows)

        got = self.repo.query_signal_transitions("run_a")
        self.assertEqual(got["total"], 1)
        self.assertEqual(got["items"][0]["recommended_green_sec"], 22.0)
        self.assertEqual(got["items"][0]["initial_committed_green_sec"], 22.0)

        # SQL injection safety test on filter arguments
        sql_inj = self.repo.list_runs(algorithm="hybrid' OR '1'='1")
        self.assertEqual(sql_inj["total"], 0)

        # Cascade delete removes scoped children cleanly
        self.assertTrue(self.repo.delete_run("run_a"))
        self.assertIsNone(self.repo.get_run("run_a"))
        self.assertEqual(self.repo.query_signal_transitions("run_a")["total"], 0)

    def test_video_provenance_enforced_strictly(self) -> None:
        self._create_sample_run("vid_test")
        good_obs = LaneObservation(
            lane_id="EAST_IN",
            approach="E",
            timestamp_sec=5.0,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            current_occupancy_count=4,
            queued_count=2,
            estimated_wait_sec=11.0,
            lane_role=LaneRole.INCOMING,
        )
        cnt = self.repo.record_video_lane_observations(
            run_id="vid_test", intersection_id="CAM_1", observations=[good_obs]
        )
        self.assertEqual(cnt, 1)

        bad_obs = LaneObservation(
            lane_id="N",
            approach="N",
            timestamp_sec=5.0,
            source_type=SourceType.SIMULATION,
            metric_precision=MetricPrecision.MEASURED,
        )
        with self.assertRaises(ValueError):
            self.repo.record_video_lane_observations(
                run_id="vid_test", intersection_id="CAM_1", observations=[bad_obs]
            )


if __name__ == "__main__":
    unittest.main()
