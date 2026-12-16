"""Phase 1 unit tests for strict configuration validation, models, and metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import ConfigError, load_config, load_json_file
from traffic_streamliner.core.metrics import compute_jains_fairness_index, compute_throughput_vpm
from traffic_streamliner.core.models import (
    LaneObservation,
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SourceType,
    VehicleType,
)


class TestConfigAndModels(unittest.TestCase):
    """Verify strict configuration validation, phase plans, metrics, and models."""

    def setUp(self) -> None:
        self.default_config_path = PROJECT_ROOT / "configs" / "default_config.yaml"
        self.base_yaml = self.default_config_path.read_text(encoding="utf-8")

    def _load_modified_yaml(self, old: str, new: str):
        self.assertIn(old, self.base_yaml, f"Test setup mismatch: {old!r} not found in default_config.yaml")
        modified = self.base_yaml.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "test_config.yaml"
            cfg_path.write_text(modified, encoding="utf-8")
            return load_config(cfg_path)

    def test_load_default_config_and_4_approach_default(self) -> None:
        config = load_config(self.default_config_path)
        self.assertEqual(config.system.device, "cpu")
        self.assertEqual(config.signal_control.phase_plan, PhasePlanType.FOUR_APPROACH)
        self.assertEqual(config.scheduling.default_algorithm, SchedulingAlgorithm.HYBRID)
        self.assertEqual(config.starvation.trigger_mode, "safe_priority_trigger")
        self.assertTrue(config.starvation.enabled)
        self.assertTrue(config.coordination.enabled)

        phases = config.signal_control.build_phases()
        self.assertEqual([p.phase_id for p in phases], ["PHASE_N", "PHASE_S", "PHASE_E", "PHASE_W"])
        for phase in phases:
            self.assertEqual(len(phase.approaches), 1)
            self.assertEqual(len(phase.conflicting_phases), 3)
            self.assertNotIn(phase.phase_id, phase.conflicting_phases)

    def test_configurable_2_phase_option(self) -> None:
        config = load_config(self.default_config_path)
        two_phases = config.signal_control.build_phases(PhasePlanType.TWO_PHASE)
        self.assertEqual([p.phase_id for p in two_phases], ["PHASE_NS", "PHASE_EW"])
        self.assertEqual(two_phases[0].approaches, ("N", "S"))
        self.assertEqual(two_phases[0].conflicting_phases, ("PHASE_EW",))
        self.assertEqual(two_phases[1].approaches, ("E", "W"))
        self.assertEqual(two_phases[1].conflicting_phases, ("PHASE_NS",))

    def test_independent_starvation_and_coordination_toggles(self) -> None:
        cfg_no_starv = self._load_modified_yaml(
            "starvation:\n  enabled: true", "starvation:\n  enabled: false"
        )
        self.assertFalse(cfg_no_starv.starvation.enabled)
        self.assertTrue(cfg_no_starv.coordination.enabled)

        cfg_no_coord = self._load_modified_yaml(
            "coordination:\n  enabled: true", "coordination:\n  enabled: false"
        )
        self.assertTrue(cfg_no_coord.starvation.enabled)
        self.assertFalse(cfg_no_coord.coordination.enabled)

    def test_load_sample_json_configs(self) -> None:
        lanes_cfg = load_json_file(PROJECT_ROOT / "configs" / "lanes_sample.json")
        self.assertEqual(set(lanes_cfg["lanes"].keys()), {"N", "S", "E", "W"})

        network_cfg = load_json_file(PROJECT_ROOT / "configs" / "network_2x2.json")
        self.assertEqual(len(network_cfg["intersections"]), 4)
        self.assertEqual(len(network_cfg["links"]), 8)

    def test_reject_invalid_frame_stride_and_dimensions(self) -> None:
        for bad_val in ("0", "-2", "1.5", "true"):
            with self.assertRaises(ConfigError):
                self._load_modified_yaml("frame_stride: 2", f"frame_stride: {bad_val}")

        with self.assertRaises(ConfigError):
            self._load_modified_yaml("resize_width: 640", "resize_width: 0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("resize_height: 360", "resize_height: -360")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("history_window_size: 120", "history_window_size: 0")
        for bad_interval in ("0.0", "-1.0", ".inf", "true"):
            with self.assertRaises(ConfigError):
                self._load_modified_yaml(
                    "adaptive_decision_interval_sec: 1.0",
                    f"adaptive_decision_interval_sec: {bad_interval}",
                )

    def test_reject_invalid_vision_thresholds(self) -> None:
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("confidence_threshold: 0.35", "confidence_threshold: 1.2")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("iou_threshold: 0.45", "iou_threshold: -0.1")

    def test_reject_invalid_signal_timings(self) -> None:
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("min_green_sec: 10.0", "min_green_sec: 70.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("fixed_green_sec: 30.0", "fixed_green_sec: 100.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("fixed_green_sec: 30.0", "fixed_green_sec: 5.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("rr_quantum_sec: 20.0", "rr_quantum_sec: 75.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("max_transition_history: 1000", "max_transition_history: 0")

    def test_reject_invalid_phase_definitions(self) -> None:
        # Invalid approach 'X'
        with self.assertRaises(ConfigError):
            self._load_modified_yaml('PHASE_N: ["N"]', 'PHASE_N: ["X"]')
        # Duplicate approach 'N'
        with self.assertRaises(ConfigError):
            self._load_modified_yaml('PHASE_S: ["S"]', 'PHASE_S: ["N"]')
        # Missing approach coverage in 2_phase
        with self.assertRaises(ConfigError):
            self._load_modified_yaml('PHASE_NS: ["N", "S"]', 'PHASE_NS: ["N"]')
        # Wrong phase count
        with self.assertRaises(ConfigError):
            self._load_modified_yaml('      PHASE_W: ["W"]', "")
        # Adjacent pair in 2_phase ({N, E} and {S, W})
        with self.assertRaises(ConfigError):
            self._load_modified_yaml(
                '      PHASE_NS: ["N", "S"]\n      PHASE_EW: ["E", "W"]',
                '      PHASE_NS: ["N", "E"]\n      PHASE_EW: ["S", "W"]',
            )
        # Unequal phase membership in 2_phase ({N, S, E} and {W})
        with self.assertRaises(ConfigError):
            self._load_modified_yaml(
                '      PHASE_NS: ["N", "S"]\n      PHASE_EW: ["E", "W"]',
                '      PHASE_NS: ["N", "S", "E"]\n      PHASE_EW: ["W"]',
            )

    def test_reject_invalid_coordination_thresholds(self) -> None:
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("spillback_threshold: 0.80", "spillback_threshold: 1.5")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("spillback_threshold: 0.80", "spillback_threshold: 0.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml(
                "backpressure_green_reduction_factor: 0.45",
                "backpressure_green_reduction_factor: 1.2",
            )

    def test_reject_invalid_rates_probabilities_pcu_and_weights(self) -> None:
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("    N: 16.0", "    N: -5.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("    car: 0.72", "    car: 0.90")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("    truck: 3.0", "    truck: 0.0")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("      density: 0.35", "      density: -0.1")
        with self.assertRaises(ConfigError):
            self._load_modified_yaml(
                "      density: 0.35\n      queue: 0.25\n      aging: 0.30",
                "      density: 0.0\n      queue: 0.0\n      aging: 0.0",
            )
        # Non-finite values (quoted or unquoted strings like .nan / inf)
        with self.assertRaises(ConfigError):
            self._load_modified_yaml("max_wait_sec: 90.0", "max_wait_sec: .inf")

    def test_reject_malformed_yaml_via_safe_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "malformed.yaml"
            bad_yaml.write_text("system:\n  device: [unclosed\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(bad_yaml)

    def test_lane_observation_distinguishes_wait_travel_counts_and_provenance(self) -> None:
        obs = LaneObservation(
            lane_id="N",
            approach="N",
            timestamp_sec=12.0,
            source_type=SourceType.SIMULATION,
            metric_precision=MetricPrecision.MEASURED,
            current_occupancy_count=4,
            queued_count=3,
            cumulative_count=15,
            discharged_count=11,
            vehicle_counts_by_type={VehicleType.CAR: 3, VehicleType.BUS: 1},
            measured_avg_queued_wait_sec=8.5,
            measured_avg_travel_time_sec=14.2,
        )
        self.assertEqual(obs.current_occupancy_count, 4)
        self.assertEqual(obs.queued_count, 3)
        self.assertEqual(obs.cumulative_count, 15)
        self.assertEqual(obs.discharged_count, 11)
        self.assertEqual(obs.measured_avg_queued_wait_sec, 8.5)
        self.assertEqual(obs.measured_avg_travel_time_sec, 14.2)
        self.assertEqual(obs.source_type, SourceType.SIMULATION)
        self.assertEqual(obs.metric_precision, MetricPrecision.MEASURED)

    def test_metrics_helpers_and_jains_zero_service_edge_cases(self) -> None:
        self.assertAlmostEqual(compute_throughput_vpm(30, 120.0), 15.0)
        self.assertEqual(compute_throughput_vpm(0, 120.0), 0.0)
        self.assertIsNone(compute_jains_fairness_index([]))
        self.assertIsNone(compute_jains_fairness_index([0.0, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(compute_jains_fairness_index([10.0, 10.0, 10.0, 10.0]), 1.0)
        fairness_skewed = compute_jains_fairness_index([100.0, 0.0, 0.0, 0.0])
        self.assertIsNotNone(fairness_skewed)
        self.assertLess(fairness_skewed, 0.3)
        with self.assertRaises(ValueError):
            compute_jains_fairness_index([10.0, -1.0])


if __name__ == "__main__":
    unittest.main()
