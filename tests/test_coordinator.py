"""Phase 9 unit tests for network topology, arrivals/routing, and NetworkCoordinator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.control.coordinator import (
    DownstreamCondition,
    LinkTelemetryInput,
    NetworkCoordinator,
    PhaseFeasibilityStatus,
    compute_backpressure,
)
from traffic_streamliner.core.models import (
    CongestionLevel,
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SignalLight,
    SourceType,
)
from traffic_streamliner.scheduling import create_scheduler
from traffic_streamliner.simulation.network_arrivals import (
    NetworkScenario,
    export_network_trace_json,
    generate_network_arrival_trace,
    load_network_trace_json,
)
from traffic_streamliner.simulation.network_topology import (
    NetworkTopology,
    NetworkTopologyError,
    load_network_topology,
)


def _make_lane_state(
    approach: str,
    *,
    density: float = 0.25,
    queued_count: int = 2,
    queued_pcu: float = 2.0,
    oldest_arr: float = 10.0,
    obs_avail: bool = True,
) -> LaneState:
    return LaneState(
        lane_id=approach,
        approach=approach,
        timestamp_sec=30.0,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        current_occupancy_count=queued_count,
        queued_count=queued_count,
        cumulative_count=queued_count,
        discharged_count=0,
        vehicle_counts_by_type={},
        pcu_load=queued_pcu,
        queued_pcu=queued_pcu,
        density_score=density,
        congestion_level=CongestionLevel.LOW if density < 0.35 else CongestionLevel.MODERATE,
        queued_wait_time_sec=20.0 if queued_count > 0 else 0.0,
        aging_score=0.0,
        starvation_triggered=False,
        throughput_vpm=0.0,
        oldest_queued_arrival_sec=oldest_arr if queued_count > 0 else None,
        lane_role=LaneRole.INCOMING,
        scheduling_eligible=True,
        observation_available=obs_avail,
    )


def _make_snapshot(
    iid: str = "I1",
    *,
    plan: PhasePlanType = PhasePlanType.FOUR_APPROACH,
    lanes: dict[str, LaneState] | None = None,
    blocked: tuple[str, ...] = (),
) -> IntersectionSnapshot:
    lane_map = lanes or {app: _make_lane_state(app) for app in ("N", "S", "E", "W")}
    return IntersectionSnapshot(
        intersection_id=iid,
        timestamp_sec=30.0,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=plan,
        active_phase_id="PHASE_N" if plan == PhasePlanType.FOUR_APPROACH else "PHASE_NS",
        signal_state=SignalLight.GREEN,
        remaining_sec=5.0,
        assigned_green_sec=15.0,
        lane_states=lane_map,
        approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
        total_discharged=0,
        throughput_vpm=0.0,
        avg_queued_wait_sec=20.0,
        max_queued_wait_sec=20.0,
        blocked_phases=blocked,
    )


class TestTopologyAndCoordinator(unittest.TestCase):
    """Deterministic validation for 2x2 topology, route acyclicity, and NetworkCoordinator."""

    def setUp(self) -> None:
        self.cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        self.topology = load_network_topology(PROJECT_ROOT / "configs" / "network_2x2.json")

    def test_default_2x2_topology_and_link_directions(self) -> None:
        self.assertEqual(self.topology.network_name, "grid_2x2")
        self.assertEqual(set(self.topology.intersection_ids()), {"I1", "I2", "I3", "I4"})
        self.assertEqual(len(self.topology.links), 8)
        # Straight-through convention: W incoming at I1 -> Eastbound (+1,0) -> W incoming at I2
        link = self.topology.outbound_link("I1", "W")
        self.assertIsNotNone(link)
        self.assertEqual(link.to_id, "I2")
        self.assertEqual(link.to_approach, "W")
        self.assertEqual(link.transit_time_sec, 6.0)
        self.assertEqual(link.capacity_pcu, 12.0)

        # Boundary exits have no outbound link
        self.assertIsNone(self.topology.outbound_link("I2", "W"))
        self.assertIsNone(self.topology.outbound_link("I1", "E"))

    def test_topology_validation_rejects_bad_definitions_and_cycles(self) -> None:
        base = {
            "network_name": "test_net",
            "intersections": [
                {"id": "I1", "grid_pos": [0, 0]},
                {"id": "I2", "grid_pos": [1, 0]},
            ],
            "links": [
                {
                    "link_id": "L1",
                    "from_id": "I1",
                    "from_approach": "W",
                    "to_id": "I2",
                    "to_approach": "W",
                    "transit_time_sec": 6.0,
                    "capacity_pcu": 12.0,
                }
            ],
        }
        topo = NetworkTopology.from_dict(base)
        topo.validate_route([("I1", "W"), ("I2", "W")])

        # Self-loop rejection
        bad_self = dict(base, links=[dict(base["links"][0], to_id="I1")])
        with self.assertRaises(NetworkTopologyError):
            NetworkTopology.from_dict(bad_self)

        # Grid direction mismatch (W approach trying to go N->S)
        bad_dir = dict(
            base,
            intersections=[{"id": "I1", "grid_pos": [0, 0]}, {"id": "I2", "grid_pos": [0, 1]}],
        )
        with self.assertRaises(NetworkTopologyError):
            NetworkTopology.from_dict(bad_dir)

        # Missing destination
        bad_dst = dict(base, links=[dict(base["links"][0], to_id="I99")])
        with self.assertRaises(NetworkTopologyError):
            NetworkTopology.from_dict(bad_dst)

        # Non-positive capacity or travel time
        bad_cap = dict(base, links=[dict(base["links"][0], capacity_pcu=0.0)])
        with self.assertRaises(NetworkTopologyError):
            NetworkTopology.from_dict(bad_cap)
        bad_tt = dict(base, links=[dict(base["links"][0], transit_time_sec=-1.0)])
        with self.assertRaises(NetworkTopologyError):
            NetworkTopology.from_dict(bad_tt)

        # Route cycle detection on valid 2x2 graph (N/E loop cannot even disconnect/repeat)
        with self.assertRaises(NetworkTopologyError):
            self.topology.validate_route([("I1", "W"), ("I2", "W"), ("I1", "E")])

    def test_backpressure_formula_bounds_and_conditions(self) -> None:
        self.assertEqual(compute_backpressure(0.0, 0.80), 0.0)
        self.assertEqual(compute_backpressure(0.80, 0.80), 0.0)
        self.assertAlmostEqual(compute_backpressure(0.90, 0.80), 0.5, places=6)
        self.assertAlmostEqual(compute_backpressure(1.00, 0.80), 1.0, places=6)
        self.assertEqual(compute_backpressure(1.30, 0.80), 1.0)

        coord = NetworkCoordinator(self.cfg.coordination)
        phases = self.cfg.signal_control.build_phases(PhasePlanType.FOUR_APPROACH)
        snap = _make_snapshot("I1")
        out_links = {
            # Congested (10.2 / 12 = 0.85 -> backpressure 0.25), still room for 1.0 PCU
            "W": LinkTelemetryInput(
                link_id="L_W",
                from_id="I1",
                from_approach="W",
                to_id="I2",
                to_approach="W",
                capacity_pcu=12.0,
                occupied_pcu=10.2,
                reserved_pcu=0.0,
                waiting_at_downstream_pcu=0.0,
                in_transit_arrival_etas_and_pcu=(),
                next_required_pcu=1.0,
            ),
            # Fully blocked (11.5 occupied -> only 0.5 avail < 3.0 truck needed)
            "N": LinkTelemetryInput(
                link_id="L_N",
                from_id="I1",
                from_approach="N",
                to_id="I3",
                to_approach="N",
                capacity_pcu=12.0,
                occupied_pcu=11.5,
                reserved_pcu=0.0,
                waiting_at_downstream_pcu=2.0,
                in_transit_arrival_etas_and_pcu=(),
                next_required_pcu=3.0,
            ),
            # Unavailable telemetry
            "S": LinkTelemetryInput(
                link_id="L_S",
                from_id="I1",
                from_approach="S",
                to_id="I0",
                to_approach="S",
                capacity_pcu=12.0,
                occupied_pcu=0.0,
                reserved_pcu=0.0,
                waiting_at_downstream_pcu=0.0,
                in_transit_arrival_etas_and_pcu=(),
                observation_available=False,
            ),
        }
        res = coord.coordinate_intersection(snap, phases, outbound_links=out_links)
        self.assertEqual(res.movement_summaries["W"].outbound_condition, DownstreamCondition.CONGESTED)
        self.assertAlmostEqual(res.movement_summaries["W"].backpressure_score, 0.25, places=6)
        self.assertFalse(res.movement_summaries["W"].physically_blocked)

        self.assertEqual(res.movement_summaries["N"].outbound_condition, DownstreamCondition.FULLY_BLOCKED)
        self.assertTrue(res.movement_summaries["N"].physically_blocked)
        self.assertIn("PHASE_N", res.blocked_phases)

        self.assertEqual(res.movement_summaries["S"].outbound_condition, DownstreamCondition.UNAVAILABLE)
        self.assertEqual(res.movement_summaries["E"].outbound_condition, DownstreamCondition.BOUNDARY_EXIT)

        # Original snapshot was not mutated
        self.assertEqual(snap.lane_states["W"].downstream_occupancy, 0.0)
        self.assertAlmostEqual(res.enriched_snapshot.lane_states["W"].downstream_occupancy, 0.85, places=6)

    def test_two_phase_partial_vs_full_blockage(self) -> None:
        coord = NetworkCoordinator(self.cfg.coordination)
        phases_2p = self.cfg.signal_control.build_phases(PhasePlanType.TWO_PHASE)

        # N is full; S has queued demand on a boundary exit -> PHASE_NS is PARTIALLY_BLOCKED, NOT blocked!
        lanes_partial = {
            "N": _make_lane_state("N", queued_count=2, queued_pcu=2.0),
            "S": _make_lane_state("S", queued_count=2, queued_pcu=2.0),
            "E": _make_lane_state("E", queued_count=2, queued_pcu=2.0),
            "W": _make_lane_state("W", queued_count=2, queued_pcu=2.0),
        }
        out_n_full = {
            "N": LinkTelemetryInput(
                link_id="L_N",
                from_id="I1",
                from_approach="N",
                to_id="I3",
                to_approach="N",
                capacity_pcu=12.0,
                occupied_pcu=12.0,
                reserved_pcu=0.0,
                waiting_at_downstream_pcu=0.0,
                in_transit_arrival_etas_and_pcu=(),
                next_required_pcu=1.0,
            ),
        }
        res_partial = coord.coordinate_intersection(
            _make_snapshot("I1", plan=PhasePlanType.TWO_PHASE, lanes=lanes_partial),
            phases_2p,
            outbound_links=out_n_full,
        )
        self.assertEqual(res_partial.phase_feasibilities["PHASE_NS"].status, PhaseFeasibilityStatus.PARTIALLY_BLOCKED)
        self.assertNotIn("PHASE_NS", res_partial.blocked_phases)

        # Now S has 0 queue while N is full with queued vehicles -> PHASE_NS IS added to blocked_phases
        lanes_only_n = dict(lanes_partial, S=_make_lane_state("S", density=0.0, queued_count=0, queued_pcu=0.0))
        res_block_partial = coord.coordinate_intersection(
            _make_snapshot("I1", plan=PhasePlanType.TWO_PHASE, lanes=lanes_only_n),
            phases_2p,
            outbound_links=out_n_full,
        )
        self.assertEqual(res_block_partial.phase_feasibilities["PHASE_NS"].status, PhaseFeasibilityStatus.PARTIALLY_BLOCKED)
        self.assertIn("PHASE_NS", res_block_partial.blocked_phases)

    def test_green_wave_lookahead_calculation_and_damping(self) -> None:
        coord = NetworkCoordinator(self.cfg.coordination)
        phases = self.cfg.signal_control.build_phases(PhasePlanType.FOUR_APPROACH)
        snap = _make_snapshot("I2")

        # Inbound platoon arriving at E in 0s (weight 1.0 * 3 PCU) and 6s (weight 0.75 * 4 PCU) = 6.0 / 12.0 = 0.5
        in_e = LinkTelemetryInput(
            link_id="L_E",
            from_id="I1",
            from_approach="E",
            to_id="I2",
            to_approach="E",
            capacity_pcu=12.0,
            occupied_pcu=7.0,
            reserved_pcu=0.0,
            waiting_at_downstream_pcu=3.0,
            in_transit_arrival_etas_and_pcu=((0.0, 3.0), (6.0, 4.0), (20.0, 5.0)),  # 20s outside 12s window
        )
        res_clear = coord.coordinate_intersection(snap, phases, inbound_links={"E": in_e})
        self.assertAlmostEqual(res_clear.movement_summaries["E"].platoon_lookahead_pcu, 6.0, places=6)
        self.assertAlmostEqual(res_clear.movement_summaries["E"].green_wave_bonus, 0.5, places=6)

        # If E's outbound link is congested at 0.90 (backpressure = 0.5), green_wave_bonus damps by (1 - 0.5) = 0.25
        out_e = replace(in_e, occupied_pcu=10.8, waiting_at_downstream_pcu=0.0, next_required_pcu=1.0)
        res_damped = coord.coordinate_intersection(
            snap, phases, outbound_links={"E": out_e}, inbound_links={"E": in_e}
        )
        self.assertAlmostEqual(res_damped.movement_summaries["E"].green_wave_bonus, 0.25, places=6)

        # Independent ablation toggles
        coord_no_gw = NetworkCoordinator(self.cfg.coordination, spillback_aware=True, green_wave_enabled=False)
        res_no_gw = coord_no_gw.coordinate_intersection(
            snap, phases, outbound_links={"E": out_e}, inbound_links={"E": in_e}
        )
        self.assertEqual(res_no_gw.enriched_snapshot.lane_states["E"].green_wave_bonus, 0.0)
        self.assertAlmostEqual(res_no_gw.enriched_snapshot.lane_states["E"].downstream_occupancy, 0.9, places=6)

        # Verify HybridAdaptiveScheduler consumes coordinator outputs directly
        hybrid = create_scheduler(SchedulingAlgorithm.HYBRID, self.cfg)
        dec = hybrid.select_phase(res_clear.enriched_snapshot, phases, "PHASE_N", 30.0)
        self.assertEqual(dec.selected_phase_id, "PHASE_E")

    def test_network_trace_export_load_and_loop_free_routes(self) -> None:
        t1 = generate_network_arrival_trace(
            self.cfg, self.topology, duration_sec=60.0, scenario=NetworkScenario.BALANCED, seed=7
        )
        t2 = generate_network_arrival_trace(
            self.cfg, self.topology, duration_sec=60.0, scenario=NetworkScenario.BALANCED, seed=7
        )
        self.assertEqual(t1, t2)
        for arr in t1.arrivals:
            self.topology.validate_route(arr.route)
            self.assertEqual(len({iid for iid, _ in arr.route}), len(arr.route))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "net_trace.json"
            export_network_trace_json(t1, p)
            loaded = load_network_trace_json(p, topology=self.topology)
            self.assertEqual(loaded, t1)


if __name__ == "__main__":
    unittest.main()
