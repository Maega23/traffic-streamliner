"""Phase 9 deterministic unit tests for synchronized 2x2 multi-intersection simulation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm, VehicleType
from traffic_streamliner.simulation.arrivals import ArrivalMode
from traffic_streamliner.simulation.network_arrivals import (
    NetworkScenario,
    NetworkScheduledArrival,
    generate_network_arrival_trace,
)
from traffic_streamliner.simulation.network_sim import (
    MultiIntersectionSimulator,
    NetworkVehicleStatus,
)
from traffic_streamliner.simulation.network_topology import NetworkTopology, load_network_topology


class TestMultiIntersectionSimulator(unittest.TestCase):
    """Comprehensive deterministic checks for Phase 9 MultiIntersectionSimulator."""

    def setUp(self) -> None:
        self.cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        self.topology = load_network_topology(PROJECT_ROOT / "configs" / "network_2x2.json")

    def test_manual_exact_multi_hop_timing_and_accounting(self) -> None:
        # Trace one car traversing I1:W -> I2:W:
        # At t=0.0, all controllers initialize in 2s initial ALL_RED before deciding first phase.
        # Single vehicle arrives at I1:W at t=2.0s. With Fixed-Time, PHASE_N starts at t=2.0..32.0,
        # so W waits until PHASE_W receives GREEN cleanly, discharges at sat_flow=0.6 PCU/s (1.6667s),
        # transits link I1:W->I2:W in exactly 6.0s, enters I2:W, and eventually exits network.
        manual = [
            NetworkScheduledArrival(
                vehicle_id="VEH-EXACT-1",
                arrival_time_sec=2.0,
                vehicle_type=VehicleType.CAR,
                pcu_weight=1.0,
                route=(("I1", "W"), ("I2", "W")),
            )
        ]
        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=180.0,
            scenario=NetworkScenario.MANUAL,
            manual_arrivals=manual,
        )
        sim = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.PRIORITY,
            duration_sec=180.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=True,
        )
        res = sim.run()
        m = res.metrics
        self.assertTrue(m.conservation_verified)
        self.assertEqual(m.total_external_arrivals, 1)
        self.assertEqual(m.total_internal_transfers, 1)
        self.assertEqual(m.total_intersection_departures, 2)
        self.assertEqual(m.final_network_exits, 1)

        v = res.vehicles["VEH-EXACT-1"]
        self.assertEqual(v.status, NetworkVehicleStatus.NETWORK_EXITED)
        self.assertEqual(v.hops_completed, 2)
        self.assertAlmostEqual(v.total_transit_sec, 6.0, places=5)
        # 2 hops of 1.0 PCU each at 0.60 PCU/s = 2 * (1/0.6) = 3.333333s total service
        self.assertAlmostEqual(v.accumulated_service_sec, 10.0 / 3.0, places=5)
        self.assertIsNotNone(v.final_exit_time_sec)
        expected_sys = v.final_exit_time_sec - v.network_entry_time_sec
        self.assertAlmostEqual(
            expected_sys,
            v.total_network_wait_sec + v.total_transit_sec + v.accumulated_service_sec,
            places=5,
        )

    def test_tick_duration_invariance_across_025_05_and_25s(self) -> None:
        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=150.0,
            scenario=NetworkScenario.CONGESTED_DOWNSTREAM,
            seed=21,
        )
        results = {}
        for dt in (0.25, 0.5, 2.5):
            sim = MultiIntersectionSimulator(
                self.cfg,
                topology=self.topology,
                algorithm=SchedulingAlgorithm.HYBRID,
                duration_sec=150.0,
                tick_dt_sec=dt,
                adaptive_decision_interval_sec=1.0,
                seed=21,
                scenario=NetworkScenario.CONGESTED_DOWNSTREAM,
                arrival_trace=trace,
                coordination_enabled=True,
            )
            results[dt] = sim.run()

        ref = results[0.5]
        for dt in (0.25, 2.5):
            cur = results[dt]
            self.assertEqual(cur.metrics.final_network_exits, ref.metrics.final_network_exits)
            self.assertEqual(cur.metrics.total_internal_transfers, ref.metrics.total_internal_transfers)
            self.assertEqual(cur.metrics.total_intersection_departures, ref.metrics.total_intersection_departures)
            self.assertAlmostEqual(
                cur.metrics.observed_all_avg_network_wait_sec,
                ref.metrics.observed_all_avg_network_wait_sec,
                places=5,
            )
            self.assertAlmostEqual(
                cur.metrics.network_time_weighted_avg_queue_length,
                ref.metrics.network_time_weighted_avg_queue_length,
                places=5,
            )
            self.assertAlmostEqual(
                cur.metrics.peak_link_occupancy_ratio,
                ref.metrics.peak_link_occupancy_ratio,
                places=5,
            )
            for iid in ("I1", "I2", "I3", "I4"):
                self.assertEqual(
                    [(round(e.timestamp_sec, 6), e.next_state.value, e.next_phase_id) for e in cur.transitions[iid]],
                    [(round(e.timestamp_sec, 6), e.next_state.value, e.next_phase_id) for e in ref.transitions[iid]],
                )

    def test_intersection_iteration_order_independence(self) -> None:
        raw = json.loads((PROJECT_ROOT / "configs" / "network_2x2.json").read_text(encoding="utf-8"))
        reversed_raw = dict(raw)
        reversed_raw["intersections"] = list(reversed(raw["intersections"]))
        reversed_raw["links"] = list(reversed(raw["links"]))
        topo_rev = NetworkTopology.from_dict(reversed_raw)

        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=120.0,
            scenario=NetworkScenario.SIMULTANEOUS_TRANSFER,
            seed=99,
        )
        res_fwd = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=120.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run()
        res_rev = MultiIntersectionSimulator(
            self.cfg,
            topology=topo_rev,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=120.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run()

        self.assertEqual(res_fwd.metrics.final_network_exits, res_rev.metrics.final_network_exits)
        self.assertEqual(res_fwd.metrics.total_internal_transfers, res_rev.metrics.total_internal_transfers)
        self.assertAlmostEqual(
            res_fwd.metrics.observed_all_avg_network_wait_sec,
            res_rev.metrics.observed_all_avg_network_wait_sec,
            places=6,
        )
        for iid in ("I1", "I2", "I3", "I4"):
            self.assertEqual(
                [(e.timestamp_sec, e.next_phase_id) for e in res_fwd.transitions[iid]],
                [(e.timestamp_sec, e.next_phase_id) for e in res_rev.transitions[iid]],
            )

    def test_physical_link_capacity_and_downstream_lane_backpressure_hold_without_loss(self) -> None:
        # Tight link capacity (3.0 PCU) + tight I2 in-lane cap (2.0 PCU) + downstream blockage at I2:W.
        # Send 4 cars + 1 truck via I1:W -> I2:W. Block I2's W phase so I2 never drains W!
        # Even under Fixed-Time with coordination_enabled=False:
        # 1) First 2 cars fill I2:W (2.0 PCU) after 6s transit.
        # 2) Next 2 cars + remaining stay on link up to link capacity 3.0 PCU in WAITING_AT_LINK_END.
        # 3) Once link hits 3.0 PCU, I1:W MUST physically hold behind stop bar (never exceed link capacity!).
        raw = json.loads((PROJECT_ROOT / "configs" / "network_2x2.json").read_text(encoding="utf-8"))
        for lk in raw["links"]:
            if lk["from_id"] == "I1" and lk["from_approach"] == "W":
                lk["capacity_pcu"] = 3.0
        tight_topo = NetworkTopology.from_dict(raw)

        manual = [
            NetworkScheduledArrival(
                vehicle_id=f"SP-{idx}",
                arrival_time_sec=2.0 + idx * 0.5,
                vehicle_type=VehicleType.CAR,
                pcu_weight=1.0,
                route=(("I1", "W"), ("I2", "W")),
            )
            for idx in range(7)
        ]
        trace = generate_network_arrival_trace(
            self.cfg,
            tight_topo,
            duration_sec=145.0,
            scenario=NetworkScenario.MANUAL,
            manual_arrivals=manual,
        )
        sim = MultiIntersectionSimulator(
            self.cfg,
            topology=tight_topo,
            algorithm=SchedulingAlgorithm.FIXED_TIME,
            duration_sec=145.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=False,
            max_in_lane_pcu=2.0,
        )
        # Advance through one full 4-phase Fixed-Time cycle (~140s) while blocking I2:PHASE_W
        for _ in range(290):
            sim.step(0.5, blocked_phases_by_intersection={"I2": ["PHASE_W"]})
        m = sim.get_metrics()
        self.assertTrue(m.conservation_verified)
        self.assertEqual(m.total_external_arrivals, 7)
        self.assertEqual(m.final_network_exits, 0)
        # Physical constraint: link occupancy ratio MUST NEVER exceed 1.0!
        self.assertLessEqual(m.link_peak_occupancy_ratios["I1:W->I2:W"], 1.0 + 1e-6)
        self.assertEqual(m.remaining_waiting_at_link_ends, 3)  # link holds 3 cars at 1.0 PCU each
        self.assertGreater(m.spillback_block_seconds, 0.0)
        # Conservation: 2 in I2:W + 3 at link end + 2 stopped at I1:W == 7
        self.assertEqual(m.remaining_at_intersections + m.remaining_on_links, 7)

    def test_coordinated_hybrid_blocks_spillback_and_respects_blocked_starvation(self) -> None:
        # When I1:W outbound link fills AND downstream link cannot accept, coordination marks
        # I1:PHASE_W blocked and triggers safe clearance to serve other approaches instead of blocking.
        # Even when vehicles on I1:W starve past 90s waiting behind the blocked link, safety keeps
        # I1:PHASE_W blocked rather than violating capacity/blockage constraints.
        raw = json.loads((PROJECT_ROOT / "configs" / "network_2x2.json").read_text(encoding="utf-8"))
        for lk in raw["links"]:
            if lk["from_id"] == "I1" and lk["from_approach"] == "W":
                lk["capacity_pcu"] = 3.0
        tight_topo = NetworkTopology.from_dict(raw)

        manual = [
            NetworkScheduledArrival(
                vehicle_id=f"SW-{idx}",
                arrival_time_sec=2.0 + idx * 0.2,
                vehicle_type=VehicleType.CAR,
                pcu_weight=1.0,
                route=(("I1", "W"), ("I2", "W")),
            )
            for idx in range(6)
        ] + [
            NetworkScheduledArrival(
                vehicle_id=f"SN-{idx}",
                arrival_time_sec=25.0 + idx * 5.0,
                vehicle_type=VehicleType.CAR,
                pcu_weight=1.0,
                route=(("I1", "N"),),
            )
            for idx in range(6)
        ]
        trace = generate_network_arrival_trace(
            self.cfg,
            tight_topo,
            duration_sec=130.0,
            scenario=NetworkScenario.MANUAL,
            manual_arrivals=manual,
        )
        sim = MultiIntersectionSimulator(
            self.cfg,
            topology=tight_topo,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=130.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            starvation_enabled=True,
            coordination_enabled=True,
            max_in_lane_pcu=2.0,
        )
        for _ in range(260):
            sim.step(0.5, blocked_phases_by_intersection={"I2": ["PHASE_W"]})
        m = sim.get_metrics()
        self.assertTrue(m.conservation_verified)
        self.assertGreater(m.downstream_block_override_count, 0)
        # Non-spillback I1:N boundary vehicles were still served safely!
        self.assertGreater(m.final_network_exits, 0)
        # Blocked I1:W link never exceeded capacity even after starvation horizon
        self.assertLessEqual(m.link_peak_occupancy_ratios["I1:W->I2:W"], 1.0 + 1e-6)

    def test_all_five_schedulers_and_two_phase_plan_run_cleanly(self) -> None:
        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=120.0,
            scenario=NetworkScenario.BALANCED,
            seed=12,
        )
        for algo in SchedulingAlgorithm:
            res = MultiIntersectionSimulator(
                self.cfg,
                topology=self.topology,
                algorithm=algo,
                duration_sec=120.0,
                arrival_trace=trace,
                coordination_enabled=(algo == SchedulingAlgorithm.HYBRID),
            ).run()
            self.assertTrue(res.metrics.conservation_verified)
            self.assertEqual(res.metrics.total_external_arrivals, len(trace.arrivals))
            self.assertLessEqual(res.metrics.peak_link_occupancy_ratio, 1.0 + 1e-6)

        # Opposing 2-phase plan support on 2x2 grid
        res_2p = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            phase_plan=PhasePlanType.TWO_PHASE,
            duration_sec=120.0,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run()
        self.assertTrue(res_2p.metrics.conservation_verified)
        self.assertGreater(res_2p.metrics.final_network_exits, 0)

    def test_phase9_corrections_bounded_history_counters_and_gap_detection(self) -> None:
        from traffic_streamliner.simulation.intersection_sim import ConservationError

        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=140.0,
            scenario=NetworkScenario.SPILLBACK,
            seed=42,
        )
        res_full = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run()
        sim_bounded = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            arrival_trace=trace,
            coordination_enabled=True,
            max_transition_history=3,
            max_starvation_event_history=2,
            max_coordination_event_history=2,
        )
        res_bounded = sim_bounded.run()

        # Cumulative counters MUST equal full-history run despite tight history bounds
        self.assertEqual(res_bounded.metrics.signal_transition_count, res_full.metrics.signal_transition_count)
        self.assertEqual(res_bounded.metrics.controller_override_count, res_full.metrics.controller_override_count)
        self.assertEqual(
            res_bounded.metrics.downstream_block_override_count, res_full.metrics.downstream_block_override_count
        )
        self.assertEqual(res_bounded.metrics.starvation_event_count, res_full.metrics.starvation_event_count)
        self.assertEqual(res_bounded.metrics.starvation_trigger_count, res_full.metrics.starvation_trigger_count)
        self.assertEqual(res_bounded.metrics.starvation_resolution_count, res_full.metrics.starvation_resolution_count)
        self.assertEqual(res_bounded.metrics.unresolved_starvation_episodes, res_full.metrics.unresolved_starvation_episodes)
        self.assertEqual(res_bounded.metrics.green_wave_recommendation_count, res_full.metrics.green_wave_recommendation_count)
        self.assertEqual(res_bounded.metrics.realized_green_wave_admissions, res_full.metrics.realized_green_wave_admissions)

        # History is strictly bounded while cursor-gap reporting flags dropped events
        t_batch = sim_bounded.get_transition_batch_since("I1", 0)
        self.assertLessEqual(len(t_batch.events), 3)
        if res_bounded.metrics.intersections["I1"].transition_count > 3:
            self.assertTrue(t_batch.truncated)
            self.assertGreater(t_batch.dropped_count, 0)

        # Conservation detector catches duplicate vehicle placement & orphan reservations explicitly
        with self.assertRaises(ConservationError):
            lk = sim_bounded._links["I1:W->I2:W"]
            lk.reservations["PHANTOM-RES"] = 1.0
            sim_bounded.verify_conservation()
        sim_bounded._links["I1:W->I2:W"].reservations.pop("PHANTOM-RES", None)
        sim_bounded.verify_conservation()

    def test_phase9_complete_invariance_across_ticks_and_iteration_order(self) -> None:
        raw = json.loads((PROJECT_ROOT / "configs" / "network_2x2.json").read_text(encoding="utf-8"))
        rev_raw = dict(raw, intersections=list(reversed(raw["intersections"])), links=list(reversed(raw["links"])))
        topo_rev = NetworkTopology.from_dict(rev_raw)
        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=140.0,
            scenario=NetworkScenario.SPILLBACK,
            seed=42,
        )
        ref = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run().metrics
        rev = MultiIntersectionSimulator(
            self.cfg,
            topology=topo_rev,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            tick_dt_sec=0.5,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run().metrics
        tick25 = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            tick_dt_sec=2.5,
            arrival_trace=trace,
            coordination_enabled=True,
        ).run().metrics

        for other in (rev, tick25):
            self.assertEqual(other.final_network_exits, ref.final_network_exits)
            self.assertEqual(other.total_internal_transfers, ref.total_internal_transfers)
            self.assertEqual(other.signal_transition_count, ref.signal_transition_count)
            self.assertEqual(other.controller_override_count, ref.controller_override_count)
            self.assertEqual(other.starvation_event_count, ref.starvation_event_count)
            self.assertEqual(other.green_wave_recommendation_count, ref.green_wave_recommendation_count)
            self.assertEqual(other.ordinary_green_link_admissions, ref.ordinary_green_link_admissions)
            self.assertEqual(other.realized_green_wave_admissions, ref.realized_green_wave_admissions)
            self.assertAlmostEqual(other.stop_bar_spillback_movement_seconds, ref.stop_bar_spillback_movement_seconds, places=5)
            self.assertAlmostEqual(other.total_link_end_wait_vehicle_seconds, ref.total_link_end_wait_vehicle_seconds, places=5)
            self.assertAlmostEqual(other.blocked_demand_vehicle_seconds, ref.blocked_demand_vehicle_seconds, places=5)

    def test_green_wave_attribution_excludes_ordinary_green_admissions(self) -> None:
        trace = generate_network_arrival_trace(
            self.cfg,
            self.topology,
            duration_sec=140.0,
            scenario=NetworkScenario.SPILLBACK,
            seed=42,
        )
        # Baseline Priority & Spillback-Only Hybrid must NEVER claim realized green-wave admissions
        prio = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.PRIORITY,
            duration_sec=140.0,
            arrival_trace=trace,
            coordination_enabled=False,
        ).run().metrics
        sp_only = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            arrival_trace=trace,
            coordination_enabled=True,
            spillback_aware=True,
            green_wave_enabled=False,
        ).run().metrics
        full_coord = MultiIntersectionSimulator(
            self.cfg,
            topology=self.topology,
            algorithm=SchedulingAlgorithm.HYBRID,
            duration_sec=140.0,
            arrival_trace=trace,
            coordination_enabled=True,
            spillback_aware=True,
            green_wave_enabled=True,
        ).run().metrics

        self.assertEqual(prio.green_wave_recommendation_count, 0)
        self.assertEqual(prio.realized_green_wave_admissions, 0)
        self.assertEqual(prio.realized_green_wave_immediate_service_count, 0)
        self.assertGreater(prio.ordinary_green_link_admissions, 0)

        self.assertEqual(sp_only.green_wave_recommendation_count, 0)
        self.assertEqual(sp_only.realized_green_wave_admissions, 0)
        self.assertGreater(sp_only.ordinary_green_link_admissions, 0)

        self.assertGreater(full_coord.green_wave_recommendation_count, 0)
        self.assertLessEqual(full_coord.realized_green_wave_admissions, full_coord.ordinary_green_link_admissions)
        self.assertLessEqual(full_coord.realized_green_wave_immediate_service_count, full_coord.realized_green_wave_admissions)


if __name__ == "__main__":
    unittest.main()
