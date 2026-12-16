"""Comprehensive deterministic tests for Phase 8 single-intersection simulation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pytest

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import (
    PhasePlanType,
    SchedulingAlgorithm,
    SignalLight,
    VehicleType,
)
from traffic_streamliner.simulation import (
    ArrivalError,
    ArrivalMode,
    ArrivalScenario,
    DemandSegment,
    ScheduledArrival,
    SimulationError,
    SingleIntersectionSimulator,
    VehicleStatus,
    export_arrival_trace_json,
    generate_arrival_trace,
    load_arrival_trace_json,
)


def test_arrival_trace_reproducibility_json_roundtrip_and_scheduler_independence(tmp_path: Path) -> None:
    cfg = load_config()
    t1 = generate_arrival_trace(cfg, duration_sec=120.0, seed=42, scenario=ArrivalScenario.CONGESTED_NORTH)
    t2 = generate_arrival_trace(cfg, duration_sec=120.0, seed=42, scenario=ArrivalScenario.CONGESTED_NORTH)
    assert t1 == t2
    assert len({a.arrival_id for a in t1.arrivals}) == len(t1.arrivals)

    # Time-varying DemandSegment support
    tv_trace = generate_arrival_trace(
        cfg,
        duration_sec=60.0,
        seed=42,
        demand_segments=[
            DemandSegment(0.0, 30.0, {"N": 20.0, "S": 4.0, "E": 4.0, "W": 4.0}),
            DemandSegment(30.0, 60.0, {"N": 4.0, "S": 20.0, "E": 4.0, "W": 4.0}),
        ],
    )
    assert len(tv_trace.arrivals) > 0

    json_path = tmp_path / "trace.json"
    export_arrival_trace_json(t1, json_path)
    loaded = load_arrival_trace_json(json_path)
    assert loaded == t1

    # Identical arrival trace shared across all 5 schedulers for the same seed
    for algo in SchedulingAlgorithm:
        sim = SingleIntersectionSimulator(
            cfg,
            algorithm=algo,
            duration_sec=60.0,
            seed=42,
            scenario=ArrivalScenario.BALANCED,
        )
        assert sim.arrival_trace.arrivals == SingleIntersectionSimulator(
            cfg, algorithm=SchedulingAlgorithm.FIXED_TIME, duration_sec=60.0, seed=42, scenario=ArrivalScenario.BALANCED
        ).arrival_trace.arrivals


def test_manual_calculable_fifo_waiting_service_and_boundary_splitting() -> None:
    """Verify exact timestamps, waiting time vs service time separation, and non-GREEN hold."""
    cfg = replace(
        load_config(),
        simulation=replace(load_config().simulation, saturation_flow_pcu_per_sec=0.5, tick_dt_sec=1.0),
    )
    # 2 Cars (1.0 PCU each => 2.0s service each at 0.5 PCU/s) arrive on N at t=0.0s, plus 1 Truck (3.0 PCU => 6.0s)
    # Schedule: ALL_RED [0, 2.0s) -> GREEN(PHASE_N) at t=2.0s (Fixed-Time => committed 30.0s):
    # - Car 1: arrives 0.0, waits [0, 2) = 2.0s, service [2, 4) = 2.0s, departs 4.0s, system = 4.0s.
    # - Car 2: arrives 0.0, waits [0, 4) = 4.0s, service [4, 6) = 2.0s, departs 6.0s, system = 6.0s.
    # - Truck: arrives 1.0, waits [1, 6) = 5.0s, service [6, 12) = 6.0s, departs 12.0s, system = 11.0s.
    manual = [
        ScheduledArrival("MAN-01", 0.0, "N", "N", VehicleType.CAR, 1.0),
        ScheduledArrival("MAN-02", 0.0, "N", "N", VehicleType.CAR, 1.0),
        ScheduledArrival("MAN-03", 1.0, "N", "N", VehicleType.TRUCK, 3.0),
    ]
    sim = SingleIntersectionSimulator(
        cfg,
        algorithm=SchedulingAlgorithm.FIXED_TIME,
        duration_sec=15.0,
        tick_dt_sec=1.0,
        manual_arrivals=manual,
    )
    # Check NO discharge during startup ALL_RED [0.0, 2.0)
    sim.step(1.5)
    assert sim.get_metrics().total_departures == 0
    assert sim.controller.get_state().signal_state == SignalLight.ALL_RED

    # Finish remaining run (13.5s) -> crosses boundary at t=2.0s mid-step cleanly!
    sim.step(13.5)
    m = sim.get_metrics()
    assert m.conservation_verified is True
    assert m.total_arrivals == 3
    assert m.total_departures == 3

    v1, v2, v3 = sim.vehicles
    assert v1.departure_time_sec == pytest.approx(4.0)
    assert v1.accumulated_queued_wait_sec == pytest.approx(2.0)
    assert v1.accumulated_service_sec == pytest.approx(2.0)
    assert v1.total_system_time_sec(15.0) == pytest.approx(4.0)

    assert v2.departure_time_sec == pytest.approx(6.0)
    assert v2.accumulated_queued_wait_sec == pytest.approx(4.0)
    assert v2.accumulated_service_sec == pytest.approx(2.0)

    assert v3.departure_time_sec == pytest.approx(12.0)
    assert v3.accumulated_queued_wait_sec == pytest.approx(5.0)
    assert v3.accumulated_service_sec == pytest.approx(6.0)
    assert v3.total_system_time_sec(15.0) == pytest.approx(11.0)

    # Throughput = 3 vehicles in 15.0s = 12.0 vpm
    assert m.throughput_vpm == pytest.approx(12.0)
    assert m.completed_avg_queued_wait_sec == pytest.approx((2.0 + 4.0 + 5.0) / 3.0)
    assert m.completed_avg_service_time_sec == pytest.approx((2.0 + 2.0 + 6.0) / 3.0)


def test_no_discharge_during_yellow_or_all_red_and_tick_size_invariance() -> None:
    """Fractional service accumulation remains consistent across tick sizes and never discharges on Y/ALL_RED."""
    cfg = load_config()
    manual = [
        ScheduledArrival("T-01", 0.0, "N", "N", VehicleType.MOTORCYCLE, 0.5),
        ScheduledArrival("T-02", 0.0, "N", "N", VehicleType.BUS, 2.5),
        ScheduledArrival("T-03", 0.5, "S", "S", VehicleType.CAR, 1.0),
        ScheduledArrival("T-04", 15.0, "E", "E", VehicleType.TRUCK, 3.0),
    ]
    res_fine = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.FIXED_TIME, duration_sec=45.0, tick_dt_sec=0.25, manual_arrivals=manual
    ).run()
    res_coarse = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.FIXED_TIME, duration_sec=45.0, tick_dt_sec=2.5, manual_arrivals=manual
    ).run()
    assert res_fine.metrics.total_departures == res_coarse.metrics.total_departures
    assert res_fine.metrics.completed_avg_queued_wait_sec == pytest.approx(res_coarse.metrics.completed_avg_queued_wait_sec)

    sim = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.FIXED_TIME, duration_sec=45.0, tick_dt_sec=0.5, manual_arrivals=manual
    )
    res = sim.run()
    for ev in res.transitions:
        if ev.next_state in {SignalLight.YELLOW, SignalLight.ALL_RED}:
            for v in sim.vehicles:
                if v.departure_time_sec is not None:
                    # Not departing inside [ALL_RED=0..2) or [YELLOW=32..35) or [ALL_RED=35..37)
                    assert not (0.0 <= v.departure_time_sec < 2.0 - 1e-9)
                    assert not (32.0 + 1e-9 < v.departure_time_sec < 37.0 - 1e-9)


def test_overflow_queue_oversaturated_density_and_conservation() -> None:
    cfg = load_config()
    # Oversaturated scenario with default max_in_lane_pcu=18.0 -> peak density > 1.0 and explicit overflow waiting
    sim = SingleIntersectionSimulator(
        cfg,
        algorithm=SchedulingAlgorithm.HYBRID,
        duration_sec=120.0,
        seed=42,
        scenario=ArrivalScenario.OVERSATURATED,
        max_in_lane_pcu=15.0,
    )
    res = sim.run()
    assert res.metrics.conservation_verified is True
    assert res.metrics.peak_density > 1.0  # 15 / 12 = 1.25 > 1.0 preserved
    assert res.metrics.total_arrivals == (
        res.metrics.total_departures + res.metrics.remaining_in_queue + res.metrics.remaining_in_overflow
    )
    # Overflow wait and unfinished vehicle metrics populated cleanly
    assert res.metrics.unfinished_count == res.metrics.remaining_total
    if res.metrics.remaining_total > 0:
        assert res.metrics.unfinished_avg_queued_wait_sec > 0.0


def test_fixed_time_round_robin_and_two_phase_preservation_in_sim() -> None:
    cfg = load_config()
    trace = generate_arrival_trace(cfg, duration_sec=80.0, seed=101, scenario=ArrivalScenario.BALANCED)

    res_ft = SingleIntersectionSimulator(cfg, algorithm=SchedulingAlgorithm.FIXED_TIME, duration_sec=80.0, arrival_trace=trace).run()
    ft_actuals = [ev.actual_green_sec for ev in res_ft.transitions if ev.actual_green_sec is not None]
    assert ft_actuals == pytest.approx([30.0, 30.0])

    res_rr = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.ROUND_ROBIN, duration_sec=80.0, arrival_trace=trace
    ).run()
    rr_actuals = [ev.actual_green_sec for ev in res_rr.transitions if ev.actual_green_sec is not None]
    assert all(dur == pytest.approx(20.0) for dur in rr_actuals)

    # 2-phase support: PHASE_NS and PHASE_EW discharge opposing N+S / E+W together cleanly
    res_2p = SingleIntersectionSimulator(
        cfg,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=PhasePlanType.TWO_PHASE,
        duration_sec=60.0,
        arrival_trace=trace,
    ).run()
    assert res_2p.metrics.phase_plan == "2_phase"
    assert res_2p.metrics.conservation_verified is True
    assert res_2p.metrics.total_departures > 0


def test_starvation_lifecycle_enabled_vs_disabled_and_empty_intersection() -> None:
    cfg = load_config()
    # Keep N, S, E heavily loaded with trucks so N<->S<->E dominate pure density demand past 90s,
    # while a single car on W waits at t=1.0s to verify STARVATION_TRIGGERED -> STARVATION_RESOLVED.
    manual = [ScheduledArrival("W-STARVE", 1.0, "W", "W", VehicleType.CAR, 1.0)]
    seq = 1
    for t_s in range(0, 120, 4):
        for app in ("N", "S", "E"):
            seq += 1
            manual.append(ScheduledArrival(f"{app}-{seq:03d}", float(t_s), app, app, VehicleType.TRUCK, 3.0))

    res_on = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.HYBRID, starvation_enabled=True, duration_sec=130.0, manual_arrivals=manual
    ).run()
    res_off = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.HYBRID, starvation_enabled=False, duration_sec=130.0, manual_arrivals=manual
    ).run()

    from traffic_streamliner.control import StarvationEventType

    assert res_on.metrics.starvation_event_count >= 2
    w_events = [e.event_type for e in res_on.starvation_events if e.lane_id == "W"]
    assert StarvationEventType.STARVATION_TRIGGERED in w_events
    assert StarvationEventType.STARVATION_RESOLVED in w_events
    assert res_off.metrics.starvation_event_count == 0
    assert res_on.metrics.conservation_verified is True

    # W is served after threshold under Hybrid-enabled, whereas disabled-starvation Hybrid keeps W waiting longer
    assert res_on.metrics.per_approach_departures["W"] == 1
    assert res_off.metrics.per_approach_departures["W"] == 0 or (
        res_off.metrics.all_vehicles_max_queued_wait_sec > res_on.metrics.all_vehicles_max_queued_wait_sec
    )

    # Empty intersection scenario -> zero departures, Jain's fairness MUST be None (never 1.0)
    res_empty = SingleIntersectionSimulator(
        cfg, algorithm=SchedulingAlgorithm.HYBRID, duration_sec=30.0, scenario=ArrivalScenario.EMPTY
    ).run()
    assert res_empty.metrics.total_arrivals == 0
    assert res_empty.metrics.total_departures == 0
    assert res_empty.metrics.jains_fairness_index is None
    assert res_empty.metrics.conservation_verified is True


def test_invalid_inputs_reset_and_full_simulation_reproducibility() -> None:
    cfg = load_config()
    with pytest.raises(SimulationError):
        SingleIntersectionSimulator(cfg, duration_sec=0.0)
    with pytest.raises(SimulationError):
        SingleIntersectionSimulator(cfg, tick_dt_sec=-0.5)
    with pytest.raises(SimulationError):
        SingleIntersectionSimulator(cfg, max_in_lane_pcu=5.0)
    with pytest.raises(ArrivalError):
        generate_arrival_trace(cfg, duration_sec=-10.0)

    sim = SingleIntersectionSimulator(cfg, algorithm=SchedulingAlgorithm.HYBRID, duration_sec=60.0, seed=42)
    with pytest.raises(SimulationError):
        sim.step(0.0)

    r1 = sim.run()
    sim.reset()
    r2 = sim.run()
    assert r1.metrics == r2.metrics
    assert [(e.timestamp_sec, e.next_state, e.next_phase_id) for e in r1.transitions] == [
        (e.timestamp_sec, e.next_state, e.next_phase_id) for e in r2.transitions
    ]


def test_phase8_corrections_tick_invariance_exact_area_overflow_and_demand_fairness() -> None:
    cfg = load_config()
    trace = generate_arrival_trace(cfg, duration_sec=90.0, seed=42, scenario=ArrivalScenario.CONGESTED_NORTH)

    # 1-3) All 5 schedulers (including adaptive Hybrid & Priority) MUST produce identical vehicle & controller
    # outcomes across ticks 0.25s, 0.5s, and 2.5s under identical adaptive_decision_interval_sec=1.0!
    for algo in SchedulingAlgorithm:
        res_025 = SingleIntersectionSimulator(
            cfg, algorithm=algo, duration_sec=90.0, tick_dt_sec=0.25, adaptive_decision_interval_sec=1.0, arrival_trace=trace
        ).run()
        res_050 = SingleIntersectionSimulator(
            cfg, algorithm=algo, duration_sec=90.0, tick_dt_sec=0.5, adaptive_decision_interval_sec=1.0, arrival_trace=trace
        ).run()
        res_250 = SingleIntersectionSimulator(
            cfg, algorithm=algo, duration_sec=90.0, tick_dt_sec=2.5, adaptive_decision_interval_sec=1.0, arrival_trace=trace
        ).run()

        for other in (res_050, res_250):
            assert res_025.metrics.total_departures == other.metrics.total_departures
            assert res_025.metrics.completed_avg_queued_wait_sec == pytest.approx(other.metrics.completed_avg_queued_wait_sec)
            assert res_025.metrics.unfinished_avg_queued_wait_sec == pytest.approx(other.metrics.unfinished_avg_queued_wait_sec)
            assert res_025.metrics.time_weighted_avg_queue_length == pytest.approx(other.metrics.time_weighted_avg_queue_length)
            assert res_025.metrics.jains_fairness_index == pytest.approx(other.metrics.jains_fairness_index)
            assert [(e.timestamp_sec, e.next_state, e.next_phase_id) for e in res_025.transitions] == [
                (e.timestamp_sec, e.next_state, e.next_phase_id) for e in other.transitions
            ]

    # 4-6 & 9) Exact queue-area integration matches sum of vehicle waits, overflow separated, system time exact
    sim_ovf = SingleIntersectionSimulator(
        cfg,
        algorithm=SchedulingAlgorithm.HYBRID,
        duration_sec=90.0,
        seed=42,
        scenario=ArrivalScenario.OVERSATURATED,
        max_in_lane_pcu=15.0,
    )
    res_ovf = sim_ovf.run()
    sum_veh_waits = sum(v.accumulated_queued_wait_sec for v in sim_ovf.vehicles)
    assert res_ovf.metrics.time_weighted_avg_queue_length * 90.0 == pytest.approx(sum_veh_waits, abs=1e-5)
    assert res_ovf.metrics.time_weighted_avg_queue_length == pytest.approx(
        res_ovf.metrics.time_weighted_avg_in_lane_queue_length + res_ovf.metrics.time_weighted_avg_overflow_queue_length
    )
    assert res_ovf.metrics.overflow_avg_queued_wait_sec > 0.0
    assert any(st.overflow_count > 0 for st in res_ovf.final_snapshot.lane_states.values())
    for v in sim_ovf.vehicles:
        assert v.total_system_time_sec(90.0) == pytest.approx(
            v.accumulated_queued_wait_sec + v.accumulated_service_sec, abs=1e-5
        )

    # 7) Demand-normalized Jain fairness excludes zero-arrival approaches and returns None on zero service
    from traffic_streamliner.core.metrics import compute_demand_normalized_jains_fairness
    # N has 10 arr / 5 dep (ratio 0.5), S has 2 arr / 1 dep (ratio 0.5), E=0, W=0 -> 1.0 across active {N, S}!
    assert compute_demand_normalized_jains_fairness({"N": 10, "S": 2, "E": 0, "W": 0}, {"N": 5, "S": 1, "E": 0, "W": 0}) == pytest.approx(1.0)
    assert compute_demand_normalized_jains_fairness({"N": 10, "S": 2, "E": 0, "W": 0}, {"N": 0, "S": 0, "E": 0, "W": 0}) is None
    assert compute_demand_normalized_jains_fairness({"N": 0, "S": 0, "E": 0, "W": 0}, {"N": 0, "S": 0, "E": 0, "W": 0}) is None
