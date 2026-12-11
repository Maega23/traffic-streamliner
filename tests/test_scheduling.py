"""Deterministic unit tests for all five Phase 5 traffic signal schedulers."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

import pytest

from traffic_streamliner.config import AppConfig, load_config
from traffic_streamliner.core.models import (
    CongestionLevel,
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    MetricPrecision,
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    SignalLight,
    SourceType,
    VehicleType,
)
from traffic_streamliner.scheduling import (
    FCFSScheduler,
    FixedTimeScheduler,
    HybridAdaptiveScheduler,
    ObservationStatus,
    PriorityScheduler,
    RoundRobinScheduler,
    SchedulerInputError,
    SchedulingHistory,
    create_scheduler,
)


def _lane(
    lane_id: str,
    approach: str,
    *,
    occ: int = 0,
    queued: int = 0,
    pcu: float = 0.0,
    q_pcu: float = 0.0,
    density: float = 0.0,
    wait_sec: float = 0.0,
    aging: float = 0.0,
    starved: bool = False,
    oldest_arrival: Optional[float] = None,
    downstream_occ: float = 0.0,
    green_wave: float = 0.0,
    role: LaneRole = LaneRole.INCOMING,
    eligible: bool = True,
    available: bool = True,
    source_type: SourceType = SourceType.SIMULATION,
    precision: MetricPrecision = MetricPrecision.MEASURED,
) -> LaneState:
    return LaneState(
        lane_id=lane_id,
        approach=approach,
        timestamp_sec=100.0,
        source_type=source_type,
        metric_precision=precision,
        current_occupancy_count=occ,
        queued_count=queued,
        cumulative_count=occ,
        discharged_count=0,
        vehicle_counts_by_type={VehicleType.CAR: occ},
        pcu_load=pcu,
        queued_pcu=q_pcu,
        density_score=density,
        congestion_level=CongestionLevel.HIGH if density >= 0.7 else CongestionLevel.LOW,
        queued_wait_time_sec=wait_sec,
        aging_score=aging,
        starvation_triggered=starved,
        throughput_vpm=0.0,
        oldest_queued_arrival_sec=oldest_arrival,
        downstream_occupancy=downstream_occ,
        green_wave_bonus=green_wave,
        lane_role=role,
        scheduling_eligible=eligible,
        observation_available=available,
    )


def _snapshot(
    lanes: Dict[str, LaneState],
    *,
    timestamp_sec: float = 100.0,
    active_phase_id: str = "PHASE_N",
    source_type: SourceType = SourceType.SIMULATION,
    precision: MetricPrecision = MetricPrecision.MEASURED,
    plan: PhasePlanType = PhasePlanType.FOUR_APPROACH,
) -> IntersectionSnapshot:
    return IntersectionSnapshot(
        intersection_id="I1",
        timestamp_sec=timestamp_sec,
        source_type=source_type,
        metric_precision=precision,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=plan,
        active_phase_id=active_phase_id,
        signal_state=SignalLight.GREEN,
        remaining_sec=0.0,
        assigned_green_sec=10.0,
        lane_states=lanes,
        approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
        total_discharged=0,
        throughput_vpm=0.0,
        avg_queued_wait_sec=0.0,
        max_queued_wait_sec=0.0,
    )


def test_fixed_time_cyclic_order_and_static_green() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = FixedTimeScheduler(cfg.signal_control.timings)

    snap = _snapshot({"N": _lane("N", "N", occ=10, pcu=15.0, density=1.25)})
    d1 = sched.select_phase(snap, phases, "PHASE_N", 100.0)
    d2 = sched.select_phase(snap, phases, d1.selected_phase_id, 130.0)
    d3 = sched.select_phase(snap, phases, d2.selected_phase_id, 160.0)
    d4 = sched.select_phase(snap, phases, d3.selected_phase_id, 190.0)

    assert [d1.selected_phase_id, d2.selected_phase_id, d3.selected_phase_id, d4.selected_phase_id] == [
        "PHASE_S",
        "PHASE_E",
        "PHASE_W",
        "PHASE_N",
    ]
    assert all(d.green_duration_sec == cfg.signal_control.timings.fixed_green_sec for d in (d1, d2, d3, d4))
    assert d1.scheduler_name == "fixed_time"


def test_fcfs_arrival_ordering_and_missing_arrival_fallback() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = FCFSScheduler(cfg.signal_control.timings)

    # S has highest PCU, but E arrived earlier at t=40.0 < t=60.0
    snap = _snapshot(
        {
            "N": _lane("N", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=80.0),
            "S": _lane("S", "S", occ=6, queued=6, pcu=8.0, q_pcu=8.0, oldest_arrival=60.0),
            "E": _lane("E", "E", occ=1, queued=1, pcu=1.0, q_pcu=1.0, oldest_arrival=40.0),
            "W": _lane("W", "W"),
        }
    )
    dec = sched.select_phase(snap, phases, "PHASE_N", 100.0)
    assert dec.selected_phase_id == "PHASE_E"
    assert dec.green_duration_sec == pytest.approx(10.0 + 2.5 * 1.0)

    # Fallback when arrival timestamps are unavailable (e.g., video mode): rank by wait then PCU
    snap_no_ts = _snapshot(
        {
            "N": _lane("N", "N", occ=3, pcu=3.0, wait_sec=5.0, oldest_arrival=None, source_type=SourceType.VIDEO, precision=MetricPrecision.ESTIMATED),
            "W": _lane("W", "W", occ=2, pcu=2.0, wait_sec=18.0, oldest_arrival=None, source_type=SourceType.VIDEO, precision=MetricPrecision.ESTIMATED),
        },
        source_type=SourceType.VIDEO,
        precision=MetricPrecision.ESTIMATED,
    )
    dec_fb = sched.select_phase(snap_no_ts, phases, "PHASE_N", 100.0)
    assert dec_fb.selected_phase_id == "PHASE_W"
    assert dec_fb.source_type == SourceType.VIDEO
    assert dec_fb.metric_precision == MetricPrecision.ESTIMATED


def test_round_robin_rotation_skip_empty_and_reset() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = RoundRobinScheduler(cfg.signal_control.timings, skip_empty=True)

    # Only N and E have demand; S and W are confirmed empty
    snap = _snapshot(
        {
            "N": _lane("N", "N", occ=2, pcu=2.0),
            "S": _lane("S", "S"),
            "E": _lane("E", "E", occ=3, pcu=3.0),
            "W": _lane("W", "W"),
        }
    )
    d1 = sched.select_phase(snap, phases, None, 10.0)
    d2 = sched.select_phase(snap, phases, None, 30.0)
    assert [d1.selected_phase_id, d2.selected_phase_id] == ["PHASE_N", "PHASE_E"]
    assert d1.green_duration_sec == cfg.signal_control.timings.rr_quantum_sec

    # Reset restores circular cursor to index 0 (PHASE_N)
    sched.reset()
    d_after_reset = sched.select_phase(snap, phases, None, 10.0)
    assert d_after_reset.selected_phase_id == "PHASE_N"

    # With skip_empty=False, S is NOT skipped
    sched_strict = RoundRobinScheduler(cfg.signal_control.timings, skip_empty=False)
    d_strict = sched_strict.select_phase(snap, phases, "PHASE_N", 10.0)
    assert d_strict.selected_phase_id == "PHASE_S"


def test_priority_demand_ordering_independent_of_aging_and_coordination() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = PriorityScheduler(cfg.signal_control.timings)

    snap = _snapshot(
        {
            "N": _lane("N", "N", occ=5, pcu=8.0, density=0.80, downstream_occ=0.99),
            "S": _lane("S", "S", occ=1, queued=1, pcu=1.0, q_pcu=1.0, wait_sec=120.0, aging=1.0, starved=True),
        }
    )
    dec = sched.select_phase(snap, phases, "PHASE_E", 100.0)
    assert dec.selected_phase_id == "PHASE_N"
    assert dec.starvation_override is False
    assert dec.green_duration_sec == pytest.approx(min(60.0, 10.0 + 2.5 * 8.0))


def test_hybrid_normalized_score_aging_backpressure_green_wave_and_clamping() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = HybridAdaptiveScheduler(
        cfg.signal_control.timings,
        cfg.scheduling,
        cfg.starvation,
        cfg.coordination,
    )

    # Phase N: oversaturated raw density 1.50 (clamped to D~=1.0), pcu=25.0, q_pcu=15.0 (Q~=1.0), aging=0.0, bp=0.0, gw=0.0
    # Score(N) = 0.35*1.0 + 0.25*1.0 = 0.60; T_base = 10 + 2.5*25 = 72.5 -> clamped to 60.0s
    # Phase E: D~=0.40, Q~=6/15=0.40, Aging=0.80, B=0.0, GW=0.50
    # Score(E) = 0.35*0.4 + 0.25*0.4 + 0.30*0.8 + 0.10*0.5 = 0.14 + 0.10 + 0.24 + 0.05 = 0.53
    snap = _snapshot(
        {
            "N": _lane("N", "N", occ=12, queued=10, pcu=25.0, q_pcu=15.0, density=1.50, wait_sec=0.0),
            "E": _lane("E", "E", occ=6, queued=6, pcu=6.0, q_pcu=6.0, density=0.40, wait_sec=60.0, aging=0.80, green_wave=0.50),
        }
    )
    dec = sched.select_phase(snap, phases, "PHASE_S", 100.0)
    assert dec.selected_phase_id == "PHASE_N"
    assert dec.candidate_scores["PHASE_N"] == pytest.approx(0.60)
    assert dec.candidate_scores["PHASE_E"] == pytest.approx(0.53)
    assert snap.lane_states["N"].density_score == pytest.approx(1.50)  # raw > 1.0 preserved
    assert dec.score_breakdown["density_norm"] == pytest.approx(1.0)
    assert dec.green_duration_sec == cfg.signal_control.timings.max_green_sec  # clamped to 60.0

    # Now add severe downstream congestion on N (downstream_occ=0.95 -> B=(0.95-0.80)/0.20=0.75)
    # Score(N) drops by 0.20*0.75 = 0.15 => 0.45 < 0.53 => E wins!
    snap_bp = _snapshot(
        {
            "N": _lane("N", "N", occ=12, queued=10, pcu=18.0, q_pcu=15.0, density=1.50, downstream_occ=0.95),
            "E": _lane("E", "E", occ=6, queued=6, pcu=6.0, q_pcu=6.0, density=0.40, wait_sec=60.0, aging=0.80, green_wave=0.50),
        }
    )
    dec_bp = sched.select_phase(snap_bp, phases, "PHASE_S", 100.0)
    assert dec_bp.selected_phase_id == "PHASE_E"
    assert dec_bp.candidate_scores["PHASE_N"] == pytest.approx(0.45)

    # Also check green duration clamping after backpressure reduction
    # When N wins with B=1.0, T_base=12.5s * (1 - 0.45*1.0) = 6.875s -> clamped up to min_green_sec=10.0s!
    snap_clamp = _snapshot(
        {"N": _lane("N", "N", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.10, downstream_occ=1.0)}
    )
    dec_clamp = sched.select_phase(snap_clamp, phases, "PHASE_S", 100.0)
    assert dec_clamp.green_duration_sec == pytest.approx(cfg.signal_control.timings.min_green_sec)

    # Starvation trigger override beats higher non-starved score
    snap_starved = _snapshot(
        {
            "N": _lane("N", "N", occ=10, queued=10, pcu=15.0, q_pcu=15.0, density=1.0),
            "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.10, wait_sec=95.0, aging=1.0, starved=True),
        }
    )
    dec_starved = sched.select_phase(snap_starved, phases, "PHASE_N", 100.0)
    assert dec_starved.selected_phase_id == "PHASE_W"
    assert dec_starved.starvation_override is True


def test_two_phase_plan_and_multiple_lanes_per_approach() -> None:
    cfg = load_config()
    two_phases = cfg.signal_control.build_phases(PhasePlanType.TWO_PHASE)
    sched = PriorityScheduler(cfg.signal_control.timings)

    # Approach N has 2 incoming lanes (N1: pcu=3, N2: pcu=4) + S has 1 lane (S1: pcu=2) => PHASE_NS=9.0
    # Approach E has 1 lane (pcu=7.0) => PHASE_EW=7.0
    snap = _snapshot(
        {
            "N1": _lane("N1", "N", occ=3, pcu=3.0, density=0.3),
            "N2": _lane("N2", "N", occ=4, pcu=4.0, density=0.4),
            "S1": _lane("S1", "S", occ=2, pcu=2.0, density=0.2),
            "E1": _lane("E1", "E", occ=7, pcu=7.0, density=0.7),
        },
        plan=PhasePlanType.TWO_PHASE,
        active_phase_id="PHASE_EW",
    )
    dec = sched.select_phase(snap, two_phases, "PHASE_EW", 50.0)
    assert dec.selected_phase_id == "PHASE_NS"
    assert dec.priority_score == pytest.approx(9.0)


def test_excludes_outgoing_and_monitoring_only_lanes_and_handles_unavailable() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    # S is outgoing with huge PCU, W is monitoring_only with huge PCU, N is unavailable, E has 1 car
    snap = _snapshot(
        {
            "N": _lane("N", "N", available=False),
            "S_OUT": _lane("S_OUT", "S", occ=15, pcu=25.0, density=2.0, role=LaneRole.OUTGOING),
            "W_MON": _lane("W_MON", "W", occ=12, pcu=20.0, density=1.8, role=LaneRole.MONITORING_ONLY),
            "E": _lane("E", "E", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.1, oldest_arrival=90.0),
        }
    )
    for algo in SchedulingAlgorithm:
        if algo == SchedulingAlgorithm.FIXED_TIME:
            continue
        sched = create_scheduler(algo, cfg)
        dec = sched.select_phase(snap, phases, "PHASE_N", 100.0)
        assert dec.selected_phase_id == "PHASE_E"
        assert dec.input_metrics["PHASE_N"]["observation_available"] is False
        assert dec.input_metrics["PHASE_S"]["eligible_lanes"] == []
        assert dec.input_metrics["PHASE_W"]["eligible_lanes"] == []

    # All unavailable vs all confirmed empty produce distinct transparent reasons
    snap_unavail = _snapshot({"N": _lane("N", "N", available=False)})
    snap_empty = _snapshot({"N": _lane("N", "N"), "S": _lane("S", "S")})
    hybrid = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    d_unavail = hybrid.select_phase(snap_unavail, phases, "PHASE_N", 10.0)
    d_empty = hybrid.select_phase(snap_empty, phases, "PHASE_N", 10.0)
    assert "no available" in d_unavail.reason
    assert "confirmed empty" in d_empty.reason


def test_equal_score_tie_breaking_invalid_inputs_and_reproducibility() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    # Exact tie between PHASE_N, PHASE_S, PHASE_E -> deterministic first in phase order (PHASE_N)
    snap_tie = _snapshot(
        {
            "N": _lane("N", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.2, oldest_arrival=50.0, wait_sec=10.0),
            "S": _lane("S", "S", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.2, oldest_arrival=50.0, wait_sec=10.0),
            "E": _lane("E", "E", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.2, oldest_arrival=50.0, wait_sec=10.0),
        }
    )
    for algo in (SchedulingAlgorithm.FCFS, SchedulingAlgorithm.PRIORITY, SchedulingAlgorithm.HYBRID):
        sched = create_scheduler(algo, cfg)
        assert sched.select_phase(snap_tie, phases, "PHASE_W", 100.0).selected_phase_id == "PHASE_N"

    # Invalid / non-finite inputs raise SchedulerInputError
    sched_h = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    with pytest.raises(SchedulerInputError):
        sched_h.select_phase(snap_tie, [], "PHASE_N", 10.0)
    with pytest.raises(SchedulerInputError):
        sched_h.select_phase(snap_tie, phases, "PHASE_N", float("nan"))
    with pytest.raises(SchedulerInputError):
        sched_h.select_phase(_snapshot({"N": _lane("N", "N", pcu=float("inf"))}), phases, "PHASE_N", 10.0)
    with pytest.raises(SchedulerInputError):
        sched_h.select_phase(_snapshot({"N": _lane("N", "N", pcu=-1.0)}), phases, "PHASE_N", 10.0)

    # Reproducibility across independent sessions after reset()
    rr = create_scheduler(SchedulingAlgorithm.ROUND_ROBIN, cfg)
    seq1 = [rr.select_phase(snap_tie, phases, None, 100.0).selected_phase_id for _ in range(4)]
    rr.reset()
    seq2 = [rr.select_phase(snap_tie, phases, None, 100.0).selected_phase_id for _ in range(4)]
    assert seq1 == seq2


def test_phase5_corrections_validation_fcfs_zero_arrival_and_partial_obs() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    sched = FCFSScheduler(cfg.signal_control.timings)

    # 1) FCFS valid oldest_queued_arrival_sec == 0.0 must NOT become -1.0
    snap_zero = _snapshot(
        {
            "N": _lane("N", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=0.0),
            "S": _lane("S", "S", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=10.0),
        },
        timestamp_sec=50.0,
    )
    dec_zero = sched.select_phase(snap_zero, phases, "PHASE_E", 50.0)
    assert dec_zero.selected_phase_id == "PHASE_N"
    assert dec_zero.score_breakdown["oldest_arrival_sec"] == 0.0

    # 2) Strengthened validation: fractional, bool, queued > occ, inconsistent q_pcu, future arrival, bad phase
    bad_frac = _lane("N", "N", occ=2, pcu=2.0)
    bad_frac.current_occupancy_count = 1.5  # type: ignore[assignment]
    with pytest.raises(SchedulerInputError):
        sched.select_phase(_snapshot({"N": bad_frac}), phases, "PHASE_N", 10.0)

    bad_bool = _lane("N", "N", occ=2, pcu=2.0)
    bad_bool.queued_count = True  # type: ignore[assignment]
    with pytest.raises(SchedulerInputError):
        sched.select_phase(_snapshot({"N": bad_bool}), phases, "PHASE_N", 10.0)

    with pytest.raises(SchedulerInputError, match="queued_count"):
        sched.select_phase(_snapshot({"N": _lane("N", "N", occ=1, queued=3, pcu=3.0, q_pcu=3.0)}), phases, "PHASE_N", 10.0)

    with pytest.raises(SchedulerInputError, match="queued_pcu"):
        sched.select_phase(_snapshot({"N": _lane("N", "N", occ=2, queued=0, pcu=2.0, q_pcu=1.0)}), phases, "PHASE_N", 10.0)

    with pytest.raises(SchedulerInputError, match="future"):
        sched.select_phase(_snapshot({"N": _lane("N", "N", occ=1, queued=1, pcu=1.0, q_pcu=1.0, oldest_arrival=120.0)}, timestamp_sec=100.0), phases, "PHASE_N", 100.0)

    bad_phases = [PhaseDefinition(phase_id="PHASE_X", approaches=("X",))]
    with pytest.raises(SchedulerInputError, match="invalid approach"):
        sched.select_phase(snap_zero, bad_phases, "PHASE_X", 50.0)

    # 3) Partially observed vs confirmed empty vs unavailable status metadata
    snap_partial = _snapshot(
        {
            "N1": _lane("N1", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=40.0),
            "N2": _lane("N2", "N", available=False),
            "S1": _lane("S1", "S"),  # confirmed_empty
            "E1": _lane("E1", "E", available=False),  # unavailable
        },
        timestamp_sec=50.0,
    )
    dec_p = sched.select_phase(snap_partial, phases, "PHASE_W", 50.0)
    assert dec_p.input_metrics["PHASE_N"]["observation_status"] == ObservationStatus.PARTIALLY_OBSERVED.value
    assert dec_p.input_metrics["PHASE_S"]["observation_status"] == ObservationStatus.CONFIRMED_EMPTY.value
    assert dec_p.input_metrics["PHASE_E"]["observation_status"] == ObservationStatus.UNAVAILABLE.value


def test_round_robin_unknown_policy_and_blocked_phase_starvation_guard() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    # Unknown observation policies in Round Robin: N=unavailable, S=confirmed_empty, E=demand
    snap_unknown = _snapshot(
        {
            "N": _lane("N", "N", available=False),
            "S": _lane("S", "S"),
            "E": _lane("E", "E", occ=2, pcu=2.0),
            "W": _lane("W", "W"),
        }
    )
    rr_skip = RoundRobinScheduler(cfg.signal_control.timings, skip_empty=True, unknown_policy="skip_if_known_demand")
    assert rr_skip.select_phase(snap_unknown, phases, "PHASE_W", 10.0).selected_phase_id == "PHASE_E"

    rr_inc = RoundRobinScheduler(cfg.signal_control.timings, skip_empty=True, unknown_policy="include")
    assert rr_inc.select_phase(snap_unknown, phases, "PHASE_W", 10.0).selected_phase_id == "PHASE_N"

    # Starvation trigger CANNOT override blocked_phases in Hybrid
    hybrid = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    snap_blocked = _snapshot(
        {
            "N": _lane("N", "N", occ=5, queued=5, pcu=8.0, q_pcu=8.0, density=0.8, wait_sec=110.0, aging=1.0, starved=True),
            "S": _lane("S", "S", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.2),
        }
    )
    dec = hybrid.select_phase(snap_blocked, phases, "PHASE_E", 120.0, blocked_phases={"PHASE_N"})
    assert dec.selected_phase_id == "PHASE_S"
    assert dec.starvation_override is False
    assert "PHASE_N" in dec.blocked_phases_excluded

