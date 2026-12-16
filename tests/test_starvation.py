"""Deterministic unit tests for control/starvation.py and Hybrid + SignalController integration."""

from __future__ import annotations

import pytest

from traffic_streamliner.config import StarvationConfig, load_config
from traffic_streamliner.control import (
    SignalController,
    StarvationError,
    StarvationEventType,
    StarvationInputError,
    StarvationMonitor,
    StarvationResolutionStatus,
    compute_aging_score,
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
    VehicleType,
)
from traffic_streamliner.scheduling import create_scheduler


def _lane(
    lane_id: str,
    approach: str,
    *,
    timestamp_sec: float = 100.0,
    source_type: SourceType = SourceType.SIMULATION,
    metric_precision: MetricPrecision = MetricPrecision.MEASURED,
    occ: int = 2,
    queued: int = 2,
    pcu: float = 2.0,
    q_pcu: float = 2.0,
    density: float = 0.2,
    wait_sec: float = 0.0,
    measured_max_wait: float | None = None,
    measured_avg_wait: float | None = None,
    measured_max_travel: float | None = None,
    oldest_arrival: float | None = None,
    role: LaneRole = LaneRole.INCOMING,
    eligible: bool = True,
    available: bool = True,
) -> LaneState:
    return LaneState(
        lane_id=lane_id,
        approach=approach,
        timestamp_sec=timestamp_sec,
        source_type=source_type,
        metric_precision=metric_precision,
        current_occupancy_count=occ,
        queued_count=queued,
        cumulative_count=occ,
        discharged_count=0,
        vehicle_counts_by_type={VehicleType.CAR: occ} if occ > 0 else {},
        pcu_load=pcu,
        queued_pcu=q_pcu,
        density_score=density,
        congestion_level=CongestionLevel.HIGH if density >= 0.7 else CongestionLevel.LOW,
        queued_wait_time_sec=wait_sec,
        aging_score=0.0,
        starvation_triggered=False,
        throughput_vpm=0.0,
        oldest_queued_arrival_sec=oldest_arrival,
        measured_avg_queued_wait_sec=measured_avg_wait,
        measured_max_queued_wait_sec=measured_max_wait,
        measured_max_travel_time_sec=measured_max_travel,
        lane_role=role,
        scheduling_eligible=eligible,
        observation_available=available,
    )


def _snap(
    lanes: dict[str, LaneState],
    *,
    t: float = 100.0,
    source_type: SourceType = SourceType.SIMULATION,
    precision: MetricPrecision = MetricPrecision.MEASURED,
    active_phase: str | None = "PHASE_N",
    blocked_phases: tuple[str, ...] = (),
) -> IntersectionSnapshot:
    return IntersectionSnapshot(
        intersection_id="I1",
        timestamp_sec=t,
        source_type=source_type,
        metric_precision=precision,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=PhasePlanType.FOUR_APPROACH,
        active_phase_id=active_phase,
        signal_state=SignalLight.GREEN if active_phase else SignalLight.ALL_RED,
        remaining_sec=5.0,
        assigned_green_sec=20.0,
        lane_states=lanes,
        approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
        total_discharged=0,
        throughput_vpm=0.0,
        avg_queued_wait_sec=0.0,
        max_queued_wait_sec=0.0,
        blocked_phases=blocked_phases,
    )


def test_aging_formula_boundaries_saturation_and_zero_wait() -> None:
    assert compute_aging_score(0.0, 90.0, 1.5) == 0.0
    assert compute_aging_score(45.0, 90.0, 1.5) == pytest.approx(0.5 ** 1.5)
    assert compute_aging_score(89.9, 90.0, 1.5) == pytest.approx((89.9 / 90.0) ** 1.5)
    assert compute_aging_score(90.0, 90.0, 1.5) == 1.0
    assert compute_aging_score(135.0, 90.0, 1.5) == 1.0  # saturated at 1.0


def test_threshold_transitions_empty_queues_and_ineligible_lanes() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)

    # Just below threshold (89.9s) -> NOT triggered
    # Empty queue with moving occupancy -> 0.0 aging, NOT triggered
    # Outgoing lane with long wait -> NOT_ELIGIBLE, never triggers
    s1 = _snap(
        {
            "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, measured_max_wait=89.9),
            "N": _lane("N", "N", occ=3, queued=0, pcu=3.0, q_pcu=0.0, measured_max_wait=None, wait_sec=0.0),
            "S_OUT": _lane(
                "S_OUT",
                "S",
                occ=4,
                queued=4,
                pcu=4.0,
                q_pcu=4.0,
                measured_max_wait=150.0,
                role=LaneRole.OUTGOING,
                eligible=False,
            ),
        },
        t=89.9,
    )
    res1 = mon.evaluate_snapshot(s1)
    assert not res1.lane_statuses["W"].starvation_triggered
    assert res1.lane_statuses["W"].aging_score == pytest.approx((89.9 / 90.0) ** 1.5)
    assert not res1.lane_statuses["N"].starvation_triggered
    assert res1.lane_statuses["N"].aging_score == 0.0
    assert res1.lane_statuses["S_OUT"].resolution_status == StarvationResolutionStatus.NOT_ELIGIBLE
    assert res1.lane_statuses["S_OUT"].aging_score == 0.0
    assert res1.starved_phase_ranking == []

    # Exactly at threshold (90.0s) -> triggers once
    s2 = _snap(
        {
            "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, measured_max_wait=90.0),
            "N": _lane("N", "N", occ=3, queued=0, pcu=3.0, q_pcu=0.0),
        },
        t=90.0,
    )
    res2 = mon.evaluate_snapshot(s2)
    assert res2.lane_statuses["W"].starvation_triggered is True
    assert res2.lane_statuses["W"].aging_score == 1.0
    assert res2.lane_statuses["W"].trigger_timestamp_sec == 90.0
    assert len(res2.new_events) == 1
    assert res2.new_events[0].event_type == StarvationEventType.STARVATION_TRIGGERED
    # Original input snapshot remains unmodified
    assert s2.lane_states["W"].starvation_triggered is False
    assert s2.lane_states["W"].aging_score == 0.0


def test_estimated_vs_measured_precision_and_no_fabrication() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)

    # Simulation lane lacking oldest arrival/measured_max_wait even with avg wait=120s and max_travel=150s -> UNKNOWN
    # Video lane with tracked stationary wait=95s -> ESTIMATED triggered
    # Video lane with queued_count=2 but untracked/missing arrival (wait_sec=0.0, oldest_arrival=None) -> UNKNOWN
    # Unavailable lane -> UNKNOWN_UNAVAILABLE
    snap = _snap(
        {
            "N": _lane(
                "N",
                "N",
                source_type=SourceType.SIMULATION,
                metric_precision=MetricPrecision.MEASURED,
                occ=2,
                queued=2,
                wait_sec=120.0,
                measured_avg_wait=120.0,
                measured_max_travel=150.0,
                measured_max_wait=None,
                oldest_arrival=None,
            ),
            "S": _lane(
                "S",
                "S",
                source_type=SourceType.VIDEO,
                metric_precision=MetricPrecision.ESTIMATED,
                occ=2,
                queued=2,
                wait_sec=95.0,
                oldest_arrival=5.0,
            ),
            "E": _lane(
                "E",
                "E",
                source_type=SourceType.VIDEO,
                metric_precision=MetricPrecision.ESTIMATED,
                occ=2,
                queued=2,
                wait_sec=0.0,
                oldest_arrival=None,
            ),
            "W": _lane("W", "W", occ=0, queued=0, pcu=0.0, q_pcu=0.0, available=False),
        },
        t=100.0,
    )
    res = mon.evaluate_snapshot(snap)
    assert res.lane_statuses["N"].resolution_status == StarvationResolutionStatus.UNKNOWN_UNAVAILABLE
    assert res.lane_statuses["N"].oldest_queued_wait_sec is None
    assert not res.lane_statuses["N"].starvation_triggered

    assert res.lane_statuses["S"].starvation_triggered is True
    assert res.lane_statuses["S"].source_type == SourceType.VIDEO
    assert res.lane_statuses["S"].metric_precision == MetricPrecision.ESTIMATED
    assert res.lane_statuses["S"].oldest_queued_wait_sec == 95.0

    assert res.lane_statuses["E"].resolution_status == StarvationResolutionStatus.UNKNOWN_UNAVAILABLE
    assert res.lane_statuses["E"].oldest_queued_wait_sec is None

    assert res.lane_statuses["W"].resolution_status == StarvationResolutionStatus.UNKNOWN_UNAVAILABLE
    assert res.lane_statuses["W"].oldest_queued_wait_sec is None


def test_multiple_starved_ranking_tie_breaking_and_blocked_exclusion() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)

    # N: 130s wait (blocked), S: 110s wait (higher PCU), E: 110s wait (lower PCU), W: 95s wait
    snap = _snap(
        {
            "N": _lane("N", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, measured_max_wait=130.0),
            "S": _lane("S", "S", occ=4, queued=4, pcu=6.0, q_pcu=6.0, measured_max_wait=110.0),
            "E": _lane("E", "E", occ=2, queued=2, pcu=2.0, q_pcu=2.0, measured_max_wait=110.0),
            "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, measured_max_wait=95.0),
        },
        t=150.0,
        blocked_phases=("PHASE_N",),
    )
    res = mon.evaluate_snapshot(snap)
    assert res.lane_statuses["N"].starvation_triggered is True
    assert res.lane_statuses["N"].blocked is True
    # Unblocked ranking excludes blocked PHASE_N; ties between S and E (110s) broken deterministically by queued PCU
    assert [r.phase_id for r in res.starved_phase_ranking] == ["PHASE_S", "PHASE_E", "PHASE_W"]
    assert [r.phase_id for r in res.all_starved_phases_including_blocked] == [
        "PHASE_N",
        "PHASE_S",
        "PHASE_E",
        "PHASE_W",
    ]


def test_persistence_through_insufficient_green_occlusion_duplicate_prevention_and_resolution() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)

    # t=90: W starves
    r1 = mon.evaluate_snapshot(
        _snap({"W": _lane("W", "W", occ=3, queued=3, pcu=3.0, q_pcu=3.0, oldest_arrival=0.0)}, t=90.0)
    )
    assert len(r1.new_events) == 1
    assert r1.new_events[0].event_type == StarvationEventType.STARVATION_TRIGGERED

    # t=95: W receives GREEN, still queued=2, oldest vehicle still waiting -> NO resolution, NO duplicate trigger!
    r2 = mon.evaluate_snapshot(
        _snap(
            {"W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=0.0)},
            t=95.0,
            active_phase="PHASE_W",
        )
    )
    assert r2.lane_statuses["W"].starvation_triggered is True
    assert r2.lane_statuses["W"].trigger_timestamp_sec == 90.0
    assert r2.lane_statuses["W"].resolution_status == StarvationResolutionStatus.ACTIVE_UNRESOLVED
    assert r2.new_events == []  # duplicate-event prevention

    # t=98: temporary occlusion (observation_available=False) -> UNKNOWN_OCCLUDED (NOT resolved!)
    r3 = mon.evaluate_snapshot(
        _snap({"W": _lane("W", "W", occ=0, queued=0, pcu=0.0, q_pcu=0.0, available=False)}, t=98.0)
    )
    assert r3.lane_statuses["W"].resolution_status == StarvationResolutionStatus.UNKNOWN_OCCLUDED
    assert r3.lane_statuses["W"].trigger_timestamp_sec == 90.0
    assert len(r3.new_events) == 1
    assert r3.new_events[0].event_type == StarvationEventType.STARVATION_OCCLUDED

    # t=100: occlusion ends and oldest remaining vehicle is STILL starved (100s) -> RESUMED, original trigger preserved
    r4 = mon.evaluate_snapshot(
        _snap({"W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, oldest_arrival=0.0)}, t=100.0)
    )
    assert r4.lane_statuses["W"].resolution_status == StarvationResolutionStatus.ACTIVE_UNRESOLVED
    assert r4.lane_statuses["W"].trigger_timestamp_sec == 90.0
    assert [e.event_type for e in r4.new_events] == [StarvationEventType.STARVATION_RESUMED]

    # t=112: starved lead vehicles discharged; remaining newest vehicle waited only 20s (<90s) -> RESOLVED
    r5 = mon.evaluate_snapshot(
        _snap({"W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, oldest_arrival=92.0)}, t=112.0)
    )
    assert r5.lane_statuses["W"].starvation_triggered is False
    assert r5.lane_statuses["W"].resolution_status == StarvationResolutionStatus.RESOLVED_BELOW_THRESHOLD
    assert [e.event_type for e in r5.new_events] == [StarvationEventType.STARVATION_RESOLVED]


def test_disabled_mode_and_independent_baseline_schedulers() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    disabled_cfg = StarvationConfig(enabled=False, max_wait_sec=90.0, aging_exponent=1.5, trigger_mode="safe_priority_trigger")
    mon_off = StarvationMonitor("I1", disabled_cfg, phases=phases)

    raw_snap = _snap(
        {
            "N": _lane("N", "N", occ=10, queued=8, pcu=14.0, q_pcu=12.0, density=1.17, oldest_arrival=110.0),
            "W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.17, oldest_arrival=0.0),
        },
        t=120.0,
    )
    res_off = mon_off.evaluate_snapshot(raw_snap)
    assert res_off.lane_statuses["W"].resolution_status == StarvationResolutionStatus.DISABLED
    assert res_off.lane_statuses["W"].aging_score == 0.0
    assert res_off.lane_statuses["W"].starvation_triggered is False

    # When enabled vs disabled: Hybrid responds to starvation; Priority baseline stays demand-only
    mon_on = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)
    res_on = mon_on.evaluate_snapshot(raw_snap)
    assert res_on.lane_statuses["W"].starvation_triggered is True

    from dataclasses import replace
    cfg_off = replace(cfg, starvation=disabled_cfg)

    hyb_on = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    hyb_off = create_scheduler(SchedulingAlgorithm.HYBRID, cfg_off)
    dec_on = hyb_on.select_phase(res_on.enriched_snapshot, phases, "PHASE_N", 120.0)
    dec_off = hyb_off.select_phase(res_off.enriched_snapshot, phases, "PHASE_N", 120.0)
    assert dec_on.selected_phase_id == "PHASE_W"
    assert dec_on.starvation_override is True
    assert dec_off.selected_phase_id == "PHASE_N"
    assert dec_off.starvation_override is False

    # Priority baseline remains completely unaffected by starvation flags
    prio = create_scheduler(SchedulingAlgorithm.PRIORITY, cfg)
    assert prio.select_phase(res_on.enriched_snapshot, phases, "PHASE_N", 120.0).selected_phase_id == "PHASE_N"


def test_validation_reset_reproducibility_and_signal_controller_clearance_integration() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    with pytest.raises(StarvationError):
        StarvationMonitor(" ", cfg.starvation)
    with pytest.raises(StarvationError):
        StarvationMonitor("I1", StarvationConfig(enabled=True, max_wait_sec=0.0, aging_exponent=1.5, trigger_mode="safe_priority_trigger"))
    with pytest.raises(StarvationInputError):
        compute_aging_score(float("nan"), 90.0, 1.5)
    with pytest.raises(StarvationInputError):
        compute_aging_score(-1.0, 90.0, 1.5)

    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)
    # Queued > occupancy and future arrival rejected
    with pytest.raises(StarvationInputError):
        mon.evaluate_snapshot(_snap({"W": _lane("W", "W", occ=1, queued=2, pcu=2.0, q_pcu=2.0)}, t=50.0))
    with pytest.raises(StarvationInputError):
        mon.evaluate_snapshot(_snap({"W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, oldest_arrival=60.0)}, t=50.0))

    # Blocked starved phase cannot receive GREEN; min_green and YELLOW/ALL_RED respected in SignalController
    hyb = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    ctrl = SignalController.from_config("I1", cfg.signal_control, start_timestamp_sec=90.0)
    snap92 = _snap(
        {
            "N": _lane("N", "N", occ=6, queued=6, pcu=9.0, q_pcu=9.0, density=0.75, oldest_arrival=77.0),
            "W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.17, oldest_arrival=0.0),
        },
        t=92.0,
        active_phase=None,
        blocked_phases=("PHASE_W",),
    )
    ctrl.advance_to(
        92.0,
        recommendation=hyb.select_phase(mon.evaluate_snapshot(snap92).enriched_snapshot, phases, None, 92.0),
        blocked_phases={"PHASE_W"},
    )
    assert ctrl.get_state().current_phase_id == "PHASE_N"

    # At t=95.0: PHASE_W is starved (wait=95s) AND blocked -> Hybrid must NOT grant green to W
    snap95 = _snap(
        {
            "N": _lane("N", "N", occ=6, queued=6, pcu=9.0, q_pcu=9.0, density=0.75, oldest_arrival=80.0),
            "W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.17, oldest_arrival=0.0),
        },
        t=95.0,
        active_phase="PHASE_N",
        blocked_phases=("PHASE_W",),
    )
    res95 = mon.evaluate_snapshot(snap95)
    assert res95.lane_statuses["W"].starvation_triggered is True
    assert res95.lane_statuses["W"].blocked is True
    rec95 = hyb.select_phase(res95.enriched_snapshot, phases, "PHASE_N", 95.0)
    assert rec95.selected_phase_id == "PHASE_N"
    assert rec95.starvation_override is False

    # Unblock W at t=96.0 (N elapsed=4s < min_green=10s) -> starvation recommends PHASE_W,
    # yet SignalController enforces remaining min_green (until 102.0s), YELLOW (3s), and ALL_RED (2s)
    snap96 = _snap(
        {
            "N": _lane("N", "N", occ=6, queued=6, pcu=9.0, q_pcu=9.0, density=0.75, oldest_arrival=81.0),
            "W": _lane("W", "W", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.17, oldest_arrival=0.0),
        },
        t=96.0,
        active_phase="PHASE_N",
    )
    rec96 = hyb.select_phase(mon.evaluate_snapshot(snap96).enriched_snapshot, phases, "PHASE_N", 96.0)
    assert rec96.selected_phase_id == "PHASE_W"
    assert rec96.starvation_override is True
    st96 = ctrl.advance_to(96.0, recommendation=rec96, blocked_phases=set())
    assert st96.signal_state == SignalLight.GREEN
    assert st96.current_phase_id == "PHASE_N"
    assert ctrl.advance_to(102.0).signal_state == SignalLight.YELLOW
    assert ctrl.advance_to(105.0).signal_state == SignalLight.ALL_RED
    st107 = ctrl.advance_to(107.0)
    assert st107.signal_state == SignalLight.GREEN
    assert st107.current_phase_id == "PHASE_W"

    # Reproducibility across reset() and non-monotonic / bool validation
    bad_bool = _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0)
    bad_bool.queued_count = True  # type: ignore[assignment]
    with pytest.raises(StarvationInputError):
        mon.evaluate_snapshot(_snap({"W": bad_bool}, t=97.0))
    with pytest.raises(StarvationInputError, match="Non-monotonic"):
        mon.evaluate_snapshot(_snap({"W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, oldest_arrival=0.0)}, t=10.0))

    events_before = [(e.event_type, e.lane_id, e.timestamp_sec) for e in mon.event_history]
    mon.reset()
    assert mon.total_event_count == 0
    mon.evaluate_snapshot(snap92)
    mon.evaluate_snapshot(snap95)
    mon.evaluate_snapshot(snap96)
    events_after = [(e.event_type, e.lane_id, e.timestamp_sec) for e in mon.event_history]
    assert events_before == events_after
    ev_tail, cursor = mon.get_events_since(0)
    assert cursor == mon.total_event_count
    assert len(ev_tail) == mon.total_event_count


def test_phase7_corrections_video_wait_missing_lanes_validation_saturated_hybrid_and_truncation() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()
    mon = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases, max_event_history=2)

    # 1) Video-derived wait prefers verified_stationary_duration (excluding unobserved occlusion gap)
    # over elapsed_since_estimated_arrival, preserving explicit wait_basis metadata.
    v_lane_stat = _lane(
        "W",
        "W",
        source_type=SourceType.VIDEO,
        metric_precision=MetricPrecision.ESTIMATED,
        occ=1,
        queued=1,
        wait_sec=90.5,
        oldest_arrival=0.0,  # elapsed=100.0 includes 9.5s unobserved gap!
    )
    v_lane_stat.estimated_max_queued_wait_sec = 90.5
    v_lane_elapsed = _lane(
        "E",
        "E",
        source_type=SourceType.VIDEO,
        metric_precision=MetricPrecision.ESTIMATED,
        occ=1,
        queued=1,
        wait_sec=0.0,
        oldest_arrival=10.0,
    )
    res_vid = mon.evaluate_snapshot(
        _snap({"W": v_lane_stat, "E": v_lane_elapsed}, t=100.0, source_type=SourceType.VIDEO, precision=MetricPrecision.ESTIMATED),
        blocked_phases={"PHASE_E"},
    )
    assert res_vid.lane_statuses["W"].oldest_queued_wait_sec == pytest.approx(90.5)
    assert res_vid.lane_statuses["W"].wait_basis == "verified_stationary_duration"
    assert res_vid.lane_statuses["E"].oldest_queued_wait_sec == pytest.approx(90.0)
    assert res_vid.lane_statuses["E"].wait_basis == "elapsed_since_estimated_arrival"
    # 5) Effective blocked phases propagated onto enriched_snapshot
    assert res_vid.enriched_snapshot.blocked_phases == ("PHASE_E",)

    # 2) Previously monitored starved lane omitted from subsequent snapshot -> UNKNOWN_OCCLUDED (not dropped!)
    res_missing = mon.evaluate_snapshot(
        _snap({"E": v_lane_elapsed}, t=105.0, source_type=SourceType.VIDEO, precision=MetricPrecision.ESTIMATED)
    )
    assert "W" in res_missing.lane_statuses
    assert res_missing.lane_statuses["W"].resolution_status == StarvationResolutionStatus.UNKNOWN_OCCLUDED
    assert res_missing.lane_statuses["W"].trigger_timestamp_sec == pytest.approx(100.0)
    assert "W" in res_missing.get_summary().occluded_starved_lanes if hasattr(res_missing, "get_summary") else "W" in mon.get_summary().occluded_starved_lanes

    # 3) & 4) Validate intersection_id mismatch, invalid blocked_phases, unmapped approach, duplicate phase_id
    with pytest.raises(StarvationInputError, match="intersection_id"):
        mon.evaluate_snapshot(IntersectionSnapshot(
            intersection_id="OTHER_I2",
            timestamp_sec=110.0,
            source_type=SourceType.SIMULATION,
            metric_precision=MetricPrecision.MEASURED,
            algorithm=SchedulingAlgorithm.HYBRID,
            phase_plan=PhasePlanType.FOUR_APPROACH,
            active_phase_id="PHASE_N",
            signal_state=SignalLight.GREEN,
            remaining_sec=5.0,
            assigned_green_sec=20.0,
            lane_states={},
            approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
            total_discharged=0,
            throughput_vpm=0.0,
            avg_queued_wait_sec=0.0,
            max_queued_wait_sec=0.0,
        ))
    with pytest.raises(StarvationInputError, match="Unknown phase"):
        mon.evaluate_snapshot(_snap({"E": v_lane_elapsed}, t=110.0), blocked_phases={"PHASE_UNKNOWN"})
    bad_app = _lane("Z", "X", occ=1, queued=1, pcu=1.0, q_pcu=1.0)
    with pytest.raises(StarvationInputError, match="invalid approach"):
        mon.evaluate_snapshot(_snap({"Z": bad_app}, t=110.0))

    # 6) Saturated aging scores (both 1.0): 180s strictly outranks 95s in StarvationMonitor AND Hybrid
    mon_sat = StarvationMonitor.from_config("I1", cfg.starvation, phases=phases)
    hyb = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    snap_sat = _snap(
        {
            "N": _lane("N", "N", occ=4, queued=4, pcu=4.0, q_pcu=4.0, wait_sec=80.0, measured_max_wait=95.0),
            "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, wait_sec=20.0, measured_max_wait=180.0),
        },
        t=200.0,
    )
    res_sat = mon_sat.evaluate_snapshot(snap_sat)
    assert res_sat.starved_phase_ranking[0].phase_id == "PHASE_W"
    assert hyb.select_phase(res_sat.enriched_snapshot, phases, "PHASE_N", 200.0).selected_phase_id == "PHASE_W"

    # 8) History truncation detection & cursor gap reporting on StarvationMonitor
    # mon had max_event_history=2 and emitted at least 3 events (W trigger, E trigger, W occluded)
    batch = mon.get_event_batch_since(0)
    assert batch.truncated is True
    assert batch.dropped_count >= 1
    assert batch.earliest_retained_sequence_id is not None and batch.earliest_retained_sequence_id > 1
    with pytest.raises(StarvationInputError, match="truncated"):
        mon.get_events_since(0, raise_on_truncation=True)
