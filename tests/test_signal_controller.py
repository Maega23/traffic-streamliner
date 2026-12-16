"""Deterministic unit tests for control/signal_controller.py FSM."""

from __future__ import annotations

import pytest

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import (
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    SchedulingDecision,
    SignalLight,
)
from traffic_streamliner.control import (
    ControllerError,
    ControllerInputError,
    GreenCommitmentPolicy,
    SchedulingCadence,
    SignalController,
    validate_conflict_matrix,
)
from traffic_streamliner.scheduling import create_scheduler


def _rec(
    phase_id: str,
    green_sec: float = 20.0,
    *,
    algo: SchedulingAlgorithm = SchedulingAlgorithm.HYBRID,
    starved: bool = False,
) -> SchedulingDecision:
    return SchedulingDecision(
        selected_phase_id=phase_id,
        green_duration_sec=green_sec,
        algorithm=algo,
        priority_score=0.75,
        starvation_override=starved,
        reason=f"test_rec_{phase_id}_{green_sec}s",
    )


def test_safe_startup_all_red_and_normal_phase_cycle() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)

    st0 = ctrl.get_state()
    assert st0.signal_state == SignalLight.ALL_RED
    assert st0.current_phase_id is None
    assert all(c == SignalLight.RED for c in st0.approach_lights.values())
    assert st0.remaining_state_sec == pytest.approx(2.0)

    # Submit PHASE_N during startup ALL_RED; advance to t=2.0 -> enters GREEN
    st2 = ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 15.0))
    assert st2.signal_state == SignalLight.GREEN
    assert st2.current_phase_id == "PHASE_N"
    assert st2.approach_lights == {
        "N": SignalLight.GREEN,
        "S": SignalLight.RED,
        "E": SignalLight.RED,
        "W": SignalLight.RED,
    }

    # At t=17.0, request PHASE_E -> enters YELLOW (3s) -> at t=20.0 ALL_RED (2s) -> at t=22.0 GREEN PHASE_E
    st17 = ctrl.advance_to(17.0, recommendation=_rec("PHASE_E", 12.0))
    assert st17.signal_state == SignalLight.YELLOW
    assert st17.approach_lights["N"] == SignalLight.YELLOW
    assert st17.approach_lights["E"] == SignalLight.RED

    st19 = ctrl.advance_to(19.0)
    assert st19.signal_state == SignalLight.YELLOW
    assert st19.remaining_state_sec == pytest.approx(1.0)

    st20 = ctrl.advance_to(20.0)
    assert st20.signal_state == SignalLight.ALL_RED
    assert all(c == SignalLight.RED for c in st20.approach_lights.values())

    st22 = ctrl.advance_to(22.0)
    assert st22.signal_state == SignalLight.GREEN
    assert st22.current_phase_id == "PHASE_E"
    assert st22.approach_lights["E"] == SignalLight.GREEN


def test_min_green_and_clearance_cannot_be_bypassed_even_on_starvation() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)
    ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 25.0))

    # At t=6.0 (elapsed green=4s < min_green=10s), send starved PHASE_S recommendation
    st6 = ctrl.advance_to(6.0, recommendation=_rec("PHASE_S", 15.0, starved=True))
    assert st6.signal_state == SignalLight.GREEN
    assert st6.current_phase_id == "PHASE_N"
    assert st6.pending_phase_id == "PHASE_S"

    # Still GREEN at t=11.5 (elapsed=9.5s)
    st11 = ctrl.advance_to(11.5)
    assert st11.signal_state == SignalLight.GREEN

    # Switches to YELLOW exactly at t=12.0 (2.0 + 10.0 min_green)
    st12 = ctrl.advance_to(12.0)
    assert st12.signal_state == SignalLight.YELLOW

    # During YELLOW (t=13.0), send another starved recommendation for PHASE_W -> updates pending, NEVER shortens YELLOW
    st13 = ctrl.advance_to(13.0, recommendation=_rec("PHASE_W", 12.0, starved=True))
    assert st13.signal_state == SignalLight.YELLOW
    assert st13.pending_phase_id == "PHASE_W"
    assert st13.remaining_state_sec == pytest.approx(2.0)

    # ALL_RED at t=15.0..17.0: recommendation during active ALL_RED locks pending PHASE_W
    st15_5 = ctrl.advance_to(15.5, recommendation=_rec("PHASE_E", 20.0))
    assert st15_5.signal_state == SignalLight.ALL_RED
    assert st15_5.pending_phase_id == "PHASE_W"

    st17 = ctrl.advance_to(17.0)
    assert st17.signal_state == SignalLight.GREEN
    assert st17.current_phase_id == "PHASE_W"


def test_repeated_same_phase_extension_and_max_continuous_green_enforcement() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)
    ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 20.0))

    # Repeatedly recommend PHASE_N every 15s (trying to hold green indefinitely)
    st17 = ctrl.advance_to(17.0, recommendation=_rec("PHASE_N", 20.0))
    assert st17.signal_state == SignalLight.GREEN
    assert st17.continuous_green_sec == pytest.approx(15.0)

    st32 = ctrl.advance_to(32.0, recommendation=_rec("PHASE_N", 20.0))
    assert st32.signal_state == SignalLight.GREEN
    assert st32.continuous_green_sec == pytest.approx(30.0)

    st52 = ctrl.advance_to(52.0, recommendation=_rec("PHASE_N", 20.0))
    assert st52.signal_state == SignalLight.GREEN
    assert st52.continuous_green_sec == pytest.approx(50.0)
    # Bounded extension: only 10.0s remaining before max_green=60.0s!
    assert st52.remaining_state_sec == pytest.approx(10.0)
    assert st52.executed_decision is not None
    assert st52.executed_decision.controller_override is True
    # Original scheduler recommendation preserved separately
    assert st52.latest_recommendation is not None
    assert st52.latest_recommendation.green_duration_sec == 20.0

    # At t=62.0 (continuous_green=60.0s), controller MUST force YELLOW and rotate off PHASE_N
    st62 = ctrl.advance_to(62.0, recommendation=_rec("PHASE_N", 20.0))
    assert st62.signal_state == SignalLight.YELLOW
    assert st62.pending_phase_id == "PHASE_S"

    # After 3s yellow (t=65) + 2s all_red (t=67), even if PHASE_N is recommended again at t=67,
    # PHASE_S must enter GREEN because ALL_RED clearance locks the pending rotation!
    st67 = ctrl.advance_to(67.0, recommendation=_rec("PHASE_N", 20.0))
    assert st67.signal_state == SignalLight.GREEN
    assert st67.current_phase_id == "PHASE_S"
    assert st67.continuous_green_sec == pytest.approx(0.0)


def test_conflict_matrix_validation_and_two_phase_support() -> None:
    cfg = load_config()
    # 2-phase support
    ctrl_2p = SignalController.from_config("I2P", cfg.signal_control, plan_override=PhasePlanType.TWO_PHASE)
    st = ctrl_2p.advance_to(2.0, recommendation=_rec("PHASE_NS", 15.0))
    assert st.approach_lights == {
        "N": SignalLight.GREEN,
        "S": SignalLight.GREEN,
        "E": SignalLight.RED,
        "W": SignalLight.RED,
    }

    # Missing conflict entry rejected
    bad_phases = [
        PhaseDefinition("P1", ("N",), ()),
        PhaseDefinition("P2", ("S",), ()),
    ]
    with pytest.raises(ControllerError, match="conflict matrix"):
        validate_conflict_matrix(bad_phases)

    # Invalid 2_phase pairing rejected
    bad_2p = [
        PhaseDefinition("P1", ("N", "E"), ("P2",)),
        PhaseDefinition("P2", ("S", "W"), ("P1",)),
    ]
    with pytest.raises(ControllerError, match="2_phase"):
        validate_conflict_matrix(bad_2p, phase_plan=PhasePlanType.TWO_PHASE)


def test_blocked_phases_and_all_phases_blocked_fallback() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)
    ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 20.0))

    # Blocked recommendation is ignored/overridden cleanly
    st4 = ctrl.advance_to(4.0, recommendation=_rec("PHASE_E", 15.0), blocked_phases={"PHASE_E"})
    assert st4.current_phase_id == "PHASE_N"
    assert st4.pending_phase_id is None
    assert st4.executed_decision is not None and st4.executed_decision.controller_override is True

    # Blocking the currently GREEN phase triggers safe YELLOW -> ALL_RED clearance (never instant green switch)
    st5 = ctrl.advance_to(5.0, blocked_phases={"PHASE_N", "PHASE_E"})
    assert st5.signal_state == SignalLight.YELLOW
    assert st5.pending_phase_id == "PHASE_S"

    # Now block ALL phases during clearance -> enters ALL_RED and stays ALL_RED
    st10 = ctrl.advance_to(10.0, blocked_phases={"PHASE_N", "PHASE_S", "PHASE_E", "PHASE_W"})
    assert st10.signal_state == SignalLight.ALL_RED
    assert all(c == SignalLight.RED for c in st10.approach_lights.values())

    # Unblock PHASE_W and recommend it -> enters GREEN immediately after existing ALL_RED
    st11 = ctrl.advance_to(11.0, recommendation=_rec("PHASE_W", 12.0), blocked_phases={"PHASE_N", "PHASE_S", "PHASE_E"})
    assert st11.signal_state == SignalLight.GREEN
    assert st11.current_phase_id == "PHASE_W"


def test_max_green_with_all_other_phases_blocked_holds_all_red() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)
    ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 60.0), blocked_phases={"PHASE_S", "PHASE_E", "PHASE_W"})
    st62 = ctrl.advance_to(62.0)
    assert st62.signal_state == SignalLight.YELLOW
    st67 = ctrl.advance_to(67.0)
    # Must remain safely in ALL_RED rather than restarting continuous green on PHASE_N
    assert st67.signal_state == SignalLight.ALL_RED
    assert st67.continuous_green_sec == 0.0


def test_large_timestep_advancement_preserves_all_transitions_and_exact_timestamps() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)
    ctrl.submit_recommendation(_rec("PHASE_N", 12.0))
    # Jump straight from t=0.0 to t=20.0:
    # t=2.0 ALL_RED -> GREEN(PHASE_N, 12s)
    # t=14.0 GREEN -> YELLOW(PHASE_N, 3s)
    # t=17.0 YELLOW -> ALL_RED(2s)
    # t=19.0 ALL_RED -> GREEN(PHASE_S, 10s fallback since no new rec)
    st20 = ctrl.advance_to(20.0)
    assert st20.signal_state == SignalLight.GREEN
    assert st20.current_phase_id == "PHASE_S"
    assert st20.elapsed_state_sec == pytest.approx(1.0)

    ev_timestamps = [(ev.timestamp_sec, ev.previous_state, ev.next_state, ev.next_phase_id) for ev in ctrl.transition_history]
    assert ev_timestamps == [
        (2.0, SignalLight.ALL_RED, SignalLight.GREEN, "PHASE_N"),
        (14.0, SignalLight.GREEN, SignalLight.YELLOW, "PHASE_N"),
        (17.0, SignalLight.YELLOW, SignalLight.ALL_RED, None),
        (19.0, SignalLight.ALL_RED, SignalLight.GREEN, "PHASE_S"),
    ]


def test_invalid_inputs_non_monotonic_timestamps_reset_and_reproducibility() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I1", cfg.signal_control)

    with pytest.raises(ControllerInputError):
        ctrl.advance_to(float("nan"))
    with pytest.raises(ControllerInputError):
        ctrl.step(-1.0)
    with pytest.raises(ControllerInputError):
        ctrl.submit_recommendation(_rec("UNKNOWN_PHASE", 15.0))
    with pytest.raises(ControllerInputError):
        ctrl.submit_recommendation(_rec("PHASE_N", 0.0))
    with pytest.raises(ControllerInputError):
        ctrl.submit_recommendation(_rec("PHASE_N", float("inf")))
    with pytest.raises(ControllerInputError):
        ctrl.set_blocked_phases({"NONEXISTENT"})

    ctrl.advance_to(10.0, recommendation=_rec("PHASE_N", 15.0))
    with pytest.raises(ControllerInputError, match="Non-monotonic"):
        ctrl.advance_to(9.0)

    # Deterministic reproducibility across reset()
    hist_a = [(e.timestamp_sec, e.next_state, e.next_phase_id) for e in ctrl.transition_history]
    st_reset = ctrl.reset(start_timestamp_sec=0.0)
    assert st_reset.signal_state == SignalLight.ALL_RED
    assert st_reset.current_timestamp_sec == 0.0
    assert ctrl.transition_history == []

    ctrl.advance_to(10.0, recommendation=_rec("PHASE_N", 15.0))
    hist_b = [(e.timestamp_sec, e.next_state, e.next_phase_id) for e in ctrl.transition_history]
    assert hist_a == hist_b


def test_fixed_time_and_round_robin_preserve_durations_and_cadence() -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    from traffic_streamliner.core.models import (
        CongestionLevel,
        IntersectionSnapshot,
        LaneRole,
        LaneState,
        MetricPrecision,
        SourceType,
        VehicleType,
    )

    def _dummy_snap(t_val: float, active_phase: str | None) -> IntersectionSnapshot:
        lanes = {
            app: LaneState(
                lane_id=app,
                approach=app,
                timestamp_sec=t_val,
                source_type=SourceType.SIMULATION,
                metric_precision=MetricPrecision.MEASURED,
                current_occupancy_count=2,
                queued_count=2,
                cumulative_count=2,
                discharged_count=0,
                vehicle_counts_by_type={VehicleType.CAR: 2},
                pcu_load=2.0,
                queued_pcu=2.0,
                density_score=0.17,
                congestion_level=CongestionLevel.LOW,
                queued_wait_time_sec=5.0,
                aging_score=0.0,
                starvation_triggered=False,
                throughput_vpm=0.0,
                oldest_queued_arrival_sec=0.0,
                lane_role=LaneRole.INCOMING,
                scheduling_eligible=True,
                observation_available=True,
            )
            for app in ("N", "S", "E", "W")
        }
        return IntersectionSnapshot(
            intersection_id="I1",
            timestamp_sec=t_val,
            source_type=SourceType.SIMULATION,
            metric_precision=MetricPrecision.MEASURED,
            algorithm=SchedulingAlgorithm.FIXED_TIME,
            phase_plan=PhasePlanType.FOUR_APPROACH,
            active_phase_id=active_phase,
            signal_state=SignalLight.GREEN,
            remaining_sec=0.0,
            assigned_green_sec=30.0,
            lane_states=lanes,
            approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
            total_discharged=0,
            throughput_vpm=0.0,
            avg_queued_wait_sec=0.0,
            max_queued_wait_sec=0.0,
        )

    # Fixed-Time: two completed 30.0s greens even if polled mid-green at t=12s or via cadence
    ft = create_scheduler(SchedulingAlgorithm.FIXED_TIME, cfg)
    ctrl_ft = SignalController.from_config("I_FT", cfg.signal_control)
    ctrl_ft.advance_with_scheduler(
        75.0,
        lambda st: ft.select_phase(
            _dummy_snap(st.current_timestamp_sec, st.current_phase_id),
            phases,
            st.current_phase_id,
            st.current_timestamp_sec,
        ),
    )
    ft_actuals = [ev.actual_green_sec for ev in ctrl_ft.transition_history if ev.actual_green_sec is not None]
    assert ft_actuals == pytest.approx([30.0, 30.0])

    # Mid-green differing Fixed-Time submission at t=12s does NOT preempt 30s green
    ft2 = create_scheduler(SchedulingAlgorithm.FIXED_TIME, cfg)
    ctrl_ft2 = SignalController.from_config("I_FT2", cfg.signal_control)
    ctrl_ft2.advance_to(2.0, recommendation=ft2.select_phase(_dummy_snap(2.0, None), phases, None, 2.0))
    st12 = ctrl_ft2.advance_to(12.0, recommendation=ft2.select_phase(_dummy_snap(12.0, "PHASE_N"), phases, "PHASE_N", 12.0))
    assert st12.signal_state == SignalLight.GREEN
    assert st12.current_phase_id == "PHASE_N"
    assert st12.committed_green_sec == pytest.approx(30.0)
    assert st12.remaining_state_sec == pytest.approx(20.0)

    # Round Robin: two completed 20.0s quanta
    rr = create_scheduler(SchedulingAlgorithm.ROUND_ROBIN, cfg)
    ctrl_rr = SignalController.from_config("I_RR", cfg.signal_control)
    ctrl_rr.advance_with_scheduler(
        55.0,
        lambda st: rr.select_phase(
            _dummy_snap(st.current_timestamp_sec, st.current_phase_id),
            phases,
            st.current_phase_id,
            st.current_timestamp_sec,
        ),
    )
    rr_actuals = [ev.actual_green_sec for ev in ctrl_rr.transition_history if ev.actual_green_sec is not None]
    assert rr_actuals == pytest.approx([20.0, 20.0])


def test_blockage_timestamp_submission_timestamp_and_pending_duration_preservation() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I_BLK", cfg.signal_control)
    ctrl.advance_to(2.0, recommendation=_rec("PHASE_N", 20.0))

    # Ambiguous future-dated submit_recommendation MUST be rejected
    with pytest.raises(ControllerInputError, match="does not match current controller timestamp"):
        ctrl.submit_recommendation(_rec("PHASE_S", 20.0), timestamp_sec=10.0)

    # Active-phase blockage via advance_to(10.0, blocked_phases={"PHASE_N"}) MUST occur at t=10.0, NOT t=2.0
    st10 = ctrl.advance_to(
        10.0,
        recommendation=_rec("PHASE_S", 25.0),
        blocked_phases={"PHASE_N"},
    )
    assert st10.signal_state == SignalLight.YELLOW
    assert ctrl.transition_history[-1].timestamp_sec == pytest.approx(10.0)
    assert ctrl.transition_history[-1].actual_green_sec == pytest.approx(8.0)
    assert st10.pending_phase_id == "PHASE_S"
    # Preserves valid pending green duration (25.0s) rather than replacing with min_green_sec (10.0s)
    assert st10.pending_green_sec == pytest.approx(25.0)
    st15 = ctrl.advance_to(15.0)
    assert st15.signal_state == SignalLight.GREEN
    assert st15.current_phase_id == "PHASE_S"
    assert st15.committed_green_sec == pytest.approx(25.0)


def test_stale_state_prevention_fallback_tiers_override_flags_and_incremental_history() -> None:
    cfg = load_config()
    ctrl = SignalController.from_config("I_HIST", cfg.signal_control)
    observed_states_at_decisions = []

    def _rec_with_metrics(t_val: float, current_phase: str | None) -> SchedulingDecision:
        observed_states_at_decisions.append((t_val, current_phase))
        return SchedulingDecision(
            selected_phase_id="PHASE_N" if current_phase != "PHASE_N" else "PHASE_E",
            green_duration_sec=15.0,
            algorithm=SchedulingAlgorithm.FIXED_TIME,
            priority_score=1.0,
            input_metrics={
                "PHASE_N": {"observation_status": "available", "has_demand": True, "observation_available": True},
                "PHASE_S": {"observation_status": "confirmed_empty", "has_demand": False, "observation_available": True},
                "PHASE_E": {"observation_status": "unavailable", "has_demand": False, "observation_available": False},
                "PHASE_W": {"observation_status": "available", "has_demand": True, "observation_available": True},
            },
        )

    # Jump to t=20s with advance_with_scheduler: must step boundary t=2.0, t=17.0 using up-to-date phase
    ctrl.advance_with_scheduler(20.0, lambda st: _rec_with_metrics(st.current_timestamp_sec, st.current_phase_id))
    assert observed_states_at_decisions[0] == (0.0, None)
    assert observed_states_at_decisions[1] == (17.0, "PHASE_N")

    # Fallback selection when PHASE_N expires with NO pending phase must prioritize demand (PHASE_W) / unavailable (PHASE_E)
    # ahead of confirmed_empty (PHASE_S), and record controller_override=True
    ctrl2 = SignalController(
        "I_FB",
        cfg.signal_control.build_phases(),
        cfg.signal_control.timings,
        max_transition_history=2,
    )
    ctrl2.advance_to(2.0, recommendation=_rec_with_metrics(2.0, None))
    # Clear pending by only recommending PHASE_N once (so assigned green expires at t=17.0 with no pending)
    st17 = ctrl2.advance_to(17.0)
    assert st17.signal_state == SignalLight.YELLOW
    assert st17.pending_phase_id == "PHASE_W"  # tier 0 (confirmed_demand) chosen over PHASE_S (confirmed_empty)!
    assert st17.executed_decision is not None and st17.executed_decision.controller_override is True

    # Bounded history retention + incremental cursor retrieval with truncation detection
    ctrl2.advance_to(25.0)
    assert ctrl2.total_transition_count >= 4
    assert len(ctrl2.transition_history) == 2
    ev_tail, cursor = ctrl2.get_transitions_since(last_sequence_id=ctrl2.total_transition_count - 1)
    assert len(ev_tail) == 1
    assert cursor == ctrl2.total_transition_count

    batch_truncated = ctrl2.get_transition_batch_since(0)
    assert batch_truncated.truncated is True
    assert batch_truncated.dropped_count >= 2
    with pytest.raises(ControllerInputError, match="truncated"):
        ctrl2.get_transitions_since(0, raise_on_truncation=True)

    # Distinct audit durations: recommended vs initial committed vs revised target vs actual executed
    ctrl3 = SignalController.from_config("I_AUDIT", cfg.signal_control)
    ctrl3.advance_to(2.0, recommendation=_rec("PHASE_N", 20.0))
    st_init = ctrl3.get_state()
    assert st_init.initial_committed_green_sec == pytest.approx(20.0)
    # Same-phase extension raises revised target to 35.0s without altering initial_committed (20.0s)
    ctrl3.advance_to(17.0, recommendation=_rec("PHASE_N", 20.0))
    st_ext = ctrl3.get_state()
    assert st_ext.initial_committed_green_sec == pytest.approx(20.0)
    assert st_ext.revised_green_target_sec == pytest.approx(35.0)
    # Transition to YELLOW at t=37.0s records all 4 values distinctly
    ctrl3.advance_to(37.0)
    yel_ev = ctrl3.transition_history[-1]
    assert yel_ev.recommended_green_sec == pytest.approx(20.0)
    assert yel_ev.initial_committed_green_sec == pytest.approx(20.0)
    assert yel_ev.revised_green_target_sec == pytest.approx(35.0)
    assert yel_ev.actual_green_sec == pytest.approx(35.0)
