"""Command-line demonstration of Phase 7 StarvationMonitor and safe SignalController integration.

Uses deterministic synthetic snapshots only (not real traffic or performance claims) to show:
1. Low-density approach W reaching the 90.0s starvation threshold while N/S remain congested.
2. Identical snapshot comparison of HybridAdaptiveScheduler with starvation enabled vs disabled
   (and independent Priority baseline remaining demand-only).
3. Blocked starved phase exclusion and mandatory YELLOW (3.0s) / ALL_RED (2.0s) / min_green (10.0s)
   enforcement via SignalController before verified starvation resolution.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import StarvationConfig, load_config
from traffic_streamliner.control import SignalController, StarvationMonitor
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
    occ: int,
    queued: int,
    pcu: float,
    q_pcu: float,
    density: float,
    oldest_arrival: float | None,
) -> LaneState:
    return LaneState(
        lane_id=lane_id,
        approach=approach,
        timestamp_sec=0.0,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        current_occupancy_count=occ,
        queued_count=queued,
        cumulative_count=occ,
        discharged_count=0,
        vehicle_counts_by_type={VehicleType.CAR: occ} if occ > 0 else {},
        pcu_load=pcu,
        queued_pcu=q_pcu,
        density_score=density,
        congestion_level=CongestionLevel.HIGH if density >= 0.7 else CongestionLevel.LOW,
        queued_wait_time_sec=0.0,
        aging_score=0.0,
        starvation_triggered=False,
        throughput_vpm=0.0,
        oldest_queued_arrival_sec=oldest_arrival,
        lane_role=LaneRole.INCOMING,
        scheduling_eligible=True,
        observation_available=True,
    )


def _snap(t: float, *, w_queued: int = 2, w_arrival: float | None = 0.0, blocked: tuple[str, ...] = ()) -> IntersectionSnapshot:
    lanes = {
        "N": _lane("N", "N", occ=10, queued=8, pcu=14.0, q_pcu=12.0, density=1.17, oldest_arrival=max(0.0, t - 15.0)),
        "S": _lane("S", "S", occ=5, queued=4, pcu=6.5, q_pcu=5.5, density=0.54, oldest_arrival=max(0.0, t - 22.0)),
        "E": _lane("E", "E", occ=3, queued=3, pcu=4.0, q_pcu=4.0, density=0.33, oldest_arrival=max(0.0, t - 18.0)),
        "W": _lane("W", "W", occ=w_queued, queued=w_queued, pcu=float(w_queued), q_pcu=float(w_queued), density=w_queued / 12.0, oldest_arrival=w_arrival),
    }
    return IntersectionSnapshot(
        intersection_id="DEMO_STARV_I1",
        timestamp_sec=t,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=PhasePlanType.FOUR_APPROACH,
        active_phase_id="PHASE_N",
        signal_state=SignalLight.GREEN,
        remaining_sec=5.0,
        assigned_green_sec=20.0,
        lane_states=lanes,
        approach_lights={"N": SignalLight.GREEN, "S": SignalLight.RED, "E": SignalLight.RED, "W": SignalLight.RED},
        total_discharged=0,
        throughput_vpm=0.0,
        avg_queued_wait_sec=0.0,
        max_queued_wait_sec=0.0,
        blocked_phases=blocked,
    )


def main() -> int:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    print("Traffic Streamliner – Phase 7 Deterministic StarvationMonitor Demonstration")
    print("NOTE: Synthetic snapshots only; max_wait_sec=90.0s is a safe priority trigger, not a hard guarantee.")

    # Part 1: Low-density approach W progressing past 90.0s max_wait_sec while N/S are dense
    print("\n=== Part 1: Low-Density Lane W Crossing Starvation Threshold (W density=0.17 vs N density=1.17) ===")
    mon = StarvationMonitor.from_config("DEMO_STARV_I1", cfg.starvation, phases=phases)
    for t in (60.0, 89.0, 90.0, 95.0):
        res = mon.evaluate_snapshot(_snap(t))
        w_st = res.lane_statuses["W"]
        n_st = res.lane_statuses["N"]
        events_str = ", ".join(f"{e.event_type.value}({e.lane_id})" for e in res.new_events) or "none"
        print(
            f"  t={t:5.1f}s | W: wait={w_st.oldest_queued_wait_sec:5.1f}s aging={w_st.aging_score:.3f} "
            f"starved={str(w_st.starvation_triggered):5s} status={w_st.resolution_status.value:18s} | "
            f"N: wait={n_st.oldest_queued_wait_sec:4.1f}s | events=[{events_str}]"
        )

    # Part 2: Enabled vs Disabled Starvation Comparison on Identical Snapshot (t=95.0s)
    print("\n=== Part 2: Identical Snapshot Comparison @ t=95.0s (Enabled vs Disabled vs Priority Baseline) ===")
    raw_95 = _snap(95.0)
    res_on = StarvationMonitor.from_config("DEMO_STARV_I1", cfg.starvation, phases=phases).evaluate_snapshot(raw_95)

    disabled_starv_cfg = StarvationConfig(enabled=False, max_wait_sec=90.0, aging_exponent=1.5, trigger_mode="safe_priority_trigger")
    cfg_disabled = replace(cfg, starvation=disabled_starv_cfg)
    res_off = StarvationMonitor.from_config("DEMO_STARV_I1", disabled_starv_cfg, phases=phases).evaluate_snapshot(raw_95)

    hyb_on = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    hyb_off = create_scheduler(SchedulingAlgorithm.HYBRID, cfg_disabled)
    prio_base = create_scheduler(SchedulingAlgorithm.PRIORITY, cfg)

    dec_on = hyb_on.select_phase(res_on.enriched_snapshot, phases, "PHASE_N", 95.0)
    dec_off = hyb_off.select_phase(res_off.enriched_snapshot, phases, "PHASE_N", 95.0)
    dec_prio = prio_base.select_phase(res_on.enriched_snapshot, phases, "PHASE_N", 95.0)

    print(f"  [Hybrid | starvation=ENABLED ] -> {dec_on.selected_phase_id} (override={dec_on.starvation_override}, green={dec_on.green_duration_sec:.1f}s)")
    print(f"    reason: {dec_on.reason}")
    print(f"  [Hybrid | starvation=DISABLED] -> {dec_off.selected_phase_id} (override={dec_off.starvation_override}, green={dec_off.green_duration_sec:.1f}s)")
    print(f"    reason: {dec_off.reason}")
    print(f"  [Priority Baseline          ] -> {dec_prio.selected_phase_id} (override={dec_prio.starvation_override}, green={dec_prio.green_duration_sec:.1f}s)")
    print(f"    reason: {dec_prio.reason}")

    # Part 3: Blocked starved phase & SignalController min_green/YELLOW/ALL_RED safety + verified resolution
    print("\n=== Part 3: Blocked Starved Phase, Mandatory Clearance Intervals & Verified Resolution ===")
    mon3 = StarvationMonitor.from_config("DEMO_STARV_I1", cfg.starvation, phases=phases)
    ctrl = SignalController.from_config("DEMO_STARV_I1", cfg.signal_control, start_timestamp_sec=90.0)

    # Start PHASE_N at t=92.0s after startup all-red (90.0 -> 92.0)
    ctrl.advance_to(92.0, recommendation=hyb_off.select_phase(_snap(92.0), phases, None, 92.0))
    # At t=95.0s, PHASE_W is starved AND blocked -> monitor records blocked=True, Hybrid must NOT pick PHASE_W
    res_blk = mon3.evaluate_snapshot(_snap(95.0, blocked=("PHASE_W",)))
    rec_blk = hyb_on.select_phase(res_blk.enriched_snapshot, phases, "PHASE_N", 95.0)
    ctrl.advance_to(95.0, recommendation=rec_blk, blocked_phases={"PHASE_W"})
    print(
        f"  t= 95.0s | PHASE_W blocked=True (monitor starved={res_blk.lane_statuses['W'].starvation_triggered}) "
        f"| Hybrid rec={rec_blk.selected_phase_id} | ctrl state={ctrl.get_state().signal_state.value}({ctrl.get_state().current_phase_id})"
    )

    # At t=96.0s (N elapsed=4.0s < min_green=10.0s), unblock PHASE_W -> Hybrid triggers PHASE_W,
    # yet SignalController enforces remaining min_green until t=102.0s, then YELLOW (3s), then ALL_RED (2s), then GREEN(PHASE_W) @ t=107.0s
    res_unblk = mon3.evaluate_snapshot(_snap(96.0))
    rec_starv = hyb_on.select_phase(res_unblk.enriched_snapshot, phases, "PHASE_N", 96.0)
    ctrl.advance_to(96.0, recommendation=rec_starv, blocked_phases=set())
    for t_step in (96.0, 102.0, 105.0, 107.0):
        st = ctrl.advance_to(t_step)
        print(
            f"  t={t_step:5.1f}s | Hybrid rec={rec_starv.selected_phase_id}(starved={rec_starv.starvation_override}) | "
            f"ctrl={st.signal_state.value:7s}({st.current_phase_id or 'NONE':7s}, pending={st.pending_phase_id or 'NONE'})"
        )

    # At t=112.0s while W is GREEN, 1 vehicle still queued (wait=112.0s) -> starvation stays ACTIVE_UNRESOLVED!
    res_partial = mon3.evaluate_snapshot(_snap(112.0, w_queued=1, w_arrival=0.0))
    print(
        f"  t=112.0s | During GREEN(PHASE_W), 1 vehicle still queued (wait=112.0s) -> "
        f"status={res_partial.lane_statuses['W'].resolution_status.value} "
        f"(trigger_ts={res_partial.lane_statuses['W'].trigger_timestamp_sec})"
    )

    # At t=120.0s W queue verified cleared (queued=0) -> starvation RESOLVED!
    res_clr = mon3.evaluate_snapshot(_snap(120.0, w_queued=0, w_arrival=None))
    print(
        f"  t=120.0s | Verified queue cleared (queued=0) -> "
        f"status={res_clr.lane_statuses['W'].resolution_status.value}, events={[e.event_type.value for e in res_clr.new_events]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
