"""Command-line demonstration of Phase 6 SignalController FSM interacting with all 5 schedulers.

Uses deterministic synthetic IntersectionSnapshots (no live video or simulation physics)
to demonstrate:
1. Scheduling decision cadence & commitment policies across all 5 schedulers:
   - Fixed-Time (`ON_PHASE_BOUNDARY` + `NON_PREEMPTIVE`): completes two full 30.0s green intervals.
   - Round Robin (`ON_PHASE_BOUNDARY` + `NON_PREEMPTIVE`): completes two full 20.0s green quanta.
   - FCFS, Priority, Hybrid (`ADAPTIVE_INTERVAL` + `EARLY_SWITCH_AFTER_MIN_GREEN`): adaptive switching
     and dynamic durations while respecting `min_green_sec = 10.0s`, `yellow_sec = 3.0s`, `all_red_sec = 2.0s`.
2. Timestamped recommendation submissions alongside recommended, committed, and actual executed green durations.
3. Repeated same-phase recommendations by Hybrid bounded strictly by `max_green_sec = 60.0s`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.control import SchedulingCadence, SignalController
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
    wait_sec: float,
    oldest_arrival: float | None,
    aging: float = 0.0,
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
        vehicle_counts_by_type={VehicleType.CAR: occ},
        pcu_load=pcu,
        queued_pcu=q_pcu,
        density_score=density,
        congestion_level=CongestionLevel.HIGH if density >= 0.7 else CongestionLevel.LOW,
        queued_wait_time_sec=wait_sec,
        aging_score=aging,
        starvation_triggered=False,
        throughput_vpm=0.0,
        oldest_queued_arrival_sec=oldest_arrival,
        lane_role=LaneRole.INCOMING,
        scheduling_eligible=True,
        observation_available=True,
    )


def _snapshot(lanes: Dict[str, LaneState], t: float, active_phase: str | None) -> IntersectionSnapshot:
    return IntersectionSnapshot(
        intersection_id="DEMO_I1",
        timestamp_sec=t,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=PhasePlanType.FOUR_APPROACH,
        active_phase_id=active_phase,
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


def _format_lights(lights: Dict[str, SignalLight]) -> str:
    return " ".join(f"{app}:{lights[app].value:7s}" for app in ("N", "S", "E", "W"))


def main() -> int:
    cfg = load_config()
    phases = cfg.signal_control.build_phases()

    print("Traffic Streamliner – Phase 6 Deterministic SignalController FSM Demonstration")
    print("NOTE: Deterministic synthetic snapshots only (simulation/research prototype).")

    def _varying_lanes(t_val: float) -> Dict[str, LaneState]:
        if t_val < 15.0:
            return {
                "N": _lane("N", "N", occ=6, queued=6, pcu=8.0, q_pcu=8.0, density=0.67, wait_sec=10.0, oldest_arrival=0.0),
                "S": _lane("S", "S", occ=2, queued=2, pcu=3.0, q_pcu=3.0, density=0.25, wait_sec=5.0, oldest_arrival=0.0),
                "E": _lane("E", "E", occ=4, queued=4, pcu=5.0, q_pcu=5.0, density=0.42, wait_sec=8.0, oldest_arrival=0.0),
                "W": _lane("W", "W", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.08, wait_sec=12.0, oldest_arrival=0.0),
            }
        if t_val < 30.0:
            return {
                "N": _lane("N", "N", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.08, wait_sec=2.0, oldest_arrival=18.0),
                "S": _lane("S", "S", occ=7, queued=7, pcu=9.5, q_pcu=9.5, density=0.79, wait_sec=22.0, oldest_arrival=2.0),
                "E": _lane("E", "E", occ=5, queued=5, pcu=6.0, q_pcu=6.0, density=0.50, wait_sec=20.0, oldest_arrival=1.0),
                "W": _lane("W", "W", occ=2, queued=2, pcu=3.0, q_pcu=3.0, density=0.25, wait_sec=28.0, oldest_arrival=0.5, aging=0.25),
            }
        return {
            "N": _lane("N", "N", occ=2, queued=2, pcu=2.0, q_pcu=2.0, density=0.17, wait_sec=12.0, oldest_arrival=18.0),
            "S": _lane("S", "S", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.08, wait_sec=5.0, oldest_arrival=32.0),
            "E": _lane("E", "E", occ=8, queued=8, pcu=10.5, q_pcu=10.5, density=0.88, wait_sec=35.0, oldest_arrival=1.0, aging=0.30),
            "W": _lane("W", "W", occ=4, queued=4, pcu=6.0, q_pcu=6.0, density=0.50, wait_sec=65.0, oldest_arrival=0.5, aging=0.70),
        }

    # Part 1: Closed-loop runs with up-to-date timestamps showing timestamped recommendations and actual greens
    print("\n=== Part 1: Closed-Loop Scheduler + SignalController Runs (Preserved Baseline Durations) ===")
    horizons = {
        SchedulingAlgorithm.FIXED_TIME: (75.0, SchedulingCadence.ON_PHASE_BOUNDARY, 5.0),
        SchedulingAlgorithm.ROUND_ROBIN: (55.0, SchedulingCadence.ON_PHASE_BOUNDARY, 5.0),
        SchedulingAlgorithm.FCFS: (50.0, SchedulingCadence.ADAPTIVE_INTERVAL, 10.0),
        SchedulingAlgorithm.PRIORITY: (50.0, SchedulingCadence.ADAPTIVE_INTERVAL, 10.0),
        SchedulingAlgorithm.HYBRID: (50.0, SchedulingCadence.ADAPTIVE_INTERVAL, 10.0),
    }

    for algo in SchedulingAlgorithm:
        end_t, cadence, interval = horizons[algo]
        sched = create_scheduler(algo, cfg)
        ctrl = SignalController.from_config("DEMO_I1", cfg.signal_control, start_timestamp_sec=0.0)
        rec_log = ctrl.advance_with_scheduler(
            end_t,
            lambda st, s=sched: s.select_phase(
                _snapshot(_varying_lanes(st.current_timestamp_sec), st.current_timestamp_sec, st.current_phase_id),
                phases,
                st.current_phase_id,
                st.current_timestamp_sec,
            ),
            cadence=cadence,
            cadence_interval_sec=interval,
        )

        print(f"\n[{algo.value}] Horizon t={end_t:.1f}s | Final -> {_format_lights(ctrl.get_state().approach_lights)}")
        print("  Submitted Recommendations:")
        for r in rec_log:
            print(
                f"    t={r.timestamp_sec:5.1f}s | state={r.controller_state_at_decision.value:7s}"
                f"({r.current_phase_at_decision or 'NONE':7s}) -> rec={r.decision.selected_phase_id}"
                f"({r.decision.green_duration_sec:4.1f}s)"
            )
        print("  Signal Transitions:")
        for ev in ctrl.transition_history:
            dur_note = ""
            if ev.committed_green_sec is not None and ev.actual_green_sec is None:
                dur_note = f" | committed={ev.committed_green_sec:.1f}s"
            elif ev.actual_green_sec is not None:
                dur_note = f" | committed={ev.committed_green_sec:.1f}s actual={ev.actual_green_sec:.1f}s"
            print(
                f"    #{ev.sequence_id:02d} t={ev.timestamp_sec:5.1f}s | {ev.previous_state.value:7s}"
                f"({ev.previous_phase_id or 'NONE':7s}) -> {ev.next_state.value:7s}({ev.next_phase_id or 'NONE':7s})"
                f"{dur_note} | override={ev.controller_override} | {ev.transition_reason}"
            )

    # Part 2: Repeated same-phase recommendations capped at max_green_sec = 60.0s
    print("\n=== Part 2: Repeated Same-Phase Recommendations Capped at max_green_sec = 60.0s ===")
    hybrid = create_scheduler(SchedulingAlgorithm.HYBRID, cfg)
    ctrl2 = SignalController.from_config("DEMO_MAX_GREEN", cfg.signal_control, start_timestamp_sec=0.0)
    heavy_n_snap = lambda t_val, cur: _snapshot(
        {
            "N": _lane("N", "N", occ=12, queued=12, pcu=18.0, q_pcu=18.0, density=1.50, wait_sec=10.0, oldest_arrival=0.0),
            "S": _lane("S", "S", occ=1, queued=1, pcu=1.0, q_pcu=1.0, density=0.08, wait_sec=5.0, oldest_arrival=0.0),
        },
        t=t_val,
        active_phase=cur or "PHASE_N",
    )

    for t in (0.0, 2.0, 20.0, 40.0, 55.0, 62.0, 65.0, 67.0):
        # Advance clock first so scheduler sees controller state AT timestamp t
        ctrl2.advance_to(t)
        cur_p = ctrl2.get_state().current_phase_id
        rec = hybrid.select_phase(heavy_n_snap(t, cur_p), phases, cur_p, t)
        ctrl2.submit_recommendation(rec, timestamp_sec=t)
        st = ctrl2.settle_boundaries()
        print(
            f"  t={t:5.1f}s | rec={rec.selected_phase_id}({rec.green_duration_sec:.1f}s) | "
            f"state={st.signal_state.value:7s} phase={st.current_phase_id or 'NONE':7s} "
            f"cont_green={st.continuous_green_sec:4.1f}s | {_format_lights(st.approach_lights)}"
        )

    print("\nTransition Log (Part 2):")
    for ev in ctrl2.transition_history:
        dur_note = f" | actual={ev.actual_green_sec:.1f}s" if ev.actual_green_sec is not None else ""
        print(
            f"  #{ev.sequence_id:02d} t={ev.timestamp_sec:5.1f}s | {ev.previous_state.value:7s}"
            f"({ev.previous_phase_id or 'NONE':7s}) -> {ev.next_state.value:7s}({ev.next_phase_id or 'NONE':7s})"
            f"{dur_note} | override={ev.controller_override} | {ev.transition_reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
