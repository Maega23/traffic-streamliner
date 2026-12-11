"""Command-line demonstration comparing all five Phase 5 scheduling strategies.

Uses clearly labeled deterministic synthetic IntersectionSnapshot scenarios to
illustrate candidate scoring, eligibility filtering, and green-duration formulas.
Does NOT represent real-world traffic observations or benchmark performance claims.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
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


def _synth_lane(
    lane_id: str,
    approach: str,
    *,
    occ: int,
    queued: int,
    pcu: float,
    q_pcu: float,
    density: float,
    wait_sec: float = 0.0,
    aging: float = 0.0,
    starved: bool = False,
    oldest_arrival: float | None = None,
    downstream_occ: float = 0.0,
    green_wave: float = 0.0,
    role: LaneRole = LaneRole.INCOMING,
    eligible: bool = True,
    available: bool = True,
) -> LaneState:
    return LaneState(
        lane_id=lane_id,
        approach=approach,
        timestamp_sec=120.0,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        current_occupancy_count=occ,
        queued_count=queued,
        cumulative_count=occ + 4,
        discharged_count=4,
        vehicle_counts_by_type={VehicleType.CAR: occ},
        pcu_load=pcu,
        queued_pcu=q_pcu,
        density_score=density,
        congestion_level=(
            CongestionLevel.HIGH
            if density >= 0.70
            else (CongestionLevel.MODERATE if density >= 0.35 else CongestionLevel.LOW)
        ),
        queued_wait_time_sec=wait_sec,
        aging_score=aging,
        starvation_triggered=starved,
        throughput_vpm=12.0,
        oldest_queued_arrival_sec=oldest_arrival,
        downstream_occupancy=downstream_occ,
        green_wave_bonus=green_wave,
        lane_role=role,
        scheduling_eligible=eligible,
        observation_available=available,
    )


def _make_snapshot(
    lanes: Dict[str, LaneState],
    *,
    active_phase_id: str = "PHASE_N",
    plan: PhasePlanType = PhasePlanType.FOUR_APPROACH,
) -> IntersectionSnapshot:
    return IntersectionSnapshot(
        intersection_id="SYNTH_DEMO_1",
        timestamp_sec=120.0,
        source_type=SourceType.SIMULATION,
        metric_precision=MetricPrecision.MEASURED,
        algorithm=SchedulingAlgorithm.HYBRID,
        phase_plan=plan,
        active_phase_id=active_phase_id,
        signal_state=SignalLight.GREEN,
        remaining_sec=0.0,
        assigned_green_sec=15.0,
        lane_states=lanes,
        approach_lights={a: SignalLight.RED for a in ("N", "S", "E", "W")},
        total_discharged=16,
        throughput_vpm=8.0,
        avg_queued_wait_sec=22.0,
        max_queued_wait_sec=72.0,
    )


def _run_scenario(title: str, snapshot: IntersectionSnapshot, plan: PhasePlanType) -> None:
    cfg = load_config()
    phases = cfg.signal_control.build_phases(plan)
    print(f"\n=== {title} (SYNTHETIC SNAPSHOT, plan={plan.value}) ===")
    print("Input Lanes:")
    for lid, st in sorted(snapshot.lane_states.items()):
        print(
            f"  {lid:8s} ({st.approach}/{st.lane_role.value}, eligible={st.scheduling_eligible}, "
            f"avail={st.observation_available}): occ={st.current_occupancy_count}, q={st.queued_count}, "
            f"pcu={st.pcu_load:.1f}, q_pcu={st.queued_pcu:.1f}, dens={st.density_score:.2f}, "
            f"wait={st.queued_wait_time_sec:.1f}s, aging={st.aging_score:.2f}, "
            f"ds_occ={st.downstream_occupancy:.2f}, gw={st.green_wave_bonus:.2f}, "
            f"oldest_arr={st.oldest_queued_arrival_sec}"
        )

    print("\nScheduler Recommendations:")
    algos: List[SchedulingAlgorithm] = [
        SchedulingAlgorithm.FIXED_TIME,
        SchedulingAlgorithm.FCFS,
        SchedulingAlgorithm.ROUND_ROBIN,
        SchedulingAlgorithm.PRIORITY,
        SchedulingAlgorithm.HYBRID,
    ]
    for algo in algos:
        sched = create_scheduler(algo, cfg)
        dec = sched.select_phase(snapshot, phases, snapshot.active_phase_id, snapshot.timestamp_sec)
        scores_str = ", ".join(f"{k}={v:.3f}" for k, v in dec.candidate_scores.items())
        print(
            f"  [{dec.scheduler_name:11s}] -> {dec.selected_phase_id:8s} | "
            f"green={dec.green_duration_sec:5.1f}s | scores=({scores_str})"
        )
        print(f"      reason: {dec.reason}")


def main() -> int:
    print("Traffic Streamliner – Phase 5 Deterministic Synthetic Scheduling Demonstration")
    print("NOTE: Synthetic input snapshots only (not real traffic or benchmark performance claims).")

    # Scenario 1: High demand on N (with downstream spillback) vs aging minor lane W vs early arrival S
    snap1 = _make_snapshot(
        {
            "N": _synth_lane(
                "N", "N", occ=10, queued=8, pcu=14.0, q_pcu=12.0, density=1.17,
                wait_sec=18.0, aging=0.09, oldest_arrival=102.0, downstream_occ=0.92,
            ),
            "S": _synth_lane(
                "S", "S", occ=3, queued=3, pcu=4.0, q_pcu=4.0, density=0.33,
                wait_sec=45.0, aging=0.35, oldest_arrival=75.0,
            ),
            "E": _synth_lane(
                "E", "E", occ=5, queued=4, pcu=7.5, q_pcu=6.0, density=0.63,
                wait_sec=28.0, aging=0.17, oldest_arrival=92.0, green_wave=0.80,
            ),
            "W": _synth_lane(
                "W", "W", occ=2, queued=2, pcu=2.5, q_pcu=2.5, density=0.21,
                wait_sec=82.0, aging=0.87, oldest_arrival=38.0,
            ),
        },
        active_phase_id="PHASE_N",
        plan=PhasePlanType.FOUR_APPROACH,
    )
    _run_scenario("Scenario 1: Conflicting Priorities (Oversaturated + Spillback vs Aging vs Early Arrival)", snap1, PhasePlanType.FOUR_APPROACH)

    # Scenario 2: Role exclusion (OUTGOING + MONITORING_ONLY) & 2_phase opposing plan
    snap2 = _make_snapshot(
        {
            "N_IN": _synth_lane("N_IN", "N", occ=4, queued=4, pcu=6.0, q_pcu=6.0, density=0.50, wait_sec=20.0, aging=0.10, oldest_arrival=100.0),
            "S_OUT": _synth_lane("S_OUT", "S", occ=12, queued=0, pcu=18.0, q_pcu=0.0, density=1.50, role=LaneRole.OUTGOING, eligible=False),
            "E_IN": _synth_lane("E_IN", "E", occ=5, queued=5, pcu=7.5, q_pcu=7.5, density=0.63, wait_sec=35.0, aging=0.24, oldest_arrival=85.0, green_wave=0.60),
            "W_MON": _synth_lane("W_MON", "W", occ=0, queued=0, pcu=0.0, q_pcu=0.0, density=0.0, role=LaneRole.MONITORING_ONLY, eligible=False, available=False),
        },
        active_phase_id="PHASE_NS",
        plan=PhasePlanType.TWO_PHASE,
    )
    _run_scenario("Scenario 2: Two-Phase Plan with Outgoing & Monitoring-Only Lane Exclusion", snap2, PhasePlanType.TWO_PHASE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
