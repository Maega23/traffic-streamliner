"""Command-line demonstration of Phase 8 deterministic single-intersection simulation.

Integrates arrival generation, FIFO lane & overflow queues, DensityAnalyzer, StarvationMonitor,
all 5 scheduling algorithms, and SignalController FSM without duplicating scheduling or signal logic.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm
from traffic_streamliner.simulation import (
    ArrivalScenario,
    SimulationRunResult,
    SingleIntersectionSimulator,
    generate_arrival_trace,
    load_arrival_trace_json,
)


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {val!r}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner – Phase 8 Deterministic Single-Intersection Simulation Demo"
    )
    parser.add_argument(
        "--scheduler",
        default="all",
        choices=["all", "fixed_time", "fcfs", "round_robin", "priority", "hybrid"],
        help="Scheduling algorithm to simulate, or 'all' for preliminary identical-trace run.",
    )
    parser.add_argument("--duration", type=float, default=180.0, help="Simulation duration in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for arrival trace generation.")
    parser.add_argument(
        "--scenario",
        default="congested_north",
        choices=["balanced", "congested_north", "low_density_starvation", "oversaturated", "empty"],
        help="Traffic demand scenario.",
    )
    parser.add_argument("--tick", type=float, default=0.5, help="Discrete simulation step size (sec).")
    parser.add_argument(
        "--phase-plan",
        default="4_approach",
        choices=["4_approach", "2_phase"],
        help="Intersection signal phase plan.",
    )
    parser.add_argument(
        "--starvation-enabled",
        type=_parse_bool,
        default=True,
        help="Enable starvation prevention (true/false). Affects Hybrid only.",
    )
    parser.add_argument("--arrival-trace", type=Path, default=None, help="Optional JSON ArrivalTrace file.")
    parser.add_argument(
        "--save-results",
        type=Path,
        default=None,
        help="Optional output path (.json or .csv) for measured simulation metrics.",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=float,
        default=30.0,
        help="Interval in seconds for printing periodic snapshots in single-scheduler mode.",
    )
    return parser.parse_args(argv)


def _run_one(
    algo: SchedulingAlgorithm,
    *,
    trace,
    args: argparse.Namespace,
    print_trace_details: bool,
) -> SimulationRunResult:
    cfg = load_config()
    plan = PhasePlanType(args.phase_plan)
    sim = SingleIntersectionSimulator(
        cfg,
        intersection_id=trace.intersection_id,
        algorithm=algo,
        phase_plan=plan,
        starvation_enabled=args.starvation_enabled,
        duration_sec=args.duration,
        tick_dt_sec=args.tick,
        seed=args.seed,
        arrival_trace=trace,
    )

    periodic_lines: List[str] = []
    next_sample_t = args.snapshot_interval

    def _on_step(snap) -> None:
        nonlocal next_sample_t
        if not print_trace_details:
            return
        if snap.timestamp_sec + 1e-9 >= next_sample_t or abs(snap.timestamp_sec - args.duration) <= 1e-9:
            q_str = " ".join(f"{a}:{snap.lane_states[a].queued_count}" for a in ("N", "S", "E", "W"))
            periodic_lines.append(
                f"  t={snap.timestamp_sec:6.1f}s | {snap.signal_state.value:7s}({snap.active_phase_id or 'NONE':7s}) | "
                f"queues=[{q_str}] | discharged={snap.total_discharged:3d} | tp={snap.throughput_vpm:5.1f} vpm"
            )
            while next_sample_t <= snap.timestamp_sec + 1e-9:
                next_sample_t += args.snapshot_interval

    result = sim.run(on_step=_on_step)

    if print_trace_details:
        print(f"\n=== Single-Intersection Simulation: scheduler={algo.value} ===")
        print("Periodic Snapshots:")
        for line in periodic_lines:
            print(line)
        print(f"\nScheduling Recommendations ({len(result.recommendations)}):")
        for r in result.recommendations[:12]:
            print(
                f"  t={r.timestamp_sec:6.1f}s | state={r.controller_state_at_decision.value:7s}"
                f"({r.current_phase_at_decision or 'NONE':7s}) -> {r.decision.selected_phase_id}({r.decision.green_duration_sec:.1f}s)"
            )
        if len(result.recommendations) > 12:
            print(f"  ... ({len(result.recommendations) - 12} more recommendations omitted)")

        print(f"\nSignal Transitions (first 12 of {len(result.transitions)}):")
        for ev in result.transitions[:12]:
            act = f" | actual={ev.actual_green_sec:.1f}s" if ev.actual_green_sec is not None else ""
            print(
                f"  #{ev.sequence_id:02d} t={ev.timestamp_sec:6.1f}s | {ev.previous_state.value:7s}"
                f"({ev.previous_phase_id or 'NONE':7s}) -> {ev.next_state.value:7s}({ev.next_phase_id or 'NONE':7s})"
                f"{act} | override={ev.controller_override}"
            )
        print(f"\nStarvation Events ({len(result.starvation_events)}):")
        if result.starvation_events:
            for sev in result.starvation_events[:10]:
                print(
                    f"  #{sev.sequence_id:02d} t={sev.timestamp_sec:6.1f}s | {sev.event_type.value:20s} "
                    f"lane={sev.lane_id} wait={sev.oldest_queued_wait_sec or 0.0:.1f}s"
                )
        else:
            print("  (none)")

        m = result.metrics
        print(
            f"\nConservation Check: verified={m.conservation_verified} "
            f"(arrivals={m.total_arrivals} == departed={m.total_departures} + in_queue={m.remaining_in_queue} + overflow={m.remaining_in_overflow})"
        )
        print(
            f"Completed Vehicles ({m.total_departures}): avg_wait={m.completed_avg_queued_wait_sec:.2f}s, "
            f"max_wait={m.completed_max_queued_wait_sec:.2f}s, med={m.completed_median_queued_wait_sec or 0.0:.2f}s, "
            f"p95={m.completed_p95_queued_wait_sec or 0.0:.2f}s, avg_sys={m.completed_avg_system_time_sec:.2f}s"
        )
        print(
            f"Unfinished Vehicles ({m.unfinished_count}): avg_wait={m.unfinished_avg_queued_wait_sec:.2f}s, "
            f"max_wait={m.unfinished_max_queued_wait_sec:.2f}s"
        )
        print(
            f"Overall: tp={m.throughput_vpm:.2f} vpm, avg_q={m.avg_queue_length:.2f}, max_q={m.max_queue_length}, "
            f"peak_dens={m.peak_density:.2f}, jains_fairness={m.jains_fairness_index}"
        )

    return result


def _save_outputs(path: Path, results: List[SimulationRunResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.metrics.to_flat_dict() for r in results]
    if path.suffix.lower() == ".csv":
        fieldnames = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                flat = {
                    k: (json.dumps(v) if isinstance(v, dict) else v)
                    for k, v in row.items()
                }
                writer.writerow(flat)
    else:
        payload = {
            "prototype_notice": "Preliminary deterministic single-intersection simulation outputs (Phase 8); not final Phase 12 statistical benchmarks.",
            "runs": rows,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config()

    if args.arrival_trace is not None:
        trace = load_arrival_trace_json(args.arrival_trace)
    else:
        trace = generate_arrival_trace(
            cfg,
            intersection_id="I1",
            duration_sec=args.duration,
            seed=args.seed,
            scenario=ArrivalScenario(args.scenario),
        )

    print("Traffic Streamliner – Phase 8 Single-Intersection Traffic Simulation")
    print(
        f"Config: scenario={trace.scenario.value}, duration={trace.duration_sec:.1f}s, tick={args.tick:.2f}s, "
        f"seed={trace.seed}, plan={args.phase_plan}, starvation_enabled={args.starvation_enabled}, "
        f"sat_flow={cfg.simulation.saturation_flow_pcu_per_sec} PCU/s, trace_arrivals={len(trace.arrivals)}"
    )

    if args.scheduler == "all":
        algos = list(SchedulingAlgorithm)
        results = [_run_one(a, trace=trace, args=args, print_trace_details=False) for a in algos]
        print(
            "\n=== Preliminary Identical-Trace Functional Comparison "
            "(Single Seed/Run — NOT Final Statistical Benchmark) ==="
        )
        header = (
            f"{'Scheduler':<12} | {'Arr':>4} | {'Dep':>4} | {'Rem':>4} | "
            f"{'CompAvgW':>8} | {'CompMaxW':>8} | {'UnfAvgW':>7} | {'ObsAllW':>7} | "
            f"{'TP(vpm)':>7} | {'TWAvgQ':>6} | {'PeakD':>5} | {'FairTP':>6} | {'FairDm':>6} | {'Cons'}"
        )
        print(header)
        print("-" * len(header))
        for res in results:
            m = res.metrics
            fair_str = f"{m.jains_fairness_index:.3f}" if m.jains_fairness_index is not None else "  None"
            dm_str = (
                f"{m.demand_normalized_jains_fairness:.3f}"
                if m.demand_normalized_jains_fairness is not None
                else "  None"
            )
            print(
                f"{m.algorithm:<12} | {m.total_arrivals:4d} | {m.total_departures:4d} | {m.remaining_total:4d} | "
                f"{m.completed_avg_queued_wait_sec:7.2f}s | {m.completed_max_queued_wait_sec:7.2f}s | "
                f"{m.unfinished_avg_queued_wait_sec:6.2f}s | {m.all_vehicles_avg_queued_wait_sec:6.2f}s | "
                f"{m.throughput_vpm:7.2f} | {m.time_weighted_avg_queue_length:6.2f} | {m.peak_density:5.2f} | "
                f"{fair_str:>6} | {dm_str:>6} | {m.conservation_verified}"
            )
    else:
        algo = SchedulingAlgorithm(args.scheduler)
        results = [_run_one(algo, trace=trace, args=args, print_trace_details=True)]

    if args.save_results is not None:
        _save_outputs(args.save_results, results)
        print(f"\nSaved metrics output to: {args.save_results}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
