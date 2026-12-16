"""Phase 9 CLI demonstration: synchronized 2x2 multi-intersection simulation & coordination.

Runs deterministic multi-intersection simulations comparing:
1. All five scheduling strategies (`fixed_time`, `fcfs`, `round_robin`, `priority`, `hybrid`) on
   an identical external arrival & route trace (with physical link capacity strictly enforced).
2. Hybrid Adaptive coordination ablation (Independent Hybrid vs Spillback-Only vs Green-Wave-Only
   vs Full Coordinated Hybrid) without fabricating performance gains.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm
from traffic_streamliner.simulation.network_arrivals import (
    NetworkArrivalTrace,
    NetworkScenario,
    export_network_trace_json,
    generate_network_arrival_trace,
    load_network_trace_json,
)
from traffic_streamliner.simulation.network_sim import MultiIntersectionSimulator, NetworkRunResult
from traffic_streamliner.simulation.network_topology import load_network_topology


def _fmt_opt(val: Optional[float], suffix: str = "s") -> str:
    return f"{val:.2f}{suffix}" if val is not None else "N/A"


def _print_row(label: str, res: NetworkRunResult) -> None:
    m = res.metrics
    in_system_links = m.remaining_in_transit_on_links
    link_end = m.remaining_waiting_at_link_ends
    print(
        f"{label:24s} | {m.total_external_arrivals:4d} | {m.total_intersection_departures:6d} | "
        f"{m.total_internal_transfers:7d} | {m.final_network_exits:7d} | {in_system_links:5d} | "
        f"{link_end:6d} | {m.network_exit_throughput_vpm:6.2f} | "
        f"{_fmt_opt(m.completed_avg_network_wait_sec):>8s} | {m.observed_all_avg_network_wait_sec:6.2f}s | "
        f"{_fmt_opt(m.completed_avg_travel_time_sec):>9s} | {m.peak_link_occupancy_ratio:6.2f} | "
        f"{m.stop_bar_spillback_movement_seconds:6.1f}s | {m.total_link_end_wait_vehicle_seconds:7.1f}s | "
        f"{m.downstream_block_override_count:3d} | {m.green_wave_recommendation_count:3d}/{m.realized_green_wave_admissions:<3d}/{m.ordinary_green_link_admissions:<3d} | "
        f"{str(m.conservation_verified):>4s}"
    )


def _table_header() -> str:
    return (
        f"{'Configuration':24s} | {'ExtA':>4s} | {'IntDep':>6s} | {'IntXfer':>7s} | {'NetExit':>7s} | "
        f"{'Trnst':>5s} | {'LnkEnd':>6s} | {'ExitTP':>6s} | {'CompAvgW':>8s} | {'ObsAllW':>7s} | "
        f"{'CompAvgTT':>9s} | {'PkLnkR':>6s} | {'SbMvS':>7s} | {'LnkEndVS':>8s} | {'Blk':>3s} | {'GW(R/A/O)':>11s} | {'Cons':>4s}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner Phase 9: 2x2 Multi-Intersection Coordination Demo"
    )
    parser.add_argument(
        "--scheduler",
        choices=["all", "fixed_time", "fcfs", "round_robin", "priority", "hybrid"],
        default="all",
        help="Scheduler to execute (default: all five on identical trace)",
    )
    parser.add_argument(
        "--scenario",
        choices=[s.value for s in NetworkScenario if s != NetworkScenario.MANUAL],
        default=NetworkScenario.SPILLBACK.value,
        help="Multi-intersection scenario preset (default: spillback)",
    )
    parser.add_argument("--duration", type=float, default=180.0, help="Horizon seconds (default: 180.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--tick", type=float, default=0.5, help="Simulation tick step seconds (default: 0.5)")
    parser.add_argument(
        "--adaptive-interval",
        type=float,
        default=1.0,
        help="Adaptive scheduling checkpoint interval seconds (default: 1.0)",
    )
    parser.add_argument(
        "--phase-plan",
        choices=["4_approach", "2_phase"],
        default="4_approach",
        help="Signal phase plan (default: 4_approach)",
    )
    parser.add_argument("--network-config", type=Path, default=None, help="Path to topology JSON")
    parser.add_argument("--through-prob", type=float, default=0.70, help="Straight-through continuation probability")
    parser.add_argument(
        "--starvation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable starvation prevention (default: true)",
    )
    parser.add_argument(
        "--coordination",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable NetworkCoordinator for Hybrid (default: true)",
    )
    parser.add_argument(
        "--spillback-aware",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override coordinator spillback-aware flag",
    )
    parser.add_argument(
        "--green-wave",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override coordinator green-wave lookahead flag",
    )
    parser.add_argument(
        "--ablation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include Hybrid coordination ablation table (default: true)",
    )
    parser.add_argument("--arrival-trace", type=Path, default=None, help="Load trace JSON")
    parser.add_argument("--export-trace", type=Path, default=None, help="Export generated trace JSON")
    parser.add_argument("--save-results", type=Path, default=None, help="Save JSON comparison summary")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
    topology = load_network_topology(args.network_config)
    plan = PhasePlanType(args.phase_plan)
    scenario = NetworkScenario(args.scenario)

    if args.arrival_trace is not None:
        trace: NetworkArrivalTrace = load_network_trace_json(args.arrival_trace, topology=topology)
    else:
        trace = generate_network_arrival_trace(
            cfg,
            topology,
            duration_sec=args.duration,
            scenario=scenario,
            seed=args.seed,
            through_probability=args.through_prob,
        )
    if args.export_trace is not None:
        export_network_trace_json(trace, args.export_trace)

    print("=== Traffic Streamliner – Phase 9 Multi-Intersection Network Demo (Simulation / Research Prototype) ===")
    print(
        f"Network: {topology.network_name} ({len(topology.intersections)} intersections, {len(topology.links)} links) | "
        f"Scenario={trace.scenario.value} | Seed={trace.seed} | Duration={args.duration:.1f}s | "
        f"Tick={args.tick:.2f}s | AdaptiveInterval={args.adaptive_interval:.2f}s | Plan={plan.value}"
    )
    print(f"External Trace Vehicles: {len(trace.arrivals)} (identical across all runs below)")
    print()

    runs: Dict[str, NetworkRunResult] = {}

    if args.scheduler == "all":
        algos = [
            ("fixed_time (uncoord)", SchedulingAlgorithm.FIXED_TIME, False, False, False),
            ("fcfs (uncoord)", SchedulingAlgorithm.FCFS, False, False, False),
            ("round_robin (uncoord)", SchedulingAlgorithm.ROUND_ROBIN, False, False, False),
            ("priority (uncoord)", SchedulingAlgorithm.PRIORITY, False, False, False),
            ("hybrid (uncoord)", SchedulingAlgorithm.HYBRID, False, False, False),
            ("hybrid (coordinated)", SchedulingAlgorithm.HYBRID, True, True, True),
        ]
    else:
        algo = SchedulingAlgorithm(args.scheduler)
        sp_flag = args.coordination if args.spillback_aware is None else args.spillback_aware
        gw_flag = args.coordination if args.green_wave is None else args.green_wave
        algos = [(f"{algo.value}", algo, args.coordination, sp_flag, gw_flag)]

    print("=== Identical-Trace Multi-Intersection Scheduling Comparison (Single Seed — NOT Final Benchmark) ===")
    hdr = _table_header()
    print(hdr)
    print("-" * len(hdr))
    for label, algo, coord_on, sp_on, gw_on in algos:
        sim = MultiIntersectionSimulator(
            cfg,
            topology=topology,
            algorithm=algo,
            phase_plan=plan,
            starvation_enabled=args.starvation,
            coordination_enabled=coord_on,
            spillback_aware=sp_on,
            green_wave_enabled=gw_on,
            duration_sec=args.duration,
            tick_dt_sec=args.tick,
            adaptive_decision_interval_sec=args.adaptive_interval,
            seed=trace.seed,
            scenario=trace.scenario,
            arrival_trace=trace,
        )
        res = sim.run()
        runs[label] = res
        _print_row(label, res)

    if args.ablation and args.scheduler == "all":
        print()
        print("=== Hybrid Adaptive Coordination Feature Ablation (Identical Trace) ===")
        print(hdr)
        print("-" * len(hdr))
        ablation_configs: List[Tuple[str, bool, bool, bool]] = [
            ("hybrid_independent", False, False, False),
            ("hybrid_spillback_only", True, True, False),
            ("hybrid_greenwave_only", True, False, True),
            ("hybrid_full_coord", True, True, True),
        ]
        for label, coord_on, sp_on, gw_on in ablation_configs:
            sim = MultiIntersectionSimulator(
                cfg,
                topology=topology,
                algorithm=SchedulingAlgorithm.HYBRID,
                phase_plan=plan,
                starvation_enabled=args.starvation,
                coordination_enabled=coord_on,
                spillback_aware=sp_on,
                green_wave_enabled=gw_on,
                duration_sec=args.duration,
                tick_dt_sec=args.tick,
                adaptive_decision_interval_sec=args.adaptive_interval,
                seed=trace.seed,
                scenario=trace.scenario,
                arrival_trace=trace,
            )
            res = sim.run()
            runs[f"ablation:{label}"] = res
            _print_row(label, res)

    # Detailed per-intersection & link breakdown of last run (coordinated hybrid when available)
    focus_key = "hybrid (coordinated)" if "hybrid (coordinated)" in runs else list(runs.keys())[-1]
    focus = runs[focus_key]
    print()
    print(f"=== Per-Intersection & Link Telemetry ({focus_key}) ===")
    for iid in sorted(focus.metrics.intersections):
        im = focus.metrics.intersections[iid]
        print(
            f"  {iid}: ExtArr={im.external_arrivals:3d} IntArr={im.internal_arrivals:3d} "
            f"Dep={im.intersection_departures:3d} (XferOut={im.internal_transfers_out:3d}, "
            f"ExitOut={im.boundary_exits:3d}) Rem={im.remaining_waiting_count:3d} "
            f"TWAvgQ={im.time_weighted_avg_queue_length:5.2f} PeakD={im.peak_density:4.2f} "
            f"BlkOvr={im.downstream_block_override_count:2d} Starv={im.starvation_event_count:2d}"
        )
    print("  Connecting Links Peak Occupancy Ratios:")
    for lid, pk_ratio in sorted(focus.metrics.link_peak_occupancy_ratios.items()):
        ls = focus.link_states[lid]
        print(
            f"    {lid} ({ls.from_id}:{ls.from_approach} -> {ls.to_id}:{ls.to_approach}): "
            f"peak_ratio={pk_ratio:.2f}, final_occ={ls.occupied_pcu:.1f}/{ls.capacity_pcu:.1f} PCU, "
            f"downstream_wait_pcu={ls.waiting_at_downstream_pcu:.1f}"
        )

    if args.save_results is not None:
        args.save_results.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: {
                "algorithm": res.metrics.algorithm.value,
                "coordination_enabled": res.metrics.coordination_enabled,
                "spillback_aware": res.metrics.spillback_aware,
                "green_wave_enabled": res.metrics.green_wave_enabled,
                "total_external_arrivals": res.metrics.total_external_arrivals,
                "total_intersection_departures": res.metrics.total_intersection_departures,
                "total_internal_transfers": res.metrics.total_internal_transfers,
                "final_network_exits": res.metrics.final_network_exits,
                "remaining_in_transit_on_links": res.metrics.remaining_in_transit_on_links,
                "remaining_waiting_at_link_ends": res.metrics.remaining_waiting_at_link_ends,
                "network_exit_throughput_vpm": round(res.metrics.network_exit_throughput_vpm, 4),
                "completed_avg_network_wait_sec": (
                    round(res.metrics.completed_avg_network_wait_sec, 4)
                    if res.metrics.completed_avg_network_wait_sec is not None
                    else None
                ),
                "observed_all_avg_network_wait_sec": round(res.metrics.observed_all_avg_network_wait_sec, 4),
                "completed_avg_travel_time_sec": (
                    round(res.metrics.completed_avg_travel_time_sec, 4)
                    if res.metrics.completed_avg_travel_time_sec is not None
                    else None
                ),
                "peak_link_occupancy_ratio": round(res.metrics.peak_link_occupancy_ratio, 4),
                "spillback_block_seconds": round(res.metrics.spillback_block_seconds, 4),
                "downstream_block_override_count": res.metrics.downstream_block_override_count,
                "conservation_verified": res.metrics.conservation_verified,
            }
            for key, res in runs.items()
        }
        args.save_results.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved summary JSON to: {args.save_results}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
