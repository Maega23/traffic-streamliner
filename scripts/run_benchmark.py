"""Command-line runner for Phase 12 reproducible statistical benchmarking & ablation studies."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import ConfigError, load_config
from traffic_streamliner.evaluation.plots import generate_benchmark_plots
from traffic_streamliner.evaluation.runner import (
    BenchmarkRunner,
    load_benchmark_config,
    validate_benchmark_config,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner Phase 12 Multi-Seed Statistical Benchmark CLI"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "benchmark_config.yaml",
        help="Path to benchmark configuration YAML",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "benchmarks" / "phase13_extended",
        help="Output directory for raw CSV/JSON, statistical summaries, and PNG charts (preserves original data/benchmarks/phase12)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional override simulation duration (seconds)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override seed list (e.g., --seeds 42 101 2026)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip Matplotlib PNG plot generation",
    )
    return parser.parse_args(argv)


def _fmt_stat(st: dict, dec: int = 2) -> str:
    if not st or st.get("mean") is None:
        return "N/A"
    m = f"{st['mean']:.{dec}f}"
    if st.get("std") is not None:
        return f"{m}+-{st['std']:.{dec}f}"
    return m


def _fmt_pct(paired: Optional[dict]) -> str:
    if not paired or paired.get("pct_improvement_vs_baseline") is None:
        return "  N/A "
    v = float(paired["pct_improvement_vs_baseline"])
    return f"{v:+6.1f}%"


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    app_cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
    try:
        bench_cfg = load_benchmark_config(args.config)
        if args.duration is not None:
            bench_cfg = replace(bench_cfg, duration_sec=float(args.duration))
        if args.seeds is not None:
            bench_cfg = replace(bench_cfg, seeds=tuple(int(s) for s in args.seeds))
        validate_benchmark_config(bench_cfg)
    except ConfigError as exc:
        print(f"ERROR: Invalid benchmark configuration: {exc}", file=sys.stderr)
        return 1

    runner = BenchmarkRunner(app_cfg, bench_cfg)
    bundle = runner.run_all(output_dir=args.output_dir)

    plots = []
    if not args.no_plots:
        plots = generate_benchmark_plots(bundle, args.output_dir / "plots")

    print(
        f"=== Phase 12 Benchmark Completed ===\n"
        f"Total Runs: {bundle['total_runs']} | Seeds: {bundle['benchmark_config']['seeds']} | "
        f"Duration: {bundle['benchmark_config']['duration_sec']}s | "
        f"All Conservation Verified: {bundle['all_conservation_verified']}"
    )

    for mode in ("single_intersection", "multi_intersection"):
        entries = [e for e in bundle["aggregated_summary"] if e["mode"] == mode and e["group"] == "core"]
        if not entries:
            continue
        print(f"\n--- {mode} (Core 5 Schedulers: Mean +- SD across {len(bench_cfg.seeds)} seeds) ---")
        print(
            f"{'Scenario':22s} | {'Variant':12s} | {'ObsWait(s)':>13s} | {'%vsFix':>7s} | "
            f"{'TP(vpm)':>12s} | {'NormFair':>11s} | {'Starv':>8s} | {'Wait>=90':>9s} | {'SpillMvS':>11s}"
        )
        print("-" * 124)
        for e in entries:
            m = e["metrics"]
            p = e["paired_vs_fixed_time"]
            print(
                f"{e['scenario']:22s} | {e['label']:12s} | "
                f"{_fmt_stat(m['observed_all_avg_wait_sec']):>13s} | "
                f"{_fmt_pct(p.get('observed_all_avg_wait_sec')):>7s} | "
                f"{_fmt_stat(m['throughput_vpm']):>12s} | "
                f"{_fmt_stat(m['jains_fairness_normalized'], 3):>11s} | "
                f"{_fmt_stat(m['starvation_event_count'], 1):>8s} | "
                f"{_fmt_stat(m.get('vehicles_exceeding_max_wait', {}), 1):>9s} | "
                f"{_fmt_stat(m['stop_bar_spillback_movement_seconds'], 1):>11s}"
            )

    print(f"\nOutputs written to: {args.output_dir} (plots generated: {len(plots)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
