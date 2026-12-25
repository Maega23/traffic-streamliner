"""Headless Matplotlib performance comparison and ablation chart generator for Phase 12."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_VARIANT_COLORS: Dict[str, str] = {
    "fixed_time": "#64748b",
    "fcfs": "#38bdf8",
    "round_robin": "#a78bfa",
    "priority": "#facc15",
    "hybrid": "#22c55e",
    "hybrid_independent": "#94a3b8",
    "ablation_hybrid_independent": "#94a3b8",
    "hybrid_spillback_only": "#38bdf8",
    "ablation_hybrid_spillback_only": "#38bdf8",
    "hybrid_greenwave_only": "#f97316",
    "ablation_hybrid_greenwave_only": "#f97316",
    "hybrid_coord_starv_off": "#facc15",
    "ablation_hybrid_coord_starv_off": "#facc15",
    "hybrid_full_coord": "#22c55e",
    "ablation_hybrid_full_coord": "#22c55e",
    "hybrid_starvation_off": "#f97316",
    "hybrid_starvation_on": "#22c55e",
}


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#111827")
    ax.figure.set_facecolor("#0b1120")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f1f5f9")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.5)


def _plot_grouped_bar(
    *,
    entries: Sequence[Dict[str, Any]],
    scenarios: Sequence[str],
    variants: Sequence[str],
    metric_key: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> Path:
    lookup = {(e["scenario"], e["variant_id"]): e["metrics"].get(metric_key, {}) for e in entries}
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    _style_axis(ax)

    x = np.arange(len(scenarios), dtype=float)
    width = 0.78 / max(1, len(variants))
    for i, vid in enumerate(variants):
        means = []
        stds = []
        for sc in scenarios:
            st = lookup.get((sc, vid), {})
            m = st.get("mean")
            s = st.get("std")
            means.append(float(m) if m is not None else np.nan)
            stds.append(float(s) if s is not None else 0.0)
        offset = (i - (len(variants) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            np.nan_to_num(means, nan=0.0),
            width=width * 0.92,
            yerr=stds,
            capsize=3,
            error_kw={"ecolor": "#e2e8f0", "elinewidth": 1.0},
            label=vid,
            color=_VARIANT_COLORS.get(vid, "#38bdf8"),
        )
        # Blank bars where value was unavailable
        for b, m_raw in zip(bars, means):
            if np.isnan(m_raw):
                b.set_alpha(0.0)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(facecolor="#172033", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5, ncol=3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_benchmark_plots(bundle: Dict[str, Any], plots_dir: Path) -> List[Path]:
    """Generate PNG comparison and ablation charts from actual executed benchmark data."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    agg: List[Dict[str, Any]] = bundle["aggregated_summary"]
    cfg = bundle["benchmark_config"]
    core_algos: List[str] = list(cfg["core_algorithms"])
    seeds_n = len(cfg["seeds"])

    single_entries = [e for e in agg if e["mode"] == "single_intersection"]
    multi_entries = [e for e in agg if e["mode"] == "multi_intersection"]
    single_scenarios: List[str] = list(cfg["single_scenarios"])
    multi_scenarios: List[str] = list(cfg["multi_scenarios"])

    generated: List[Path] = []
    if single_entries and single_scenarios:
        generated.append(
            _plot_grouped_bar(
                entries=single_entries,
                scenarios=single_scenarios,
                variants=core_algos,
                metric_key="observed_all_avg_wait_sec",
                ylabel="Observed-All Avg Queued Wait (s, Mean ± SD)",
                title=f"Single-Intersection Observed Waiting Time (Mean ± SD, n={seeds_n} seeds)",
                out_path=plots_dir / "single_observed_wait.png",
            )
        )
        generated.append(
            _plot_grouped_bar(
                entries=single_entries,
                scenarios=single_scenarios,
                variants=core_algos,
                metric_key="throughput_vpm",
                ylabel="Throughput (vehicles/min, Mean ± SD)",
                title=f"Single-Intersection Throughput (Mean ± SD, n={seeds_n} seeds)",
                out_path=plots_dir / "single_throughput.png",
            )
        )

    if multi_entries and multi_scenarios:
        generated.append(
            _plot_grouped_bar(
                entries=multi_entries,
                scenarios=multi_scenarios,
                variants=core_algos,
                metric_key="observed_all_avg_wait_sec",
                ylabel="Observed-All Avg Network Wait (s, Mean ± SD)",
                title=f"2×2 Network Observed Waiting Time (Mean ± SD, n={seeds_n} seeds)",
                out_path=plots_dir / "multi_observed_wait.png",
            )
        )
        generated.append(
            _plot_grouped_bar(
                entries=multi_entries,
                scenarios=multi_scenarios,
                variants=core_algos,
                metric_key="throughput_vpm",
                ylabel="Network Exit Throughput (vehicles/min, Mean ± SD)",
                title=f"2×2 Network Exit Throughput (Mean ± SD, n={seeds_n} seeds)",
                out_path=plots_dir / "multi_throughput.png",
            )
        )
        generated.append(
            _plot_grouped_bar(
                entries=multi_entries,
                scenarios=multi_scenarios,
                variants=[
                    "ablation_hybrid_independent",
                    "ablation_hybrid_spillback_only",
                    "ablation_hybrid_greenwave_only",
                    "ablation_hybrid_coord_starv_off",
                    "ablation_hybrid_full_coord",
                ],
                metric_key="stop_bar_spillback_movement_seconds",
                ylabel="Stop-Bar Spillback (movement-seconds, Mean ± SD)",
                title=f"2×2 Hybrid Coordination Ablation — Stop-Bar Spillback (n={seeds_n} seeds)",
                out_path=plots_dir / "multi_ablation_spillback.png",
            )
        )
        generated.append(
            _plot_grouped_bar(
                entries=multi_entries,
                scenarios=multi_scenarios,
                variants=[
                    "ablation_hybrid_independent",
                    "ablation_hybrid_spillback_only",
                    "ablation_hybrid_greenwave_only",
                    "ablation_hybrid_coord_starv_off",
                    "ablation_hybrid_full_coord",
                ],
                metric_key="observed_all_avg_wait_sec",
                ylabel="Observed-All Avg Network Wait (s, Mean ± SD)",
                title=f"2×2 Hybrid Coordination Ablation — Waiting Time (n={seeds_n} seeds)",
                out_path=plots_dir / "multi_ablation_wait.png",
            )
        )

    return generated
