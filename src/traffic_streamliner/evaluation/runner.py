"""Reproducible Phase 12 benchmark runner (single-intersection, 2x2 network, & ablation studies)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import yaml

from traffic_streamliner.config import AppConfig, ConfigError, load_config
from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm
from traffic_streamliner.evaluation.statistics import paired_comparison, summarize_samples
from traffic_streamliner.simulation.arrivals import ArrivalScenario, generate_arrival_trace
from traffic_streamliner.simulation.intersection_sim import SingleIntersectionSimulator
from traffic_streamliner.simulation.network_arrivals import NetworkScenario, generate_network_arrival_trace
from traffic_streamliner.simulation.network_sim import MultiIntersectionSimulator
from traffic_streamliner.simulation.network_topology import NetworkTopology, load_network_topology
from traffic_streamliner.storage.database import compute_content_hash


@dataclass(frozen=True)
class BenchmarkVariant:
    """Algorithm or ablation configuration tested across shared traces."""

    variant_id: str
    label: str
    group: str  # "core" or "ablation"
    algorithm: SchedulingAlgorithm
    starvation_enabled: bool = True
    coordination_enabled: bool = False
    spillback_aware: bool = False
    green_wave_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "label": self.label,
            "group": self.group,
            "algorithm": self.algorithm.value,
            "starvation_enabled": self.starvation_enabled,
            "coordination_enabled": self.coordination_enabled,
            "spillback_aware": self.spillback_aware,
            "green_wave_enabled": self.green_wave_enabled,
        }


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated Phase 12 benchmark configuration."""

    duration_sec: float
    tick_dt_sec: float
    adaptive_decision_interval_sec: float
    phase_plan: PhasePlanType
    through_probability: float
    seeds: Tuple[int, ...]
    single_scenarios: Tuple[ArrivalScenario, ...]
    multi_scenarios: Tuple[NetworkScenario, ...]
    core_algorithms: Tuple[SchedulingAlgorithm, ...]

    def __post_init__(self) -> None:
        validate_benchmark_config(self)


def _parse_finite_float(val: Any, name: str, *, min_exclusive: Optional[float] = None, bounds: Optional[Tuple[float, float]] = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"Benchmark config '{name}' must be numeric, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ConfigError(f"Benchmark config '{name}' must be finite, got {val!r}")
    if min_exclusive is not None and f <= min_exclusive:
        raise ConfigError(f"Benchmark config '{name}' must be > {min_exclusive}, got {f}")
    if bounds is not None and not (bounds[0] <= f <= bounds[1]):
        raise ConfigError(f"Benchmark config '{name}' must be within [{bounds[0]}, {bounds[1]}], got {f}")
    return f


def validate_benchmark_config(cfg: BenchmarkConfig) -> BenchmarkConfig:
    """Enforce identical benchmark config invariants across YAML load, CLI overrides, and direct construction."""
    if not isinstance(cfg, BenchmarkConfig):
        raise ConfigError(f"Expected BenchmarkConfig instance, got {type(cfg).__name__}")

    duration = _parse_finite_float(cfg.duration_sec, "duration_sec", min_exclusive=0.0)
    tick = _parse_finite_float(cfg.tick_dt_sec, "tick_dt_sec", min_exclusive=0.0)
    adapt = _parse_finite_float(
        cfg.adaptive_decision_interval_sec, "adaptive_decision_interval_sec", min_exclusive=0.0
    )
    if tick > duration + 1e-9:
        raise ConfigError(f"tick_dt_sec ({tick}) cannot exceed duration_sec ({duration})")
    if adapt > duration + 1e-9:
        raise ConfigError(
            f"adaptive_decision_interval_sec ({adapt}) cannot exceed duration_sec ({duration})"
        )

    if not isinstance(cfg.phase_plan, PhasePlanType):
        raise ConfigError(f"Invalid phase_plan '{cfg.phase_plan}'")
    _parse_finite_float(cfg.through_probability, "through_probability", bounds=(0.0, 1.0))

    if not isinstance(cfg.seeds, (tuple, list)) or not cfg.seeds:
        raise ConfigError("Benchmark config 'seeds' must be a non-empty sequence of integers")
    seen_seeds: set[int] = set()
    for item in cfg.seeds:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ConfigError(f"Every seed must be a non-negative integer, got {item!r}")
        if item in seen_seeds:
            raise ConfigError(f"Duplicate seed {item} in benchmark config")
        seen_seeds.add(item)

    for key_name, items, enum_cls in (
        ("single_scenarios", cfg.single_scenarios, ArrivalScenario),
        ("multi_scenarios", cfg.multi_scenarios, NetworkScenario),
        ("core_algorithms", cfg.core_algorithms, SchedulingAlgorithm),
    ):
        if not isinstance(items, (tuple, list)) or not items:
            raise ConfigError(f"Benchmark config '{key_name}' must be a non-empty sequence")
        seen_items: set[Any] = set()
        for it in items:
            if not isinstance(it, enum_cls):
                raise ConfigError(f"Invalid {key_name} entry {it!r}: expected {enum_cls.__name__}")
            if it in seen_items:
                raise ConfigError(f"Duplicate {key_name} entry '{it.value}'")
            seen_items.add(it)
    return cfg


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    if not path.is_file():
        raise ConfigError(f"Benchmark config not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed benchmark YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Benchmark config must be a YAML mapping")

    duration = _parse_finite_float(raw.get("duration_sec", 180.0), "duration_sec", min_exclusive=0.0)
    tick = _parse_finite_float(raw.get("tick_dt_sec", 0.5), "tick_dt_sec", min_exclusive=0.0)
    adapt = _parse_finite_float(raw.get("adaptive_decision_interval_sec", 1.0), "adaptive_decision_interval_sec", min_exclusive=0.0)
    if tick > duration + 1e-9:
        raise ConfigError(f"tick_dt_sec ({tick}) cannot exceed duration_sec ({duration})")
    if adapt > duration + 1e-9:
        raise ConfigError(f"adaptive_decision_interval_sec ({adapt}) cannot exceed duration_sec ({duration})")

    raw_plan = raw.get("phase_plan", "4_approach")
    try:
        plan = PhasePlanType(str(raw_plan))
    except ValueError as exc:
        raise ConfigError(f"Invalid phase_plan '{raw_plan}'") from exc

    tp = _parse_finite_float(raw.get("through_probability", 0.70), "through_probability", bounds=(0.0, 1.0))

    raw_seeds = raw.get("seeds", [42, 101, 2026])
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ConfigError("Benchmark config 'seeds' must be a non-empty list of integers")
    parsed_seeds: List[int] = []
    seen_seeds: set[int] = set()
    for item in raw_seeds:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ConfigError(f"Every seed must be a non-negative integer, got {item!r}")
        if item in seen_seeds:
            raise ConfigError(f"Duplicate seed {item} in benchmark config")
        seen_seeds.add(item)
        parsed_seeds.append(item)

    raw_single = raw.get("single_scenarios", ["balanced", "congested_north", "oversaturated", "low_density_starvation"])
    raw_multi = raw.get("multi_scenarios", ["balanced", "congested_downstream", "oversaturated", "starvation", "spillback"])
    raw_algos = raw.get("core_algorithms", ["fixed_time", "fcfs", "round_robin", "priority", "hybrid"])
    for key_name, val_list in (
        ("single_scenarios", raw_single),
        ("multi_scenarios", raw_multi),
        ("core_algorithms", raw_algos),
    ):
        if not isinstance(val_list, list) or not val_list:
            raise ConfigError(f"Benchmark config '{key_name}' must be a non-empty list")

    def _parse_enum_list(items: List[Any], enum_cls: Any, field_name: str) -> Tuple[Any, ...]:
        res: List[Any] = []
        seen: set[Any] = set()
        for it in items:
            if not isinstance(it, str):
                raise ConfigError(f"Invalid {field_name} entry {it!r}: expected string")
            try:
                ev = enum_cls(it)
            except ValueError as exc:
                raise ConfigError(f"Unsupported {field_name} value '{it}'") from exc
            if ev in seen:
                raise ConfigError(f"Duplicate {field_name} entry '{it}'")
            seen.add(ev)
            res.append(ev)
        return tuple(res)

    single_scens = _parse_enum_list(raw_single, ArrivalScenario, "single_scenarios")
    multi_scens = _parse_enum_list(raw_multi, NetworkScenario, "multi_scenarios")
    algos = _parse_enum_list(raw_algos, SchedulingAlgorithm, "core_algorithms")
    return BenchmarkConfig(
        duration_sec=duration,
        tick_dt_sec=tick,
        adaptive_decision_interval_sec=adapt,
        phase_plan=plan,
        through_probability=tp,
        seeds=tuple(parsed_seeds),
        single_scenarios=single_scens,
        multi_scenarios=multi_scens,
        core_algorithms=algos,
    )


def build_single_variants(core_algos: Sequence[SchedulingAlgorithm]) -> List[BenchmarkVariant]:
    out: List[BenchmarkVariant] = []
    for algo in core_algos:
        out.append(
            BenchmarkVariant(
                variant_id=algo.value,
                label=algo.value,
                group="core",
                algorithm=algo,
                starvation_enabled=(algo == SchedulingAlgorithm.HYBRID),
            )
        )
    # Single-intersection starvation ablation on Hybrid
    out.append(
        BenchmarkVariant(
            variant_id="ablation_hybrid_starvation_off",
            label="hybrid_starvation_off",
            group="ablation",
            algorithm=SchedulingAlgorithm.HYBRID,
            starvation_enabled=False,
        )
    )
    out.append(
        BenchmarkVariant(
            variant_id="ablation_hybrid_starvation_on",
            label="hybrid_starvation_on",
            group="ablation",
            algorithm=SchedulingAlgorithm.HYBRID,
            starvation_enabled=True,
        )
    )
    return out


def build_multi_variants(core_algos: Sequence[SchedulingAlgorithm]) -> List[BenchmarkVariant]:
    out: List[BenchmarkVariant] = []
    for algo in core_algos:
        is_hyb = algo == SchedulingAlgorithm.HYBRID
        out.append(
            BenchmarkVariant(
                variant_id=algo.value,
                label=algo.value,
                group="core",
                algorithm=algo,
                starvation_enabled=is_hyb,
                coordination_enabled=is_hyb,
                spillback_aware=is_hyb,
                green_wave_enabled=is_hyb,
            )
        )
    # Requested 6 ablation axes on multi-intersection Hybrid
    out.extend(
        [
            BenchmarkVariant(
                variant_id="ablation_hybrid_independent",
                label="hybrid_independent",
                group="ablation",
                algorithm=SchedulingAlgorithm.HYBRID,
                starvation_enabled=True,
                coordination_enabled=False,
                spillback_aware=False,
                green_wave_enabled=False,
            ),
            BenchmarkVariant(
                variant_id="ablation_hybrid_spillback_only",
                label="hybrid_spillback_only",
                group="ablation",
                algorithm=SchedulingAlgorithm.HYBRID,
                starvation_enabled=True,
                coordination_enabled=True,
                spillback_aware=True,
                green_wave_enabled=False,
            ),
            BenchmarkVariant(
                variant_id="ablation_hybrid_greenwave_only",
                label="hybrid_greenwave_only",
                group="ablation",
                algorithm=SchedulingAlgorithm.HYBRID,
                starvation_enabled=True,
                coordination_enabled=True,
                spillback_aware=False,
                green_wave_enabled=True,
            ),
            BenchmarkVariant(
                variant_id="ablation_hybrid_coord_starv_off",
                label="hybrid_coord_starv_off",
                group="ablation",
                algorithm=SchedulingAlgorithm.HYBRID,
                starvation_enabled=False,
                coordination_enabled=True,
                spillback_aware=True,
                green_wave_enabled=True,
            ),
            BenchmarkVariant(
                variant_id="ablation_hybrid_full_coord",
                label="hybrid_full_coord",
                group="ablation",
                algorithm=SchedulingAlgorithm.HYBRID,
                starvation_enabled=True,
                coordination_enabled=True,
                spillback_aware=True,
                green_wave_enabled=True,
            ),
        ]
    )
    return out


METRIC_SPECS: List[Tuple[str, bool]] = [
    ("observed_all_avg_wait_sec", True),
    ("completed_avg_wait_sec", True),
    ("max_wait_sec", True),
    ("completed_p95_wait_sec", True),
    ("throughput_vpm", False),
    ("completed_exits_or_departures", False),
    ("remaining_vehicles", True),
    ("remaining_overflow", True),
    ("time_weighted_avg_queue_length", True),
    ("peak_density", True),
    ("jains_fairness_raw", False),
    ("jains_fairness_normalized", False),
    ("starvation_event_count", True),
    ("unresolved_starvation_episodes", True),
    ("vehicles_exceeding_max_wait", True),
    ("pct_vehicles_exceeding_max_wait", True),
    ("stop_bar_spillback_movement_seconds", True),
    ("blocked_demand_vehicle_seconds", True),
    ("green_wave_recommendation_count", False),
    ("realized_green_wave_admissions", False),
]


class BenchmarkRunner:
    """Executes deterministic identical-trace single & 2x2 benchmarks and exports reports."""

    def __init__(
        self,
        app_config: AppConfig,
        bench_config: BenchmarkConfig,
        *,
        topology: Optional[NetworkTopology] = None,
    ) -> None:
        self._cfg = app_config
        self._bench = validate_benchmark_config(bench_config)
        self._topology = topology or load_network_topology()

    def _run_single_cell(
        self,
        scenario: ArrivalScenario,
        seed: int,
        variants: Sequence[BenchmarkVariant],
    ) -> List[Dict[str, Any]]:
        trace = generate_arrival_trace(
            self._cfg,
            scenario=scenario,
            duration_sec=self._bench.duration_sec,
            seed=seed,
        )
        trace_hash = compute_content_hash([a.to_dict() for a in trace.arrivals])
        rows: List[Dict[str, Any]] = []
        constraint_sig = (
            self._cfg.signal_control.timings.min_green_sec,
            self._cfg.signal_control.timings.max_green_sec,
            self._cfg.signal_control.timings.yellow_sec,
            self._cfg.signal_control.timings.all_red_sec,
            self._cfg.simulation.saturation_flow_pcu_per_sec,
            self._cfg.density.default_lane_capacity_pcu,
        )

        for v in variants:
            sim = SingleIntersectionSimulator(
                self._cfg,
                intersection_id="I1",
                algorithm=v.algorithm,
                phase_plan=self._bench.phase_plan,
                starvation_enabled=v.starvation_enabled,
                duration_sec=self._bench.duration_sec,
                tick_dt_sec=self._bench.tick_dt_sec,
                adaptive_decision_interval_sec=self._bench.adaptive_decision_interval_sec,
                seed=seed,
                arrival_trace=trace,
            )
            res = sim.run()
            m = res.metrics
            if not m.conservation_verified:
                raise RuntimeError(f"Conservation check failed for single/{scenario.value}/{seed}/{v.variant_id}")

            has_comp = m.total_departures > 0
            rows.append(
                {
                    "mode": "single_intersection",
                    "scenario": scenario.value,
                    "seed": seed,
                    "duration_sec": self._bench.duration_sec,
                    "phase_plan": self._bench.phase_plan.value,
                    "arrival_trace_hash": trace_hash,
                    "physical_constraints_hash": compute_content_hash(list(constraint_sig)),
                    "variant_id": v.variant_id,
                    "label": v.label,
                    "group": v.group,
                    "algorithm": v.algorithm.value,
                    "starvation_enabled": v.starvation_enabled,
                    "coordination_enabled": False,
                    "spillback_aware": False,
                    "green_wave_enabled": False,
                    "total_arrivals": m.total_arrivals,
                    "total_departures": m.total_departures,
                    "final_network_exits": None,
                    "completed_exits_or_departures": m.total_departures,
                    "remaining_vehicles": m.remaining_total,
                    "remaining_overflow": m.remaining_in_overflow,
                    "observed_all_avg_wait_sec": round(m.all_vehicles_avg_queued_wait_sec, 6),
                    "completed_avg_wait_sec": round(m.completed_avg_queued_wait_sec, 6) if has_comp else None,
                    "max_wait_sec": round(m.all_vehicles_max_queued_wait_sec, 6),
                    "completed_p95_wait_sec": round(m.completed_p95_queued_wait_sec, 6) if (has_comp and m.completed_p95_queued_wait_sec is not None) else None,
                    "throughput_vpm": round(m.throughput_vpm, 6),
                    "time_weighted_avg_queue_length": round(m.time_weighted_avg_queue_length, 6),
                    "peak_density": round(m.peak_density, 6),
                    "jains_fairness_raw": round(m.jains_fairness_index, 6) if m.jains_fairness_index is not None else None,
                    "jains_fairness_normalized": round(m.demand_normalized_jains_fairness, 6) if m.demand_normalized_jains_fairness is not None else None,
                    "starvation_event_count": m.starvation_event_count,
                    "unresolved_starvation_episodes": m.unresolved_starvation_episodes,
                    "vehicles_exceeding_max_wait": m.vehicles_exceeding_max_wait,
                    "pct_vehicles_exceeding_max_wait": (
                        round(100.0 * m.vehicles_exceeding_max_wait / m.total_arrivals, 6)
                        if m.total_arrivals > 0
                        else None
                    ),
                    "stop_bar_spillback_movement_seconds": 0.0,
                    "blocked_demand_vehicle_seconds": 0.0,
                    "peak_link_occupancy_ratio": None,
                    "green_wave_recommendation_count": 0,
                    "realized_green_wave_admissions": 0,
                    "ordinary_green_link_admissions": 0,
                    "conservation_verified": m.conservation_verified,
                }
            )
        return rows

    def _run_multi_cell(
        self,
        scenario: NetworkScenario,
        seed: int,
        variants: Sequence[BenchmarkVariant],
    ) -> List[Dict[str, Any]]:
        trace = generate_network_arrival_trace(
            self._cfg,
            self._topology,
            scenario=scenario,
            duration_sec=self._bench.duration_sec,
            seed=seed,
            through_probability=self._bench.through_probability,
        )
        trace_hash = compute_content_hash([a.to_dict() for a in trace.arrivals])
        constraint_sig = (
            self._cfg.signal_control.timings.min_green_sec,
            self._cfg.signal_control.timings.max_green_sec,
            self._cfg.signal_control.timings.yellow_sec,
            self._cfg.signal_control.timings.all_red_sec,
            self._cfg.simulation.saturation_flow_pcu_per_sec,
            self._cfg.density.default_lane_capacity_pcu,
            tuple((lk.link_id, lk.capacity_pcu, lk.transit_time_sec) for lk in sorted(self._topology.links.values(), key=lambda x: x.link_id)),
        )
        rows: List[Dict[str, Any]] = []
        for v in variants:
            sim = MultiIntersectionSimulator(
                self._cfg,
                topology=self._topology,
                algorithm=v.algorithm,
                phase_plan=self._bench.phase_plan,
                starvation_enabled=v.starvation_enabled,
                coordination_enabled=v.coordination_enabled,
                spillback_aware=v.spillback_aware,
                green_wave_enabled=v.green_wave_enabled,
                duration_sec=self._bench.duration_sec,
                tick_dt_sec=self._bench.tick_dt_sec,
                adaptive_decision_interval_sec=self._bench.adaptive_decision_interval_sec,
                seed=seed,
                arrival_trace=trace,
            )
            res = sim.run()
            m = res.metrics
            if not m.conservation_verified:
                raise RuntimeError(f"Conservation check failed for multi/{scenario.value}/{seed}/{v.variant_id}")

            peak_dens = max((im.peak_density for im in m.intersections.values()), default=0.0)
            raw_jfi_vals = [im.throughput_jains_fairness for im in m.intersections.values() if im.throughput_jains_fairness is not None]
            norm_jfi_vals = [im.demand_normalized_jains_fairness for im in m.intersections.values() if im.demand_normalized_jains_fairness is not None]
            raw_jfi = (sum(raw_jfi_vals) / len(raw_jfi_vals)) if raw_jfi_vals else None
            norm_jfi = (sum(norm_jfi_vals) / len(norm_jfi_vals)) if norm_jfi_vals else None

            rows.append(
                {
                    "mode": "multi_intersection",
                    "scenario": scenario.value,
                    "seed": seed,
                    "duration_sec": self._bench.duration_sec,
                    "phase_plan": self._bench.phase_plan.value,
                    "arrival_trace_hash": trace_hash,
                    "physical_constraints_hash": compute_content_hash(list(constraint_sig)),
                    "variant_id": v.variant_id,
                    "label": v.label,
                    "group": v.group,
                    "algorithm": v.algorithm.value,
                    "starvation_enabled": v.starvation_enabled,
                    "coordination_enabled": v.coordination_enabled,
                    "spillback_aware": v.spillback_aware,
                    "green_wave_enabled": v.green_wave_enabled,
                    "total_arrivals": m.total_external_arrivals,
                    "total_departures": m.total_intersection_departures,
                    "final_network_exits": m.final_network_exits,
                    "completed_exits_or_departures": m.final_network_exits,
                    "remaining_vehicles": m.remaining_at_intersections + m.remaining_on_links,
                    "remaining_overflow": m.remaining_overflow,
                    "observed_all_avg_wait_sec": round(m.observed_all_avg_network_wait_sec, 6),
                    "completed_avg_wait_sec": round(m.completed_avg_network_wait_sec, 6) if m.completed_avg_network_wait_sec is not None else None,
                    "max_wait_sec": round(m.observed_all_max_network_wait_sec, 6),
                    "completed_p95_wait_sec": round(m.completed_p95_network_wait_sec, 6) if m.completed_p95_network_wait_sec is not None else None,
                    "throughput_vpm": round(m.network_exit_throughput_vpm, 6),
                    "time_weighted_avg_queue_length": round(m.network_time_weighted_avg_queue_length, 6),
                    "peak_density": round(peak_dens, 6),
                    "jains_fairness_raw": round(raw_jfi, 6) if raw_jfi is not None else None,
                    "jains_fairness_normalized": round(norm_jfi, 6) if norm_jfi is not None else None,
                    "starvation_event_count": m.starvation_event_count,
                    "unresolved_starvation_episodes": m.unresolved_starvation_episodes,
                    "vehicles_exceeding_max_wait": m.vehicles_exceeding_max_wait,
                    "pct_vehicles_exceeding_max_wait": (
                        round(100.0 * m.vehicles_exceeding_max_wait / m.total_external_arrivals, 6)
                        if m.total_external_arrivals > 0
                        else None
                    ),
                    "stop_bar_spillback_movement_seconds": round(m.stop_bar_spillback_movement_seconds, 6),
                    "blocked_demand_vehicle_seconds": round(m.blocked_demand_vehicle_seconds, 6),
                    "peak_link_occupancy_ratio": round(m.peak_link_occupancy_ratio, 6),
                    "green_wave_recommendation_count": m.green_wave_recommendation_count,
                    "realized_green_wave_admissions": m.realized_green_wave_admissions,
                    "ordinary_green_link_admissions": m.ordinary_green_link_admissions,
                    "conservation_verified": m.conservation_verified,
                }
            )
        return rows

    def _aggregate_rows(self, raw_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Compute statistical summaries + paired % vs fixed_time grouped by (mode, scenario, variant)."""
        grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for r in raw_rows:
            grouped.setdefault((r["mode"], r["scenario"], r["variant_id"]), []).append(r)

        agg_rows: List[Dict[str, Any]] = []
        ablation_rows: List[Dict[str, Any]] = []

        for (mode, scenario, variant_id), items in sorted(grouped.items()):
            base_items = grouped.get((mode, scenario, "fixed_time"), [])
            entry: Dict[str, Any] = {
                "mode": mode,
                "scenario": scenario,
                "variant_id": variant_id,
                "label": items[0]["label"],
                "group": items[0]["group"],
                "algorithm": items[0]["algorithm"],
                "starvation_enabled": items[0]["starvation_enabled"],
                "coordination_enabled": items[0]["coordination_enabled"],
                "spillback_aware": items[0]["spillback_aware"],
                "green_wave_enabled": items[0]["green_wave_enabled"],
                "seeds_count": len(items),
                "all_conservation_verified": all(bool(x["conservation_verified"]) for x in items),
                "metrics": {},
                "paired_vs_fixed_time": {},
            }
            for m_key, lower_better in METRIC_SPECS:
                vals = [x[m_key] for x in items]
                summary = summarize_samples(vals)
                entry["metrics"][m_key] = summary.to_dict()
                if base_items and variant_id != "fixed_time":
                    cand_map = {int(x["seed"]): x[m_key] for x in items}
                    base_map = {int(x["seed"]): x[m_key] for x in base_items}
                    entry["paired_vs_fixed_time"][m_key] = paired_comparison(
                        cand_map, base_map, lower_is_better=lower_better
                    ).to_dict()
            agg_rows.append(entry)
            if items[0]["group"] == "ablation" or variant_id == "hybrid":
                ablation_rows.append(entry)

        return agg_rows, ablation_rows

    def run_all(self, *, output_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Run full reproducible benchmark suite and optionally export CSV/JSON artifacts."""
        raw_rows: List[Dict[str, Any]] = []
        single_vars = build_single_variants(self._bench.core_algorithms)
        multi_vars = build_multi_variants(self._bench.core_algorithms)

        for scen in self._bench.single_scenarios:
            for sd in self._bench.seeds:
                raw_rows.extend(self._run_single_cell(scen, sd, single_vars))

        for mscen in self._bench.multi_scenarios:
            for sd in self._bench.seeds:
                raw_rows.extend(self._run_multi_cell(mscen, sd, multi_vars))

        # Verify shared trace hashes match across every variant inside each (mode, scenario, seed)
        trace_registry: Dict[Tuple[str, str, int], str] = {}
        constraint_registry: Dict[Tuple[str, str, int], str] = {}
        mode_constraint_hashes: Dict[str, str] = {}
        for r in raw_rows:
            k = (r["mode"], r["scenario"], int(r["seed"]))
            th = r["arrival_trace_hash"]
            ch = r["physical_constraints_hash"]
            if k in trace_registry and trace_registry[k] != th:
                raise RuntimeError(f"Arrival trace hash mismatch in {k}")
            if k in constraint_registry and constraint_registry[k] != ch:
                raise RuntimeError(f"Physical constraint mismatch in {k}")
            trace_registry[k] = th
            constraint_registry[k] = ch
            mode_constraint_hashes[r["mode"]] = ch

        agg_rows, ablation_rows = self._aggregate_rows(raw_rows)
        effective_provenance: Dict[str, Any] = {
            "effective_config": {
                "density": asdict(self._cfg.density),
                "signal_timings": asdict(self._cfg.signal_control.timings),
                "starvation": asdict(self._cfg.starvation),
                "simulation": asdict(self._cfg.simulation),
                "scheduling_weights": asdict(self._cfg.scheduling.weights),
                "coordination": asdict(self._cfg.coordination),
            },
            "topology": {
                "network_name": self._topology.network_name,
                "intersections": sorted(self._topology.intersections.keys()),
                "links": [
                    asdict(lk)
                    for lk in sorted(self._topology.links.values(), key=lambda x: x.link_id)
                ],
            },
            "physical_constraints_hashes": mode_constraint_hashes,
            "trace_hashes": {
                f"{m}:{s}:{sd}": th for (m, s, sd), th in sorted(trace_registry.items())
            },
            "methodology_notes": [
                "vehicles_exceeding_max_wait and pct_vehicles_exceeding_max_wait measure threshold breaches (>= max_wait_sec) across all runs even when StarvationMonitor is disabled.",
                "observed_all_avg_wait_sec reflects horizon-censored waiting accumulated up to duration_sec.",
                "95% Student-t CIs use df = n - 1 across configured seeds and should be interpreted cautiously when n = 3.",
            ],
        }
        bundle: Dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "benchmark_config": {
                "duration_sec": self._bench.duration_sec,
                "tick_dt_sec": self._bench.tick_dt_sec,
                "adaptive_decision_interval_sec": self._bench.adaptive_decision_interval_sec,
                "phase_plan": self._bench.phase_plan.value,
                "through_probability": self._bench.through_probability,
                "seeds": list(self._bench.seeds),
                "single_scenarios": [s.value for s in self._bench.single_scenarios],
                "multi_scenarios": [s.value for s in self._bench.multi_scenarios],
                "core_algorithms": [a.value for a in self._bench.core_algorithms],
            },
            "provenance": effective_provenance,
            "trace_hashes": {
                f"{m}:{s}:{sd}": th for (m, s, sd), th in sorted(trace_registry.items())
            },
            "total_runs": len(raw_rows),
            "all_conservation_verified": all(bool(r["conservation_verified"]) for r in raw_rows),
            "raw_runs": raw_rows,
            "aggregated_summary": agg_rows,
            "ablation_summary": ablation_rows,
        }

        if output_dir is not None:
            self._write_exports(output_dir, bundle)
        return bundle

    @staticmethod
    def _flatten_agg_for_csv(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        flat: List[Dict[str, Any]] = []
        for e in entries:
            row: Dict[str, Any] = {
                "mode": e["mode"],
                "scenario": e["scenario"],
                "variant_id": e["variant_id"],
                "label": e["label"],
                "group": e["group"],
                "algorithm": e["algorithm"],
                "starvation_enabled": e["starvation_enabled"],
                "coordination_enabled": e["coordination_enabled"],
                "spillback_aware": e["spillback_aware"],
                "green_wave_enabled": e["green_wave_enabled"],
                "seeds_count": e["seeds_count"],
                "all_conservation_verified": e["all_conservation_verified"],
            }
            for mk, _ in METRIC_SPECS:
                st = e["metrics"].get(mk, {})
                row[f"{mk}__mean"] = st.get("mean")
                row[f"{mk}__std"] = st.get("std")
                row[f"{mk}__ci95_low"] = st.get("ci95_low")
                row[f"{mk}__ci95_high"] = st.get("ci95_high")
                row[f"{mk}__n"] = st.get("available_n")
                p = e["paired_vs_fixed_time"].get(mk)
                row[f"{mk}__pct_vs_fixed"] = p.get("pct_improvement_vs_baseline") if p else None
            flat.append(row)
        return flat

    @staticmethod
    def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_exports(self, output_dir: Path, bundle: Dict[str, Any]) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self._write_csv(output_dir / "raw_runs.csv", bundle["raw_runs"])
        (output_dir / "raw_runs.json").write_text(json.dumps(bundle["raw_runs"], indent=2), encoding="utf-8")

        agg_flat = self._flatten_agg_for_csv(bundle["aggregated_summary"])
        self._write_csv(output_dir / "aggregated_summary.csv", agg_flat)
        (output_dir / "aggregated_summary.json").write_text(json.dumps(bundle["aggregated_summary"], indent=2), encoding="utf-8")

        abl_flat = self._flatten_agg_for_csv(bundle["ablation_summary"])
        self._write_csv(output_dir / "ablation_summary.csv", abl_flat)
        (output_dir / "ablation_summary.json").write_text(json.dumps(bundle["ablation_summary"], indent=2), encoding="utf-8")

        (output_dir / "benchmark_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
