"""Measured queue, waiting-time, fairness, and conservation metrics for simulation runs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence

from traffic_streamliner.core.metrics import (
    compute_demand_normalized_jains_fairness,
    compute_jains_fairness_index,
    compute_throughput_vpm,
)


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@dataclass(frozen=True)
class SimulationMetrics:
    """Complete measured metrics summarizing a single-intersection simulation run.

    Explicitly separates:
    - Completed (departed) vehicle lifetime waiting/system/service times.
    - Unfinished/overflow vehicles remaining at `t = duration_sec` (censored horizon wait only).
    - Exact piecewise-constant time-weighted queue lengths (in-lane waiting, upstream overflow,
      total waiting excluding actively discharging head vehicle) vs. discrete sampled averages.
    - Throughput-based Jain Fairness Index vs. demand-normalized Jain Fairness Index
      (`departures / arrivals` excluding zero-arrival approaches).
    """

    intersection_id: str
    algorithm: str
    phase_plan: str
    scenario: str
    seed: int
    starvation_enabled: bool
    duration_sec: float
    tick_dt_sec: float
    adaptive_decision_interval_sec: float
    total_arrivals: int
    total_departures: int
    remaining_in_queue: int
    remaining_in_overflow: int
    remaining_total: int

    # Completed vehicles only (lifetime wait = completed wait)
    completed_avg_queued_wait_sec: float
    completed_max_queued_wait_sec: float
    completed_median_queued_wait_sec: Optional[float]
    completed_p95_queued_wait_sec: Optional[float]
    completed_avg_system_time_sec: float
    completed_avg_service_time_sec: float

    # Unfinished (in-lane queued + upstream overflow) vehicles remaining at simulation horizon
    unfinished_count: int
    unfinished_avg_queued_wait_sec: float
    unfinished_max_queued_wait_sec: float
    overflow_avg_queued_wait_sec: float
    overflow_max_queued_wait_sec: float

    # Combined observed waiting accumulated up to simulation horizon (censored at t = end for unfinished)
    all_vehicles_avg_queued_wait_sec: float
    all_vehicles_max_queued_wait_sec: float
    all_vehicles_median_queued_wait_sec: Optional[float]
    all_vehicles_p95_queued_wait_sec: Optional[float]

    throughput_vpm: float
    per_approach_arrivals: Dict[str, int]
    per_approach_departures: Dict[str, int]
    per_approach_throughput_vpm: Dict[str, float]
    avg_queue_length: float
    max_queue_length: int
    time_weighted_avg_queue_length: float
    time_weighted_avg_in_lane_queue_length: float
    time_weighted_avg_overflow_queue_length: float
    avg_density: float
    peak_density: float
    starvation_event_count: int
    unresolved_starvation_episodes: int
    vehicles_exceeding_max_wait: int
    controller_override_count: int
    signal_transition_count: int
    jains_fairness_index: Optional[float]
    demand_normalized_jains_fairness: Optional[float]
    jains_fairness_note: str
    conservation_verified: bool

    def to_flat_dict(self) -> Dict[str, object]:
        """Serialize metrics cleanly for JSON or CSV comparison reports."""
        return {
            "intersection_id": self.intersection_id,
            "algorithm": self.algorithm,
            "phase_plan": self.phase_plan,
            "scenario": self.scenario,
            "seed": self.seed,
            "starvation_enabled": self.starvation_enabled,
            "duration_sec": round(self.duration_sec, 4),
            "tick_dt_sec": round(self.tick_dt_sec, 4),
            "adaptive_decision_interval_sec": round(self.adaptive_decision_interval_sec, 4),
            "total_arrivals": self.total_arrivals,
            "total_departures": self.total_departures,
            "remaining_in_queue": self.remaining_in_queue,
            "remaining_in_overflow": self.remaining_in_overflow,
            "remaining_total": self.remaining_total,
            "completed_avg_queued_wait_sec": round(self.completed_avg_queued_wait_sec, 4),
            "completed_max_queued_wait_sec": round(self.completed_max_queued_wait_sec, 4),
            "completed_median_queued_wait_sec": (
                round(self.completed_median_queued_wait_sec, 4)
                if self.completed_median_queued_wait_sec is not None
                else None
            ),
            "completed_p95_queued_wait_sec": (
                round(self.completed_p95_queued_wait_sec, 4)
                if self.completed_p95_queued_wait_sec is not None
                else None
            ),
            "completed_avg_system_time_sec": round(self.completed_avg_system_time_sec, 4),
            "completed_avg_service_time_sec": round(self.completed_avg_service_time_sec, 4),
            "unfinished_count": self.unfinished_count,
            "unfinished_avg_queued_wait_sec": round(self.unfinished_avg_queued_wait_sec, 4),
            "unfinished_max_queued_wait_sec": round(self.unfinished_max_queued_wait_sec, 4),
            "overflow_avg_queued_wait_sec": round(self.overflow_avg_queued_wait_sec, 4),
            "overflow_max_queued_wait_sec": round(self.overflow_max_queued_wait_sec, 4),
            "observed_all_avg_queued_wait_sec": round(self.all_vehicles_avg_queued_wait_sec, 4),
            "all_vehicles_avg_queued_wait_sec": round(self.all_vehicles_avg_queued_wait_sec, 4),
            "all_vehicles_max_queued_wait_sec": round(self.all_vehicles_max_queued_wait_sec, 4),
            "all_vehicles_median_queued_wait_sec": (
                round(self.all_vehicles_median_queued_wait_sec, 4)
                if self.all_vehicles_median_queued_wait_sec is not None
                else None
            ),
            "all_vehicles_p95_queued_wait_sec": (
                round(self.all_vehicles_p95_queued_wait_sec, 4)
                if self.all_vehicles_p95_queued_wait_sec is not None
                else None
            ),
            "throughput_vpm": round(self.throughput_vpm, 4),
            "per_approach_arrivals": dict(self.per_approach_arrivals),
            "per_approach_departures": dict(self.per_approach_departures),
            "per_approach_throughput_vpm": {
                k: round(v, 4) for k, v in self.per_approach_throughput_vpm.items()
            },
            "sampled_avg_queue_length": round(self.avg_queue_length, 4),
            "avg_queue_length": round(self.avg_queue_length, 4),
            "max_queue_length": self.max_queue_length,
            "time_weighted_avg_queue_length": round(self.time_weighted_avg_queue_length, 4),
            "time_weighted_avg_in_lane_queue_length": round(self.time_weighted_avg_in_lane_queue_length, 4),
            "time_weighted_avg_overflow_queue_length": round(self.time_weighted_avg_overflow_queue_length, 4),
            "avg_density": round(self.avg_density, 4),
            "peak_density": round(self.peak_density, 4),
            "starvation_event_count": self.starvation_event_count,
            "unresolved_starvation_episodes": self.unresolved_starvation_episodes,
            "vehicles_exceeding_max_wait": self.vehicles_exceeding_max_wait,
            "controller_override_count": self.controller_override_count,
            "signal_transition_count": self.signal_transition_count,
            "jains_fairness_index": (
                round(self.jains_fairness_index, 4)
                if self.jains_fairness_index is not None
                else None
            ),
            "demand_normalized_jains_fairness": (
                round(self.demand_normalized_jains_fairness, 4)
                if self.demand_normalized_jains_fairness is not None
                else None
            ),
            "jains_fairness_note": self.jains_fairness_note,
            "conservation_verified": self.conservation_verified,
        }


def compute_simulation_metrics(
    *,
    intersection_id: str,
    algorithm: str,
    phase_plan: str,
    scenario: str,
    seed: int,
    starvation_enabled: bool,
    elapsed_sec: float,
    tick_dt_sec: float,
    adaptive_decision_interval_sec: float,
    all_vehicles: Sequence[object],
    departed_vehicles: Sequence[object],
    in_lane_count: int,
    overflow_count: int,
    per_approach_arrivals: Dict[str, int],
    per_approach_departures: Dict[str, int],
    sample_queue_lengths: Sequence[int],
    exact_in_lane_waiting_area: float,
    exact_overflow_area: float,
    exact_total_waiting_area: float,
    sample_densities: Sequence[float],
    peak_density: float,
    starvation_event_count: int,
    unresolved_starvation_episodes: int,
    max_wait_threshold_sec: float,
    controller_override_count: int,
    signal_transition_count: int,
    conservation_verified: bool,
) -> SimulationMetrics:
    """Compute exact SimulationMetrics strictly from recorded vehicle objects and exact area integrals."""
    total_arrivals = len(all_vehicles)
    total_departures = len(departed_vehicles)
    remaining_total = in_lane_count + overflow_count

    comp_waits = sorted(float(v.accumulated_queued_wait_sec) for v in departed_vehicles)
    comp_sys = [float(v.total_system_time_sec(elapsed_sec)) for v in departed_vehicles]
    comp_srv = [float(v.accumulated_service_sec) for v in departed_vehicles]

    unfinished_vehs = [v for v in all_vehicles if v.departure_time_sec is None]
    unfin_waits = sorted(float(v.accumulated_queued_wait_sec) for v in unfinished_vehs)
    ovf_waits = sorted(
        float(v.accumulated_overflow_wait_sec)
        for v in all_vehicles
        if float(v.accumulated_overflow_wait_sec) > 0.0
    )
    all_waits = sorted(float(v.accumulated_queued_wait_sec) for v in all_vehicles)

    per_app_tp = {
        app: compute_throughput_vpm(per_approach_departures.get(app, 0), elapsed_sec)
        for app in ("N", "S", "E", "W")
    }
    fairness = compute_jains_fairness_index([per_app_tp[a] for a in ("N", "S", "E", "W")])
    demand_fairness = compute_demand_normalized_jains_fairness(
        per_approach_arrivals, per_approach_departures
    )
    if fairness is None:
        fairness_note = "Undefined (zero vehicle departures across all approaches; not reported as 1.0)."
    else:
        fairness_note = (
            "Throughput Jain index across N/S/E/W + demand-normalized service ratio index "
            "(departures/arrivals excluding zero-arrival approaches); combined wait reflects horizon-observed wait."
        )

    exceeding = sum(1 for w in all_waits if w + 1e-9 >= max_wait_threshold_sec)

    return SimulationMetrics(
        intersection_id=intersection_id,
        algorithm=algorithm,
        phase_plan=phase_plan,
        scenario=scenario,
        seed=seed,
        starvation_enabled=starvation_enabled,
        duration_sec=elapsed_sec,
        tick_dt_sec=tick_dt_sec,
        adaptive_decision_interval_sec=adaptive_decision_interval_sec,
        total_arrivals=total_arrivals,
        total_departures=total_departures,
        remaining_in_queue=in_lane_count,
        remaining_in_overflow=overflow_count,
        remaining_total=remaining_total,
        completed_avg_queued_wait_sec=(sum(comp_waits) / len(comp_waits)) if comp_waits else 0.0,
        completed_max_queued_wait_sec=comp_waits[-1] if comp_waits else 0.0,
        completed_median_queued_wait_sec=_percentile(comp_waits, 0.50),
        completed_p95_queued_wait_sec=_percentile(comp_waits, 0.95),
        completed_avg_system_time_sec=(sum(comp_sys) / len(comp_sys)) if comp_sys else 0.0,
        completed_avg_service_time_sec=(sum(comp_srv) / len(comp_srv)) if comp_srv else 0.0,
        unfinished_count=len(unfinished_vehs),
        unfinished_avg_queued_wait_sec=(sum(unfin_waits) / len(unfin_waits)) if unfin_waits else 0.0,
        unfinished_max_queued_wait_sec=unfin_waits[-1] if unfin_waits else 0.0,
        overflow_avg_queued_wait_sec=(sum(ovf_waits) / len(ovf_waits)) if ovf_waits else 0.0,
        overflow_max_queued_wait_sec=ovf_waits[-1] if ovf_waits else 0.0,
        all_vehicles_avg_queued_wait_sec=(sum(all_waits) / len(all_waits)) if all_waits else 0.0,
        all_vehicles_max_queued_wait_sec=all_waits[-1] if all_waits else 0.0,
        all_vehicles_median_queued_wait_sec=_percentile(all_waits, 0.50),
        all_vehicles_p95_queued_wait_sec=_percentile(all_waits, 0.95),
        throughput_vpm=compute_throughput_vpm(total_departures, elapsed_sec),
        per_approach_arrivals=dict(per_approach_arrivals),
        per_approach_departures=dict(per_approach_departures),
        per_approach_throughput_vpm=per_app_tp,
        avg_queue_length=(sum(sample_queue_lengths) / len(sample_queue_lengths)) if sample_queue_lengths else 0.0,
        max_queue_length=max(sample_queue_lengths) if sample_queue_lengths else 0,
        time_weighted_avg_queue_length=(exact_total_waiting_area / elapsed_sec) if elapsed_sec > 0.0 else 0.0,
        time_weighted_avg_in_lane_queue_length=(exact_in_lane_waiting_area / elapsed_sec) if elapsed_sec > 0.0 else 0.0,
        time_weighted_avg_overflow_queue_length=(exact_overflow_area / elapsed_sec) if elapsed_sec > 0.0 else 0.0,
        avg_density=(sum(sample_densities) / len(sample_densities)) if sample_densities else 0.0,
        peak_density=peak_density,
        starvation_event_count=starvation_event_count,
        unresolved_starvation_episodes=unresolved_starvation_episodes,
        vehicles_exceeding_max_wait=exceeding,
        controller_override_count=controller_override_count,
        signal_transition_count=signal_transition_count,
        jains_fairness_index=fairness,
        demand_normalized_jains_fairness=demand_fairness,
        jains_fairness_note=fairness_note,
        conservation_verified=conservation_verified,
    )
