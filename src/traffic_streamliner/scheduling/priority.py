"""Instantaneous Priority traffic signal scheduler (baseline without aging or coordination)."""

from __future__ import annotations

from typing import AbstractSet, Dict, Optional, Sequence, Tuple

from traffic_streamliner.config import SignalTimingsConfig
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)
from traffic_streamliner.scheduling.base import (
    BaseScheduler,
    PhaseDemand,
    SchedulingHistory,
    aggregate_phase_demands,
    build_input_metrics_map,
    clamp_green_duration,
    has_sensed_unblocked_observations,
    resolve_blocked_phases,
    resolve_fallback_phase,
    summarize_availability_status,
    validate_scheduler_inputs,
)


class PriorityScheduler(BaseScheduler):
    """Selects the eligible unblocked phase with highest instantaneous PCU traffic demand.

    Strictly independent of starvation aging and multi-intersection coordination.
    """

    def __init__(self, timings: SignalTimingsConfig) -> None:
        self._timings = timings

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.PRIORITY

    def _rank_key(self, demand: PhaseDemand) -> Tuple[float, float, int, int]:
        return (
            -demand.pcu_load,
            -demand.max_density_score,
            -demand.queued_count,
            demand.phase_order_idx,
        )

    def select_phase(
        self,
        snapshot: IntersectionSnapshot,
        phases: Sequence[PhaseDefinition],
        current_phase_id: Optional[str],
        timestamp_sec: float,
        history: Optional[SchedulingHistory] = None,
        *,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> SchedulingDecision:
        validate_scheduler_inputs(snapshot, phases, timestamp_sec)
        blocked_set = resolve_blocked_phases(snapshot, blocked_phases)
        demands = aggregate_phase_demands(snapshot, phases, blocked_phases=blocked_set)
        active = [
            d
            for d in demands
            if (not d.is_blocked) and d.has_available_observation and d.has_demand
        ]

        candidate_scores: Dict[str, float] = {
            d.phase_id: (
                d.pcu_load
                if ((not d.is_blocked) and d.has_available_observation and d.has_demand)
                else 0.0
            )
            for d in demands
        }
        excluded = tuple(sorted(d.phase_id for d in demands if d.is_blocked))

        if not active:
            fallback = resolve_fallback_phase(
                phases, current_phase_id, blocked_phases=blocked_set, demands=demands
            )
            status_note = summarize_availability_status(demands)
            has_sensed = has_sensed_unblocked_observations(demands)
            prefix = (
                "idle confirmed-empty fallback (NOT density-based)"
                if has_sensed
                else "unsensed fallback (NOT density-based)"
            )
            return SchedulingDecision(
                selected_phase_id=fallback.phase_id,
                green_duration_sec=self._timings.min_green_sec,
                algorithm=self.algorithm,
                priority_score=0.0,
                candidate_scores=candidate_scores,
                score_breakdown={
                    "min_green_sec": self._timings.min_green_sec,
                    "is_density_based": 0.0,
                    "has_sensed_observations": 1.0 if has_sensed else 0.0,
                },
                input_metrics=build_input_metrics_map(demands),
                source_type=snapshot.source_type,
                metric_precision=snapshot.metric_precision,
                blocked_phases_excluded=excluded,
                reason=f"Priority {prefix} to {fallback.phase_id} ({status_note}).",
            )

        winner = min(active, key=self._rank_key)
        green_sec = clamp_green_duration(
            self._timings.min_green_sec + self._timings.pcu_green_gain_sec * winner.pcu_load,
            self._timings,
        )

        return SchedulingDecision(
            selected_phase_id=winner.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=winner.pcu_load,
            candidate_scores=candidate_scores,
            score_breakdown={
                "pcu_load": winner.pcu_load,
                "max_density_score": winner.max_density_score,
                "green_duration_sec": green_sec,
                "is_density_based": 1.0,
                "has_sensed_observations": 1.0,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            blocked_phases_excluded=excluded,
            reason=(
                f"Priority selected {winner.phase_id} with highest instantaneous demand "
                f"(pcu={winner.pcu_load:.1f}, density={winner.max_density_score:.3f}, "
                f"status={winner.observation_status.value}, green={green_sec:.1f}s)."
            ),
        )
