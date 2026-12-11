"""Instantaneous Priority traffic signal scheduler (baseline without aging or coordination)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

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
    resolve_fallback_phase,
    validate_scheduler_inputs,
)


class PriorityScheduler(BaseScheduler):
    """Selects the eligible phase with highest instantaneous PCU traffic demand.

    Strictly independent of starvation aging and multi-intersection coordination,
    serving as the non-fairness-aware demand baseline.
    """

    def __init__(self, timings: SignalTimingsConfig) -> None:
        self._timings = timings

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.PRIORITY

    def _rank_key(self, demand: PhaseDemand) -> Tuple[float, float, int, int]:
        # Higher demand wins (negated for min()); tie-break deterministically by phase_order_idx.
        return (-demand.pcu_load, -demand.max_density_score, -demand.queued_count, demand.phase_order_idx)

    def select_phase(
        self,
        snapshot: IntersectionSnapshot,
        phases: Sequence[PhaseDefinition],
        current_phase_id: Optional[str],
        timestamp_sec: float,
        history: Optional[SchedulingHistory] = None,
    ) -> SchedulingDecision:
        validate_scheduler_inputs(snapshot, phases, timestamp_sec)
        demands = aggregate_phase_demands(snapshot, phases)
        active = [d for d in demands if d.has_available_observation and d.has_demand]

        candidate_scores: Dict[str, float] = {
            d.phase_id: (d.pcu_load if (d.has_available_observation and d.has_demand) else 0.0)
            for d in demands
        }

        if not active:
            fallback = resolve_fallback_phase(phases, current_phase_id)
            any_avail = any(d.has_available_observation for d in demands)
            status_note = (
                "all eligible incoming phases confirmed empty"
                if any_avail
                else "no available incoming lane observations"
            )
            return SchedulingDecision(
                selected_phase_id=fallback.phase_id,
                green_duration_sec=self._timings.min_green_sec,
                algorithm=self.algorithm,
                priority_score=0.0,
                candidate_scores=candidate_scores,
                score_breakdown={"min_green_sec": self._timings.min_green_sec},
                input_metrics=build_input_metrics_map(demands),
                source_type=snapshot.source_type,
                metric_precision=snapshot.metric_precision,
                reason=f"Priority idle fallback to {fallback.phase_id} ({status_note}).",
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
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            reason=(
                f"Priority selected {winner.phase_id} with highest instantaneous demand "
                f"(pcu={winner.pcu_load:.1f}, density={winner.max_density_score:.3f}, "
                f"green={green_sec:.1f}s)."
            ),
        )
