"""First Come First Served (FCFS) traffic signal scheduler."""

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


class FCFSScheduler(BaseScheduler):
    """Serves the phase holding the earliest queued vehicle arrival timestamp.

    Note on mixed/incomplete observations:
    Phases with a known `oldest_queued_arrival_sec` are explicitly ranked ahead of
    phases lacking arrival timestamps (e.g., moving-only occupancy or incomplete CV
    queue observations), which can disadvantage approaches with incomplete sensing
    when mixed with exact simulation timestamps.

    Fallback order when `oldest_queued_arrival_sec` is `None`:
    rank by longest observed `max_queued_wait_sec`, then highest `pcu_load`, then
    `phase_order_idx`.
    """

    def __init__(self, timings: SignalTimingsConfig) -> None:
        self._timings = timings

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.FCFS

    def _rank_key(self, demand: PhaseDemand) -> Tuple[int, float, float, float, int]:
        if demand.oldest_queued_arrival_sec is not None:
            return (
                0,
                demand.oldest_queued_arrival_sec,
                -demand.queued_pcu,
                -demand.pcu_load,
                demand.phase_order_idx,
            )
        return (1, -demand.max_queued_wait_sec, -demand.pcu_load, 0.0, demand.phase_order_idx)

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

        candidate_scores: Dict[str, float] = {}
        for d in demands:
            if d.is_blocked or not d.has_available_observation or not d.has_demand:
                candidate_scores[d.phase_id] = 0.0
            elif d.oldest_queued_arrival_sec is not None:
                candidate_scores[d.phase_id] = max(
                    0.001, timestamp_sec - d.oldest_queued_arrival_sec + 1.0
                )
            else:
                candidate_scores[d.phase_id] = max(
                    0.001, d.max_queued_wait_sec + 0.01 * d.pcu_load
                )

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
                reason=f"FCFS {prefix} to {fallback.phase_id} ({status_note}).",
            )

        winner = min(active, key=self._rank_key)
        effective_pcu = winner.queued_pcu if winner.queued_pcu > 0.0 else winner.pcu_load
        green_sec = clamp_green_duration(
            self._timings.min_green_sec + self._timings.pcu_green_gain_sec * effective_pcu,
            self._timings,
        )
        if winner.oldest_queued_arrival_sec is not None:
            reason = (
                f"FCFS selected {winner.phase_id} (earliest queued arrival at "
                f"t={winner.oldest_queued_arrival_sec:.2f}s, status={winner.observation_status.value}, "
                f"effective_pcu={effective_pcu:.1f})."
            )
        else:
            reason = (
                f"FCFS selected {winner.phase_id} via fallback (arrival timestamp unavailable; "
                f"status={winner.observation_status.value}, wait={winner.max_queued_wait_sec:.2f}s, "
                f"pcu={winner.pcu_load:.1f})."
            )

        return SchedulingDecision(
            selected_phase_id=winner.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=candidate_scores[winner.phase_id],
            candidate_scores=candidate_scores,
            score_breakdown={
                "oldest_arrival_sec": (
                    float(winner.oldest_queued_arrival_sec)
                    if winner.oldest_queued_arrival_sec is not None
                    else None
                ),
                "effective_pcu": effective_pcu,
                "green_duration_sec": green_sec,
                "is_density_based": 1.0,
                "has_sensed_observations": 1.0,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            blocked_phases_excluded=excluded,
            reason=reason,
        )
