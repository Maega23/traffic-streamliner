"""First Come First Served (FCFS) traffic signal scheduler."""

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


class FCFSScheduler(BaseScheduler):
    """Serves the phase holding the earliest queued vehicle arrival timestamp.

    Fallback behavior when `oldest_queued_arrival_sec` is unavailable on active phases
    (e.g., video detections without stable queue arrival times or moving-only occupancy):
    1. Phases with a valid `oldest_queued_arrival_sec` take precedence over phases without one.
    2. Among active phases lacking `oldest_queued_arrival_sec`, rank by longest observed
       `max_queued_wait_sec`, then highest `pcu_load`, then `phase_order_idx`.
    """

    def __init__(self, timings: SignalTimingsConfig) -> None:
        self._timings = timings

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.FCFS

    def _rank_key(self, demand: PhaseDemand) -> Tuple[int, float, float, float, int]:
        # Lower key wins.
        if demand.oldest_queued_arrival_sec is not None:
            return (0, demand.oldest_queued_arrival_sec, -demand.queued_pcu, -demand.pcu_load, demand.phase_order_idx)
        return (1, -demand.max_queued_wait_sec, -demand.pcu_load, 0.0, demand.phase_order_idx)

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

        candidate_scores: Dict[str, float] = {}
        for d in demands:
            if not d.has_available_observation or not d.has_demand:
                candidate_scores[d.phase_id] = 0.0
            elif d.oldest_queued_arrival_sec is not None:
                # Higher score for earlier arrival (elapsed wait proxy >= 0)
                candidate_scores[d.phase_id] = max(0.001, timestamp_sec - d.oldest_queued_arrival_sec + 1.0)
            else:
                candidate_scores[d.phase_id] = max(0.001, d.max_queued_wait_sec + 0.01 * d.pcu_load)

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
                reason=f"FCFS idle fallback to {fallback.phase_id} ({status_note}).",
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
                f"t={winner.oldest_queued_arrival_sec:.2f}s, effective_pcu={effective_pcu:.1f})."
            )
        else:
            reason = (
                f"FCFS selected {winner.phase_id} via fallback (arrival timestamp unavailable; "
                f"wait={winner.max_queued_wait_sec:.2f}s, pcu={winner.pcu_load:.1f})."
            )

        return SchedulingDecision(
            selected_phase_id=winner.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=candidate_scores[winner.phase_id],
            candidate_scores=candidate_scores,
            score_breakdown={
                "oldest_arrival_sec": winner.oldest_queued_arrival_sec or -1.0,
                "effective_pcu": effective_pcu,
                "green_duration_sec": green_sec,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            reason=reason,
        )
