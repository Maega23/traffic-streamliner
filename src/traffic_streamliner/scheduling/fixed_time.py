"""Fixed-Time cyclic traffic signal scheduler (baseline)."""

from __future__ import annotations

from typing import Optional, Sequence

from traffic_streamliner.config import SignalTimingsConfig
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)
from traffic_streamliner.scheduling.base import (
    BaseScheduler,
    SchedulingHistory,
    aggregate_phase_demands,
    build_input_metrics_map,
    clamp_green_duration,
    validate_scheduler_inputs,
)


class FixedTimeScheduler(BaseScheduler):
    """Selects phases in predetermined cyclic order with a static green duration."""

    def __init__(self, timings: SignalTimingsConfig) -> None:
        self._timings = timings
        self._next_index = 0

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.FIXED_TIME

    def reset(self) -> None:
        self._next_index = 0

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

        phase_ids = [p.phase_id for p in phases]
        if current_phase_id in phase_ids:
            next_idx = (phase_ids.index(current_phase_id) + 1) % len(phases)
        else:
            next_idx = self._next_index % len(phases)

        selected = phases[next_idx]
        self._next_index = (next_idx + 1) % len(phases)

        green_sec = clamp_green_duration(self._timings.fixed_green_sec, self._timings)
        candidate_scores = {p.phase_id: (1.0 if p.phase_id == selected.phase_id else 0.0) for p in phases}

        return SchedulingDecision(
            selected_phase_id=selected.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=1.0,
            candidate_scores=candidate_scores,
            score_breakdown={"fixed_green_sec": green_sec, "cycle_index": float(next_idx)},
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            reason=(
                f"Fixed-Time cyclic rotation selected {selected.phase_id} "
                f"(index {next_idx}) for static {green_sec:.1f}s independent of demand."
            ),
        )
