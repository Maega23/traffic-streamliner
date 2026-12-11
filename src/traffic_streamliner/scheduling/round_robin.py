"""Round Robin circular traffic signal scheduler with configurable time quantum."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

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


class RoundRobinScheduler(BaseScheduler):
    """Cycles deterministically across phases with a bounded green quantum.

    Optionally skips confirmed-empty (and unavailable) phases when active demand
    exists elsewhere, and cleanly resets its circular cursor between runs.
    """

    def __init__(
        self,
        timings: SignalTimingsConfig,
        *,
        skip_empty: bool = True,
    ) -> None:
        self._timings = timings
        self._skip_empty = skip_empty
        self._cursor_idx = 0

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.ROUND_ROBIN

    def reset(self) -> None:
        self._cursor_idx = 0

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
        demand_by_id = {d.phase_id: d for d in demands}
        phase_ids = [p.phase_id for p in phases]
        n = len(phases)

        if current_phase_id in phase_ids:
            start_idx = (phase_ids.index(current_phase_id) + 1) % n
        elif history is not None:
            start_idx = history.round_robin_index % n
        else:
            start_idx = self._cursor_idx % n

        selected_idx = start_idx
        skipped_phases = []

        if self._skip_empty:
            found = False
            for offset in range(n):
                cand_idx = (start_idx + offset) % n
                cand_demand = demand_by_id[phases[cand_idx].phase_id]
                if cand_demand.has_available_observation and cand_demand.has_demand:
                    selected_idx = cand_idx
                    found = True
                    break
                skipped_phases.append(phases[cand_idx].phase_id)
            if not found:
                # All phases either confirmed empty or unavailable; advance one circular step cleanly
                selected_idx = start_idx

        selected = phases[selected_idx]
        selected_demand = demand_by_id[selected.phase_id]
        self._cursor_idx = (selected_idx + 1) % n

        if selected_demand.has_available_observation and selected_demand.has_demand:
            green_sec = clamp_green_duration(self._timings.rr_quantum_sec, self._timings)
            reason = (
                f"Round Robin selected {selected.phase_id} (circular turn, quantum={green_sec:.1f}s"
                + (f", skipped={skipped_phases}" if skipped_phases else "")
                + ")."
            )
        else:
            green_sec = self._timings.min_green_sec
            status = "no available observations" if not any(d.has_available_observation for d in demands) else "all eligible phases empty"
            reason = (
                f"Round Robin rotated to {selected.phase_id} for min_green={green_sec:.1f}s ({status})."
            )

        candidate_scores: Dict[str, float] = {
            p.phase_id: (1.0 if p.phase_id == selected.phase_id else 0.0) for p in phases
        }

        return SchedulingDecision(
            selected_phase_id=selected.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=1.0,
            candidate_scores=candidate_scores,
            score_breakdown={
                "rr_quantum_sec": self._timings.rr_quantum_sec,
                "selected_index": float(selected_idx),
                "skipped_count": float(len(skipped_phases)),
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            reason=reason,
        )
