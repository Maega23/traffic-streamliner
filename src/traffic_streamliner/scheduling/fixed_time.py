"""Fixed-Time cyclic traffic signal scheduler (baseline)."""

from __future__ import annotations

from typing import AbstractSet, Optional, Sequence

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
    resolve_blocked_phases,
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
        *,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> SchedulingDecision:
        validate_scheduler_inputs(snapshot, phases, timestamp_sec)
        blocked_set = resolve_blocked_phases(snapshot, blocked_phases)
        demands = aggregate_phase_demands(snapshot, phases, blocked_phases=blocked_set)

        phase_ids = [p.phase_id for p in phases]
        n = len(phases)
        if current_phase_id in phase_ids:
            start_idx = (phase_ids.index(current_phase_id) + 1) % n
        else:
            start_idx = self._next_index % n

        selected_idx = start_idx
        for offset in range(n):
            cand_idx = (start_idx + offset) % n
            if phases[cand_idx].phase_id not in blocked_set:
                selected_idx = cand_idx
                break

        selected = phases[selected_idx]
        self._next_index = (selected_idx + 1) % n
        all_blocked = all(p.phase_id in blocked_set for p in phases)

        green_sec = clamp_green_duration(self._timings.fixed_green_sec, self._timings)
        candidate_scores = {
            p.phase_id: (1.0 if p.phase_id == selected.phase_id and not all_blocked else 0.0)
            for p in phases
        }
        reason = (
            f"Fixed-Time: all phases blocked; holding fallback {selected.phase_id} (controller enforces ALL_RED)."
            if all_blocked
            else f"Fixed-Time cyclic rotation selected {selected.phase_id} (index {selected_idx}) for static {green_sec:.1f}s independent of demand."
        )

        return SchedulingDecision(
            selected_phase_id=selected.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=0.0 if all_blocked else 1.0,
            candidate_scores=candidate_scores,
            score_breakdown={
                "fixed_green_sec": green_sec,
                "cycle_index": float(selected_idx),
                "is_density_based": 0.0,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            blocked_phases_excluded=tuple(sorted(blocked_set & set(phase_ids))),
            reason=reason,
        )
