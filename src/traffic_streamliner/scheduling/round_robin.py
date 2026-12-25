"""Round Robin circular traffic signal scheduler with unknown-observation policy."""

from __future__ import annotations

from typing import AbstractSet, Dict, List, Optional, Sequence

from traffic_streamliner.config import SignalTimingsConfig
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)
from traffic_streamliner.scheduling.base import (
    BaseScheduler,
    ObservationStatus,
    PhaseDemand,
    SchedulingHistory,
    aggregate_phase_demands,
    build_input_metrics_map,
    clamp_green_duration,
    resolve_blocked_phases,
    summarize_availability_status,
    validate_scheduler_inputs,
)

VALID_UNKNOWN_POLICIES = {"skip_if_known_demand", "include", "always_skip"}


class RoundRobinScheduler(BaseScheduler):
    """Cycles deterministically across unblocked phases with a bounded green quantum.

    Unknown-observation policies (`unknown_policy`):
    - `"skip_if_known_demand"` (default): skips unavailable phases whenever any unblocked
      phase has confirmed demand, without labeling unavailable phases as confirmed empty.
      If no phase has known demand, rotates cleanly across unblocked phases.
    - `"include"`: treats unavailable phases as eligible for circular service (never starved
      when sensors/cameras drop out), while still skipping confirmed-empty phases if `skip_empty=True`.
    - `"always_skip"`: skips unavailable phases even when no other phase has known demand,
      unless every unblocked phase is unavailable.
    """

    def __init__(
        self,
        timings: SignalTimingsConfig,
        *,
        skip_empty: bool = True,
        unknown_policy: str = "skip_if_known_demand",
    ) -> None:
        if unknown_policy not in VALID_UNKNOWN_POLICIES:
            raise ValueError(
                f"Invalid unknown_policy '{unknown_policy}'; allowed: {sorted(VALID_UNKNOWN_POLICIES)}"
            )
        self._timings = timings
        self._skip_empty = skip_empty
        self._unknown_policy = unknown_policy
        self._cursor_idx = 0

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.ROUND_ROBIN

    def reset(self) -> None:
        self._cursor_idx = 0

    def _is_candidate(self, d: PhaseDemand, *, any_known_demand: bool) -> bool:
        if d.is_blocked:
            return False
        if d.observation_status == ObservationStatus.UNAVAILABLE:
            if self._unknown_policy == "include":
                return True
            if self._unknown_policy == "always_skip":
                return False
            # skip_if_known_demand
            return not any_known_demand
        if d.observation_status == ObservationStatus.CONFIRMED_EMPTY:
            return not self._skip_empty
        # AVAILABLE or PARTIALLY_OBSERVED:
        if d.has_demand:
            return True
        # Partially observed with 0 seen on observed lanes: treat per unknown policy
        if d.observation_status == ObservationStatus.PARTIALLY_OBSERVED:
            if self._unknown_policy == "include":
                return True
            if self._unknown_policy == "always_skip":
                return False
            return not any_known_demand
        return not self._skip_empty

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
        demand_by_id = {d.phase_id: d for d in demands}
        phase_ids = [p.phase_id for p in phases]
        n = len(phases)

        if current_phase_id in phase_ids:
            start_idx = (phase_ids.index(current_phase_id) + 1) % n
        elif history is not None:
            start_idx = history.round_robin_index % n
        else:
            start_idx = self._cursor_idx % n

        unblocked = [d for d in demands if not d.is_blocked]
        any_known_demand = any(d.has_available_observation and d.has_demand for d in unblocked)

        selected_idx = start_idx
        skipped_empty: List[str] = []
        skipped_unavailable: List[str] = []
        found = False

        for offset in range(n):
            cand_idx = (start_idx + offset) % n
            cand_d = demand_by_id[phases[cand_idx].phase_id]
            if self._is_candidate(cand_d, any_known_demand=any_known_demand):
                selected_idx = cand_idx
                found = True
                break
            if not cand_d.is_blocked:
                if cand_d.observation_status == ObservationStatus.UNAVAILABLE:
                    skipped_unavailable.append(cand_d.phase_id)
                elif cand_d.observation_status == ObservationStatus.CONFIRMED_EMPTY:
                    skipped_empty.append(cand_d.phase_id)

        if not found:
            # Fallback to first unblocked phase in circular order (or start_idx if all blocked)
            for offset in range(n):
                cand_idx = (start_idx + offset) % n
                if not demand_by_id[phases[cand_idx].phase_id].is_blocked:
                    selected_idx = cand_idx
                    break

        selected = phases[selected_idx]
        selected_demand = demand_by_id[selected.phase_id]
        self._cursor_idx = (selected_idx + 1) % n
        excluded = tuple(sorted(d.phase_id for d in demands if d.is_blocked))
        all_blocked = len(unblocked) == 0

        if all_blocked:
            green_sec = self._timings.min_green_sec
            reason = f"Round Robin: all phases blocked; fallback {selected.phase_id} (controller enforces ALL_RED)."
        elif selected_demand.has_available_observation and selected_demand.has_demand:
            green_sec = clamp_green_duration(self._timings.rr_quantum_sec, self._timings)
            notes = []
            if skipped_empty:
                notes.append(f"skipped_empty={skipped_empty}")
            if skipped_unavailable:
                notes.append(f"skipped_unavailable={skipped_unavailable}")
            note_str = (", " + ", ".join(notes)) if notes else ""
            reason = (
                f"Round Robin selected {selected.phase_id} (quantum={green_sec:.1f}s, "
                f"status={selected_demand.observation_status.value}{note_str})."
            )
        elif selected_demand.observation_status == ObservationStatus.UNAVAILABLE:
            green_sec = self._timings.min_green_sec
            reason = (
                f"Round Robin rotated to {selected.phase_id} for min_green={green_sec:.1f}s "
                f"(observation_status=unavailable, policy={self._unknown_policy})."
            )
        else:
            green_sec = self._timings.min_green_sec
            reason = (
                f"Round Robin rotated to {selected.phase_id} for min_green={green_sec:.1f}s "
                f"({summarize_availability_status(demands)})."
            )

        candidate_scores: Dict[str, float] = {
            p.phase_id: (1.0 if p.phase_id == selected.phase_id and not all_blocked else 0.0)
            for p in phases
        }

        return SchedulingDecision(
            selected_phase_id=selected.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=0.0 if all_blocked else 1.0,
            candidate_scores=candidate_scores,
            score_breakdown={
                "rr_quantum_sec": self._timings.rr_quantum_sec,
                "selected_index": float(selected_idx),
                "skipped_empty_count": float(len(skipped_empty)),
                "skipped_unavailable_count": float(len(skipped_unavailable)),
                "is_density_based": 0.0,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            blocked_phases_excluded=excluded,
            reason=reason,
        )
