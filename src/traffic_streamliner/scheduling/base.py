"""Common scheduler interface, phase aggregation, input validation, and shared utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.config import SignalTimingsConfig
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)


class SchedulerInputError(ValueError):
    """Raised when invalid, empty, or non-finite inputs are passed to a scheduler."""


@dataclass
class SchedulingHistory:
    """Optional external scheduling history passed to stateless or stateful schedulers."""

    last_served_phase_id: Optional[str] = None
    phase_last_served_ts: Dict[str, float] = field(default_factory=dict)
    round_robin_index: int = 0
    cycle_count: int = 0
    recent_decisions: List[SchedulingDecision] = field(default_factory=list)


@dataclass(frozen=True)
class PhaseDemand:
    """Aggregated traffic demand across all eligible incoming lanes of one signal phase.

    Outgoing and monitoring-only lanes are strictly excluded. Unavailable lane
    observations are distinguished from confirmed empty observations via
    `has_available_observation`.
    """

    phase_id: str
    approaches: Tuple[str, ...]
    phase_order_idx: int
    has_eligible_lanes: bool
    has_available_observation: bool
    has_demand: bool
    occupancy_count: int
    queued_count: int
    pcu_load: float
    queued_pcu: float
    max_density_score: float
    max_queued_wait_sec: float
    max_aging_score: float
    any_starvation_triggered: bool
    oldest_queued_arrival_sec: Optional[float]
    max_downstream_occupancy: float
    max_green_wave_bonus: float
    eligible_lane_ids: Tuple[str, ...]
    unavailable_lane_ids: Tuple[str, ...]

    def to_input_metrics(self) -> Dict[str, object]:
        """Serialize phase-level input metrics for SchedulingDecision transparency."""
        return {
            "approaches": list(self.approaches),
            "eligible_lanes": list(self.eligible_lane_ids),
            "unavailable_lanes": list(self.unavailable_lane_ids),
            "observation_available": self.has_available_observation,
            "has_demand": self.has_demand,
            "occupancy_count": self.occupancy_count,
            "queued_count": self.queued_count,
            "pcu_load": round(self.pcu_load, 4),
            "queued_pcu": round(self.queued_pcu, 4),
            "max_density_score": round(self.max_density_score, 4),
            "max_queued_wait_sec": round(self.max_queued_wait_sec, 4),
            "max_aging_score": round(self.max_aging_score, 4),
            "starvation_triggered": self.any_starvation_triggered,
            "oldest_queued_arrival_sec": self.oldest_queued_arrival_sec,
            "downstream_occupancy": round(self.max_downstream_occupancy, 4),
            "green_wave_bonus": round(self.max_green_wave_bonus, 4),
        }


def _check_finite_non_negative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchedulerInputError(f"Scheduler input '{name}' must be numeric, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise SchedulerInputError(f"Scheduler input '{name}' must be finite, got {value!r}")
    if fval < 0.0:
        raise SchedulerInputError(f"Scheduler input '{name}' cannot be negative, got {fval}")


def validate_scheduler_inputs(
    snapshot: IntersectionSnapshot,
    phases: Sequence[PhaseDefinition],
    timestamp_sec: float,
) -> None:
    """Validate snapshot, phases, timestamp, and numeric lane metrics."""
    if not isinstance(snapshot, IntersectionSnapshot):
        raise SchedulerInputError("snapshot must be an IntersectionSnapshot instance")
    if not phases:
        raise SchedulerInputError("phases must be a non-empty sequence of PhaseDefinition")

    seen_ids = set()
    for phase in phases:
        if not phase.phase_id:
            raise SchedulerInputError("PhaseDefinition.phase_id cannot be empty")
        if phase.phase_id in seen_ids:
            raise SchedulerInputError(f"Duplicate phase_id in phases: {phase.phase_id}")
        seen_ids.add(phase.phase_id)

    _check_finite_non_negative(timestamp_sec, "timestamp_sec")

    for lane_id, st in snapshot.lane_states.items():
        if not isinstance(st, LaneState):
            raise SchedulerInputError(f"lane_states[{lane_id!r}] must be a LaneState")
        if st.current_occupancy_count < 0 or st.queued_count < 0:
            raise SchedulerInputError(
                f"Lane '{lane_id}' cannot have negative occupancy/queued counts"
            )
        _check_finite_non_negative(st.pcu_load, f"lane_states[{lane_id}].pcu_load")
        _check_finite_non_negative(st.queued_pcu, f"lane_states[{lane_id}].queued_pcu")
        _check_finite_non_negative(st.density_score, f"lane_states[{lane_id}].density_score")
        _check_finite_non_negative(
            st.queued_wait_time_sec, f"lane_states[{lane_id}].queued_wait_time_sec"
        )
        _check_finite_non_negative(st.aging_score, f"lane_states[{lane_id}].aging_score")
        _check_finite_non_negative(
            st.downstream_occupancy, f"lane_states[{lane_id}].downstream_occupancy"
        )
        _check_finite_non_negative(
            st.green_wave_bonus, f"lane_states[{lane_id}].green_wave_bonus"
        )
        if st.oldest_queued_arrival_sec is not None:
            _check_finite_non_negative(
                st.oldest_queued_arrival_sec,
                f"lane_states[{lane_id}].oldest_queued_arrival_sec",
            )


def aggregate_phase_demands(
    snapshot: IntersectionSnapshot,
    phases: Sequence[PhaseDefinition],
) -> List[PhaseDemand]:
    """Aggregate eligible incoming LaneStates per PhaseDefinition in deterministic order."""
    results: List[PhaseDemand] = []
    for idx, phase in enumerate(phases):
        approach_set = set(phase.approaches)
        eligible_lanes: List[LaneState] = []
        for lid in sorted(snapshot.lane_states.keys()):
            st = snapshot.lane_states[lid]
            if st.approach not in approach_set:
                continue
            if st.lane_role == LaneRole.INCOMING and st.scheduling_eligible:
                eligible_lanes.append(st)

        available_lanes = [st for st in eligible_lanes if st.observation_available]
        unavailable_ids = tuple(st.lane_id for st in eligible_lanes if not st.observation_available)
        eligible_ids = tuple(st.lane_id for st in eligible_lanes)

        if not available_lanes:
            results.append(
                PhaseDemand(
                    phase_id=phase.phase_id,
                    approaches=phase.approaches,
                    phase_order_idx=idx,
                    has_eligible_lanes=bool(eligible_lanes),
                    has_available_observation=False,
                    has_demand=False,
                    occupancy_count=0,
                    queued_count=0,
                    pcu_load=0.0,
                    queued_pcu=0.0,
                    max_density_score=0.0,
                    max_queued_wait_sec=0.0,
                    max_aging_score=0.0,
                    any_starvation_triggered=False,
                    oldest_queued_arrival_sec=None,
                    max_downstream_occupancy=0.0,
                    max_green_wave_bonus=0.0,
                    eligible_lane_ids=eligible_ids,
                    unavailable_lane_ids=unavailable_ids,
                )
            )
            continue

        occ = sum(st.current_occupancy_count for st in available_lanes)
        queued = sum(st.queued_count for st in available_lanes)
        pcu = sum(st.pcu_load for st in available_lanes)
        q_pcu = sum(st.queued_pcu for st in available_lanes)
        max_dens = max(st.density_score for st in available_lanes)
        max_wait = max(st.queued_wait_time_sec for st in available_lanes)
        max_aging = max(st.aging_score for st in available_lanes)
        starved = any(st.starvation_triggered for st in available_lanes)
        max_ds = max(st.downstream_occupancy for st in available_lanes)
        max_gw = max(st.green_wave_bonus for st in available_lanes)

        arrival_candidates = [
            st.oldest_queued_arrival_sec
            for st in available_lanes
            if st.oldest_queued_arrival_sec is not None and (st.queued_count > 0 or st.current_occupancy_count > 0)
        ]
        oldest_arrival = min(arrival_candidates) if arrival_candidates else None

        results.append(
            PhaseDemand(
                phase_id=phase.phase_id,
                approaches=phase.approaches,
                phase_order_idx=idx,
                has_eligible_lanes=True,
                has_available_observation=True,
                has_demand=(occ > 0 or queued > 0 or pcu > 0.0),
                occupancy_count=occ,
                queued_count=queued,
                pcu_load=pcu,
                queued_pcu=q_pcu,
                max_density_score=max_dens,
                max_queued_wait_sec=max_wait,
                max_aging_score=max_aging,
                any_starvation_triggered=starved,
                oldest_queued_arrival_sec=oldest_arrival,
                max_downstream_occupancy=max_ds,
                max_green_wave_bonus=max_gw,
                eligible_lane_ids=eligible_ids,
                unavailable_lane_ids=unavailable_ids,
            )
        )
    return results


def clamp_green_duration(duration_sec: float, timings: SignalTimingsConfig) -> float:
    """Clamp recommended green duration strictly within [min_green_sec, max_green_sec]."""
    return max(timings.min_green_sec, min(timings.max_green_sec, float(duration_sec)))


def resolve_fallback_phase(
    phases: Sequence[PhaseDefinition],
    current_phase_id: Optional[str],
) -> PhaseDefinition:
    """Return current_phase_id if valid in `phases`, otherwise the first configured phase."""
    if current_phase_id is not None:
        for phase in phases:
            if phase.phase_id == current_phase_id:
                return phase
    return phases[0]


def build_input_metrics_map(demands: Sequence[PhaseDemand]) -> Dict[str, Dict[str, object]]:
    """Convert aggregated PhaseDemands into a serializable dictionary keyed by phase_id."""
    return {d.phase_id: d.to_input_metrics() for d in demands}


class BaseScheduler(ABC):
    """Abstract base class for all Traffic Streamliner signal scheduling algorithms.

    Schedulers recommend a next `selected_phase_id` and `green_duration_sec` purely
    from standardized intersection telemetry. They never mutate traffic lights or
    bypass FSM yellow/all-red safety intervals.
    """

    @property
    @abstractmethod
    def algorithm(self) -> SchedulingAlgorithm:
        """Canonical SchedulingAlgorithm enum value."""

    @abstractmethod
    def select_phase(
        self,
        snapshot: IntersectionSnapshot,
        phases: Sequence[PhaseDefinition],
        current_phase_id: Optional[str],
        timestamp_sec: float,
        history: Optional[SchedulingHistory] = None,
    ) -> SchedulingDecision:
        """Recommend the next signal phase and green duration."""

    def reset(self) -> None:
        """Reset any internal scheduler state between independent simulation/test runs."""
        return None
