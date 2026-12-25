"""Common scheduler interface, phase aggregation, input validation, and shared utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import AbstractSet, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.config import SignalTimingsConfig
from traffic_streamliner.core.models import (
    Approach,
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)

VALID_APPROACHES: Set[str] = {a.value for a in Approach}


class SchedulerInputError(ValueError):
    """Raised when invalid, empty, inconsistent, or non-finite inputs are passed to a scheduler."""


class ObservationStatus(str, Enum):
    """Availability status of eligible incoming lanes belonging to a signal phase."""

    AVAILABLE = "available"
    CONFIRMED_EMPTY = "confirmed_empty"
    PARTIALLY_OBSERVED = "partially_observed"
    UNAVAILABLE = "unavailable"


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
    """Aggregated traffic demand across all eligible incoming lanes of one signal phase."""

    phase_id: str
    approaches: Tuple[str, ...]
    phase_order_idx: int
    has_eligible_lanes: bool
    observation_status: ObservationStatus
    has_available_observation: bool
    has_demand: bool
    is_blocked: bool
    occupancy_count: int
    queued_count: int
    pcu_load: float
    queued_pcu: float
    max_density_score: float
    max_queued_wait_sec: float
    max_oldest_queued_wait_sec: float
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
            "observation_status": self.observation_status.value,
            "observation_available": self.has_available_observation,
            "has_demand": self.has_demand,
            "is_blocked": self.is_blocked,
            "occupancy_count": self.occupancy_count,
            "queued_count": self.queued_count,
            "pcu_load": round(self.pcu_load, 4),
            "queued_pcu": round(self.queued_pcu, 4),
            "max_density_score": round(self.max_density_score, 4),
            "max_queued_wait_sec": round(self.max_queued_wait_sec, 4),
            "max_oldest_queued_wait_sec": round(self.max_oldest_queued_wait_sec, 4),
            "max_aging_score": round(self.max_aging_score, 4),
            "starvation_triggered": self.any_starvation_triggered,
            "oldest_queued_arrival_sec": self.oldest_queued_arrival_sec,
            "downstream_occupancy": round(self.max_downstream_occupancy, 4),
            "green_wave_bonus": round(self.max_green_wave_bonus, 4),
        }


def _check_finite_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchedulerInputError(f"Scheduler input '{name}' must be numeric, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise SchedulerInputError(f"Scheduler input '{name}' must be finite, got {value!r}")
    if fval < 0.0:
        raise SchedulerInputError(f"Scheduler input '{name}' cannot be negative, got {fval}")
    return fval


def _check_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchedulerInputError(
            f"Scheduler input '{name}' must be a non-negative integer, got {value!r}"
        )
    if value < 0:
        raise SchedulerInputError(f"Scheduler input '{name}' cannot be negative, got {value}")
    return value


def validate_scheduler_inputs(
    snapshot: IntersectionSnapshot,
    phases: Sequence[PhaseDefinition],
    timestamp_sec: float,
) -> None:
    """Strictly validate snapshot, phase definitions, timestamps, counts, and PCU consistency."""
    if not isinstance(snapshot, IntersectionSnapshot):
        raise SchedulerInputError("snapshot must be an IntersectionSnapshot instance")
    if not phases:
        raise SchedulerInputError("phases must be a non-empty sequence of PhaseDefinition")

    seen_ids: Set[str] = set()
    for phase in phases:
        if not isinstance(phase, PhaseDefinition) or not phase.phase_id:
            raise SchedulerInputError("Each phase must be a PhaseDefinition with non-empty phase_id")
        if phase.phase_id in seen_ids:
            raise SchedulerInputError(f"Duplicate phase_id in phases: {phase.phase_id}")
        seen_ids.add(phase.phase_id)

        if not phase.approaches:
            raise SchedulerInputError(f"Phase '{phase.phase_id}' must define at least one approach")
        if len(set(phase.approaches)) != len(phase.approaches):
            raise SchedulerInputError(
                f"Phase '{phase.phase_id}' contains duplicate approach identifiers: {phase.approaches}"
            )
        for app in phase.approaches:
            if app not in VALID_APPROACHES:
                raise SchedulerInputError(
                    f"Phase '{phase.phase_id}' contains invalid approach '{app}'; "
                    f"allowed: {sorted(VALID_APPROACHES)}"
                )
        if phase.phase_id in phase.conflicting_phases:
            raise SchedulerInputError(
                f"Phase '{phase.phase_id}' cannot list itself in conflicting_phases"
            )

    ts = _check_finite_non_negative(timestamp_sec, "timestamp_sec")

    for lane_id, st in snapshot.lane_states.items():
        if not isinstance(st, LaneState):
            raise SchedulerInputError(f"lane_states[{lane_id!r}] must be a LaneState")

        occ = _check_non_negative_int(
            st.current_occupancy_count, f"lane_states[{lane_id}].current_occupancy_count"
        )
        queued = _check_non_negative_int(
            st.queued_count, f"lane_states[{lane_id}].queued_count"
        )
        _check_non_negative_int(st.cumulative_count, f"lane_states[{lane_id}].cumulative_count")
        _check_non_negative_int(st.discharged_count, f"lane_states[{lane_id}].discharged_count")

        if queued > occ:
            raise SchedulerInputError(
                f"Lane '{lane_id}' queued_count ({queued}) cannot exceed current_occupancy_count ({occ})"
            )

        for vtype, vcount in st.vehicle_counts_by_type.items():
            _check_non_negative_int(
                vcount, f"lane_states[{lane_id}].vehicle_counts_by_type[{vtype}]"
            )

        pcu = _check_finite_non_negative(st.pcu_load, f"lane_states[{lane_id}].pcu_load")
        q_pcu = _check_finite_non_negative(st.queued_pcu, f"lane_states[{lane_id}].queued_pcu")
        if q_pcu > pcu + 1e-6:
            raise SchedulerInputError(
                f"Lane '{lane_id}' queued_pcu ({q_pcu}) cannot exceed pcu_load ({pcu})"
            )
        if queued == 0 and q_pcu > 1e-6:
            raise SchedulerInputError(
                f"Lane '{lane_id}' has queued_count=0 but non-zero queued_pcu ({q_pcu})"
            )
        if occ == 0 and pcu > 1e-6:
            raise SchedulerInputError(
                f"Lane '{lane_id}' has current_occupancy_count=0 but non-zero pcu_load ({pcu})"
            )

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
            arr_ts = _check_finite_non_negative(
                st.oldest_queued_arrival_sec,
                f"lane_states[{lane_id}].oldest_queued_arrival_sec",
            )
            if arr_ts > ts + 1e-9:
                raise SchedulerInputError(
                    f"Lane '{lane_id}' oldest_queued_arrival_sec ({arr_ts}) cannot be in the future "
                    f"relative to timestamp_sec ({ts})"
                )


def resolve_blocked_phases(
    snapshot: IntersectionSnapshot,
    blocked_phases: Optional[AbstractSet[str]] = None,
) -> Set[str]:
    """Combine snapshot-level and call-level blocked phase identifiers."""
    merged = set(snapshot.blocked_phases)
    if blocked_phases:
        merged.update(blocked_phases)
    return merged


def aggregate_phase_demands(
    snapshot: IntersectionSnapshot,
    phases: Sequence[PhaseDefinition],
    *,
    blocked_phases: Optional[AbstractSet[str]] = None,
) -> List[PhaseDemand]:
    """Aggregate eligible incoming LaneStates per PhaseDefinition in deterministic order."""
    blocked_set = resolve_blocked_phases(snapshot, blocked_phases)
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
        is_blocked = phase.phase_id in blocked_set

        if not available_lanes:
            results.append(
                PhaseDemand(
                    phase_id=phase.phase_id,
                    approaches=phase.approaches,
                    phase_order_idx=idx,
                    has_eligible_lanes=bool(eligible_lanes),
                    observation_status=ObservationStatus.UNAVAILABLE,
                    has_available_observation=False,
                    has_demand=False,
                    is_blocked=is_blocked,
                    occupancy_count=0,
                    queued_count=0,
                    pcu_load=0.0,
                    queued_pcu=0.0,
                    max_density_score=0.0,
                    max_queued_wait_sec=0.0,
                    max_oldest_queued_wait_sec=0.0,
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
        oldest_wait_candidates: List[float] = []
        for st in available_lanes:
            if st.oldest_queued_wait_sec is not None:
                oldest_wait_candidates.append(st.oldest_queued_wait_sec)
            elif st.measured_max_queued_wait_sec is not None:
                oldest_wait_candidates.append(st.measured_max_queued_wait_sec)
            elif st.estimated_max_queued_wait_sec is not None:
                oldest_wait_candidates.append(st.estimated_max_queued_wait_sec)
            elif st.oldest_queued_arrival_sec is not None and st.queued_count > 0:
                oldest_wait_candidates.append(max(0.0, snapshot.timestamp_sec - st.oldest_queued_arrival_sec))
            elif st.queued_wait_time_sec > 0.0:
                oldest_wait_candidates.append(st.queued_wait_time_sec)
        max_oldest_wait = max(oldest_wait_candidates) if oldest_wait_candidates else max_wait
        max_aging = max(st.aging_score for st in available_lanes)
        starved = any(st.starvation_triggered for st in available_lanes)
        max_ds = max(st.downstream_occupancy for st in available_lanes)
        max_gw = max(st.green_wave_bonus for st in available_lanes)
        has_demand = occ > 0 or queued > 0 or pcu > 0.0

        if unavailable_ids:
            obs_status = ObservationStatus.PARTIALLY_OBSERVED
        elif has_demand:
            obs_status = ObservationStatus.AVAILABLE
        else:
            obs_status = ObservationStatus.CONFIRMED_EMPTY

        arrival_candidates = [
            st.oldest_queued_arrival_sec
            for st in available_lanes
            if st.oldest_queued_arrival_sec is not None
            and (st.queued_count > 0 or st.current_occupancy_count > 0)
        ]
        oldest_arrival = min(arrival_candidates) if arrival_candidates else None

        results.append(
            PhaseDemand(
                phase_id=phase.phase_id,
                approaches=phase.approaches,
                phase_order_idx=idx,
                has_eligible_lanes=True,
                observation_status=obs_status,
                has_available_observation=True,
                has_demand=has_demand,
                is_blocked=is_blocked,
                occupancy_count=occ,
                queued_count=queued,
                pcu_load=pcu,
                queued_pcu=q_pcu,
                max_density_score=max_dens,
                max_queued_wait_sec=max_wait,
                max_oldest_queued_wait_sec=max_oldest_wait,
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


def summarize_availability_status(demands: Sequence[PhaseDemand]) -> str:
    """Summarize phase availability status for transparent idle/fallback decision messages."""
    unblocked = [d for d in demands if not d.is_blocked]
    if not unblocked:
        return "all phases are currently blocked"
    statuses = {d.observation_status for d in unblocked}
    if statuses == {ObservationStatus.UNAVAILABLE}:
        return "no available incoming lane observations"
    if ObservationStatus.PARTIALLY_OBSERVED in statuses or (
        ObservationStatus.UNAVAILABLE in statuses and ObservationStatus.CONFIRMED_EMPTY in statuses
    ):
        return "unblocked phases are either confirmed empty or unavailable/partially observed"
    return "all unblocked incoming phases confirmed empty"


def clamp_green_duration(duration_sec: float, timings: SignalTimingsConfig) -> float:
    """Clamp recommended green duration strictly within [min_green_sec, max_green_sec]."""
    return max(timings.min_green_sec, min(timings.max_green_sec, float(duration_sec)))


def resolve_fallback_phase(
    phases: Sequence[PhaseDefinition],
    current_phase_id: Optional[str],
    *,
    blocked_phases: Optional[AbstractSet[str]] = None,
    demands: Optional[Sequence[PhaseDemand]] = None,
) -> PhaseDefinition:
    """Select an unblocked fallback phase, preferring phases with sensed eligible incoming lanes.

    Tier order among unblocked phases when `demands` is supplied:
    1. Phases with `has_eligible_lanes and has_available_observation` (preferring `current_phase_id`).
    2. Phases with `has_eligible_lanes` even if currently unavailable.
    3. Any other unblocked phase (e.g., all phases lack eligible lanes).
    4. `phases[0]` if every phase is blocked.
    """
    blocked_set = blocked_phases or set()
    if demands is not None:
        demand_by_id = {d.phase_id: d for d in demands}
        tier1 = [
            p for p in phases
            if p.phase_id not in blocked_set
            and p.phase_id in demand_by_id
            and demand_by_id[p.phase_id].has_eligible_lanes
            and demand_by_id[p.phase_id].has_available_observation
        ]
        if tier1:
            for p in tier1:
                if p.phase_id == current_phase_id:
                    return p
            return tier1[0]
        tier2 = [
            p for p in phases
            if p.phase_id not in blocked_set
            and p.phase_id in demand_by_id
            and demand_by_id[p.phase_id].has_eligible_lanes
        ]
        if tier2:
            for p in tier2:
                if p.phase_id == current_phase_id:
                    return p
            return tier2[0]

    if current_phase_id is not None and current_phase_id not in blocked_set:
        for phase in phases:
            if phase.phase_id == current_phase_id:
                return phase
    for phase in phases:
        if phase.phase_id not in blocked_set:
            return phase
    return phases[0]


def has_sensed_unblocked_observations(demands: Sequence[PhaseDemand]) -> bool:
    """Return True if at least one unblocked phase has eligible available lane observations."""
    return any(
        (not d.is_blocked) and d.has_eligible_lanes and d.has_available_observation
        for d in demands
    )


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
        *,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> SchedulingDecision:
        """Recommend the next signal phase and green duration."""

    def reset(self) -> None:
        """Reset any internal scheduler state between independent simulation/test runs."""
        return None
