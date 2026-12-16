"""Deterministic starvation prevention, aging score computation, and priority monitoring.

Safety & Scope Notice:
- Research prototype & simulation component only.
- `max_wait_sec` (default 90.0s) is a priority intervention threshold, NOT a mathematical
  guarantee that no vehicle will ever wait longer than `max_wait_sec` (actual waiting
  time depends on demand, lane capacity, blocked downstream links, and FSM timing safety
  constraints such as `min_green_sec`, `max_green_sec`, `yellow_sec`, and `all_red_sec`).
- Monitors scheduling-eligible `LaneRole.INCOMING` lanes only.
- Never fabricates waiting times for unavailable observations, untracked CV detections,
  or missing arrival telemetry, and never counts unobserved occlusion gaps as verified
  stationary waiting time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import AbstractSet, Deque, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.config import VALID_STARVATION_MODES, StarvationConfig
from traffic_streamliner.core.models import (
    Approach,
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    MetricPrecision,
    PhaseDefinition,
    SourceType,
)

VALID_APPROACH_SET: Set[str] = {a.value for a in Approach}


class StarvationError(ValueError):
    """Base error raised for invalid StarvationMonitor configuration or inputs."""


class StarvationInputError(StarvationError):
    """Raised when non-finite, negative, non-monotonic, or inconsistent telemetry is passed."""


class StarvationResolutionStatus(str, Enum):
    """Explicit lifecycle status distinguishing active, unknown, resolved, and non-eligible states."""

    NONE = "none"
    ACTIVE_UNRESOLVED = "active_unresolved"
    UNKNOWN_OCCLUDED = "unknown_occluded"
    UNKNOWN_UNAVAILABLE = "unknown_unavailable"
    RESOLVED_QUEUE_CLEARED = "resolved_queue_cleared"
    RESOLVED_BELOW_THRESHOLD = "resolved_below_threshold"
    DISABLED = "disabled"
    NOT_ELIGIBLE = "not_eligible"


class StarvationEventType(str, Enum):
    """Meaningful transition event types emitted without per-tick duplication."""

    STARVATION_TRIGGERED = "starvation_triggered"
    STARVATION_OCCLUDED = "starvation_occluded"
    STARVATION_RESUMED = "starvation_resumed"
    STARVATION_BLOCKED = "starvation_blocked"
    STARVATION_UNBLOCKED = "starvation_unblocked"
    STARVATION_RESOLVED = "starvation_resolved"


@dataclass(frozen=True)
class LaneStarvationStatus:
    """Point-in-time starvation assessment for one intersection lane."""

    intersection_id: str
    lane_id: str
    approach: str
    phase_id: Optional[str]
    timestamp_sec: float
    oldest_queued_wait_sec: Optional[float]
    aging_score: float
    starvation_triggered: bool
    trigger_timestamp_sec: Optional[float]
    source_type: SourceType
    metric_precision: MetricPrecision
    blocked: bool
    resolution_status: StarvationResolutionStatus
    resolution_reason: str
    queued_count: int
    queued_pcu: float
    scheduling_eligible: bool
    observation_available: bool
    wait_basis: str = "unavailable"


@dataclass(frozen=True)
class StarvationEvent:
    """Audit event emitted strictly on meaningful starvation state transitions."""

    sequence_id: int
    event_type: StarvationEventType
    intersection_id: str
    lane_id: str
    approach: str
    phase_id: Optional[str]
    timestamp_sec: float
    oldest_queued_wait_sec: Optional[float]
    aging_score: float
    starvation_triggered: bool
    trigger_timestamp_sec: Optional[float]
    source_type: SourceType
    metric_precision: MetricPrecision
    blocked: bool
    resolution_status: StarvationResolutionStatus
    resolution_reason: str
    wait_basis: str = "unavailable"


@dataclass(frozen=True)
class IncrementalEventBatch:
    """Cursor-aware starvation event batch with explicit truncation & gap reporting."""

    events: List[StarvationEvent]
    next_cursor: int
    truncated: bool
    dropped_count: int
    earliest_retained_sequence_id: Optional[int]


@dataclass(frozen=True)
class StarvedPhaseRank:
    """Deterministic phase-level starvation ranking across eligible starved lanes."""

    phase_id: str
    approaches: Tuple[str, ...]
    max_oldest_queued_wait_sec: float
    max_aging_score: float
    total_queued_pcu: float
    blocked: bool
    starved_lane_ids: Tuple[str, ...]
    trigger_timestamp_sec: Optional[float]
    source_type: SourceType
    metric_precision: MetricPrecision


@dataclass(frozen=True)
class StarvationSummary:
    """Periodic summary of current monitor state across an intersection."""

    intersection_id: str
    timestamp_sec: float
    enabled: bool
    active_starved_lanes: Tuple[str, ...]
    occluded_starved_lanes: Tuple[str, ...]
    blocked_starved_lanes: Tuple[str, ...]
    unknown_observation_lanes: Tuple[str, ...]
    max_wait_observed_sec: Optional[float]
    total_events_recorded: int
    total_triggers: int = 0
    total_resolutions: int = 0
    total_occlusions: int = 0
    unresolved_episodes: int = 0


@dataclass(frozen=True)
class StarvationSnapshotResult:
    """Combined result containing structured statuses, rankings, transitions, and enriched snapshot."""

    intersection_id: str
    timestamp_sec: float
    enabled: bool
    lane_statuses: Dict[str, LaneStarvationStatus]
    starved_phase_ranking: List[StarvedPhaseRank]
    all_starved_phases_including_blocked: List[StarvedPhaseRank]
    new_events: List[StarvationEvent]
    enriched_snapshot: IntersectionSnapshot
    effective_blocked_phases: Tuple[str, ...] = ()


@dataclass
class _LaneEpisodeMemory:
    """Minimal per-lane episode memory retained across consecutive observations."""

    approach: str = ""
    phase_id: Optional[str] = None
    last_source_type: SourceType = SourceType.SIMULATION
    last_metric_precision: MetricPrecision = MetricPrecision.MEASURED
    last_eligible: bool = True
    active_episode: bool = False
    occluded: bool = False
    trigger_timestamp_sec: Optional[float] = None
    last_blocked: bool = False
    last_known_wait_sec: Optional[float] = None


def compute_aging_score(
    waiting_time_sec: float,
    max_wait_sec: float,
    aging_exponent: float,
) -> float:
    """Compute normalized [0.0, 1.0] aging score:

        aging_score = min(1.0, (waiting_time_sec / max_wait_sec) ** aging_exponent)
    """
    for val, name in (
        (waiting_time_sec, "waiting_time_sec"),
        (max_wait_sec, "max_wait_sec"),
        (aging_exponent, "aging_exponent"),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise StarvationInputError(f"'{name}' must be a finite number, got {val!r}")
    w = float(waiting_time_sec)
    m = float(max_wait_sec)
    exp = float(aging_exponent)
    if w < 0.0:
        raise StarvationInputError(f"waiting_time_sec cannot be negative, got {w}")
    if m <= 0.0:
        raise StarvationInputError(f"max_wait_sec must be > 0, got {m}")
    if exp <= 0.0:
        raise StarvationInputError(f"aging_exponent must be > 0, got {exp}")
    if w == 0.0:
        return 0.0
    return min(1.0, (w / m) ** exp)


def _validate_non_negative_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise StarvationInputError(f"'{name}' must be a non-negative int, got {val!r}")
    return val


def _validate_finite_non_negative(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise StarvationInputError(f"'{name}' must be finite numeric, got {val!r}")
    fval = float(val)
    if fval < 0.0:
        raise StarvationInputError(f"'{name}' cannot be negative, got {fval}")
    return fval


class StarvationMonitor:
    """Deterministic monitor for waiting-time aging and safe starvation priority intervention."""

    def __init__(
        self,
        intersection_id: str,
        starvation_config: StarvationConfig,
        *,
        phases: Optional[Sequence[PhaseDefinition]] = None,
        max_event_history: Optional[int] = 1000,
    ) -> None:
        if not intersection_id or not str(intersection_id).strip():
            raise StarvationError("intersection_id must be a non-empty string")
        self._validate_config(starvation_config)
        if phases is not None:
            self._validate_phases(phases)
        if max_event_history is not None:
            if isinstance(max_event_history, bool) or not isinstance(max_event_history, int) or max_event_history <= 0:
                raise StarvationError(
                    f"max_event_history must be a positive int or None, got {max_event_history!r}"
                )

        self._intersection_id = str(intersection_id)
        self._cfg = starvation_config
        self._phases: Optional[Tuple[PhaseDefinition, ...]] = tuple(phases) if phases is not None else None
        self._max_event_history = max_event_history

        self._last_timestamp_sec: Optional[float] = None
        self._episodes: Dict[str, _LaneEpisodeMemory] = {}
        self._latest_statuses: Dict[str, LaneStarvationStatus] = {}
        self._event_history: Deque[StarvationEvent] = deque(maxlen=max_event_history)
        self._event_seq: int = 0
        self._trigger_count: int = 0
        self._resolution_count: int = 0
        self._occlusion_count: int = 0
        self._resume_count: int = 0
        self._blocked_event_count: int = 0
        self._unblocked_event_count: int = 0

    @staticmethod
    def _validate_config(cfg: StarvationConfig) -> None:
        if not isinstance(cfg, StarvationConfig):
            raise StarvationError("starvation_config must be a StarvationConfig instance")
        if not isinstance(cfg.enabled, bool):
            raise StarvationError(f"starvation.enabled must be bool, got {cfg.enabled!r}")
        _validate_finite_non_negative(cfg.max_wait_sec, "starvation.max_wait_sec")
        if float(cfg.max_wait_sec) <= 0.0:
            raise StarvationError(f"starvation.max_wait_sec must be > 0, got {cfg.max_wait_sec!r}")
        _validate_finite_non_negative(cfg.aging_exponent, "starvation.aging_exponent")
        if float(cfg.aging_exponent) <= 0.0:
            raise StarvationError(f"starvation.aging_exponent must be > 0, got {cfg.aging_exponent!r}")
        if cfg.trigger_mode not in VALID_STARVATION_MODES:
            raise StarvationError(
                f"starvation.trigger_mode must be one of {sorted(VALID_STARVATION_MODES)}, got {cfg.trigger_mode!r}"
            )

    @staticmethod
    def _validate_phases(phases: Sequence[PhaseDefinition]) -> Dict[str, str]:
        if not phases:
            raise StarvationError("phases sequence cannot be empty when provided")
        seen_ids: Set[str] = set()
        seen_approaches: Dict[str, str] = {}
        for phase in phases:
            if not isinstance(phase, PhaseDefinition) or not phase.phase_id:
                raise StarvationError("All phases must be PhaseDefinition instances with non-empty phase_id")
            if phase.phase_id in seen_ids:
                raise StarvationError(f"Duplicate phase_id '{phase.phase_id}' in StarvationMonitor phases")
            seen_ids.add(phase.phase_id)
            if not phase.approaches:
                raise StarvationError(f"Phase '{phase.phase_id}' must define at least one approach")
            for app in phase.approaches:
                if app not in VALID_APPROACH_SET:
                    raise StarvationError(
                        f"Phase '{phase.phase_id}' contains invalid approach '{app}'; "
                        f"allowed: {sorted(VALID_APPROACH_SET)}"
                    )
                if app in seen_approaches:
                    raise StarvationError(
                        f"Approach '{app}' mapped to multiple phases ('{seen_approaches[app]}' and '{phase.phase_id}')"
                    )
                seen_approaches[app] = phase.phase_id
            if phase.phase_id in phase.conflicting_phases:
                raise StarvationError(f"Phase '{phase.phase_id}' cannot conflict with itself")
        for phase in phases:
            for cid in phase.conflicting_phases:
                if cid not in seen_ids:
                    raise StarvationError(f"Phase '{phase.phase_id}' references unknown conflict '{cid}'")
        return seen_approaches

    @classmethod
    def from_config(
        cls,
        intersection_id: str,
        starvation_config: StarvationConfig,
        *,
        phases: Optional[Sequence[PhaseDefinition]] = None,
        max_event_history: Optional[int] = 1000,
    ) -> "StarvationMonitor":
        return cls(
            intersection_id=intersection_id,
            starvation_config=starvation_config,
            phases=phases,
            max_event_history=max_event_history,
        )

    @property
    def intersection_id(self) -> str:
        return self._intersection_id

    @property
    def event_history(self) -> List[StarvationEvent]:
        return list(self._event_history)

    @property
    def total_event_count(self) -> int:
        return self._event_seq

    @property
    def total_trigger_count(self) -> int:
        return self._trigger_count

    @property
    def total_resolution_count(self) -> int:
        return self._resolution_count

    @property
    def total_occlusion_count(self) -> int:
        return self._occlusion_count

    @property
    def total_resume_count(self) -> int:
        return self._resume_count

    @property
    def total_blocked_event_count(self) -> int:
        return self._blocked_event_count

    @property
    def total_unblocked_event_count(self) -> int:
        return self._unblocked_event_count

    @property
    def unresolved_episode_count(self) -> int:
        return sum(1 for mem in self._episodes.values() if mem.active_episode)

    def get_event_batch_since(self, last_sequence_id: int = 0) -> IncrementalEventBatch:
        """Return events with `sequence_id > last_sequence_id` and explicit truncation/gap info."""
        if isinstance(last_sequence_id, bool) or not isinstance(last_sequence_id, int) or last_sequence_id < 0:
            raise StarvationInputError(
                f"last_sequence_id must be a non-negative integer, got {last_sequence_id!r}"
            )
        retained = list(self._event_history)
        earliest_seq = retained[0].sequence_id if retained else None
        truncated = False
        dropped_count = 0
        if self._event_seq > last_sequence_id:
            if earliest_seq is None:
                truncated = True
                dropped_count = self._event_seq - last_sequence_id
            elif last_sequence_id + 1 < earliest_seq:
                truncated = True
                dropped_count = earliest_seq - (last_sequence_id + 1)

        events = [ev for ev in retained if ev.sequence_id > last_sequence_id]
        return IncrementalEventBatch(
            events=events,
            next_cursor=self._event_seq,
            truncated=truncated,
            dropped_count=dropped_count,
            earliest_retained_sequence_id=earliest_seq,
        )

    def get_events_since(
        self,
        last_sequence_id: int = 0,
        *,
        raise_on_truncation: bool = False,
    ) -> Tuple[List[StarvationEvent], int]:
        """Return retained events with `sequence_id > last_sequence_id` and current cursor."""
        batch = self.get_event_batch_since(last_sequence_id)
        if raise_on_truncation and batch.truncated:
            raise StarvationInputError(
                f"Starvation event history truncated: cursor={last_sequence_id}, "
                f"earliest_retained={batch.earliest_retained_sequence_id}, dropped={batch.dropped_count}"
            )
        return batch.events, batch.next_cursor

    def reset(self) -> None:
        """Clear all tracked episodes, timestamps, statuses, and events for reproducible sessions."""
        self._last_timestamp_sec = None
        self._episodes.clear()
        self._latest_statuses.clear()
        self._event_history.clear()
        self._event_seq = 0
        self._trigger_count = 0
        self._resolution_count = 0
        self._occlusion_count = 0
        self._resume_count = 0
        self._blocked_event_count = 0
        self._unblocked_event_count = 0

    def _emit_event(
        self,
        event_type: StarvationEventType,
        status: LaneStarvationStatus,
        out_events: List[StarvationEvent],
    ) -> None:
        self._event_seq += 1
        if event_type == StarvationEventType.STARVATION_TRIGGERED:
            self._trigger_count += 1
        elif event_type == StarvationEventType.STARVATION_RESOLVED:
            self._resolution_count += 1
        elif event_type == StarvationEventType.STARVATION_OCCLUDED:
            self._occlusion_count += 1
        elif event_type == StarvationEventType.STARVATION_RESUMED:
            self._resume_count += 1
        elif event_type == StarvationEventType.STARVATION_BLOCKED:
            self._blocked_event_count += 1
        elif event_type == StarvationEventType.STARVATION_UNBLOCKED:
            self._unblocked_event_count += 1
        ev = StarvationEvent(
            sequence_id=self._event_seq,
            event_type=event_type,
            intersection_id=status.intersection_id,
            lane_id=status.lane_id,
            approach=status.approach,
            phase_id=status.phase_id,
            timestamp_sec=status.timestamp_sec,
            oldest_queued_wait_sec=status.oldest_queued_wait_sec,
            aging_score=status.aging_score,
            starvation_triggered=status.starvation_triggered,
            trigger_timestamp_sec=status.trigger_timestamp_sec,
            source_type=status.source_type,
            metric_precision=status.metric_precision,
            blocked=status.blocked,
            resolution_status=status.resolution_status,
            resolution_reason=status.resolution_reason,
            wait_basis=status.wait_basis,
        )
        self._event_history.append(ev)
        out_events.append(ev)

    @staticmethod
    def _validate_lane_state(lane_id: str, st: LaneState, snapshot_ts: float) -> None:
        if not isinstance(st, LaneState):
            raise StarvationInputError(f"lane_states[{lane_id!r}] must be a LaneState instance")
        if st.approach not in VALID_APPROACH_SET:
            raise StarvationInputError(
                f"Lane '{lane_id}' has invalid approach '{st.approach}'; allowed: {sorted(VALID_APPROACH_SET)}"
            )
        occ = _validate_non_negative_int(st.current_occupancy_count, f"lane_states[{lane_id}].current_occupancy_count")
        queued = _validate_non_negative_int(st.queued_count, f"lane_states[{lane_id}].queued_count")
        _validate_non_negative_int(st.cumulative_count, f"lane_states[{lane_id}].cumulative_count")
        _validate_non_negative_int(st.discharged_count, f"lane_states[{lane_id}].discharged_count")
        if queued > occ:
            raise StarvationInputError(
                f"Lane '{lane_id}' queued_count ({queued}) cannot exceed current_occupancy_count ({occ})"
            )
        pcu = _validate_finite_non_negative(st.pcu_load, f"lane_states[{lane_id}].pcu_load")
        q_pcu = _validate_finite_non_negative(st.queued_pcu, f"lane_states[{lane_id}].queued_pcu")
        if q_pcu > pcu + 1e-6:
            raise StarvationInputError(f"Lane '{lane_id}' queued_pcu ({q_pcu}) cannot exceed pcu_load ({pcu})")
        if queued == 0 and q_pcu > 1e-6:
            raise StarvationInputError(f"Lane '{lane_id}' has queued_count=0 but non-zero queued_pcu ({q_pcu})")
        if occ == 0 and pcu > 1e-6:
            raise StarvationInputError(f"Lane '{lane_id}' has occupancy=0 but non-zero pcu_load ({pcu})")

        _validate_finite_non_negative(st.queued_wait_time_sec, f"lane_states[{lane_id}].queued_wait_time_sec")
        if st.measured_max_queued_wait_sec is not None:
            _validate_finite_non_negative(
                st.measured_max_queued_wait_sec, f"lane_states[{lane_id}].measured_max_queued_wait_sec"
            )
        if st.measured_avg_queued_wait_sec is not None:
            _validate_finite_non_negative(
                st.measured_avg_queued_wait_sec, f"lane_states[{lane_id}].measured_avg_queued_wait_sec"
            )
        if st.estimated_max_queued_wait_sec is not None:
            _validate_finite_non_negative(
                st.estimated_max_queued_wait_sec, f"lane_states[{lane_id}].estimated_max_queued_wait_sec"
            )
        if st.oldest_queued_wait_sec is not None:
            _validate_finite_non_negative(
                st.oldest_queued_wait_sec, f"lane_states[{lane_id}].oldest_queued_wait_sec"
            )
        if st.oldest_queued_arrival_sec is not None:
            arr_ts = _validate_finite_non_negative(
                st.oldest_queued_arrival_sec, f"lane_states[{lane_id}].oldest_queued_arrival_sec"
            )
            if arr_ts > snapshot_ts + 1e-9:
                raise StarvationInputError(
                    f"Lane '{lane_id}' oldest_queued_arrival_sec ({arr_ts}) cannot be in the future "
                    f"relative to snapshot timestamp ({snapshot_ts})"
                )

    @staticmethod
    def _extract_oldest_queued_wait(st: LaneState, snapshot_ts: float) -> Tuple[Optional[float], str, str]:
        """Extract `(wait_sec, resolution_note, wait_basis)` without fabricating or counting unobserved gaps.

        Rules:
        - `observation_available == False`: `(None, "observation_unavailable", "unavailable")`.
        - `queued_count == 0`: `(0.0, "empty_queue", "empty_queue")`.
        - Simulation (`SourceType.SIMULATION` / `MEASURED`):
          uses ONLY `measured_max_queued_wait_sec` (`wait_basis="measured_oldest_wait"`) or
          `timestamp_sec - oldest_queued_arrival_sec` (`wait_basis="measured_oldest_arrival"`).
          Never substitutes `measured_avg_queued_wait_sec`, travel time, or signal red duration.
        - Video (`SourceType.VIDEO` / `ESTIMATED`):
          1. Prefer `estimated_max_queued_wait_sec` (verified stationary duration, excluding
             unobserved occlusion intervals): `wait_basis="verified_stationary_duration"`.
          2. Else if `queued_wait_time_sec > 0.0` (verified stationary duration): `wait_basis="verified_stationary_duration"`.
          3. Else if `oldest_queued_arrival_sec is not None`: `wait_basis="elapsed_since_estimated_arrival"`.
          4. Else: `(None, "missing_video_arrival_or_untracked", "unavailable")`.
        """
        if not st.observation_available:
            return None, "observation_unavailable", "unavailable"
        if st.queued_count == 0:
            return 0.0, "empty_queue", "empty_queue"

        if st.source_type == SourceType.SIMULATION or st.metric_precision == MetricPrecision.MEASURED:
            if st.measured_max_queued_wait_sec is not None:
                return float(st.measured_max_queued_wait_sec), "measured_max_queued_wait", "measured_oldest_wait"
            if st.oldest_queued_arrival_sec is not None:
                return max(0.0, snapshot_ts - float(st.oldest_queued_arrival_sec)), "measured_oldest_arrival", "measured_oldest_wait"
            return None, "missing_measured_oldest_wait", "unavailable"

        # Video-derived (ESTIMATED): prefer verified stationary duration over raw arrival elapsed
        if st.estimated_max_queued_wait_sec is not None:
            return (
                float(st.estimated_max_queued_wait_sec),
                "estimated_verified_stationary_duration",
                "verified_stationary_duration",
            )
        if st.queued_wait_time_sec > 0.0:
            return (
                float(st.queued_wait_time_sec),
                "estimated_tracked_stationary_duration",
                "verified_stationary_duration",
            )
        if st.oldest_queued_arrival_sec is not None:
            return (
                max(0.0, snapshot_ts - float(st.oldest_queued_arrival_sec)),
                "estimated_elapsed_since_arrival",
                "elapsed_since_estimated_arrival",
            )
        return None, "missing_video_arrival_or_untracked", "unavailable"

    def _resolve_phase_map(self, phases: Optional[Sequence[PhaseDefinition]]) -> Dict[str, str]:
        """Validate phase definitions and map approach identifier -> phase_id."""
        if phases is not None:
            return self._validate_phases(phases)
        if self._phases is not None:
            return self._validate_phases(self._phases)
        return {}

    def evaluate_snapshot(
        self,
        snapshot: IntersectionSnapshot,
        *,
        phases: Optional[Sequence[PhaseDefinition]] = None,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> StarvationSnapshotResult:
        """Evaluate starvation across eligible incoming lanes and return an enriched snapshot copy.

        Does not mutate the input `snapshot` or its original `LaneState` objects.
        Propagates `effective_blocked_phases` and `oldest_queued_wait_sec` onto `enriched_snapshot`,
        and retains unknown/occluded status if a previously monitored eligible lane is omitted.
        """
        if not isinstance(snapshot, IntersectionSnapshot):
            raise StarvationInputError("snapshot must be an IntersectionSnapshot instance")
        if snapshot.intersection_id != self._intersection_id:
            raise StarvationInputError(
                f"Snapshot intersection_id '{snapshot.intersection_id}' does not match "
                f"StarvationMonitor intersection_id '{self._intersection_id}'"
            )
        ts = _validate_finite_non_negative(snapshot.timestamp_sec, "snapshot.timestamp_sec")
        if self._last_timestamp_sec is not None and ts < self._last_timestamp_sec - 1e-9:
            raise StarvationInputError(
                f"Non-monotonic snapshot timestamp {ts:.4f}s < previous {self._last_timestamp_sec:.4f}s"
            )
        ts = max(ts, self._last_timestamp_sec) if self._last_timestamp_sec is not None else ts

        active_phases = tuple(phases) if phases is not None else self._phases
        approach_to_phase = self._resolve_phase_map(active_phases)
        valid_phase_ids: Optional[Set[str]] = (
            {p.phase_id for p in active_phases} if active_phases is not None else None
        )

        blocked_set: Set[str] = set(snapshot.blocked_phases)
        if blocked_phases is not None:
            blocked_set.update(blocked_phases)
        if valid_phase_ids is not None:
            unknown_blocked = blocked_set - valid_phase_ids
            if unknown_blocked:
                raise StarvationInputError(
                    f"Unknown phase identifier(s) in blocked_phases: {sorted(unknown_blocked)}"
                )

        for lane_id, st in snapshot.lane_states.items():
            self._validate_lane_state(lane_id, st, ts)
            if (
                approach_to_phase
                and st.lane_role == LaneRole.INCOMING
                and st.scheduling_eligible
                and st.approach not in approach_to_phase
            ):
                raise StarvationInputError(
                    f"Eligible incoming lane '{lane_id}' (approach='{st.approach}') has no mapped phase"
                )

        effective_blocked = tuple(sorted(blocked_set))
        self._last_timestamp_sec = ts
        new_events: List[StarvationEvent] = []
        statuses: Dict[str, LaneStarvationStatus] = {}
        enriched_lanes: Dict[str, LaneState] = {}

        for lane_id in sorted(snapshot.lane_states.keys()):
            st = snapshot.lane_states[lane_id]
            phase_id = approach_to_phase.get(st.approach)
            is_eligible = st.lane_role == LaneRole.INCOMING and st.scheduling_eligible
            is_blocked = phase_id is not None and phase_id in blocked_set
            mem = self._episodes.setdefault(lane_id, _LaneEpisodeMemory())
            mem.approach = st.approach
            mem.phase_id = phase_id
            mem.last_source_type = st.source_type
            mem.last_metric_precision = st.metric_precision
            mem.last_eligible = is_eligible

            if not is_eligible:
                status = LaneStarvationStatus(
                    intersection_id=self._intersection_id,
                    lane_id=lane_id,
                    approach=st.approach,
                    phase_id=phase_id,
                    timestamp_sec=ts,
                    oldest_queued_wait_sec=None,
                    aging_score=0.0,
                    starvation_triggered=False,
                    trigger_timestamp_sec=None,
                    source_type=st.source_type,
                    metric_precision=st.metric_precision,
                    blocked=is_blocked,
                    resolution_status=StarvationResolutionStatus.NOT_ELIGIBLE,
                    resolution_reason=f"lane_role_{st.lane_role.value}_ineligible",
                    queued_count=st.queued_count if st.observation_available else 0,
                    queued_pcu=st.queued_pcu if st.observation_available else 0.0,
                    scheduling_eligible=False,
                    observation_available=st.observation_available,
                    wait_basis="not_eligible",
                )
                statuses[lane_id] = status
                enriched_lanes[lane_id] = replace(
                    st,
                    aging_score=0.0,
                    starvation_triggered=False,
                    oldest_queued_wait_sec=None,
                )
                continue

            if not self._cfg.enabled:
                wait_val, _, w_basis = self._extract_oldest_queued_wait(st, ts)
                mem.active_episode = False
                mem.occluded = False
                mem.trigger_timestamp_sec = None
                mem.last_blocked = is_blocked
                status = LaneStarvationStatus(
                    intersection_id=self._intersection_id,
                    lane_id=lane_id,
                    approach=st.approach,
                    phase_id=phase_id,
                    timestamp_sec=ts,
                    oldest_queued_wait_sec=wait_val,
                    aging_score=0.0,
                    starvation_triggered=False,
                    trigger_timestamp_sec=None,
                    source_type=st.source_type,
                    metric_precision=st.metric_precision,
                    blocked=is_blocked,
                    resolution_status=StarvationResolutionStatus.DISABLED,
                    resolution_reason="starvation_disabled_by_config",
                    queued_count=st.queued_count if st.observation_available else 0,
                    queued_pcu=st.queued_pcu if st.observation_available else 0.0,
                    scheduling_eligible=True,
                    observation_available=st.observation_available,
                    wait_basis=w_basis,
                )
                statuses[lane_id] = status
                enriched_lanes[lane_id] = replace(
                    st,
                    aging_score=0.0,
                    starvation_triggered=False,
                    oldest_queued_wait_sec=wait_val,
                )
                continue

            wait_sec, wait_note, wait_basis = self._extract_oldest_queued_wait(st, ts)

            if wait_sec is None:
                if mem.active_episode:
                    was_occluded = mem.occluded
                    mem.occluded = True
                    status = LaneStarvationStatus(
                        intersection_id=self._intersection_id,
                        lane_id=lane_id,
                        approach=st.approach,
                        phase_id=phase_id,
                        timestamp_sec=ts,
                        oldest_queued_wait_sec=None,
                        aging_score=0.0,
                        starvation_triggered=False,
                        trigger_timestamp_sec=mem.trigger_timestamp_sec,
                        source_type=st.source_type,
                        metric_precision=st.metric_precision,
                        blocked=is_blocked,
                        resolution_status=StarvationResolutionStatus.UNKNOWN_OCCLUDED,
                        resolution_reason=f"active_starvation_unverified_due_to_{wait_note}",
                        queued_count=st.queued_count if st.observation_available else 0,
                        queued_pcu=st.queued_pcu if st.observation_available else 0.0,
                        scheduling_eligible=True,
                        observation_available=st.observation_available,
                        wait_basis=wait_basis,
                    )
                    if not was_occluded:
                        self._emit_event(StarvationEventType.STARVATION_OCCLUDED, status, new_events)
                    mem.last_blocked = is_blocked
                else:
                    status = LaneStarvationStatus(
                        intersection_id=self._intersection_id,
                        lane_id=lane_id,
                        approach=st.approach,
                        phase_id=phase_id,
                        timestamp_sec=ts,
                        oldest_queued_wait_sec=None,
                        aging_score=0.0,
                        starvation_triggered=False,
                        trigger_timestamp_sec=None,
                        source_type=st.source_type,
                        metric_precision=st.metric_precision,
                        blocked=is_blocked,
                        resolution_status=StarvationResolutionStatus.UNKNOWN_UNAVAILABLE,
                        resolution_reason=wait_note,
                        queued_count=st.queued_count if st.observation_available else 0,
                        queued_pcu=st.queued_pcu if st.observation_available else 0.0,
                        scheduling_eligible=True,
                        observation_available=st.observation_available,
                        wait_basis=wait_basis,
                    )
                statuses[lane_id] = status
                enriched_lanes[lane_id] = replace(
                    st,
                    aging_score=0.0,
                    starvation_triggered=False,
                    oldest_queued_wait_sec=None,
                )
                continue

            has_queue = st.queued_count > 0
            aging = compute_aging_score(wait_sec, self._cfg.max_wait_sec, self._cfg.aging_exponent) if has_queue else 0.0
            threshold_reached = has_queue and (wait_sec + 1e-9 >= self._cfg.max_wait_sec)

            if threshold_reached:
                was_active = mem.active_episode
                was_occluded = mem.occluded
                prev_blocked = mem.last_blocked
                if not was_active:
                    mem.active_episode = True
                    mem.trigger_timestamp_sec = ts
                mem.occluded = False
                mem.last_known_wait_sec = wait_sec
                mem.last_blocked = is_blocked

                reason = (
                    "blocked_phase_starved_waiting"
                    if is_blocked
                    else f"oldest_queued_wait_{wait_sec:.2f}s_ge_max_wait_{self._cfg.max_wait_sec:.1f}s"
                )
                status = LaneStarvationStatus(
                    intersection_id=self._intersection_id,
                    lane_id=lane_id,
                    approach=st.approach,
                    phase_id=phase_id,
                    timestamp_sec=ts,
                    oldest_queued_wait_sec=wait_sec,
                    aging_score=aging,
                    starvation_triggered=True,
                    trigger_timestamp_sec=mem.trigger_timestamp_sec,
                    source_type=st.source_type,
                    metric_precision=st.metric_precision,
                    blocked=is_blocked,
                    resolution_status=StarvationResolutionStatus.ACTIVE_UNRESOLVED,
                    resolution_reason=reason,
                    queued_count=st.queued_count,
                    queued_pcu=st.queued_pcu,
                    scheduling_eligible=True,
                    observation_available=True,
                    wait_basis=wait_basis,
                )

                if not was_active:
                    self._emit_event(StarvationEventType.STARVATION_TRIGGERED, status, new_events)
                elif was_occluded:
                    self._emit_event(StarvationEventType.STARVATION_RESUMED, status, new_events)
                if was_active and is_blocked != prev_blocked:
                    self._emit_event(
                        StarvationEventType.STARVATION_BLOCKED if is_blocked else StarvationEventType.STARVATION_UNBLOCKED,
                        status,
                        new_events,
                    )

                statuses[lane_id] = status
                enriched_lanes[lane_id] = replace(
                    st,
                    oldest_queued_wait_sec=wait_sec,
                    aging_score=aging,
                    starvation_triggered=True,
                )
            else:
                if mem.active_episode:
                    prev_trigger = mem.trigger_timestamp_sec
                    res_status = (
                        StarvationResolutionStatus.RESOLVED_QUEUE_CLEARED
                        if not has_queue
                        else StarvationResolutionStatus.RESOLVED_BELOW_THRESHOLD
                    )
                    res_reason = (
                        "verified_queued_demand_cleared"
                        if not has_queue
                        else f"oldest_queued_wait_{wait_sec:.2f}s_below_max_wait_{self._cfg.max_wait_sec:.1f}s"
                    )
                    mem.active_episode = False
                    mem.occluded = False
                    mem.trigger_timestamp_sec = None
                    mem.last_blocked = is_blocked
                    mem.last_known_wait_sec = wait_sec
                    status = LaneStarvationStatus(
                        intersection_id=self._intersection_id,
                        lane_id=lane_id,
                        approach=st.approach,
                        phase_id=phase_id,
                        timestamp_sec=ts,
                        oldest_queued_wait_sec=wait_sec,
                        aging_score=aging,
                        starvation_triggered=False,
                        trigger_timestamp_sec=prev_trigger,
                        source_type=st.source_type,
                        metric_precision=st.metric_precision,
                        blocked=is_blocked,
                        resolution_status=res_status,
                        resolution_reason=res_reason,
                        queued_count=st.queued_count,
                        queued_pcu=st.queued_pcu,
                        scheduling_eligible=True,
                        observation_available=True,
                        wait_basis=wait_basis,
                    )
                    self._emit_event(StarvationEventType.STARVATION_RESOLVED, status, new_events)
                else:
                    mem.last_blocked = is_blocked
                    mem.last_known_wait_sec = wait_sec
                    status = LaneStarvationStatus(
                        intersection_id=self._intersection_id,
                        lane_id=lane_id,
                        approach=st.approach,
                        phase_id=phase_id,
                        timestamp_sec=ts,
                        oldest_queued_wait_sec=wait_sec,
                        aging_score=aging,
                        starvation_triggered=False,
                        trigger_timestamp_sec=None,
                        source_type=st.source_type,
                        metric_precision=st.metric_precision,
                        blocked=is_blocked,
                        resolution_status=StarvationResolutionStatus.NONE,
                        resolution_reason=wait_note,
                        queued_count=st.queued_count,
                        queued_pcu=st.queued_pcu,
                        scheduling_eligible=True,
                        observation_available=True,
                        wait_basis=wait_basis,
                    )

                statuses[lane_id] = status
                enriched_lanes[lane_id] = replace(
                    st,
                    oldest_queued_wait_sec=wait_sec if has_queue else 0.0,
                    aging_score=aging,
                    starvation_triggered=False,
                )

        # Handle previously monitored eligible lanes omitted from this snapshot (never silently drop!)
        for missing_lane_id in sorted(set(self._episodes.keys()) - set(snapshot.lane_states.keys())):
            mem = self._episodes[missing_lane_id]
            if not mem.last_eligible:
                continue
            m_phase_id = approach_to_phase.get(mem.approach, mem.phase_id)
            m_blocked = m_phase_id is not None and m_phase_id in blocked_set
            if mem.active_episode:
                was_occluded = mem.occluded
                mem.occluded = True
                status = LaneStarvationStatus(
                    intersection_id=self._intersection_id,
                    lane_id=missing_lane_id,
                    approach=mem.approach,
                    phase_id=m_phase_id,
                    timestamp_sec=ts,
                    oldest_queued_wait_sec=None,
                    aging_score=0.0,
                    starvation_triggered=False,
                    trigger_timestamp_sec=mem.trigger_timestamp_sec,
                    source_type=mem.last_source_type,
                    metric_precision=mem.last_metric_precision,
                    blocked=m_blocked,
                    resolution_status=StarvationResolutionStatus.UNKNOWN_OCCLUDED,
                    resolution_reason="lane_missing_from_snapshot_preserving_starvation_episode",
                    queued_count=0,
                    queued_pcu=0.0,
                    scheduling_eligible=True,
                    observation_available=False,
                    wait_basis="unavailable",
                )
                if not was_occluded:
                    self._emit_event(StarvationEventType.STARVATION_OCCLUDED, status, new_events)
                mem.last_blocked = m_blocked
            else:
                status = LaneStarvationStatus(
                    intersection_id=self._intersection_id,
                    lane_id=missing_lane_id,
                    approach=mem.approach,
                    phase_id=m_phase_id,
                    timestamp_sec=ts,
                    oldest_queued_wait_sec=None,
                    aging_score=0.0,
                    starvation_triggered=False,
                    trigger_timestamp_sec=None,
                    source_type=mem.last_source_type,
                    metric_precision=mem.last_metric_precision,
                    blocked=m_blocked,
                    resolution_status=StarvationResolutionStatus.UNKNOWN_UNAVAILABLE,
                    resolution_reason="lane_missing_from_snapshot",
                    queued_count=0,
                    queued_pcu=0.0,
                    scheduling_eligible=True,
                    observation_available=False,
                    wait_basis="unavailable",
                )
            statuses[missing_lane_id] = status

        self._latest_statuses = statuses
        all_ranks = self._build_phase_rankings(statuses, active_phases, include_blocked=True)
        unblocked_ranks = [r for r in all_ranks if not r.blocked]

        enriched_snapshot = replace(
            snapshot,
            lane_states=enriched_lanes,
            blocked_phases=effective_blocked,
        )

        return StarvationSnapshotResult(
            intersection_id=self._intersection_id,
            timestamp_sec=ts,
            enabled=self._cfg.enabled,
            lane_statuses=statuses,
            starved_phase_ranking=unblocked_ranks,
            all_starved_phases_including_blocked=all_ranks,
            new_events=new_events,
            enriched_snapshot=enriched_snapshot,
            effective_blocked_phases=effective_blocked,
        )

    def _build_phase_rankings(
        self,
        statuses: Dict[str, LaneStarvationStatus],
        phases: Optional[Sequence[PhaseDefinition]],
        *,
        include_blocked: bool,
    ) -> List[StarvedPhaseRank]:
        if not phases:
            return []
        ranks: List[StarvedPhaseRank] = []
        for phase in phases:
            starved_lanes = [
                statuses[lid]
                for lid in sorted(statuses.keys())
                if statuses[lid].approach in phase.approaches
                and statuses[lid].scheduling_eligible
                and statuses[lid].starvation_triggered
            ]
            if not starved_lanes:
                continue
            blocked = any(s.blocked for s in starved_lanes)
            if blocked and not include_blocked:
                continue

            max_wait = max(s.oldest_queued_wait_sec or 0.0 for s in starved_lanes)
            max_aging = max(s.aging_score for s in starved_lanes)
            total_q_pcu = sum(s.queued_pcu for s in starved_lanes)
            earliest_triggers = [s.trigger_timestamp_sec for s in starved_lanes if s.trigger_timestamp_sec is not None]
            trig_ts = min(earliest_triggers) if earliest_triggers else None
            precision = (
                MetricPrecision.ESTIMATED
                if any(s.metric_precision == MetricPrecision.ESTIMATED for s in starved_lanes)
                else starved_lanes[0].metric_precision
            )
            ranks.append(
                StarvedPhaseRank(
                    phase_id=phase.phase_id,
                    approaches=phase.approaches,
                    max_oldest_queued_wait_sec=max_wait,
                    max_aging_score=max_aging,
                    total_queued_pcu=total_q_pcu,
                    blocked=blocked,
                    starved_lane_ids=tuple(s.lane_id for s in starved_lanes),
                    trigger_timestamp_sec=trig_ts,
                    source_type=starved_lanes[0].source_type,
                    metric_precision=precision,
                )
            )

        ranks.sort(
            key=lambda r: (
                -r.max_oldest_queued_wait_sec,
                -r.max_aging_score,
                -r.total_queued_pcu,
                r.trigger_timestamp_sec if r.trigger_timestamp_sec is not None else float("inf"),
                r.phase_id,
            )
        )
        return ranks

    def rank_starved_phases(
        self,
        phases: Optional[Sequence[PhaseDefinition]] = None,
        *,
        include_blocked: bool = False,
    ) -> List[StarvedPhaseRank]:
        """Return deterministically ranked starved phases from the most recent evaluation."""
        active_phases = tuple(phases) if phases is not None else self._phases
        return self._build_phase_rankings(self._latest_statuses, active_phases, include_blocked=include_blocked)

    def get_summary(self) -> StarvationSummary:
        """Return a periodic summary snapshot of current monitor status."""
        active = tuple(
            lid for lid, st in sorted(self._latest_statuses.items())
            if st.resolution_status == StarvationResolutionStatus.ACTIVE_UNRESOLVED
        )
        occluded = tuple(
            lid for lid, st in sorted(self._latest_statuses.items())
            if st.resolution_status == StarvationResolutionStatus.UNKNOWN_OCCLUDED
        )
        blocked = tuple(
            lid for lid, st in sorted(self._latest_statuses.items())
            if st.starvation_triggered and st.blocked
        )
        unknown = tuple(
            lid for lid, st in sorted(self._latest_statuses.items())
            if st.resolution_status in {
                StarvationResolutionStatus.UNKNOWN_OCCLUDED,
                StarvationResolutionStatus.UNKNOWN_UNAVAILABLE,
            }
        )
        waits = [
            st.oldest_queued_wait_sec
            for st in self._latest_statuses.values()
            if st.oldest_queued_wait_sec is not None and st.scheduling_eligible
        ]
        return StarvationSummary(
            intersection_id=self._intersection_id,
            timestamp_sec=self._last_timestamp_sec or 0.0,
            enabled=self._cfg.enabled,
            active_starved_lanes=active,
            occluded_starved_lanes=occluded,
            blocked_starved_lanes=blocked,
            unknown_observation_lanes=unknown,
            max_wait_observed_sec=max(waits) if waits else None,
            total_events_recorded=self._event_seq,
            total_triggers=self._trigger_count,
            total_resolutions=self._resolution_count,
            total_occlusions=self._occlusion_count,
            unresolved_episodes=self.unresolved_episode_count,
        )
