"""Deterministic simulation-only traffic signal Finite State Machine (FSM) controller.

Safety & Scope Notice:
- Research prototype & simulation FSM only; cannot interact with physical road signals.
- Independent of computer vision (`vision/`) and individual scheduler internals.
- Enforces `GREEN -> YELLOW -> ALL_RED -> GREEN` clearance sequences, minimum green
  (except documented active-phase blockage clearance), maximum continuous green,
  symmetric conflict matrix invariants, and explicit blocked-phase restrictions without
  using wall-clock timing or `time.sleep()`.

Decision Cadence & Green Commitment Policy:
- Baseline non-preemptive (`GreenCommitmentPolicy.NON_PREEMPTIVE` +
  `SchedulingCadence.ON_PHASE_BOUNDARY`): once `GREEN` starts with a committed duration
  (e.g., Fixed-Time `30.0s` or Round Robin `20.0s`), new recommendations queue as pending
  until the committed interval expires rather than being shortened to `min_green_sec`.
- Adaptive early switch (`GreenCommitmentPolicy.EARLY_SWITCH_AFTER_MIN_GREEN` +
  `SchedulingCadence.ADAPTIVE_INTERVAL`): after `min_green_sec` elapses, a recommendation
  for a different phase may preempt the remaining green allocation cleanly via `YELLOW -> ALL_RED`.
- `GreenCommitmentPolicy.AUTO` (default): automatically selects `NON_PREEMPTIVE` for
  `FIXED_TIME` and `ROUND_ROBIN`, and `EARLY_SWITCH_AFTER_MIN_GREEN` for `FCFS`,
  `PRIORITY`, and `HYBRID`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import AbstractSet, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.config import SignalControlConfig, SignalTimingsConfig
from traffic_streamliner.core.models import (
    Approach,
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    SchedulingDecision,
    SignalLight,
)

ALL_APPROACHES: Tuple[str, ...] = tuple(a.value for a in Approach)


class GreenCommitmentPolicy(str, Enum):
    """Controls whether a committed GREEN interval may end early on differing advice."""

    AUTO = "auto"
    NON_PREEMPTIVE = "non_preemptive"
    EARLY_SWITCH_AFTER_MIN_GREEN = "early_switch_after_min_green"


class SchedulingCadence(str, Enum):
    """Defines when a closed-loop simulation should query the active scheduler."""

    ON_PHASE_BOUNDARY = "on_phase_boundary"
    ADAPTIVE_INTERVAL = "adaptive_interval"


def default_cadence_for_algorithm(algorithm: SchedulingAlgorithm) -> SchedulingCadence:
    """Return the canonical decision cadence for baseline vs adaptive schedulers."""
    if algorithm in {SchedulingAlgorithm.FIXED_TIME, SchedulingAlgorithm.ROUND_ROBIN}:
        return SchedulingCadence.ON_PHASE_BOUNDARY
    return SchedulingCadence.ADAPTIVE_INTERVAL


class ControllerError(ValueError):
    """Base error raised for invalid signal controller configuration or transitions."""


class ControllerInputError(ControllerError):
    """Raised when invalid timestamps, recommendations, or blocked phases are supplied."""


class ConflictInvariantError(RuntimeError):
    """Raised if incompatible approaches ever attempt simultaneous non-RED signals."""


@dataclass(frozen=True)
class ExecutedDecision:
    """Distinguishes recommended, initial committed, revised target, and actual executed green durations."""

    executed_phase_id: Optional[str]
    executed_green_sec: float
    controller_override: bool
    override_reason: str = ""
    recommended_green_sec: Optional[float] = None
    initial_committed_green_sec: Optional[float] = None
    committed_green_sec: float = 0.0
    revised_green_target_sec: Optional[float] = None
    actual_executed_green_sec: Optional[float] = None
    decision_origin: str = "scheduler"


@dataclass(frozen=True)
class SignalTransitionEvent:
    """Structured audit record of a single FSM state transition."""

    timestamp_sec: float
    previous_state: SignalLight
    next_state: SignalLight
    previous_phase_id: Optional[str]
    next_phase_id: Optional[str]
    transition_reason: str
    original_recommendation: Optional[SchedulingDecision]
    executed_green_sec: Optional[float]
    controller_override: bool
    sequence_id: int = 0
    recommended_green_sec: Optional[float] = None
    initial_committed_green_sec: Optional[float] = None
    committed_green_sec: Optional[float] = None
    revised_green_target_sec: Optional[float] = None
    actual_green_sec: Optional[float] = None
    override_reason: str = ""


@dataclass(frozen=True)
class IncrementalTransitionBatch:
    """Cursor-aware transition batch with explicit truncation & cursor-gap reporting."""

    events: List[SignalTransitionEvent]
    next_cursor: int
    truncated: bool
    dropped_count: int
    earliest_retained_sequence_id: Optional[int]


@dataclass(frozen=True)
class RecommendationAuditRecord:
    """Timestamped record of a scheduling recommendation applied to the controller."""

    timestamp_sec: float
    controller_state_at_decision: SignalLight
    current_phase_at_decision: Optional[str]
    decision: SchedulingDecision


@dataclass(frozen=True)
class ControllerState:
    """Complete deterministic point-in-time snapshot of the SignalController FSM."""

    intersection_id: str
    current_phase_id: Optional[str]
    pending_phase_id: Optional[str]
    signal_state: SignalLight
    approach_lights: Dict[str, SignalLight]
    state_entry_ts: float
    elapsed_state_sec: float
    remaining_state_sec: float
    continuous_green_sec: float
    latest_recommendation: Optional[SchedulingDecision]
    executed_decision: Optional[ExecutedDecision]
    blocked_phases: Tuple[str, ...]
    transition_reason: str
    current_timestamp_sec: float
    committed_green_sec: float = 0.0
    initial_committed_green_sec: float = 0.0
    revised_green_target_sec: float = 0.0
    pending_green_sec: Optional[float] = None
    total_transition_count: int = 0
    max_transition_history: Optional[int] = None


def validate_conflict_matrix(
    phases: Sequence[PhaseDefinition],
    phase_plan: Optional[PhasePlanType] = None,
) -> Dict[str, Set[str]]:
    """Validate phase definitions and construct symmetric conflict matrix.

    Note: In `2_phase` mode (`PHASE_NS` and `PHASE_EW`), opposing straight movements
    share green in this simplified simulation abstraction; this does not claim that
    unprotected real-world turning movements are conflict-free.
    """
    if not phases:
        raise ControllerError("SignalController requires at least one PhaseDefinition")

    phase_map: Dict[str, PhaseDefinition] = {}
    for p in phases:
        if not isinstance(p, PhaseDefinition) or not p.phase_id:
            raise ControllerError("All phases must have a non-empty phase_id")
        if p.phase_id in phase_map:
            raise ControllerError(f"Duplicate phase_id '{p.phase_id}' in phase definitions")
        if not p.approaches:
            raise ControllerError(f"Phase '{p.phase_id}' must cover at least one approach")
        for app in p.approaches:
            if app not in ALL_APPROACHES:
                raise ControllerError(f"Phase '{p.phase_id}' has unknown approach '{app}'")
        if p.phase_id in p.conflicting_phases:
            raise ControllerError(f"Phase '{p.phase_id}' cannot conflict with itself")
        phase_map[p.phase_id] = p

    if phase_plan == PhasePlanType.TWO_PHASE:
        phase_sets = {frozenset(p.approaches) for p in phases}
        if phase_sets != {frozenset({"N", "S"}), frozenset({"E", "W"})}:
            raise ControllerError(
                "2_phase plan requires exact opposing approach groups {N, S} and {E, W}"
            )

    matrix: Dict[str, Set[str]] = {pid: set() for pid in phase_map}
    for pid, pdef in phase_map.items():
        for cid in pdef.conflicting_phases:
            if cid not in phase_map:
                raise ControllerError(
                    f"Phase '{pid}' lists unknown conflicting phase '{cid}'"
                )
            matrix[pid].add(cid)
            matrix[cid].add(pid)

    phase_ids = list(phase_map.keys())
    for i in range(len(phase_ids)):
        for j in range(i + 1, len(phase_ids)):
            pa, pb = phase_ids[i], phase_ids[j]
            if pb not in matrix[pa]:
                raise ControllerError(
                    f"Phases '{pa}' and '{pb}' are missing from the conflict matrix; "
                    "incompatible approaches cannot share simultaneous green."
                )

    return matrix


class SignalController:
    """Deterministic Finite State Machine controlling intersection traffic signal phases.

    State Lifecycle:
    - Safe startup / reset: initializes in `ALL_RED` (`all approaches RED`) for
      `initial_all_red_sec`.
    - Normal cycle: `ALL_RED -> GREEN -> YELLOW -> ALL_RED -> GREEN`.
    - Clearance protection: `YELLOW` and `ALL_RED` intervals are never shortened or bypassed.
    - Commitment policy: Fixed-Time and Round Robin preserve committed green durations under
      `AUTO`/`NON_PREEMPTIVE`; adaptive algorithms may switch early after `min_green_sec`.
    - Exceptional active-phase blockage: if the currently `GREEN` phase becomes blocked via
      `set_blocked_phases` / `advance_to`, the controller enters mandatory `YELLOW -> ALL_RED`
      clearance immediately (recorded as `controller_override=True`) even before `min_green_sec`,
      never jumping directly to a conflicting `GREEN`.
    """

    def __init__(
        self,
        intersection_id: str,
        phases: Sequence[PhaseDefinition],
        timings: SignalTimingsConfig,
        *,
        phase_plan: Optional[PhasePlanType] = None,
        initial_all_red_sec: Optional[float] = None,
        start_timestamp_sec: float = 0.0,
        commitment_policy: GreenCommitmentPolicy = GreenCommitmentPolicy.AUTO,
        max_transition_history: Optional[int] = 1000,
    ) -> None:
        if not intersection_id or not str(intersection_id).strip():
            raise ControllerError("intersection_id must be a non-empty string")
        if isinstance(start_timestamp_sec, bool) or not isinstance(start_timestamp_sec, (int, float)):
            raise ControllerInputError(
                f"start_timestamp_sec must be numeric, got {start_timestamp_sec!r}"
            )
        if not math.isfinite(start_timestamp_sec) or start_timestamp_sec < 0.0:
            raise ControllerInputError(
                f"start_timestamp_sec must be finite and >= 0.0, got {start_timestamp_sec!r}"
            )
        if max_transition_history is not None:
            if isinstance(max_transition_history, bool) or not isinstance(max_transition_history, int) or max_transition_history <= 0:
                raise ControllerError(
                    f"max_transition_history must be a positive int or None, got {max_transition_history!r}"
                )

        self._intersection_id = str(intersection_id)
        self._phases: Tuple[PhaseDefinition, ...] = tuple(phases)
        self._phase_by_id: Dict[str, PhaseDefinition] = {p.phase_id: p for p in self._phases}
        self._phase_order: List[str] = [p.phase_id for p in self._phases]
        self._timings = timings
        self._phase_plan = phase_plan
        self._conflict_matrix = validate_conflict_matrix(self._phases, phase_plan=phase_plan)
        self._commitment_policy = commitment_policy
        self._max_transition_history = max_transition_history

        init_ar = timings.initial_all_red_sec if initial_all_red_sec is None else float(initial_all_red_sec)
        if not math.isfinite(init_ar) or init_ar < 0.0:
            raise ControllerError(f"initial_all_red_sec must be finite and >= 0, got {init_ar!r}")
        self._initial_all_red_sec = init_ar
        self._start_ts = float(start_timestamp_sec)

        self._current_ts: float = self._start_ts
        self._signal_state: SignalLight = SignalLight.ALL_RED
        self._current_phase_id: Optional[str] = None
        self._pending_phase_id: Optional[str] = None
        self._pending_green_sec: Optional[float] = None
        self._pending_recommended_sec: Optional[float] = None
        self._pending_algorithm: Optional[SchedulingAlgorithm] = None
        self._active_algorithm: Optional[SchedulingAlgorithm] = None
        self._active_recommended_green_sec: Optional[float] = None
        self._active_initial_committed_green_sec: Optional[float] = None
        self._active_committed_green_sec: Optional[float] = None
        self._state_entry_ts: float = self._start_ts
        self._state_target_duration: float = self._initial_all_red_sec
        self._continuous_green_sec: float = 0.0
        self._blocked_phases: Set[str] = set()
        self._latest_recommendation: Optional[SchedulingDecision] = None
        self._executed_decision: Optional[ExecutedDecision] = None
        self._transition_reason: str = "safe_startup_all_red"
        self._transition_history: Deque[SignalTransitionEvent] = deque(maxlen=self._max_transition_history)
        self._transition_seq: int = 0
        self._override_count: int = 0
        self._blockage_override_count: int = 0
        self._last_green_phase_id: Optional[str] = None

        self._assert_conflict_invariant()

    @classmethod
    def from_config(
        cls,
        intersection_id: str,
        signal_config: SignalControlConfig,
        *,
        plan_override: Optional[PhasePlanType] = None,
        start_timestamp_sec: float = 0.0,
        commitment_policy: GreenCommitmentPolicy = GreenCommitmentPolicy.AUTO,
    ) -> "SignalController":
        """Construct a SignalController directly from validated SignalControlConfig."""
        plan = plan_override or signal_config.phase_plan
        phases = signal_config.build_phases(plan)
        return cls(
            intersection_id=intersection_id,
            phases=phases,
            timings=signal_config.timings,
            phase_plan=plan,
            initial_all_red_sec=signal_config.timings.initial_all_red_sec,
            start_timestamp_sec=start_timestamp_sec,
            commitment_policy=commitment_policy,
            max_transition_history=signal_config.max_transition_history,
        )

    @property
    def phases(self) -> Tuple[PhaseDefinition, ...]:
        return self._phases

    @property
    def conflict_matrix(self) -> Dict[str, Set[str]]:
        return {k: set(v) for k, v in self._conflict_matrix.items()}

    @property
    def transition_history(self) -> List[SignalTransitionEvent]:
        return list(self._transition_history)

    @property
    def total_transition_count(self) -> int:
        return self._transition_seq

    @property
    def total_override_count(self) -> int:
        return self._override_count

    @property
    def total_blockage_override_count(self) -> int:
        return self._blockage_override_count

    def get_transition_batch_since(self, last_sequence_id: int = 0) -> IncrementalTransitionBatch:
        """Return transitions with `sequence_id > last_sequence_id` and explicit truncation/gap info."""
        if isinstance(last_sequence_id, bool) or not isinstance(last_sequence_id, int) or last_sequence_id < 0:
            raise ControllerInputError(
                f"last_sequence_id must be a non-negative integer, got {last_sequence_id!r}"
            )
        retained = list(self._transition_history)
        earliest_seq = retained[0].sequence_id if retained else None
        truncated = False
        dropped_count = 0
        if self._transition_seq > last_sequence_id:
            if earliest_seq is None:
                truncated = True
                dropped_count = self._transition_seq - last_sequence_id
            elif last_sequence_id + 1 < earliest_seq:
                truncated = True
                dropped_count = earliest_seq - (last_sequence_id + 1)

        events = [ev for ev in retained if ev.sequence_id > last_sequence_id]
        return IncrementalTransitionBatch(
            events=events,
            next_cursor=self._transition_seq,
            truncated=truncated,
            dropped_count=dropped_count,
            earliest_retained_sequence_id=earliest_seq,
        )

    def get_transitions_since(
        self,
        last_sequence_id: int = 0,
        *,
        raise_on_truncation: bool = False,
    ) -> Tuple[List[SignalTransitionEvent], int]:
        """Return retained transitions with `sequence_id > last_sequence_id` and latest cursor."""
        batch = self.get_transition_batch_since(last_sequence_id)
        if raise_on_truncation and batch.truncated:
            raise ControllerInputError(
                f"Transition history truncated: cursor={last_sequence_id}, "
                f"earliest_retained={batch.earliest_retained_sequence_id}, dropped={batch.dropped_count}"
            )
        return batch.events, batch.next_cursor

    def reset(self, *, start_timestamp_sec: Optional[float] = None) -> ControllerState:
        """Reset FSM state, timers, pending decisions, blocked phases, and history."""
        if start_timestamp_sec is not None:
            if isinstance(start_timestamp_sec, bool) or not isinstance(start_timestamp_sec, (int, float)):
                raise ControllerInputError(
                    f"start_timestamp_sec must be numeric, got {start_timestamp_sec!r}"
                )
            if not math.isfinite(start_timestamp_sec) or start_timestamp_sec < 0.0:
                raise ControllerInputError(
                    f"start_timestamp_sec must be finite and >= 0, got {start_timestamp_sec!r}"
                )
            self._start_ts = float(start_timestamp_sec)

        self._current_ts = self._start_ts
        self._signal_state = SignalLight.ALL_RED
        self._current_phase_id = None
        self._pending_phase_id = None
        self._pending_green_sec = None
        self._pending_recommended_sec = None
        self._pending_algorithm = None
        self._active_algorithm = None
        self._active_recommended_green_sec = None
        self._active_initial_committed_green_sec = None
        self._active_committed_green_sec = None
        self._state_entry_ts = self._start_ts
        self._state_target_duration = self._initial_all_red_sec
        self._continuous_green_sec = 0.0
        self._blocked_phases.clear()
        self._latest_recommendation = None
        self._executed_decision = None
        self._transition_reason = "controller_reset_all_red"
        self._transition_history.clear()
        self._transition_seq = 0
        self._override_count = 0
        self._blockage_override_count = 0
        self._last_green_phase_id = None

        self._assert_conflict_invariant()
        return self.get_state()

    def _effective_commitment_policy(self) -> GreenCommitmentPolicy:
        if self._commitment_policy != GreenCommitmentPolicy.AUTO:
            return self._commitment_policy
        if self._active_algorithm in {SchedulingAlgorithm.FIXED_TIME, SchedulingAlgorithm.ROUND_ROBIN}:
            return GreenCommitmentPolicy.NON_PREEMPTIVE
        return GreenCommitmentPolicy.EARLY_SWITCH_AFTER_MIN_GREEN

    def needs_scheduling_decision(
        self,
        cadence: SchedulingCadence = SchedulingCadence.ON_PHASE_BOUNDARY,
    ) -> bool:
        """Return True when the controller requires a scheduler query at `_current_ts`."""
        if self._signal_state == SignalLight.ALL_RED:
            return self._pending_phase_id is None
        if self._signal_state == SignalLight.YELLOW:
            return self._pending_phase_id is None
        # GREEN:
        elapsed = self._current_ts - self._state_entry_ts
        if elapsed + 1e-9 >= self._state_target_duration:
            return self._pending_phase_id is None
        if cadence == SchedulingCadence.ADAPTIVE_INTERVAL:
            if (
                self._effective_commitment_policy() == GreenCommitmentPolicy.EARLY_SWITCH_AFTER_MIN_GREEN
                and elapsed + 1e-9 >= self._timings.min_green_sec
            ):
                return True
        return False

    def _compute_approach_lights(self) -> Dict[str, SignalLight]:
        lights = {app: SignalLight.RED for app in ALL_APPROACHES}
        if self._signal_state in {SignalLight.GREEN, SignalLight.YELLOW} and self._current_phase_id is not None:
            active_apps = self._phase_by_id[self._current_phase_id].approaches
            for app in active_apps:
                lights[app] = self._signal_state
        return lights

    def _assert_conflict_invariant(self) -> None:
        lights = self._compute_approach_lights()
        non_red_approaches = {app for app, color in lights.items() if color != SignalLight.RED}

        if self._signal_state == SignalLight.ALL_RED:
            if non_red_approaches:
                raise ConflictInvariantError(
                    f"ALL_RED invariant violated: non-RED approaches {sorted(non_red_approaches)}"
                )
            return

        if self._current_phase_id is None or self._current_phase_id not in self._phase_by_id:
            raise ConflictInvariantError(
                f"Active state {self._signal_state.value} requires valid current_phase_id"
            )

        active_set = set(self._phase_by_id[self._current_phase_id].approaches)
        if non_red_approaches != active_set:
            raise ConflictInvariantError(
                f"Active approaches {sorted(non_red_approaches)} do not match "
                f"current phase {self._current_phase_id} {sorted(active_set)}"
            )

        for conflict_pid in self._conflict_matrix[self._current_phase_id]:
            conflict_apps = set(self._phase_by_id[conflict_pid].approaches)
            overlap = non_red_approaches & conflict_apps
            if overlap:
                raise ConflictInvariantError(
                    f"Conflicting phase '{conflict_pid}' shares non-RED approach {sorted(overlap)}"
                )

    def get_state(self) -> ControllerState:
        """Return a structured snapshot of the current FSM state."""
        elapsed = max(0.0, self._current_ts - self._state_entry_ts)
        remaining = max(0.0, self._state_target_duration - elapsed)
        committed_green = (
            self._state_target_duration if self._signal_state == SignalLight.GREEN else 0.0
        )
        init_committed = (
            self._active_initial_committed_green_sec
            if (self._signal_state == SignalLight.GREEN and self._active_initial_committed_green_sec is not None)
            else 0.0
        )
        return ControllerState(
            intersection_id=self._intersection_id,
            current_phase_id=self._current_phase_id,
            pending_phase_id=self._pending_phase_id,
            signal_state=self._signal_state,
            approach_lights=self._compute_approach_lights(),
            state_entry_ts=self._state_entry_ts,
            elapsed_state_sec=elapsed,
            remaining_state_sec=remaining,
            continuous_green_sec=self._continuous_green_sec,
            latest_recommendation=self._latest_recommendation,
            executed_decision=self._executed_decision,
            blocked_phases=tuple(sorted(self._blocked_phases)),
            transition_reason=self._transition_reason,
            current_timestamp_sec=self._current_ts,
            committed_green_sec=committed_green,
            initial_committed_green_sec=init_committed,
            revised_green_target_sec=committed_green,
            pending_green_sec=self._pending_green_sec,
            total_transition_count=self._transition_seq,
            max_transition_history=self._max_transition_history,
        )

    def _validate_timestamp(self, timestamp_sec: float) -> float:
        if isinstance(timestamp_sec, bool) or not isinstance(timestamp_sec, (int, float)):
            raise ControllerInputError(f"timestamp_sec must be numeric, got {timestamp_sec!r}")
        ts = float(timestamp_sec)
        if not math.isfinite(ts) or ts < 0.0:
            raise ControllerInputError(f"timestamp_sec must be finite and >= 0, got {timestamp_sec!r}")
        if ts < self._current_ts - 1e-9:
            raise ControllerInputError(
                f"Non-monotonic timestamp {ts:.4f}s < current controller time {self._current_ts:.4f}s"
            )
        return max(ts, self._current_ts)

    def _validate_blocked_phases(self, blocked_phases: AbstractSet[str]) -> Set[str]:
        cleaned: Set[str] = set()
        for pid in blocked_phases:
            if pid not in self._phase_by_id:
                raise ControllerInputError(f"Unknown phase_id '{pid}' in blocked_phases")
            cleaned.add(pid)
        return cleaned

    def _validate_recommendation(self, decision: SchedulingDecision) -> Tuple[str, float]:
        if not isinstance(decision, SchedulingDecision):
            raise ControllerInputError("recommendation must be a SchedulingDecision instance")
        if decision.selected_phase_id not in self._phase_by_id:
            raise ControllerInputError(
                f"Recommendation specifies unknown phase_id '{decision.selected_phase_id}'"
            )
        if isinstance(decision.green_duration_sec, bool) or not isinstance(
            decision.green_duration_sec, (int, float)
        ):
            raise ControllerInputError(
                f"green_duration_sec must be numeric, got {decision.green_duration_sec!r}"
            )
        g_sec = float(decision.green_duration_sec)
        if not math.isfinite(g_sec) or g_sec <= 0.0:
            raise ControllerInputError(
                f"green_duration_sec must be finite and > 0, got {decision.green_duration_sec!r}"
            )
        if isinstance(decision.priority_score, bool) or not isinstance(
            decision.priority_score, (int, float)
        ) or not math.isfinite(float(decision.priority_score)):
            raise ControllerInputError(
                f"priority_score must be finite, got {decision.priority_score!r}"
            )
        return decision.selected_phase_id, g_sec

    def _clamp_phase_green(self, requested_sec: float) -> Tuple[float, bool, str]:
        clamped = max(self._timings.min_green_sec, min(self._timings.max_green_sec, requested_sec))
        if abs(clamped - requested_sec) > 1e-9:
            return (
                clamped,
                True,
                f"clamped_requested_green_{requested_sec:.2f}s_to_{clamped:.2f}s",
            )
        return clamped, False, ""

    def _resolve_pending_duration(
        self,
        phase_id: Optional[str],
    ) -> Tuple[Optional[float], Optional[float], Optional[SchedulingAlgorithm]]:
        """Preserve valid pending or recommended durations instead of clobbering to min_green."""
        if phase_id is None:
            return None, None, None
        if phase_id == self._pending_phase_id and self._pending_green_sec is not None:
            return (
                self._pending_green_sec,
                self._pending_recommended_sec,
                self._pending_algorithm,
            )
        if (
            self._latest_recommendation is not None
            and self._latest_recommendation.selected_phase_id == phase_id
        ):
            clamped, _, _ = self._clamp_phase_green(self._latest_recommendation.green_duration_sec)
            return (
                clamped,
                float(self._latest_recommendation.green_duration_sec),
                self._latest_recommendation.algorithm,
            )
        return self._timings.min_green_sec, None, self._active_algorithm

    def _classify_phase_availability_tier(self, phase_id: str) -> Tuple[int, str]:
        """Classify phase availability using latest input_metrics without assuming unavailable=empty."""
        if self._latest_recommendation is None or not self._latest_recommendation.input_metrics:
            return 1, "no_observation_metadata"
        metrics = self._latest_recommendation.input_metrics.get(phase_id)
        if not isinstance(metrics, dict):
            return 1, "no_phase_metadata"

        status = str(metrics.get("observation_status", ""))
        has_demand = bool(metrics.get("has_demand", False))
        obs_avail = bool(metrics.get("observation_available", False))

        if obs_avail and has_demand:
            return 0, "confirmed_demand"
        if status in {"unavailable", "partially_observed"} or not obs_avail:
            return 1, f"{status or 'unavailable'}_not_assumed_empty"
        return 2, "confirmed_empty"

    def _select_alternative_unblocked_phase(
        self,
        *,
        exclude_phase_id: Optional[str],
    ) -> Tuple[Optional[str], str]:
        """Select a safe alternative unblocked phase using availability tiers + cyclic tie-break."""
        if (
            self._pending_phase_id is not None
            and self._pending_phase_id != exclude_phase_id
            and self._pending_phase_id not in self._blocked_phases
        ):
            _, tier_note = self._classify_phase_availability_tier(self._pending_phase_id)
            return self._pending_phase_id, f"pending({tier_note})"

        if (
            self._latest_recommendation is not None
            and self._latest_recommendation.selected_phase_id != exclude_phase_id
            and self._latest_recommendation.selected_phase_id not in self._blocked_phases
        ):
            cand = self._latest_recommendation.selected_phase_id
            _, tier_note = self._classify_phase_availability_tier(cand)
            return cand, f"latest_rec({tier_note})"

        n = len(self._phase_order)
        if exclude_phase_id in self._phase_order:
            start_idx = (self._phase_order.index(exclude_phase_id) + 1) % n
        else:
            start_idx = 0

        candidates: List[Tuple[int, int, str, str]] = []
        for offset in range(n):
            cand = self._phase_order[(start_idx + offset) % n]
            if cand != exclude_phase_id and cand not in self._blocked_phases:
                tier, tier_note = self._classify_phase_availability_tier(cand)
                candidates.append((tier, offset, cand, tier_note))

        if not candidates:
            return None, "all_other_phases_blocked"
        _, _, best_phase, best_note = min(candidates)
        return best_phase, f"cyclic_fallback({best_note})"

    def set_blocked_phases(self, blocked_phases: AbstractSet[str]) -> None:
        """Update active blocked-phase restrictions at `_current_ts`."""
        self._blocked_phases = self._validate_blocked_phases(blocked_phases)

        if self._signal_state == SignalLight.GREEN and self._current_phase_id in self._blocked_phases:
            # Exceptional safety clearance: active GREEN became blocked; bypasses min_green via YELLOW -> ALL_RED
            alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
            alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
            self._pending_phase_id = alt
            self._pending_green_sec = alt_green
            self._pending_recommended_sec = alt_rec
            self._pending_algorithm = alt_algo
            self._executed_decision = ExecutedDecision(
                executed_phase_id=alt,
                executed_green_sec=alt_green or 0.0,
                recommended_green_sec=self._active_recommended_green_sec,
                committed_green_sec=self._active_committed_green_sec or 0.0,
                actual_executed_green_sec=self._continuous_green_sec,
                controller_override=True,
                override_reason=f"active_phase_{self._current_phase_id}_blocked_early_clearance({alt_note})",
                decision_origin="controller_blockage",
            )
            self._enter_yellow(reason=f"active_phase_{self._current_phase_id}_blocked_early_clearance")
        elif self._signal_state == SignalLight.YELLOW and self._pending_phase_id in self._blocked_phases:
            old_pending = self._pending_phase_id
            alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
            alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
            self._pending_phase_id = alt
            self._pending_green_sec = alt_green
            self._pending_recommended_sec = alt_rec
            self._pending_algorithm = alt_algo
            self._executed_decision = ExecutedDecision(
                executed_phase_id=alt,
                executed_green_sec=alt_green or 0.0,
                recommended_green_sec=alt_rec,
                committed_green_sec=alt_green or 0.0,
                controller_override=True,
                override_reason=f"pending_phase_{old_pending}_blocked_fallback_to_{alt or 'ALL_RED'}({alt_note})",
                decision_origin="controller_blockage",
            )
        elif self._signal_state == SignalLight.ALL_RED and self._pending_phase_id in self._blocked_phases:
            old_pending = self._pending_phase_id
            alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._last_green_phase_id)
            alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
            self._pending_phase_id = alt
            self._pending_green_sec = alt_green
            self._pending_recommended_sec = alt_rec
            self._pending_algorithm = alt_algo
            self._executed_decision = ExecutedDecision(
                executed_phase_id=alt,
                executed_green_sec=alt_green or 0.0,
                recommended_green_sec=alt_rec,
                committed_green_sec=alt_green or 0.0,
                controller_override=True,
                override_reason=f"pending_phase_{old_pending}_blocked_fallback_to_{alt or 'ALL_RED'}({alt_note})",
                decision_origin="controller_blockage",
            )

    def submit_recommendation(
        self,
        decision: SchedulingDecision,
        *,
        timestamp_sec: Optional[float] = None,
    ) -> ControllerState:
        """Validate and register a SchedulingDecision at `_current_ts`.

        If `timestamp_sec` is provided, it must equal `current_timestamp_sec` within tolerance;
        use `advance_to(timestamp_sec, recommendation=...)` to advance simulation time explicitly.
        """
        if timestamp_sec is not None:
            ts = self._validate_timestamp(timestamp_sec)
            if abs(ts - self._current_ts) > 1e-9:
                raise ControllerInputError(
                    f"submit_recommendation(timestamp_sec={ts:.4f}) does not match current controller "
                    f"timestamp {self._current_ts:.4f}; use advance_to() to advance time before submitting."
                )

        target_phase_id, raw_green_sec = self._validate_recommendation(decision)
        self._latest_recommendation = decision
        clamped_green, was_clamped, clamp_note = self._clamp_phase_green(raw_green_sec)

        if target_phase_id in self._blocked_phases:
            self._executed_decision = ExecutedDecision(
                executed_phase_id=self._pending_phase_id,
                executed_green_sec=self._pending_green_sec or 0.0,
                recommended_green_sec=raw_green_sec,
                committed_green_sec=self._pending_green_sec or 0.0,
                controller_override=True,
                override_reason=f"recommended_phase_{target_phase_id}_is_blocked",
                decision_origin="controller_blockage",
            )
            return self.get_state()

        if self._signal_state == SignalLight.ALL_RED:
            if self._pending_phase_id is None:
                self._pending_phase_id = target_phase_id
                self._pending_green_sec = clamped_green
                self._pending_recommended_sec = raw_green_sec
                self._pending_algorithm = decision.algorithm
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=target_phase_id,
                    executed_green_sec=clamped_green,
                    recommended_green_sec=raw_green_sec,
                    committed_green_sec=clamped_green,
                    controller_override=was_clamped,
                    override_reason=clamp_note,
                    decision_origin="controller_clamped" if was_clamped else "scheduler",
                )
            else:
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=self._pending_phase_id,
                    executed_green_sec=self._pending_green_sec or self._timings.min_green_sec,
                    recommended_green_sec=raw_green_sec,
                    committed_green_sec=self._pending_green_sec or self._timings.min_green_sec,
                    controller_override=True,
                    override_reason="clearance_all_red_locked_pending_phase",
                    decision_origin="controller_clearance_lock",
                )
            return self.get_state()

        if self._signal_state == SignalLight.YELLOW:
            if target_phase_id != self._current_phase_id:
                self._pending_phase_id = target_phase_id
                self._pending_green_sec = clamped_green
                self._pending_recommended_sec = raw_green_sec
                self._pending_algorithm = decision.algorithm
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=target_phase_id,
                    executed_green_sec=clamped_green,
                    recommended_green_sec=raw_green_sec,
                    committed_green_sec=clamped_green,
                    controller_override=was_clamped,
                    override_reason=clamp_note,
                    decision_origin="controller_clamped" if was_clamped else "scheduler",
                )
            return self.get_state()

        # Currently GREEN
        if target_phase_id == self._current_phase_id:
            remaining_max = max(0.0, self._timings.max_green_sec - self._continuous_green_sec)
            if remaining_max <= 1e-9:
                alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
                self._pending_phase_id = alt
                self._pending_green_sec = alt_green
                self._pending_recommended_sec = alt_rec
                self._pending_algorithm = alt_algo
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=alt,
                    executed_green_sec=alt_green or 0.0,
                    recommended_green_sec=raw_green_sec,
                    committed_green_sec=alt_green or 0.0,
                    actual_executed_green_sec=self._continuous_green_sec,
                    controller_override=True,
                    override_reason=f"max_continuous_green_reached_reject_extension({alt_note})",
                    decision_origin="controller_extension_cap",
                )
                return self.get_state()

            elapsed_green = max(0.0, self._current_ts - self._state_entry_ts)
            allowed_extension = min(raw_green_sec, remaining_max)
            new_target = min(
                self._timings.max_green_sec,
                max(self._state_target_duration, elapsed_green + allowed_extension),
            )
            self._state_target_duration = new_target
            self._active_committed_green_sec = new_target
            self._pending_phase_id = None
            self._pending_green_sec = None
            self._pending_recommended_sec = None
            self._pending_algorithm = None
            bounded_override = (allowed_extension + 1e-9 < raw_green_sec) or was_clamped
            self._executed_decision = ExecutedDecision(
                executed_phase_id=self._current_phase_id,
                executed_green_sec=new_target,
                recommended_green_sec=raw_green_sec,
                committed_green_sec=new_target,
                controller_override=bounded_override,
                override_reason=(
                    f"bounded_same_phase_extension_capped_at_{new_target:.2f}s"
                    if bounded_override
                    else ""
                ),
                decision_origin="controller_extension_cap" if bounded_override else "scheduler",
            )
            return self.get_state()

        # Different phase recommended during GREEN
        self._pending_phase_id = target_phase_id
        self._pending_green_sec = clamped_green
        self._pending_recommended_sec = raw_green_sec
        self._pending_algorithm = decision.algorithm

        elapsed_green = max(0.0, self._current_ts - self._state_entry_ts)
        if self._effective_commitment_policy() == GreenCommitmentPolicy.NON_PREEMPTIVE:
            # Preserve the active committed green duration (e.g., Fixed-Time 30s or RR 20s)
            self._executed_decision = ExecutedDecision(
                executed_phase_id=target_phase_id,
                executed_green_sec=clamped_green,
                recommended_green_sec=raw_green_sec,
                committed_green_sec=clamped_green,
                controller_override=was_clamped,
                override_reason=(
                    clamp_note or f"non_preemptive_pending_{target_phase_id}_after_{self._state_target_duration:.1f}s"
                ),
                decision_origin="controller_clamped" if was_clamped else "scheduler",
            )
            return self.get_state()

        # Adaptive early-switch policy: terminate GREEN after min_green_sec
        self._state_target_duration = max(self._timings.min_green_sec, elapsed_green)
        self._active_committed_green_sec = self._state_target_duration
        self._executed_decision = ExecutedDecision(
            executed_phase_id=target_phase_id,
            executed_green_sec=clamped_green,
            recommended_green_sec=raw_green_sec,
            initial_committed_green_sec=self._active_initial_committed_green_sec,
            committed_green_sec=clamped_green,
            revised_green_target_sec=self._state_target_duration,
            controller_override=was_clamped,
            override_reason=clamp_note,
            decision_origin="controller_clamped" if was_clamped else "scheduler",
        )
        return self.get_state()

    def _record_transition(
        self,
        *,
        prev_state: SignalLight,
        next_state: SignalLight,
        prev_phase: Optional[str],
        next_phase: Optional[str],
        reason: str,
        executed_green: Optional[float],
        recommended_green: Optional[float],
        committed_green: Optional[float],
        actual_green: Optional[float],
        override: bool,
        initial_committed_green: Optional[float] = None,
        revised_green_target: Optional[float] = None,
        override_reason: str = "",
    ) -> None:
        self._transition_seq += 1
        if override:
            self._override_count += 1
            if "blocked" in reason or "blocked" in override_reason:
                self._blockage_override_count += 1
        self._transition_history.append(
            SignalTransitionEvent(
                sequence_id=self._transition_seq,
                timestamp_sec=self._current_ts,
                previous_state=prev_state,
                next_state=next_state,
                previous_phase_id=prev_phase,
                next_phase_id=next_phase,
                transition_reason=reason,
                original_recommendation=self._latest_recommendation,
                executed_green_sec=executed_green,
                recommended_green_sec=recommended_green,
                initial_committed_green_sec=initial_committed_green,
                committed_green_sec=committed_green,
                revised_green_target_sec=revised_green_target,
                actual_green_sec=actual_green,
                controller_override=override,
                override_reason=override_reason,
            )
        )

    def _enter_yellow(self, *, reason: str) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        actual_green = self._continuous_green_sec
        revised_green = self._active_committed_green_sec
        init_committed = self._active_initial_committed_green_sec
        recommended_green = self._active_recommended_green_sec
        override = bool(self._executed_decision and self._executed_decision.controller_override)
        override_reason = self._executed_decision.override_reason if self._executed_decision else ""
        if self._executed_decision is not None:
            self._executed_decision = ExecutedDecision(
                executed_phase_id=self._executed_decision.executed_phase_id,
                executed_green_sec=self._executed_decision.executed_green_sec,
                recommended_green_sec=recommended_green if recommended_green is not None else self._executed_decision.recommended_green_sec,
                initial_committed_green_sec=init_committed,
                committed_green_sec=revised_green or self._executed_decision.committed_green_sec,
                revised_green_target_sec=revised_green,
                actual_executed_green_sec=actual_green,
                controller_override=override,
                override_reason=override_reason,
                decision_origin=self._executed_decision.decision_origin,
            )
        self._last_green_phase_id = prev_phase
        self._signal_state = SignalLight.YELLOW
        self._state_entry_ts = self._current_ts
        self._state_target_duration = self._timings.yellow_sec
        self._transition_reason = reason
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.YELLOW,
            prev_phase=prev_phase,
            next_phase=prev_phase,
            reason=reason,
            executed_green=None,
            recommended_green=recommended_green,
            initial_committed_green=init_committed,
            committed_green=revised_green,
            revised_green_target=revised_green,
            actual_green=actual_green,
            override=override,
            override_reason=override_reason,
        )
        self._assert_conflict_invariant()

    def _enter_all_red(self, *, reason: str) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        self._signal_state = SignalLight.ALL_RED
        self._current_phase_id = None
        self._continuous_green_sec = 0.0
        self._active_algorithm = None
        self._active_recommended_green_sec = None
        self._active_initial_committed_green_sec = None
        self._active_committed_green_sec = None
        self._state_entry_ts = self._current_ts
        self._state_target_duration = self._timings.all_red_sec
        self._transition_reason = reason
        override = bool(self._executed_decision and self._executed_decision.controller_override)
        override_reason = self._executed_decision.override_reason if self._executed_decision else ""
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.ALL_RED,
            prev_phase=prev_phase,
            next_phase=None,
            reason=reason,
            executed_green=None,
            recommended_green=None,
            committed_green=None,
            actual_green=None,
            override=override,
            override_reason=override_reason,
        )
        self._assert_conflict_invariant()

    def _enter_green(
        self,
        phase_id: str,
        green_sec: float,
        *,
        recommended_sec: Optional[float],
        algorithm: Optional[SchedulingAlgorithm],
        reason: str,
    ) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        bounded_green, was_clamped, clamp_note = self._clamp_phase_green(green_sec)
        prev_override = bool(self._executed_decision and self._executed_decision.controller_override)
        prev_override_reason = self._executed_decision.override_reason if self._executed_decision else ""
        prev_origin = self._executed_decision.decision_origin if self._executed_decision else "scheduler"

        self._signal_state = SignalLight.GREEN
        self._current_phase_id = phase_id
        self._pending_phase_id = None
        self._pending_green_sec = None
        self._pending_recommended_sec = None
        self._pending_algorithm = None
        self._active_algorithm = algorithm
        self._active_recommended_green_sec = recommended_sec
        self._active_initial_committed_green_sec = bounded_green
        self._active_committed_green_sec = bounded_green
        self._continuous_green_sec = 0.0
        self._state_entry_ts = self._current_ts
        self._state_target_duration = bounded_green
        self._transition_reason = reason

        combined_override = was_clamped or prev_override
        combined_reason = clamp_note or prev_override_reason
        origin = "controller_clamped" if was_clamped and not prev_override else prev_origin

        self._executed_decision = ExecutedDecision(
            executed_phase_id=phase_id,
            executed_green_sec=bounded_green,
            recommended_green_sec=recommended_sec,
            initial_committed_green_sec=bounded_green,
            committed_green_sec=bounded_green,
            revised_green_target_sec=bounded_green,
            actual_executed_green_sec=None,
            controller_override=combined_override,
            override_reason=combined_reason,
            decision_origin=origin,
        )
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.GREEN,
            prev_phase=prev_phase,
            next_phase=phase_id,
            reason=reason,
            executed_green=bounded_green,
            recommended_green=recommended_sec,
            initial_committed_green=bounded_green,
            committed_green=bounded_green,
            revised_green_target=bounded_green,
            actual_green=None,
            override=combined_override,
            override_reason=combined_reason,
        )
        self._assert_conflict_invariant()

    def _handle_boundary(self) -> bool:
        """Execute state transition if the current state's target duration has elapsed."""
        elapsed = self._current_ts - self._state_entry_ts
        if elapsed + 1e-9 < self._state_target_duration:
            return False

        if self._signal_state == SignalLight.GREEN:
            assert self._current_phase_id is not None
            maxed = self._continuous_green_sec + 1e-9 >= self._timings.max_green_sec
            if maxed:
                alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
                self._pending_phase_id = alt
                self._pending_green_sec = alt_green
                self._pending_recommended_sec = alt_rec
                self._pending_algorithm = alt_algo
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=alt,
                    executed_green_sec=alt_green or 0.0,
                    recommended_green_sec=self._active_recommended_green_sec,
                    committed_green_sec=self._active_committed_green_sec or 0.0,
                    actual_executed_green_sec=self._continuous_green_sec,
                    controller_override=True,
                    override_reason=(
                        f"max_continuous_green_forced_rotation_to_{alt}({alt_note})"
                        if alt is not None
                        else "max_continuous_green_no_alternative_all_red"
                    ),
                    decision_origin="controller_extension_cap",
                )
                reason = f"max_continuous_green_{self._timings.max_green_sec:.1f}s_reached"
            elif self._pending_phase_id is not None and self._pending_phase_id != self._current_phase_id:
                if self._pending_phase_id in self._blocked_phases:
                    old_p = self._pending_phase_id
                    alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                    alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
                    self._pending_phase_id = alt
                    self._pending_green_sec = alt_green
                    self._pending_recommended_sec = alt_rec
                    self._pending_algorithm = alt_algo
                    self._executed_decision = ExecutedDecision(
                        executed_phase_id=alt,
                        executed_green_sec=alt_green or 0.0,
                        recommended_green_sec=alt_rec,
                        committed_green_sec=alt_green or 0.0,
                        actual_executed_green_sec=self._continuous_green_sec,
                        controller_override=True,
                        override_reason=f"pending_phase_{old_p}_blocked_fallback_to_{alt or 'ALL_RED'}({alt_note})",
                        decision_origin="controller_blockage",
                    )
                reason = f"switch_to_pending_phase_{self._pending_phase_id or 'ALL_RED'}"
            else:
                # Assigned green expired without new pending phase: controller generates cyclic fallback override
                alt, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                alt_green, alt_rec, alt_algo = self._resolve_pending_duration(alt)
                self._pending_phase_id = alt
                self._pending_green_sec = alt_green
                self._pending_recommended_sec = alt_rec
                self._pending_algorithm = alt_algo
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=alt,
                    executed_green_sec=alt_green or 0.0,
                    recommended_green_sec=self._active_recommended_green_sec,
                    committed_green_sec=self._active_committed_green_sec or 0.0,
                    actual_executed_green_sec=self._continuous_green_sec,
                    controller_override=True,
                    override_reason=(
                        f"assigned_green_expired_controller_fallback_to_{alt}({alt_note})"
                        if alt is not None
                        else "assigned_green_expired_no_alternative_all_red"
                    ),
                    decision_origin="controller_fallback",
                )
                reason = "assigned_green_completed"
            self._enter_yellow(reason=reason)
            return True

        if self._signal_state == SignalLight.YELLOW:
            self._enter_all_red(reason="yellow_clearance_completed")
            return True

        # SignalLight.ALL_RED
        target = self._pending_phase_id
        if target is not None and target in self._blocked_phases:
            old_t = target
            target, alt_note = self._select_alternative_unblocked_phase(exclude_phase_id=self._last_green_phase_id)
            alt_green, alt_rec, alt_algo = self._resolve_pending_duration(target)
            self._pending_phase_id = target
            self._pending_green_sec = alt_green
            self._pending_recommended_sec = alt_rec
            self._pending_algorithm = alt_algo
            self._executed_decision = ExecutedDecision(
                executed_phase_id=target,
                executed_green_sec=alt_green or 0.0,
                recommended_green_sec=alt_rec,
                committed_green_sec=alt_green or 0.0,
                controller_override=True,
                override_reason=f"pending_phase_{old_t}_blocked_in_all_red_fallback_to_{target or 'ALL_RED'}({alt_note})",
                decision_origin="controller_blockage",
            )

        if target is None:
            self._executed_decision = ExecutedDecision(
                executed_phase_id=None,
                executed_green_sec=0.0,
                recommended_green_sec=(
                    self._latest_recommendation.green_duration_sec
                    if self._latest_recommendation is not None
                    else None
                ),
                committed_green_sec=0.0,
                controller_override=bool(self._blocked_phases),
                override_reason=(
                    "all_phases_blocked_or_unavailable_all_red_hold"
                    if self._blocked_phases
                    else "awaiting_eligible_phase_all_red_hold"
                ),
                decision_origin="controller_fallback",
            )
            self._state_target_duration = max(self._state_target_duration, elapsed)
            return False

        green_sec = self._pending_green_sec if self._pending_green_sec is not None else self._timings.min_green_sec
        self._enter_green(
            target,
            green_sec,
            recommended_sec=self._pending_recommended_sec,
            algorithm=self._pending_algorithm,
            reason="all_red_clearance_completed",
        )
        return True

    def _advance_clock_strictly_before_target(self, target_ts: float) -> None:
        while self._current_ts < target_ts - 1e-9:
            elapsed = self._current_ts - self._state_entry_ts
            remaining_in_state = max(0.0, self._state_target_duration - elapsed)

            if remaining_in_state <= 1e-9:
                did_transition = self._handle_boundary()
                if did_transition:
                    continue
                self._current_ts = target_ts
                break

            remaining_to_target = max(0.0, target_ts - self._current_ts)
            step_dt = min(remaining_to_target, remaining_in_state)
            self._current_ts += step_dt
            if self._signal_state == SignalLight.GREEN:
                self._continuous_green_sec += step_dt

            if self._current_ts < target_ts - 1e-9:
                new_elapsed = self._current_ts - self._state_entry_ts
                if new_elapsed + 1e-9 >= self._state_target_duration:
                    self._handle_boundary()

    def settle_boundaries(self) -> ControllerState:
        """Process any boundaries due right at `_current_ts`."""
        while True:
            elapsed = self._current_ts - self._state_entry_ts
            remaining_in_state = max(0.0, self._state_target_duration - elapsed)
            if remaining_in_state <= 1e-9:
                if not self._handle_boundary():
                    break
            else:
                break
        self._assert_conflict_invariant()
        return self.get_state()

    def _next_scheduled_boundary_ts(self) -> Optional[float]:
        """Return exact future timestamp of the current state's expiry, or None if holding ALL_RED."""
        if self._signal_state == SignalLight.ALL_RED and self._pending_phase_id is None:
            elapsed = self._current_ts - self._state_entry_ts
            if elapsed + 1e-9 >= self._state_target_duration:
                return None
        return self._state_entry_ts + self._state_target_duration

    def advance_to(
        self,
        target_timestamp_sec: float,
        *,
        recommendation: Optional[SchedulingDecision] = None,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> ControllerState:
        """Deterministically advance FSM to `target_timestamp_sec`.

        Event ordering at `target_timestamp_sec`:
        1. Advance clock to `target_timestamp_sec`, firing intermediate boundaries `< target_timestamp_sec`
           under the previously active blockage/state.
        2. Apply `blocked_phases` update associated with `target_timestamp_sec`.
        3. Apply `recommendation` arriving at `target_timestamp_sec`.
        4. Settle any state boundaries due right at `target_timestamp_sec`.
        """
        target_ts = self._validate_timestamp(target_timestamp_sec)
        validated_blocked = self._validate_blocked_phases(blocked_phases) if blocked_phases is not None else None
        if recommendation is not None:
            self._validate_recommendation(recommendation)

        # Step 1: Advance strictly < target_ts using prior blockage/state
        self._advance_clock_strictly_before_target(target_ts)

        # Step 2a: Apply blocked_phases update AT target_ts (never prematurely at previous ts)
        if validated_blocked is not None:
            self.set_blocked_phases(validated_blocked)

        # Step 2b: Apply recommendation arriving AT target_ts
        if recommendation is not None:
            self.submit_recommendation(recommendation, timestamp_sec=target_ts)

        # Step 3: Fire boundaries due right at target_ts
        return self.settle_boundaries()

    def advance_with_scheduler(
        self,
        target_timestamp_sec: float,
        decide_fn: Callable[[ControllerState], SchedulingDecision],
        *,
        cadence: Optional[SchedulingCadence] = None,
        cadence_interval_sec: float = 1.0,
        blocked_phases_fn: Optional[Callable[[float], AbstractSet[str]]] = None,
    ) -> List[RecommendationAuditRecord]:
        """Advance closed-loop to `target_timestamp_sec`, querying `decide_fn` only at up-to-date timestamps.

        Eliminates stale-state scheduling across large time steps by stopping at every intermediate
        boundary and cadence checkpoint `< target_timestamp_sec`, updating `blocked_phases` at that
        timestamp, querying `decide_fn(state_at_t)`, submitting the decision, and settling boundaries.
        """
        target_ts = self._validate_timestamp(target_timestamp_sec)
        if isinstance(cadence_interval_sec, bool) or not isinstance(cadence_interval_sec, (int, float)) or not math.isfinite(cadence_interval_sec) or cadence_interval_sec <= 0.0:
            raise ControllerInputError("cadence_interval_sec must be finite and > 0.0")

        audit_log: List[RecommendationAuditRecord] = []
        active_cadence = cadence

        def _evaluate_if_needed(ts_now: float) -> None:
            nonlocal active_cadence
            st_now = self.get_state()
            eff_cadence = active_cadence
            if eff_cadence is None:
                if self._active_algorithm is not None:
                    eff_cadence = default_cadence_for_algorithm(self._active_algorithm)
                else:
                    eff_cadence = SchedulingCadence.ON_PHASE_BOUNDARY
            if self.needs_scheduling_decision(eff_cadence):
                rec = decide_fn(st_now)
                if active_cadence is None:
                    active_cadence = default_cadence_for_algorithm(rec.algorithm)
                audit_log.append(
                    RecommendationAuditRecord(
                        timestamp_sec=ts_now,
                        controller_state_at_decision=st_now.signal_state,
                        current_phase_at_decision=st_now.current_phase_id,
                        decision=rec,
                    )
                )
                self.submit_recommendation(rec, timestamp_sec=ts_now)

        # Handle start timestamp immediately if needed
        if blocked_phases_fn is not None:
            self.set_blocked_phases(self._validate_blocked_phases(blocked_phases_fn(self._current_ts)))
        _evaluate_if_needed(self._current_ts)
        self.settle_boundaries()

        while self._current_ts < target_ts - 1e-9:
            boundary_ts = self._next_scheduled_boundary_ts()
            candidates: List[float] = [target_ts]
            if boundary_ts is not None and boundary_ts > self._current_ts + 1e-9 and boundary_ts <= target_ts + 1e-9:
                candidates.append(min(target_ts, boundary_ts))

            eff_cadence = active_cadence or (
                default_cadence_for_algorithm(self._active_algorithm)
                if self._active_algorithm is not None
                else SchedulingCadence.ON_PHASE_BOUNDARY
            )
            if eff_cadence == SchedulingCadence.ADAPTIVE_INTERVAL and self._signal_state == SignalLight.GREEN:
                min_green_ts = self._state_entry_ts + self._timings.min_green_sec
                if min_green_ts > self._current_ts + 1e-9:
                    candidates.append(min(target_ts, min_green_ts))
                else:
                    candidates.append(min(target_ts, self._current_ts + cadence_interval_sec))

            next_ts = min(candidates)
            if next_ts <= self._current_ts + 1e-9:
                next_ts = target_ts

            self._advance_clock_strictly_before_target(next_ts)
            if blocked_phases_fn is not None:
                self.set_blocked_phases(self._validate_blocked_phases(blocked_phases_fn(next_ts)))

            # If YELLOW or ALL_RED just completed and already has a pending phase, settle into GREEN
            # first so next decision sees the active GREEN phase or clean ALL_RED hold.
            if self._signal_state in {SignalLight.YELLOW, SignalLight.ALL_RED} and self._pending_phase_id is not None:
                self.settle_boundaries()

            _evaluate_if_needed(next_ts)
            self.settle_boundaries()

        return audit_log

    def step(
        self,
        dt_sec: float,
        *,
        recommendation: Optional[SchedulingDecision] = None,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> ControllerState:
        """Advance deterministic simulation clock by `dt_sec >= 0.0`."""
        if isinstance(dt_sec, bool) or not isinstance(dt_sec, (int, float)):
            raise ControllerInputError(f"dt_sec must be numeric, got {dt_sec!r}")
        dt = float(dt_sec)
        if not math.isfinite(dt) or dt < 0.0:
            raise ControllerInputError(f"dt_sec must be finite and >= 0.0, got {dt_sec!r}")
        return self.advance_to(
            self._current_ts + dt,
            recommendation=recommendation,
            blocked_phases=blocked_phases,
        )
