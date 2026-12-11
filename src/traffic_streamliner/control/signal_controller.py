"""Deterministic simulation-only traffic signal Finite State Machine (FSM) controller.

Safety & Scope Notice:
- Research prototype & simulation FSM only; cannot interact with physical road signals.
- Independent of computer vision (`vision/`) and individual scheduler internals.
- Strictly enforces GREEN -> YELLOW -> ALL_RED -> GREEN clearance sequences,
  minimum green, maximum continuous green, conflict matrix invariants, and
  explicit blocked-phase restrictions without using wall-clock timing or `time.sleep()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import AbstractSet, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.config import SignalControlConfig, SignalTimingsConfig
from traffic_streamliner.core.models import (
    Approach,
    PhaseDefinition,
    PhasePlanType,
    SchedulingDecision,
    SignalLight,
)

ALL_APPROACHES: Tuple[str, ...] = tuple(a.value for a in Approach)


class ControllerError(ValueError):
    """Base error raised for invalid signal controller configuration or transitions."""


class ControllerInputError(ControllerError):
    """Raised when invalid timestamps, recommendations, or blocked phases are supplied."""


class ConflictInvariantError(RuntimeError):
    """Raised if incompatible approaches ever attempt simultaneous non-RED signals."""


@dataclass(frozen=True)
class ExecutedDecision:
    """Separates controller-executed timing/phase from original scheduler recommendation."""

    executed_phase_id: Optional[str]
    executed_green_sec: float
    controller_override: bool
    override_reason: str = ""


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

    # Validate conflict symmetry and ensure non-identical phases without shared compatibility conflict
    matrix: Dict[str, Set[str]] = {pid: set() for pid in phase_map}
    for pid, pdef in phase_map.items():
        for cid in pdef.conflicting_phases:
            if cid not in phase_map:
                raise ControllerError(
                    f"Phase '{pid}' lists unknown conflicting phase '{cid}'"
                )
            matrix[pid].add(cid)
            matrix[cid].add(pid)

    # Ensure every pair of distinct phases is marked conflicting unless identical (impossible)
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
    - Same-phase extension: bounded by `max_green_sec - continuous_green_sec` without
      ever resetting `continuous_green_sec`.
    - Max continuous green policy: forces `GREEN -> YELLOW -> ALL_RED`, selecting
      another eligible unblocked phase (pending recommendation if different & unblocked,
      else next cyclic unblocked phase). If none is available, holds safely in `ALL_RED`.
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
    ) -> None:
        if not intersection_id or not str(intersection_id).strip():
            raise ControllerError("intersection_id must be a non-empty string")
        if not math.isfinite(start_timestamp_sec) or start_timestamp_sec < 0.0:
            raise ControllerInputError(
                f"start_timestamp_sec must be finite and >= 0.0, got {start_timestamp_sec!r}"
            )

        self._intersection_id = str(intersection_id)
        self._phases: Tuple[PhaseDefinition, ...] = tuple(phases)
        self._phase_by_id: Dict[str, PhaseDefinition] = {p.phase_id: p for p in self._phases}
        self._phase_order: List[str] = [p.phase_id for p in self._phases]
        self._timings = timings
        self._phase_plan = phase_plan
        self._conflict_matrix = validate_conflict_matrix(self._phases, phase_plan=phase_plan)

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
        self._state_entry_ts: float = self._start_ts
        self._state_target_duration: float = self._initial_all_red_sec
        self._continuous_green_sec: float = 0.0
        self._blocked_phases: Set[str] = set()
        self._latest_recommendation: Optional[SchedulingDecision] = None
        self._executed_decision: Optional[ExecutedDecision] = None
        self._transition_reason: str = "safe_startup_all_red"
        self._transition_history: List[SignalTransitionEvent] = []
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

    def reset(self, *, start_timestamp_sec: Optional[float] = None) -> ControllerState:
        """Reset FSM state, timers, pending recommendations, blocked phases, and history."""
        if start_timestamp_sec is not None:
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
        self._state_entry_ts = self._start_ts
        self._state_target_duration = self._initial_all_red_sec
        self._continuous_green_sec = 0.0
        self._blocked_phases.clear()
        self._latest_recommendation = None
        self._executed_decision = None
        self._transition_reason = "controller_reset_all_red"
        self._transition_history.clear()
        self._last_green_phase_id = None

        self._assert_conflict_invariant()
        return self.get_state()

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

        # Confirm no conflicting phase shares any active approach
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

    def _select_alternative_unblocked_phase(
        self,
        *,
        exclude_phase_id: Optional[str],
    ) -> Optional[str]:
        """Select a safe alternative unblocked phase when forced off current phase."""
        # 1. Prefer pending phase if already different and unblocked
        if (
            self._pending_phase_id is not None
            and self._pending_phase_id != exclude_phase_id
            and self._pending_phase_id not in self._blocked_phases
        ):
            return self._pending_phase_id

        # 2. Prefer latest recommendation if different and unblocked
        if (
            self._latest_recommendation is not None
            and self._latest_recommendation.selected_phase_id != exclude_phase_id
            and self._latest_recommendation.selected_phase_id not in self._blocked_phases
        ):
            return self._latest_recommendation.selected_phase_id

        # 3. Deterministic cyclic fallback across unblocked phases
        n = len(self._phase_order)
        if exclude_phase_id in self._phase_order:
            start_idx = (self._phase_order.index(exclude_phase_id) + 1) % n
        else:
            start_idx = 0

        for offset in range(n):
            cand = self._phase_order[(start_idx + offset) % n]
            if cand != exclude_phase_id and cand not in self._blocked_phases:
                return cand
        return None

    def set_blocked_phases(self, blocked_phases: AbstractSet[str]) -> None:
        """Update active blocked-phase restrictions and apply safe transitions if active is blocked."""
        self._blocked_phases = self._validate_blocked_phases(blocked_phases)

        if self._signal_state == SignalLight.GREEN and self._current_phase_id in self._blocked_phases:
            # Active green phase became blocked: initiate immediate safe YELLOW -> ALL_RED clearance
            alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
            self._pending_phase_id = alt
            self._pending_green_sec = self._timings.min_green_sec if alt is not None else None
            self._executed_decision = ExecutedDecision(
                executed_phase_id=alt,
                executed_green_sec=0.0,
                controller_override=True,
                override_reason=f"active_phase_{self._current_phase_id}_blocked_safe_clearance",
            )
            self._enter_yellow(reason=f"active_phase_{self._current_phase_id}_blocked")
        elif self._signal_state == SignalLight.YELLOW and self._pending_phase_id in self._blocked_phases:
            alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
            self._pending_phase_id = alt
            self._pending_green_sec = self._timings.min_green_sec if alt is not None else None
        elif self._signal_state == SignalLight.ALL_RED and self._pending_phase_id in self._blocked_phases:
            alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._last_green_phase_id)
            self._pending_phase_id = alt
            self._pending_green_sec = self._timings.min_green_sec if alt is not None else None

    def submit_recommendation(
        self,
        decision: SchedulingDecision,
        *,
        timestamp_sec: Optional[float] = None,
    ) -> ControllerState:
        """Validate and register a SchedulingDecision without compromising FSM invariants."""
        if timestamp_sec is not None:
            self._validate_timestamp(timestamp_sec)
            # Note: caller may submit recommendation at current_ts or advance explicitly via advance_to()

        target_phase_id, raw_green_sec = self._validate_recommendation(decision)
        self._latest_recommendation = decision
        clamped_green, was_clamped, clamp_note = self._clamp_phase_green(raw_green_sec)

        # Blocked recommendation cannot receive green while blocked
        if target_phase_id in self._blocked_phases:
            self._executed_decision = ExecutedDecision(
                executed_phase_id=self._pending_phase_id,
                executed_green_sec=0.0,
                controller_override=True,
                override_reason=f"recommended_phase_{target_phase_id}_is_blocked",
            )
            return self.get_state()

        if self._signal_state == SignalLight.ALL_RED:
            # During an active transition ALL_RED, lock `_pending_phase_id` until GREEN begins.
            # Only adopt a new recommendation when resting in ALL_RED (`_pending_phase_id is None`).
            if self._pending_phase_id is None:
                self._pending_phase_id = target_phase_id
                self._pending_green_sec = clamped_green
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=target_phase_id,
                    executed_green_sec=clamped_green,
                    controller_override=was_clamped,
                    override_reason=clamp_note,
                )
            else:
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=self._pending_phase_id,
                    executed_green_sec=self._pending_green_sec or self._timings.min_green_sec,
                    controller_override=True,
                    override_reason="clearance_all_red_locked_pending_phase",
                )
            return self.get_state()

        if self._signal_state == SignalLight.YELLOW:
            # Update pending target for post-clearance GREEN without touching YELLOW duration
            if target_phase_id != self._current_phase_id:
                self._pending_phase_id = target_phase_id
                self._pending_green_sec = clamped_green
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=target_phase_id,
                    executed_green_sec=clamped_green,
                    controller_override=was_clamped,
                    override_reason=clamp_note,
                )
            return self.get_state()

        # Currently GREEN
        if target_phase_id == self._current_phase_id:
            remaining_max = max(0.0, self._timings.max_green_sec - self._continuous_green_sec)
            if remaining_max <= 1e-9:
                # Max continuous green reached -> cannot extend; prepare safe switch
                alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                self._pending_phase_id = alt
                self._pending_green_sec = self._timings.min_green_sec if alt is not None else None
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=alt,
                    executed_green_sec=0.0,
                    controller_override=True,
                    override_reason="max_continuous_green_reached_reject_extension",
                )
                return self.get_state()

            # Bounded extension within remaining maximum continuous green allowance
            elapsed_green = max(0.0, self._current_ts - self._state_entry_ts)
            allowed_extension = min(raw_green_sec, remaining_max)
            new_target = min(
                self._timings.max_green_sec,
                max(self._state_target_duration, elapsed_green + allowed_extension),
            )
            self._state_target_duration = new_target
            self._pending_phase_id = None
            self._pending_green_sec = None
            bounded_override = (allowed_extension + 1e-9 < raw_green_sec) or was_clamped
            self._executed_decision = ExecutedDecision(
                executed_phase_id=self._current_phase_id,
                executed_green_sec=new_target,
                controller_override=bounded_override,
                override_reason=(
                    f"bounded_same_phase_extension_capped_at_{new_target:.2f}s"
                    if bounded_override
                    else ""
                ),
            )
            return self.get_state()

        # Different phase recommended during GREEN: schedule switch (respecting min_green)
        self._pending_phase_id = target_phase_id
        self._pending_green_sec = clamped_green
        # Earliest switch allowed is max(min_green_sec, elapsed_green)
        elapsed_green = max(0.0, self._current_ts - self._state_entry_ts)
        self._state_target_duration = max(self._timings.min_green_sec, elapsed_green)
        self._executed_decision = ExecutedDecision(
            executed_phase_id=target_phase_id,
            executed_green_sec=clamped_green,
            controller_override=was_clamped,
            override_reason=clamp_note,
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
        override: bool,
    ) -> None:
        self._transition_history.append(
            SignalTransitionEvent(
                timestamp_sec=self._current_ts,
                previous_state=prev_state,
                next_state=next_state,
                previous_phase_id=prev_phase,
                next_phase_id=next_phase,
                transition_reason=reason,
                original_recommendation=self._latest_recommendation,
                executed_green_sec=executed_green,
                controller_override=override,
            )
        )

    def _enter_yellow(self, *, reason: str) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        self._last_green_phase_id = prev_phase
        self._signal_state = SignalLight.YELLOW
        self._state_entry_ts = self._current_ts
        self._state_target_duration = self._timings.yellow_sec
        self._transition_reason = reason
        override = bool(self._executed_decision and self._executed_decision.controller_override)
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.YELLOW,
            prev_phase=prev_phase,
            next_phase=prev_phase,
            reason=reason,
            executed_green=None,
            override=override,
        )
        self._assert_conflict_invariant()

    def _enter_all_red(self, *, reason: str) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        self._signal_state = SignalLight.ALL_RED
        self._current_phase_id = None
        self._continuous_green_sec = 0.0
        self._state_entry_ts = self._current_ts
        self._state_target_duration = self._timings.all_red_sec
        self._transition_reason = reason
        override = bool(self._executed_decision and self._executed_decision.controller_override)
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.ALL_RED,
            prev_phase=prev_phase,
            next_phase=None,
            reason=reason,
            executed_green=None,
            override=override,
        )
        self._assert_conflict_invariant()

    def _enter_green(self, phase_id: str, green_sec: float, *, reason: str) -> None:
        prev_state = self._signal_state
        prev_phase = self._current_phase_id
        bounded_green, was_clamped, clamp_note = self._clamp_phase_green(green_sec)
        self._signal_state = SignalLight.GREEN
        self._current_phase_id = phase_id
        self._pending_phase_id = None
        self._pending_green_sec = None
        self._continuous_green_sec = 0.0
        self._state_entry_ts = self._current_ts
        self._state_target_duration = bounded_green
        self._transition_reason = reason
        self._executed_decision = ExecutedDecision(
            executed_phase_id=phase_id,
            executed_green_sec=bounded_green,
            controller_override=was_clamped or (
                bool(self._executed_decision and self._executed_decision.controller_override)
            ),
            override_reason=clamp_note or (
                self._executed_decision.override_reason if self._executed_decision else ""
            ),
        )
        self._record_transition(
            prev_state=prev_state,
            next_state=SignalLight.GREEN,
            prev_phase=prev_phase,
            next_phase=phase_id,
            reason=reason,
            executed_green=bounded_green,
            override=self._executed_decision.controller_override,
        )
        self._assert_conflict_invariant()

    def _handle_boundary(self) -> bool:
        """Execute state transition if the current state's target duration has elapsed.

        Returns True if a transition occurred, False if holding in ALL_RED waiting for a phase.
        """
        elapsed = self._current_ts - self._state_entry_ts
        if elapsed + 1e-9 < self._state_target_duration:
            return False

        if self._signal_state == SignalLight.GREEN:
            assert self._current_phase_id is not None
            maxed = self._continuous_green_sec + 1e-9 >= self._timings.max_green_sec
            if maxed:
                alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                self._pending_phase_id = alt
                self._pending_green_sec = self._timings.min_green_sec if alt is not None else None
                self._executed_decision = ExecutedDecision(
                    executed_phase_id=alt,
                    executed_green_sec=self._pending_green_sec or 0.0,
                    controller_override=True,
                    override_reason=(
                        f"max_continuous_green_forced_rotation_to_{alt}"
                        if alt is not None
                        else "max_continuous_green_no_alternative_all_red"
                    ),
                )
                reason = f"max_continuous_green_{self._timings.max_green_sec:.1f}s_reached"
            elif self._pending_phase_id is not None and self._pending_phase_id != self._current_phase_id:
                if self._pending_phase_id in self._blocked_phases:
                    alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                    self._pending_phase_id = alt
                reason = f"switch_to_pending_phase_{self._pending_phase_id or 'ALL_RED'}"
            else:
                # Assigned green expired without new pending phase; rotate safely if alternative exists
                alt = self._select_alternative_unblocked_phase(exclude_phase_id=self._current_phase_id)
                self._pending_phase_id = alt
                self._pending_green_sec = self._timings.min_green_sec if alt is not None else None
                reason = "assigned_green_completed"
            self._enter_yellow(reason=reason)
            return True

        if self._signal_state == SignalLight.YELLOW:
            self._enter_all_red(reason="yellow_clearance_completed")
            return True

        # SignalLight.ALL_RED
        target = self._pending_phase_id
        if target is not None and target in self._blocked_phases:
            target = self._select_alternative_unblocked_phase(exclude_phase_id=self._last_green_phase_id)
            self._pending_phase_id = target

        if target is None:
            # Hold safely in ALL_RED (startup waiting for recommendation, or all phases blocked/unavailable)
            self._state_target_duration = max(self._state_target_duration, elapsed)
            return False

        green_sec = self._pending_green_sec if self._pending_green_sec is not None else self._timings.min_green_sec
        self._enter_green(target, green_sec, reason="all_red_clearance_completed")
        return True

    def advance_to(
        self,
        target_timestamp_sec: float,
        *,
        recommendation: Optional[SchedulingDecision] = None,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> ControllerState:
        """Deterministically advance FSM to `target_timestamp_sec` without skipping clearances."""
        target_ts = self._validate_timestamp(target_timestamp_sec)

        if blocked_phases is not None:
            self.set_blocked_phases(blocked_phases)

        rec_applied = False

        # Step 1: Advance time up to target_ts, firing all intermediate boundaries strictly < target_ts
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

            # Only fire boundary immediately if we haven't reached target_ts yet;
            # boundaries occurring right at target_ts wait until `recommendation` at target_ts is evaluated.
            if self._current_ts < target_ts - 1e-9:
                new_elapsed = self._current_ts - self._state_entry_ts
                if new_elapsed + 1e-9 >= self._state_target_duration:
                    self._handle_boundary()

        # Step 2: Apply recommendation arriving at target_ts
        if recommendation is not None and not rec_applied:
            self.submit_recommendation(recommendation)
            rec_applied = True

        # Step 3: Process any boundary due right at target_ts (including zero-wait ALL_RED -> GREEN)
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
