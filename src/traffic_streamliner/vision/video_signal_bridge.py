"""Offline causal bridge connecting YOLOv8/ByteTrack/ROI/Density to Starvation, Scheduler & FSM.

IMPORTANT SCOPE & SAFETY NOTICE:
- Offline research demonstration ONLY; never drives or connects to physical traffic signal hardware.
- Strictly causal frame-by-frame processing: decisions at timestamp `t` depend solely on observations
  at or prior to `t` (zero future-frame leakage).
- Preserves `SourceType.VIDEO` and `MetricPrecision.ESTIMATED` throughout and explicitly reports
  unavailable, outgoing, or monitoring-only lanes without fabricating traffic counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from traffic_streamliner.analysis import DensityAnalyzer, DensitySnapshot
from traffic_streamliner.config import AppConfig
from traffic_streamliner.control import (
    ControllerState,
    SchedulingCadence,
    SignalController,
    SignalTransitionEvent,
    StarvationEvent,
    StarvationMonitor,
    default_cadence_for_algorithm,
)
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    LaneObservation,
    MetricPrecision,
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    SchedulingDecision,
    SignalLight,
    SourceType,
)
from traffic_streamliner.scheduling import (
    BaseScheduler,
    SchedulingHistory,
    create_scheduler,
)

DEPLOYMENT_DISCLAIMER = (
    "Offline research demonstration only; derived from estimated video telemetry and a virtual FSM — "
    "not certified for physical traffic signal control."
)


@dataclass(frozen=True)
class VideoSignalStep:
    """Single causal step output from the video-driven virtual signal pipeline."""

    timestamp_sec: float
    source_type: str
    metric_precision: str
    signal_state: str
    active_phase_id: Optional[str]
    pending_phase_id: Optional[str]
    remaining_state_sec: float
    continuous_green_sec: float
    approach_lights: Dict[str, str]
    most_congested_eligible_lane: Optional[str]
    eligible_lanes_summary: Dict[str, Dict[str, Any]]
    unavailable_or_ineligible_lanes: List[str]
    decision_issued_now: bool
    recommended_phase_id: Optional[str]
    recommended_green_sec: Optional[float]
    recommendation_reason: str
    candidate_scores: Dict[str, float]
    starvation_override: bool
    new_starvation_events: List[Dict[str, Any]]
    new_signal_transitions: List[Dict[str, Any]]


class VideoSignalBridge:
    """Causal per-frame bridge from video lane observations to virtual signal controller FSM."""

    def __init__(
        self,
        config: AppConfig,
        *,
        intersection_id: str = "VIDEO_DEMO_I1",
        algorithm: SchedulingAlgorithm = SchedulingAlgorithm.HYBRID,
        phase_plan: Optional[PhasePlanType] = None,
        starvation_enabled: Optional[bool] = None,
        adaptive_decision_interval_sec: Optional[float] = None,
    ) -> None:
        self._cfg = config
        self._intersection_id = intersection_id
        self._algorithm = algorithm
        self._phase_plan = phase_plan or config.signal_control.phase_plan
        self._phases: List[PhaseDefinition] = config.signal_control.build_phases(self._phase_plan)
        self._decision_interval = (
            adaptive_decision_interval_sec
            if adaptive_decision_interval_sec is not None
            else config.simulation.adaptive_decision_interval_sec
        )

        self._density = DensityAnalyzer(config.density)
        starv_cfg = config.starvation
        if starvation_enabled is not None and starvation_enabled != starv_cfg.enabled:
            from dataclasses import replace

            starv_cfg = replace(starv_cfg, enabled=starvation_enabled)
        self._starvation = StarvationMonitor.from_config(
            intersection_id, starv_cfg, phases=self._phases
        )
        self._scheduler: BaseScheduler = create_scheduler(algorithm, config)
        self._cadence: SchedulingCadence = default_cadence_for_algorithm(algorithm)
        self._controller = SignalController.from_config(
            intersection_id,
            config.signal_control,
            plan_override=self._phase_plan,
            start_timestamp_sec=0.0,
        )
        self._sched_history = SchedulingHistory()

        self._last_ts: Optional[float] = None
        self._next_decision_ts: float = 0.0
        self._starv_cursor: int = 0
        self._trans_cursor: int = 0
        self._last_decision: Optional[SchedulingDecision] = None
        self._decisions_log: List[Dict[str, Any]] = []
        self._transitions_log: List[Dict[str, Any]] = []
        self._starvation_log: List[Dict[str, Any]] = []
        self._steps: List[VideoSignalStep] = []
        self._latest_lane_states: Dict[str, Any] = {}

    @property
    def latest_lane_states(self) -> Dict[str, Any]:
        """Return latest analyzed LaneState mapping (read-only copy)."""
        return dict(self._latest_lane_states)

    def process_observations(
        self,
        observations: Iterable[LaneObservation],
        *,
        timestamp_sec: float,
    ) -> VideoSignalStep:
        """Process one causal timestamp of video observations without future-frame lookahead."""
        ts = float(timestamp_sec)
        if self._last_ts is not None and ts < self._last_ts - 1e-9:
            raise ValueError(
                f"Non-monotonic causal timestamp: got {ts:.4f}s < previous {self._last_ts:.4f}s"
            )
        self._last_ts = ts

        obs_list = list(observations)
        for obs in obs_list:
            if obs.source_type != SourceType.VIDEO:
                raise ValueError(
                    f"VideoSignalBridge requires VIDEO provenance, got {obs.source_type.value}"
                )

        # 1. Advance virtual FSM clock up to current causal timestamp first (never stale state)
        ctrl_state: ControllerState = self._controller.advance_to(ts)

        # 2. Compute PCU density snapshot from current observations only
        dens: DensitySnapshot = self._density.analyze_observations(
            obs_list, elapsed_sec=max(ts, 1e-6)
        )
        self._latest_lane_states = dict(dens.lane_states)

        # 3. Assemble standardized IntersectionSnapshot preserving VIDEO / ESTIMATED provenance
        eligible_states = [
            st for st in dens.lane_states.values() if st.scheduling_eligible and st.observation_available
        ]
        total_discharged = sum(
            st.discharged_count for st in dens.lane_states.values() if st.observation_available
        )
        avg_wait = (
            sum(st.queued_wait_time_sec for st in eligible_states) / len(eligible_states)
            if eligible_states
            else 0.0
        )
        wait_candidates = [
            st.oldest_queued_wait_sec
            for st in eligible_states
            if st.oldest_queued_wait_sec is not None
        ]
        max_wait = max(wait_candidates) if wait_candidates else 0.0
        total_tp = sum(st.throughput_vpm for st in eligible_states)

        active_phase = ctrl_state.current_phase_id or self._phases[0].phase_id
        raw_snap = IntersectionSnapshot(
            intersection_id=self._intersection_id,
            timestamp_sec=ts,
            source_type=SourceType.VIDEO,
            metric_precision=MetricPrecision.ESTIMATED,
            algorithm=self._algorithm,
            phase_plan=self._phase_plan,
            active_phase_id=active_phase,
            signal_state=ctrl_state.signal_state,
            remaining_sec=ctrl_state.remaining_state_sec,
            assigned_green_sec=ctrl_state.committed_green_sec,
            lane_states=dens.lane_states,
            approach_lights=dict(ctrl_state.approach_lights),
            total_discharged=total_discharged,
            throughput_vpm=total_tp,
            avg_queued_wait_sec=avg_wait,
            max_queued_wait_sec=max_wait,
            most_congested_lane=dens.most_congested_eligible_lane,
            last_decision=self._last_decision,
            blocked_phases=tuple(ctrl_state.blocked_phases),
        )

        # 4. Evaluate starvation monitor on causal snapshot (handles unavailable lanes honestly)
        starv_res = self._starvation.evaluate_snapshot(raw_snap)
        enriched_snap = starv_res.enriched_snapshot

        # 5. Query scheduler strictly on deterministic cadence / FSM need (zero future lookahead)
        need_fsm = self._controller.needs_scheduling_decision(self._cadence)
        adaptive_due = (
            self._cadence == SchedulingCadence.ADAPTIVE_INTERVAL
            and ts + 1e-9 >= self._next_decision_ts
        )
        issued_now = False
        if need_fsm or adaptive_due:
            decision = self._scheduler.select_phase(
                enriched_snap,
                self._phases,
                ctrl_state.current_phase_id,
                ts,
                history=self._sched_history,
            )
            self._last_decision = decision
            issued_now = True
            self._sched_history.last_served_phase_id = decision.selected_phase_id
            self._sched_history.recent_decisions.append(decision)
            if adaptive_due:
                while self._next_decision_ts <= ts + 1e-9:
                    self._next_decision_ts += self._decision_interval

            ctrl_state = self._controller.advance_to(ts, recommendation=decision)
            self._decisions_log.append(
                {
                    "timestamp_sec": round(ts, 4),
                    "source_type": decision.source_type.value,
                    "metric_precision": decision.metric_precision.value,
                    "algorithm": decision.algorithm.value,
                    "selected_phase_id": decision.selected_phase_id,
                    "recommended_green_sec": round(decision.green_duration_sec, 4),
                    "priority_score": round(decision.priority_score, 6),
                    "starvation_override": decision.starvation_override,
                    "candidate_scores": {k: round(v, 6) for k, v in decision.candidate_scores.items()},
                    "reason": decision.reason,
                    "controller_state": ctrl_state.signal_state.value,
                    "active_phase_id": ctrl_state.current_phase_id,
                    "pending_phase_id": ctrl_state.pending_phase_id,
                }
            )

        # 6. Collect incremental starvation & transition events at causal timestamp `ts`
        s_batch = self._starvation.get_event_batch_since(self._starv_cursor)
        self._starv_cursor = s_batch.next_cursor
        new_starv: List[Dict[str, Any]] = []
        for ev in s_batch.events:
            rec = _serialize_starvation_event(ev)
            new_starv.append(rec)
            self._starvation_log.append(rec)

        t_batch = self._controller.get_transition_batch_since(self._trans_cursor)
        self._trans_cursor = t_batch.next_cursor
        new_trans: List[Dict[str, Any]] = []
        for tev in t_batch.events:
            trec = _serialize_transition_event(tev)
            new_trans.append(trec)
            self._transitions_log.append(trec)

        elig_summary: Dict[str, Dict[str, Any]] = {}
        unavail_lanes: List[str] = []
        for lid, st in sorted(enriched_snap.lane_states.items()):
            if not st.scheduling_eligible or not st.observation_available:
                unavail_lanes.append(
                    f"{lid}({st.lane_role.value},obs={'avail' if st.observation_available else 'unavail'})"
                )
                continue
            elig_summary[lid] = {
                "approach": st.approach,
                "occupancy": st.current_occupancy_count,
                "queued": st.queued_count,
                "pcu_load": round(st.pcu_load, 3),
                "density_score": round(st.density_score, 4),
                "congestion_level": st.congestion_level.value,
                "estimated_oldest_wait_sec": (
                    round(st.oldest_queued_wait_sec, 3) if st.oldest_queued_wait_sec is not None else None
                ),
                "aging_score": round(st.aging_score, 4),
                "starvation_triggered": st.starvation_triggered,
            }

        step = VideoSignalStep(
            timestamp_sec=round(ts, 4),
            source_type=SourceType.VIDEO.value,
            metric_precision=MetricPrecision.ESTIMATED.value,
            signal_state=ctrl_state.signal_state.value,
            active_phase_id=ctrl_state.current_phase_id,
            pending_phase_id=ctrl_state.pending_phase_id,
            remaining_state_sec=round(ctrl_state.remaining_state_sec, 3),
            continuous_green_sec=round(ctrl_state.continuous_green_sec, 3),
            approach_lights={k: v.value for k, v in ctrl_state.approach_lights.items()},
            most_congested_eligible_lane=dens.most_congested_eligible_lane,
            eligible_lanes_summary=elig_summary,
            unavailable_or_ineligible_lanes=unavail_lanes,
            decision_issued_now=issued_now,
            recommended_phase_id=self._last_decision.selected_phase_id if self._last_decision else None,
            recommended_green_sec=(
                round(self._last_decision.green_duration_sec, 3) if self._last_decision else None
            ),
            recommendation_reason=self._last_decision.reason if self._last_decision else "",
            candidate_scores=(
                {k: round(v, 4) for k, v in self._last_decision.candidate_scores.items()}
                if self._last_decision
                else {}
            ),
            starvation_override=bool(self._last_decision.starvation_override) if self._last_decision else False,
            new_starvation_events=new_starv,
            new_signal_transitions=new_trans,
        )
        self._steps.append(step)
        return step

    def build_summary(self, *, source_label: str, unique_track_ids: int = 0) -> Dict[str, Any]:
        """Return full JSON-serializable summary preserving safety disclaimers & provenance."""
        ctrl_state = self._controller.get_state()
        return {
            "is_offline_research_demo": True,
            "deployment_status": "OFFLINE_RESEARCH_DEMO_NOT_FOR_PHYSICAL_SIGNALS",
            "disclaimer": DEPLOYMENT_DISCLAIMER,
            "intersection_id": self._intersection_id,
            "source_label": source_label,
            "source_type": SourceType.VIDEO.value,
            "metric_precision": MetricPrecision.ESTIMATED.value,
            "algorithm": self._algorithm.value,
            "phase_plan": self._phase_plan.value,
            "processed_steps": len(self._steps),
            "duration_observed_sec": round(self._last_ts or 0.0, 4),
            "unique_track_ids_observed": unique_track_ids,
            "fsm_constraints_sec": {
                "min_green_sec": self._cfg.signal_control.timings.min_green_sec,
                "max_green_sec": self._cfg.signal_control.timings.max_green_sec,
                "yellow_sec": self._cfg.signal_control.timings.yellow_sec,
                "all_red_sec": self._cfg.signal_control.timings.all_red_sec,
            },
            "final_controller_state": {
                "signal_state": ctrl_state.signal_state.value,
                "active_phase_id": ctrl_state.current_phase_id,
                "pending_phase_id": ctrl_state.pending_phase_id,
                "remaining_state_sec": round(ctrl_state.remaining_state_sec, 3),
                "continuous_green_sec": round(ctrl_state.continuous_green_sec, 3),
                "approach_lights": {k: v.value for k, v in ctrl_state.approach_lights.items()},
                "total_transitions": len(self._transitions_log),
            },
            "total_decisions_issued": len(self._decisions_log),
            "total_starvation_events": len(self._starvation_log),
            "decisions": list(self._decisions_log),
            "transitions": list(self._transitions_log),
            "starvation_events": list(self._starvation_log),
            "timeline": [asdict(s) for s in self._steps],
        }


def _serialize_starvation_event(ev: StarvationEvent) -> Dict[str, Any]:
    return {
        "sequence_id": ev.sequence_id,
        "timestamp_sec": round(ev.timestamp_sec, 4),
        "event_type": ev.event_type.value,
        "lane_id": ev.lane_id,
        "approach": ev.approach,
        "phase_id": ev.phase_id,
        "oldest_queued_wait_sec": (
            round(ev.oldest_queued_wait_sec, 4) if ev.oldest_queued_wait_sec is not None else None
        ),
        "aging_score": round(ev.aging_score, 6),
        "source_type": ev.source_type.value,
        "metric_precision": ev.metric_precision.value,
        "resolution_status": ev.resolution_status.value,
    }


def _serialize_transition_event(ev: SignalTransitionEvent) -> Dict[str, Any]:
    return {
        "sequence_id": ev.sequence_id,
        "timestamp_sec": round(ev.timestamp_sec, 4),
        "previous_state": ev.previous_state.value,
        "next_state": ev.next_state.value,
        "previous_phase_id": ev.previous_phase_id,
        "next_phase_id": ev.next_phase_id,
        "transition_reason": ev.transition_reason,
        "recommended_green_sec": (
            round(ev.recommended_green_sec, 3) if ev.recommended_green_sec is not None else None
        ),
        "committed_green_sec": (
            round(ev.committed_green_sec, 3) if ev.committed_green_sec is not None else None
        ),
        "actual_green_sec": round(ev.actual_green_sec, 3) if ev.actual_green_sec is not None else None,
        "controller_override": ev.controller_override,
        "override_reason": ev.override_reason,
    }


def annotate_virtual_signal_hud(frame: np.ndarray, step: VideoSignalStep) -> np.ndarray:
    """Overlay compact Virtual Signal HUD strip cleanly below the top detection HUD."""
    out = frame.copy()
    h, w = out.shape[:2]
    # Top detection HUD sits around y=0..26; place strip at y=28..54 above intersection ROIs
    y0 = 28 if h > 160 else 0
    bar_h = 26
    y1 = min(h, y0 + bar_h)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, y0), (w, y1), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.80, out, 0.20, 0, out)

    sig_color = {
        "green": (80, 220, 120),
        "yellow": (0, 215, 255),
        "all_red": (70, 70, 240),
    }.get(step.signal_state, (200, 210, 220))

    rec_str = f"Rec:{step.recommended_phase_id}({step.recommended_green_sec or 0:.0f}s)" if step.recommended_phase_id else "Rec:none"
    txt = (
        f"[OFFLINE DEMO] Virtual Signal: {step.signal_state.upper()} "
        f"({step.active_phase_id or 'ALL_RED'}, rem={step.remaining_state_sec:.1f}s) | "
        f"{rec_str} | t={step.timestamp_sec:.2f}s"
    )
    cv2.putText(
        out,
        txt[:96],
        (10, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        sig_color,
        1,
        cv2.LINE_AA,
    )
    return out
