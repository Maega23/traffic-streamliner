"""Deterministic, vehicle-level, queue-based single-intersection traffic simulator.

Integrates existing `DensityAnalyzer`, `StarvationMonitor`, all five `BaseScheduler` strategies,
and `SignalController` FSM without duplicating scheduling or signal-control logic.

Simulation Abstractions & Limitations:
- Simplified queue-based single-server-per-lane model with fractional discharge in
  `saturation_flow_pcu_per_sec` (PCU/sec).
- Does not model microscopic car-following, acceleration profiles, lane-changing, or detailed
  turning-movement trajectories.
- Strict stop-bar hold policy: vehicles only discharge when their approach has `SignalLight.GREEN`.
  Any vehicle still holding partial service progress when `GREEN` ends remains parked safely behind
  the stop bar during `YELLOW` and `ALL_RED` without crossing and resumes on the next `GREEN`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.analysis.density import DensityAnalyzer, DensitySnapshot
from traffic_streamliner.config import AppConfig
from traffic_streamliner.control.signal_controller import (
    GreenCommitmentPolicy,
    RecommendationAuditRecord,
    SchedulingCadence,
    SignalController,
    SignalTransitionEvent,
    default_cadence_for_algorithm,
)
from traffic_streamliner.control.starvation import StarvationEvent, StarvationMonitor
from traffic_streamliner.core.models import (
    Approach,
    CongestionLevel,
    IntersectionSnapshot,
    LaneObservation,
    LaneRole,
    LaneState,
    MetricPrecision,
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    SchedulingDecision,
    SignalLight,
    SourceType,
    VehicleType,
)
from traffic_streamliner.scheduling import create_scheduler
from traffic_streamliner.simulation.arrivals import (
    ArrivalMode,
    ArrivalScenario,
    ArrivalTrace,
    DemandSegment,
    ScheduledArrival,
    generate_arrival_trace,
)
from traffic_streamliner.simulation.entities import (
    SimulatedLaneQueue,
    SimulatedVehicle,
    VehicleStatus,
)
from traffic_streamliner.simulation.metrics import SimulationMetrics, compute_simulation_metrics


class SimulationError(ValueError):
    """Base error raised for invalid simulation parameters or state."""


class ConservationError(RuntimeError):
    """Raised if vehicle conservation or timestamp monotonicity invariants are violated."""


@dataclass(frozen=True)
class SimulationRunResult:
    """Complete deterministic output bundle produced by running a single-intersection simulation."""

    metrics: SimulationMetrics
    final_snapshot: IntersectionSnapshot
    transitions: List[SignalTransitionEvent]
    starvation_events: List[StarvationEvent]
    recommendations: List[RecommendationAuditRecord]
    arrival_trace: ArrivalTrace


class SingleIntersectionSimulator:
    """Discrete-time, event-split simulator for a single four-way intersection.

    Event Ordering at Atomic Sub-Interval `[s0, s1]`:
    1. Apply signal-constant GREEN vehicle discharge and waiting-time accumulation across `(s0, s1)`
       (zero discharge during RED/YELLOW/ALL_RED; fractional progress preserved; no unused idle credit banked).
    2. Advance `SignalController` clock across `(s0, s1]` before `s1` (settling non-pending clearances).
    3. Apply upstream overflow spill-forward and inject any `ScheduledArrival`s due at `s1`.
    4. Verify strict vehicle conservation invariant.
    5. Refresh `LaneObservation -> DensityAnalyzer -> StarvationMonitor -> IntersectionSnapshot` at `s1`.
    6. Query the active scheduler if due according to `SchedulingCadence`, submit recommendation
       at `s1`, and settle boundaries due right at `s1`.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        intersection_id: str = "I1",
        algorithm: Optional[SchedulingAlgorithm] = None,
        phase_plan: Optional[PhasePlanType] = None,
        starvation_enabled: Optional[bool] = None,
        duration_sec: float = 180.0,
        tick_dt_sec: Optional[float] = None,
        adaptive_decision_interval_sec: Optional[float] = None,
        seed: Optional[int] = None,
        scenario: ArrivalScenario = ArrivalScenario.CONGESTED_NORTH,
        arrival_mode: ArrivalMode = ArrivalMode.POISSON,
        custom_rates_vpm: Optional[Dict[str, float]] = None,
        demand_segments: Optional[Sequence[DemandSegment]] = None,
        manual_arrivals: Optional[Sequence[ScheduledArrival]] = None,
        arrival_trace: Optional[ArrivalTrace] = None,
        lane_capacity_pcu: Optional[float] = None,
        max_in_lane_pcu: Optional[float] = 18.0,
        cadence: Optional[SchedulingCadence] = None,
        commitment_policy: GreenCommitmentPolicy = GreenCommitmentPolicy.AUTO,
        max_transition_history: Optional[int] = None,
        max_starvation_event_history: Optional[int] = None,
    ) -> None:
        if not intersection_id or not str(intersection_id).strip():
            raise SimulationError("intersection_id must be a non-empty string")
        if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)) or not math.isfinite(duration_sec) or duration_sec <= 0.0:
            raise SimulationError(f"duration_sec must be finite and > 0, got {duration_sec!r}")

        dt = config.simulation.tick_dt_sec if tick_dt_sec is None else float(tick_dt_sec)
        if isinstance(tick_dt_sec, bool) or not math.isfinite(dt) or dt <= 0.0:
            raise SimulationError(f"tick_dt_sec must be finite and > 0, got {tick_dt_sec!r}")

        dec_interval = (
            config.simulation.adaptive_decision_interval_sec
            if adaptive_decision_interval_sec is None
            else float(adaptive_decision_interval_sec)
        )
        if isinstance(adaptive_decision_interval_sec, bool) or not math.isfinite(dec_interval) or dec_interval <= 0.0:
            raise SimulationError(
                f"adaptive_decision_interval_sec must be finite and > 0, got {adaptive_decision_interval_sec!r}"
            )

        cap_pcu = config.density.default_lane_capacity_pcu if lane_capacity_pcu is None else float(lane_capacity_pcu)
        if not math.isfinite(cap_pcu) or cap_pcu <= 0.0:
            raise SimulationError(f"lane_capacity_pcu must be finite and > 0, got {cap_pcu!r}")

        if max_in_lane_pcu is not None:
            if isinstance(max_in_lane_pcu, bool) or not isinstance(max_in_lane_pcu, (int, float)) or not math.isfinite(max_in_lane_pcu) or max_in_lane_pcu < cap_pcu:
                raise SimulationError(
                    f"max_in_lane_pcu must be None or >= lane_capacity_pcu ({cap_pcu}), got {max_in_lane_pcu!r}"
                )

        eff_algo = algorithm or config.scheduling.default_algorithm
        eff_plan = phase_plan or config.signal_control.phase_plan
        eff_starv = (
            replace(config.starvation, enabled=starvation_enabled)
            if starvation_enabled is not None
            else config.starvation
        )
        eff_cfg = replace(config, starvation=eff_starv)

        self._base_cfg = eff_cfg
        self._intersection_id = str(intersection_id)
        self._algorithm = eff_algo
        self._phase_plan = eff_plan
        self._phases: Tuple[PhaseDefinition, ...] = tuple(eff_cfg.signal_control.build_phases(eff_plan))
        self._duration_sec = float(duration_sec)
        self._tick_dt_sec = dt
        self._adaptive_decision_interval_sec = dec_interval
        self._seed = eff_cfg.system.default_seed if seed is None else int(seed)
        self._sat_flow = float(eff_cfg.simulation.saturation_flow_pcu_per_sec)
        self._cap_pcu = cap_pcu
        self._max_in_lane_pcu = float(max_in_lane_pcu) if max_in_lane_pcu is not None else None
        self._cadence = cadence or default_cadence_for_algorithm(eff_algo)

        if arrival_trace is not None:
            if arrival_trace.intersection_id != self._intersection_id:
                raise SimulationError(
                    f"ArrivalTrace intersection_id '{arrival_trace.intersection_id}' != '{self._intersection_id}'"
                )
            self._arrival_trace = arrival_trace
            self._scenario = arrival_trace.scenario
        else:
            self._scenario = ArrivalScenario.MANUAL if manual_arrivals is not None else scenario
            self._arrival_trace = generate_arrival_trace(
                eff_cfg,
                intersection_id=self._intersection_id,
                duration_sec=self._duration_sec,
                seed=self._seed,
                scenario=self._scenario,
                mode=arrival_mode,
                custom_rates_vpm=custom_rates_vpm,
                demand_segments=demand_segments,
                manual_arrivals=manual_arrivals,
            )

        self._density = DensityAnalyzer(eff_cfg.density)
        self._starvation = StarvationMonitor(
            self._intersection_id,
            eff_cfg.starvation,
            phases=self._phases,
            max_event_history=max_starvation_event_history,
        )
        self._scheduler = create_scheduler(eff_algo, eff_cfg)
        self._controller = SignalController(
            self._intersection_id,
            self._phases,
            eff_cfg.signal_control.timings,
            phase_plan=eff_plan,
            start_timestamp_sec=0.0,
            commitment_policy=commitment_policy,
            max_transition_history=max_transition_history,
        )

        self._lanes: Dict[str, SimulatedLaneQueue] = {
            app.value: SimulatedLaneQueue(
                lane_id=app.value,
                approach=app.value,
                capacity_pcu=self._cap_pcu,
                max_in_lane_pcu=self._max_in_lane_pcu,
            )
            for app in Approach
        }
        self._current_ts: float = 0.0
        self._arrival_cursor: int = 0
        self._all_vehicles: List[SimulatedVehicle] = []
        self._vehicle_ids_seen: set[str] = set()
        self._per_approach_arrivals: Dict[str, int] = {a.value: 0 for a in Approach}
        self._per_approach_departures: Dict[str, int] = {a.value: 0 for a in Approach}
        self._sample_queue_lengths: List[int] = []
        self._exact_in_lane_waiting_area: float = 0.0
        self._exact_overflow_area: float = 0.0
        self._exact_total_waiting_area: float = 0.0
        self._next_adaptive_checkpoint_ts: float = self._adaptive_decision_interval_sec
        self._sample_densities: List[float] = []
        self._recommendations: List[RecommendationAuditRecord] = []
        self._last_decision: Optional[SchedulingDecision] = None
        self._last_density_snapshot: Optional[DensitySnapshot] = None
        self._last_enriched_snapshot: IntersectionSnapshot

        self.reset()

    @property
    def current_time_sec(self) -> float:
        return self._current_ts

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    @property
    def vehicles(self) -> List[SimulatedVehicle]:
        return list(self._all_vehicles)

    @property
    def recommendations(self) -> List[RecommendationAuditRecord]:
        return list(self._recommendations)

    def get_transition_batch_since(self, last_sequence_id: int = 0):
        return self._controller.get_transition_batch_since(last_sequence_id)

    def get_starvation_batch_since(self, last_sequence_id: int = 0):
        return self._starvation.get_event_batch_since(last_sequence_id)

    @property
    def arrival_trace(self) -> ArrivalTrace:
        return self._arrival_trace

    @property
    def current_timestamp_sec(self) -> float:
        return self._current_ts

    @property
    def vehicles(self) -> List[SimulatedVehicle]:
        return list(self._all_vehicles)

    @property
    def recommendations(self) -> List[RecommendationAuditRecord]:
        return list(self._recommendations)

    @property
    def controller(self) -> SignalController:
        return self._controller

    @property
    def starvation_monitor(self) -> StarvationMonitor:
        return self._starvation

    def reset(self) -> IntersectionSnapshot:
        """Reset queues, vehicles, analyzer, starvation monitor, scheduler, and controller to t=0.0s."""
        self._current_ts = 0.0
        self._arrival_cursor = 0
        self._all_vehicles.clear()
        self._vehicle_ids_seen.clear()
        self._per_approach_arrivals = {a.value: 0 for a in Approach}
        self._per_approach_departures = {a.value: 0 for a in Approach}
        self._sample_queue_lengths.clear()
        self._exact_in_lane_waiting_area = 0.0
        self._exact_overflow_area = 0.0
        self._exact_total_waiting_area = 0.0
        self._next_adaptive_checkpoint_ts = self._adaptive_decision_interval_sec
        self._sample_densities.clear()
        self._recommendations.clear()
        self._last_decision = None

        for q in self._lanes.values():
            q.clear()
        self._density.reset()
        self._starvation.reset()
        self._scheduler.reset()
        self._controller.reset(start_timestamp_sec=0.0)

        # Inject any scheduled arrivals exactly at t == 0.0s
        self._inject_arrivals_up_to(0.0)
        self.verify_conservation()

        self._last_enriched_snapshot = self._refresh_state_snapshot(0.0)
        self._record_telemetry_sample()
        return self._last_enriched_snapshot

    def verify_conservation(self) -> None:
        """Verify strict vehicle conservation, ID uniqueness, and non-negative monotonic times."""
        total_generated = len(self._all_vehicles)
        if len(self._vehicle_ids_seen) != total_generated:
            raise ConservationError("Duplicate vehicle_id detected in simulation")

        in_lane_ids: List[str] = []
        overflow_ids: List[str] = []
        departed_ids: List[str] = []
        for q in self._lanes.values():
            in_lane_ids.extend(v.vehicle_id for v in q.in_lane)
            overflow_ids.extend(v.vehicle_id for v in q.overflow)
            departed_ids.extend(v.vehicle_id for v in q.departed_vehicles)

        combined = in_lane_ids + overflow_ids + departed_ids
        if len(set(combined)) != len(combined):
            raise ConservationError("Vehicle exists simultaneously in multiple states or departed twice")
        if len(combined) != total_generated:
            raise ConservationError(
                f"Conservation violated: total_arrivals={total_generated} != "
                f"in_lane({len(in_lane_ids)}) + overflow({len(overflow_ids)}) + departed({len(departed_ids)})"
            )

        for v in self._all_vehicles:
            if v.accumulated_queued_wait_sec < -1e-9 or v.accumulated_service_sec < -1e-9:
                raise ConservationError(f"Negative wait/service time on vehicle {v.vehicle_id}")
            if v.departure_time_sec is not None and v.departure_time_sec + 1e-9 < v.arrival_time_sec:
                raise ConservationError(
                    f"Vehicle {v.vehicle_id} departed ({v.departure_time_sec}) before arrival ({v.arrival_time_sec})"
                )
            sys_t = v.total_system_time_sec(self._current_ts)
            if abs(sys_t - (v.accumulated_queued_wait_sec + v.accumulated_service_sec)) > 1e-5:
                raise ConservationError(
                    f"Vehicle {v.vehicle_id} time accounting mismatch: system_time={sys_t:.6f} != "
                    f"wait({v.accumulated_queued_wait_sec:.6f}) + service({v.accumulated_service_sec:.6f})"
                )

    def _inject_arrivals_up_to(self, target_ts: float) -> None:
        arrs = self._arrival_trace.arrivals
        while self._arrival_cursor < len(arrs) and arrs[self._arrival_cursor].arrival_time_sec <= target_ts + 1e-9:
            arr = arrs[self._arrival_cursor]
            self._arrival_cursor += 1
            if arr.arrival_id in self._vehicle_ids_seen:
                raise ConservationError(f"Duplicate arrival_id '{arr.arrival_id}'")
            self._vehicle_ids_seen.add(arr.arrival_id)

            q = self._lanes[arr.lane_id]
            veh = SimulatedVehicle(
                vehicle_id=arr.arrival_id,
                vehicle_type=arr.vehicle_type,
                pcu_weight=arr.pcu_weight,
                intersection_id=self._intersection_id,
                approach=arr.approach,
                lane_id=arr.lane_id,
                arrival_time_sec=arr.arrival_time_sec,
            )
            self._all_vehicles.append(veh)
            q.cumulative_arrivals += 1
            self._per_approach_arrivals[arr.approach] += 1

            self._spill_overflow_into_lane(q, arr.arrival_time_sec)
            fits_in_lane = (
                self._max_in_lane_pcu is None
                or (
                    not q.overflow
                    and (len(q.in_lane) == 0 or q.in_lane_pcu + veh.pcu_weight <= self._max_in_lane_pcu + 1e-9)
                )
            )
            if fits_in_lane:
                veh.status = VehicleStatus.QUEUED
                veh.queue_entry_time_sec = arr.arrival_time_sec
                q.in_lane.append(veh)
            else:
                veh.status = VehicleStatus.OVERFLOW_UPSTREAM
                veh.queue_entry_time_sec = None
                q.overflow.append(veh)

    def _spill_overflow_into_lane(self, q: SimulatedLaneQueue, at_ts: float) -> None:
        if self._max_in_lane_pcu is None:
            while q.overflow:
                v = q.overflow.popleft()
                v.status = VehicleStatus.QUEUED
                v.queue_entry_time_sec = at_ts
                q.in_lane.append(v)
            return

        while q.overflow:
            nxt = q.overflow[0]
            if len(q.in_lane) == 0 or q.in_lane_pcu + nxt.pcu_weight <= self._max_in_lane_pcu + 1e-9:
                q.overflow.popleft()
                nxt.status = VehicleStatus.QUEUED
                nxt.queue_entry_time_sec = at_ts
                q.in_lane.append(nxt)
            else:
                break

    def _serve_and_wait_subinterval(self, s0: float, s1: float) -> None:
        sub_dt = s1 - s0
        if sub_dt <= 1e-12:
            return

        lights = self._controller.get_state().approach_lights
        for lid in ("N", "S", "E", "W"):
            q = self._lanes[lid]

            if lights[q.approach] == SignalLight.GREEN:
                credit = self._sat_flow * sub_dt
                t_cur = s0
                while credit > 1e-12 and q.in_lane:
                    head = q.in_lane[0]
                    if head.service_start_time_sec is None:
                        head.service_start_time_sec = t_cur
                    head.status = VehicleStatus.IN_SERVICE
                    rem_pcu = max(0.0, head.pcu_weight - head.service_progress_pcu)
                    dt_left = max(0.0, s1 - t_cur)

                    if credit + 1e-12 >= rem_pcu and dt_left > 0.0:
                        dt_srv = min(dt_left, rem_pcu / self._sat_flow)
                        t_dep = min(s1, t_cur + dt_srv)
                        # Exact piecewise-constant queue areas over [t_cur, t_dep] excluding head in service
                        in_lane_waiting_cnt = max(0, len(q.in_lane) - 1)
                        overflow_cnt = len(q.overflow)
                        self._exact_in_lane_waiting_area += in_lane_waiting_cnt * dt_srv
                        self._exact_overflow_area += overflow_cnt * dt_srv
                        self._exact_total_waiting_area += (in_lane_waiting_cnt + overflow_cnt) * dt_srv

                        for v in list(q.in_lane)[1:]:
                            v.accumulated_queued_wait_sec += dt_srv
                        for v in q.overflow:
                            v.accumulated_queued_wait_sec += dt_srv
                            v.accumulated_overflow_wait_sec += dt_srv

                        head.accumulated_service_sec += dt_srv
                        head.service_progress_pcu = head.pcu_weight
                        head.departure_time_sec = t_dep
                        head.status = VehicleStatus.DEPARTED
                        q.in_lane.popleft()
                        q.cumulative_departures += 1
                        self._per_approach_departures[q.approach] += 1
                        q.departed_vehicles.append(head)

                        # Spill any upstream overflow into freed lane space at t_dep
                        self._spill_overflow_into_lane(q, t_dep)

                        credit = max(0.0, credit - rem_pcu)
                        t_cur = t_dep
                    else:
                        in_lane_waiting_cnt = max(0, len(q.in_lane) - 1)
                        overflow_cnt = len(q.overflow)
                        self._exact_in_lane_waiting_area += in_lane_waiting_cnt * dt_left
                        self._exact_overflow_area += overflow_cnt * dt_left
                        self._exact_total_waiting_area += (in_lane_waiting_cnt + overflow_cnt) * dt_left

                        head.service_progress_pcu += credit
                        head.accumulated_service_sec += dt_left
                        for v in list(q.in_lane)[1:]:
                            v.accumulated_queued_wait_sec += dt_left
                        for v in q.overflow:
                            v.accumulated_queued_wait_sec += dt_left
                            v.accumulated_overflow_wait_sec += dt_left
                        credit = 0.0
                        t_cur = s1
                        break
                # Unused credit during empty queue is discarded (not banked)
            else:
                # Non-GREEN: zero service/discharge; all vehicles in_lane + overflow wait full sub_dt
                in_lane_waiting_cnt = len(q.in_lane)
                overflow_cnt = len(q.overflow)
                self._exact_in_lane_waiting_area += in_lane_waiting_cnt * sub_dt
                self._exact_overflow_area += overflow_cnt * sub_dt
                self._exact_total_waiting_area += (in_lane_waiting_cnt + overflow_cnt) * sub_dt

                for v in q.in_lane:
                    if v.status == VehicleStatus.IN_SERVICE:
                        v.status = VehicleStatus.QUEUED
                    v.accumulated_queued_wait_sec += sub_dt
                for v in q.overflow:
                    v.accumulated_queued_wait_sec += sub_dt
                    v.accumulated_overflow_wait_sec += sub_dt

    def _build_lane_observations(self, ts: float) -> List[LaneObservation]:
        obs_list: List[LaneObservation] = []
        for lid in ("N", "S", "E", "W"):
            q = self._lanes[lid]
            waiting_all = q.active_vehicles()  # includes in_lane + overflow for accurate waiting metrics
            in_lane_counts = q.counts_by_type()

            if waiting_all:
                oldest_arr = min(v.arrival_time_sec for v in waiting_all)
                waits = [v.accumulated_queued_wait_sec for v in waiting_all]
                avg_wait = sum(waits) / len(waits)
                max_wait = max(waits)
                sys_times = [v.total_system_time_sec(ts) for v in waiting_all]
                avg_sys = sum(sys_times) / len(sys_times)
                max_sys = max(sys_times)
            else:
                oldest_arr = None
                avg_wait = 0.0
                max_wait = 0.0
                avg_sys = 0.0
                max_sys = 0.0

            ovf_waits = [v.accumulated_overflow_wait_sec for v in q.overflow]
            ovf_avg = (sum(ovf_waits) / len(ovf_waits)) if ovf_waits else 0.0
            ovf_max = max(ovf_waits) if ovf_waits else 0.0

            obs_list.append(
                LaneObservation(
                    lane_id=lid,
                    approach=q.approach,
                    timestamp_sec=ts,
                    source_type=SourceType.SIMULATION,
                    metric_precision=MetricPrecision.MEASURED,
                    current_occupancy_count=q.in_lane_count,
                    queued_count=q.in_lane_count,
                    cumulative_count=q.cumulative_arrivals,
                    discharged_count=q.cumulative_departures,
                    vehicle_counts_by_type=in_lane_counts,
                    queued_counts_by_type=in_lane_counts,
                    oldest_queued_arrival_sec=oldest_arr,
                    measured_avg_queued_wait_sec=avg_wait,
                    measured_max_queued_wait_sec=max_wait,
                    measured_avg_travel_time_sec=avg_sys,
                    measured_max_travel_time_sec=max_sys,
                    estimated_wait_sec=avg_wait,
                    overflow_count=q.overflow_count,
                    overflow_pcu=q.overflow_pcu,
                    overflow_avg_wait_sec=ovf_avg,
                    overflow_max_wait_sec=ovf_max,
                    capacity_pcu=q.capacity_pcu,
                    lane_role=LaneRole.INCOMING,
                    scheduling_eligible=True,
                    observation_available=True,
                )
            )
        return obs_list

    def _refresh_state_snapshot(self, ts: float) -> IntersectionSnapshot:
        observations = self._build_lane_observations(ts)
        dens_snap = self._density.analyze_observations(observations, elapsed_sec=ts if ts > 0.0 else None)
        self._last_density_snapshot = dens_snap

        ctrl_st = self._controller.get_state()
        waits_all = [v.accumulated_queued_wait_sec for q in self._lanes.values() for v in q.active_vehicles()]
        total_discharged = sum(self._per_approach_departures.values())
        tp_vpm = (total_discharged / ts) * 60.0 if ts > 0.0 and total_discharged > 0 else 0.0

        raw_snap = IntersectionSnapshot(
            intersection_id=self._intersection_id,
            timestamp_sec=ts,
            source_type=SourceType.SIMULATION,
            metric_precision=MetricPrecision.MEASURED,
            algorithm=self._algorithm,
            phase_plan=self._phase_plan,
            active_phase_id=ctrl_st.current_phase_id or "",
            signal_state=ctrl_st.signal_state,
            remaining_sec=ctrl_st.remaining_state_sec,
            assigned_green_sec=ctrl_st.committed_green_sec,
            lane_states=dens_snap.lane_states,
            approach_lights=ctrl_st.approach_lights,
            total_discharged=total_discharged,
            throughput_vpm=tp_vpm,
            avg_queued_wait_sec=(sum(waits_all) / len(waits_all)) if waits_all else 0.0,
            max_queued_wait_sec=max(waits_all) if waits_all else 0.0,
            most_congested_lane=dens_snap.most_congested_eligible_lane,
            last_decision=self._last_decision,
            blocked_phases=ctrl_st.blocked_phases,
        )
        starv_res = self._starvation.evaluate_snapshot(raw_snap, phases=self._phases)
        return starv_res.enriched_snapshot

    def _record_telemetry_sample(self) -> None:
        total_q = sum(q.waiting_count for q in self._lanes.values())
        self._sample_queue_lengths.append(total_q)
        if self._last_density_snapshot is not None:
            self._sample_densities.append(self._last_density_snapshot.avg_density_score)

    def _at_mandatory_decision_boundary(self) -> bool:
        st = self._controller.get_state()
        if st.signal_state == SignalLight.ALL_RED:
            return st.pending_phase_id is None and st.remaining_state_sec <= 1e-9
        if st.signal_state == SignalLight.GREEN:
            return st.pending_phase_id is None and st.remaining_state_sec <= 1e-9
        return False

    def step(
        self,
        dt_sec: Optional[float] = None,
        *,
        blocked_phases: Optional[Sequence[str]] = None,
    ) -> IntersectionSnapshot:
        """Advance simulation deterministically by `dt_sec` (defaults to `tick_dt_sec`),
        splitting at exact intermediate arrival and signal boundary timestamps.
        """
        dt = self._tick_dt_sec if dt_sec is None else float(dt_sec)
        if isinstance(dt_sec, bool) or not math.isfinite(dt) or dt <= 0.0:
            raise SimulationError(f"step dt_sec must be finite and > 0, got {dt_sec!r}")

        target_ts = self._current_ts + dt
        block_set = set(blocked_phases) if blocked_phases is not None else None

        while self._current_ts < target_ts - 1e-9:
            candidates: List[float] = [target_ts]
            if self._arrival_cursor < len(self._arrival_trace.arrivals):
                next_arr_t = self._arrival_trace.arrivals[self._arrival_cursor].arrival_time_sec
                if next_arr_t > self._current_ts + 1e-9:
                    candidates.append(min(target_ts, next_arr_t))

            bound_t = self._controller._next_scheduled_boundary_ts()
            if bound_t is not None and bound_t > self._current_ts + 1e-9:
                candidates.append(min(target_ts, bound_t))

            if (
                self._cadence == SchedulingCadence.ADAPTIVE_INTERVAL
                and self._next_adaptive_checkpoint_ts > self._current_ts + 1e-9
            ):
                candidates.append(min(target_ts, self._next_adaptive_checkpoint_ts))

            next_ts = min(candidates)
            if next_ts <= self._current_ts + 1e-9:
                next_ts = target_ts

            # 1. Service & waiting over signal-constant sub-interval [current, next_ts]
            self._serve_and_wait_subinterval(self._current_ts, next_ts)

            # 2. Advance SignalController strictly up to next_ts
            self._controller._advance_clock_strictly_before_target(next_ts)
            self._current_ts = next_ts

            # 3. Apply blockage update at end of step / sub-step if due at target_ts
            if block_set is not None and abs(next_ts - target_ts) <= 1e-9:
                self._controller.set_blocked_phases(block_set)

            # 4. Inject arrivals at next_ts & verify strict vehicle conservation
            self._inject_arrivals_up_to(next_ts)
            self.verify_conservation()

            # 5. Settle YELLOW->ALL_RED or pending ALL_RED->GREEN right at next_ts before sampling
            st_mid = self._controller.get_state()
            if (
                (st_mid.signal_state in {SignalLight.YELLOW, SignalLight.ALL_RED} and st_mid.pending_phase_id is not None)
                or st_mid.signal_state == SignalLight.YELLOW
            ):
                self._controller.settle_boundaries()

            # 6. Check decoupled adaptive decision checkpoint vs signal boundary (independent of tick_dt_sec)
            is_tick_boundary = abs(next_ts - target_ts) <= 1e-9
            is_adaptive_checkpoint = (
                self._cadence == SchedulingCadence.ADAPTIVE_INTERVAL
                and abs(next_ts - self._next_adaptive_checkpoint_ts) <= 1e-9
            )
            if is_adaptive_checkpoint:
                while self._next_adaptive_checkpoint_ts <= next_ts + 1e-9:
                    self._next_adaptive_checkpoint_ts += self._adaptive_decision_interval_sec

            mandatory_boundary = self._at_mandatory_decision_boundary()
            adaptive_due = is_adaptive_checkpoint and self._controller.needs_scheduling_decision(self._cadence)
            if mandatory_boundary or adaptive_due:
                snap = self._refresh_state_snapshot(next_ts)
                ctrl_st = self._controller.get_state()
                rec = self._scheduler.select_phase(
                    snap,
                    self._phases,
                    ctrl_st.current_phase_id,
                    next_ts,
                )
                self._last_decision = rec
                self._recommendations.append(
                    RecommendationAuditRecord(
                        timestamp_sec=next_ts,
                        controller_state_at_decision=ctrl_st.signal_state,
                        current_phase_at_decision=ctrl_st.current_phase_id,
                        decision=rec,
                    )
                )
                self._controller.submit_recommendation(rec, timestamp_sec=next_ts)
                ctrl_after = self._controller.settle_boundaries()
                self._last_enriched_snapshot = replace(
                    snap,
                    active_phase_id=ctrl_after.current_phase_id or "",
                    signal_state=ctrl_after.signal_state,
                    remaining_sec=ctrl_after.remaining_state_sec,
                    assigned_green_sec=ctrl_after.committed_green_sec,
                    approach_lights=ctrl_after.approach_lights,
                    last_decision=self._last_decision,
                    blocked_phases=ctrl_after.blocked_phases,
                )
            elif is_tick_boundary:
                self._controller.settle_boundaries()
                self._last_enriched_snapshot = self._refresh_state_snapshot(next_ts)

        self._record_telemetry_sample()
        return self._last_enriched_snapshot

    def run(
        self,
        *,
        duration_sec: Optional[float] = None,
        on_step: Optional[Callable[[IntersectionSnapshot], None]] = None,
    ) -> SimulationRunResult:
        """Execute complete simulation horizon deterministically and return metrics + logs."""
        target_dur = self._duration_sec if duration_sec is None else float(duration_sec)
        if isinstance(duration_sec, bool) or not math.isfinite(target_dur) or target_dur <= 0.0:
            raise SimulationError(f"duration_sec must be finite and > 0, got {duration_sec!r}")

        while self._current_ts < target_dur - 1e-9:
            step_dt = min(self._tick_dt_sec, target_dur - self._current_ts)
            snap = self.step(step_dt)
            if on_step is not None:
                on_step(snap)

        self.verify_conservation()
        metrics = self.get_metrics()
        return SimulationRunResult(
            metrics=metrics,
            final_snapshot=self._last_enriched_snapshot,
            transitions=self._controller.transition_history,
            starvation_events=self._starvation.event_history,
            recommendations=list(self._recommendations),
            arrival_trace=self._arrival_trace,
        )

    def get_snapshot(self) -> IntersectionSnapshot:
        """Return latest standardized enriched IntersectionSnapshot."""
        return self._last_enriched_snapshot

    def get_metrics(self) -> SimulationMetrics:
        """Compute exact verified SimulationMetrics from current simulation vehicle records."""
        conservation_ok = True
        try:
            self.verify_conservation()
        except ConservationError:
            conservation_ok = False

        departed = [v for q in self._lanes.values() for v in q.departed_vehicles]
        in_lane_cnt = sum(q.in_lane_count for q in self._lanes.values())
        overflow_cnt = sum(q.overflow_count for q in self._lanes.values())

        peaks = self._density.get_all_session_peaks()
        peak_dens = max((pk.peak_density_score for pk in peaks.values()), default=0.0)
        summary = self._starvation.get_summary()
        override_cnt = self._controller.total_override_count

        return compute_simulation_metrics(
            intersection_id=self._intersection_id,
            algorithm=self._algorithm.value,
            phase_plan=self._phase_plan.value,
            scenario=self._scenario.value,
            seed=self._seed,
            starvation_enabled=self._base_cfg.starvation.enabled,
            elapsed_sec=self._current_ts,
            tick_dt_sec=self._tick_dt_sec,
            adaptive_decision_interval_sec=self._adaptive_decision_interval_sec,
            all_vehicles=self._all_vehicles,
            departed_vehicles=departed,
            in_lane_count=in_lane_cnt,
            overflow_count=overflow_cnt,
            per_approach_arrivals=self._per_approach_arrivals,
            per_approach_departures=self._per_approach_departures,
            sample_queue_lengths=self._sample_queue_lengths,
            exact_in_lane_waiting_area=self._exact_in_lane_waiting_area,
            exact_overflow_area=self._exact_overflow_area,
            exact_total_waiting_area=self._exact_total_waiting_area,
            sample_densities=self._sample_densities,
            peak_density=peak_dens,
            starvation_event_count=self._starvation.total_event_count,
            unresolved_starvation_episodes=len(summary.active_starved_lanes) + len(summary.occluded_starved_lanes),
            max_wait_threshold_sec=self._base_cfg.starvation.max_wait_sec,
            controller_override_count=override_cnt,
            signal_transition_count=self._controller.total_transition_count,
            conservation_verified=conservation_ok,
        )
