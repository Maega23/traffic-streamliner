"""Thread-safe simulation session manager with SQLite incremental persistence.

Lifecycle States:
    CREATED -> RUNNING -> PAUSED -> RUNNING -> COMPLETED
                       -> STOPPED (from CREATED/RUNNING/PAUSED)
                       -> FAILED  (worker/persistence exception)

Design Guarantees:
- Each session guards its simulator instance with an individual `threading.Lock`, preventing
  concurrent `step()` / worker advancement on the same run.
- Long simulations run on bounded `ThreadPoolExecutor` workers without blocking Flask HTTP routes.
- Telemetry observation persistence uses `observation_interval_sec` (decoupled from simulation
  `tick_dt_sec`, `adaptive_decision_interval_sec`, and HTTP polling intervals), while critical
  signal transitions, starvation events, coordination events, and scheduling decisions are flushed
  via cursor-based incremental batches (with truncation gap checks) so none are lost.
- `reset_run(run_id)` preserves historical completed/stopped runs intact in SQLite and creates a
  fresh active run record initialized from the same effective configuration and arrival trace.
- Interrupted `RUNNING`/`PAUSED` sessions do NOT survive process restarts (no snapshot
  checkpointing); completed historical runs remain queryable across restarts.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from traffic_streamliner import __version__
from traffic_streamliner.config import AppConfig, load_config
from traffic_streamliner.core.models import (
    LaneRole,
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SourceType,
)
from traffic_streamliner.simulation.arrivals import (
    ArrivalMode,
    ArrivalScenario,
    ArrivalTrace,
    generate_arrival_trace,
)
from traffic_streamliner.simulation.intersection_sim import SingleIntersectionSimulator
from traffic_streamliner.simulation.network_arrivals import (
    NetworkArrivalTrace,
    NetworkScenario,
    generate_network_arrival_trace,
)
from traffic_streamliner.simulation.network_sim import MultiIntersectionSimulator
from traffic_streamliner.simulation.network_topology import NetworkTopology, load_network_topology
from traffic_streamliner.storage.database import compute_content_hash
from traffic_streamliner.storage.migrations import utc_now_iso
from traffic_streamliner.storage.repositories import TrafficRepository
from traffic_streamliner.web.serialization import (
    coordination_events_to_db_rows,
    links_to_db_rows,
    network_metrics_to_db_payload,
    network_vehicles_to_db_rows,
    recommendations_to_db_rows,
    serialize_link_telemetry,
    serialize_snapshot,
    single_metrics_to_db_payload,
    single_vehicles_to_db_rows,
    snapshot_to_lane_db_rows,
    starvation_events_to_db_rows,
    transitions_to_db_rows,
)
from traffic_streamliner.web.validation import (
    ApiConflictError,
    ApiNotFoundError,
    ApiPayloadTooLargeError,
    ApiValidationError,
    BackendLimits,
)

LOGGER = logging.getLogger(__name__)


class RunLifecycleStatus(str, Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


ACTIVE_WORKER_STATUSES = {RunLifecycleStatus.RUNNING}
TERMINAL_STATUSES = {RunLifecycleStatus.COMPLETED, RunLifecycleStatus.STOPPED, RunLifecycleStatus.FAILED}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class SimulationSession:
    """In-memory active execution wrapper around a single or multi-intersection simulator."""

    run_id: str
    run_type: str
    params: Dict[str, Any]
    simulator: Any
    observation_interval_sec: float
    status: RunLifecycleStatus = RunLifecycleStatus.CREATED
    step_lock: threading.Lock = field(default_factory=threading.Lock)
    pause_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker_future: Optional[Future[None]] = None
    next_obs_persist_ts: float = 0.0
    transition_cursors: Dict[str, int] = field(default_factory=dict)
    starvation_cursors: Dict[str, int] = field(default_factory=dict)
    decision_cursors: Dict[str, int] = field(default_factory=dict)
    coordination_cursor: int = 0
    cursor_gaps_detected: int = 0
    error_message: Optional[str] = None


class SimulationSessionManager:
    """Thread-safe orchestrator binding simulation engines, background workers, and SQLite persistence."""

    def __init__(
        self,
        config: AppConfig,
        repo: TrafficRepository,
        *,
        default_topology: Optional[NetworkTopology] = None,
        limits: Optional[BackendLimits] = None,
        step_sleep_sec: float = 0.0,
    ) -> None:
        self._base_config = config
        self._repo = repo
        self._default_topology = default_topology or load_network_topology()
        self._limits = limits or BackendLimits()
        self._step_sleep_sec = max(0.0, float(step_sleep_sec))

        self._manager_lock = threading.RLock()
        self._sessions: Dict[str, SimulationSession] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self._limits.max_active_sessions,
            thread_name_prefix="ts-sim-worker",
        )
        self._shutdown_flag = False
        self._mark_stale_running_runs_on_startup()

    @property
    def limits(self) -> BackendLimits:
        return self._limits

    @property
    def repo(self) -> TrafficRepository:
        return self._repo

    @property
    def default_topology(self) -> NetworkTopology:
        return self._default_topology

    def _mark_stale_running_runs_on_startup(self) -> None:
        """Mark leftover RUNNING DB rows from prior crashed processes as FAILED safely."""
        stale = self._repo.list_runs(status=RunLifecycleStatus.RUNNING.value, limit=200, offset=0)
        for item in stale["items"]:
            self._repo.update_run_status(
                item["run_id"],
                status=RunLifecycleStatus.FAILED.value,
                error_message="interrupted_by_process_restart (background execution does not resume across restarts)",
            )

    def active_session_count(self) -> int:
        with self._manager_lock:
            return sum(
                1 for s in self._sessions.values() if s.status in {RunLifecycleStatus.CREATED, RunLifecycleStatus.RUNNING, RunLifecycleStatus.PAUSED}
            )

    def _build_effective_config(self, params: Dict[str, Any]) -> AppConfig:
        base = self._base_config
        eff_starv = replace(base.starvation, enabled=bool(params["starvation_enabled"]))
        eff_coord = replace(base.coordination, enabled=bool(params["coordination_enabled"]))
        eff_dens = replace(base.density, default_lane_capacity_pcu=float(params["lane_capacity_pcu"]))
        eff_sim = replace(
            base.simulation,
            tick_dt_sec=float(params["tick_dt_sec"]),
            adaptive_decision_interval_sec=float(params["adaptive_decision_interval_sec"]),
            saturation_flow_pcu_per_sec=float(params["saturation_flow_pcu_per_sec"]),
        )
        return replace(base, density=eff_dens, starvation=eff_starv, coordination=eff_coord, simulation=eff_sim)

    def _create_run_internal(
        self,
        params: Dict[str, Any],
        *,
        precomputed_trace: Any = None,
    ) -> Dict[str, Any]:
        with self._manager_lock:
            if self._shutdown_flag:
                raise ApiConflictError("SessionManager has been shut down")
            if self.active_session_count() >= self._limits.max_active_sessions:
                raise ApiPayloadTooLargeError(
                    f"Maximum active concurrent sessions ({self._limits.max_active_sessions}) reached; "
                    f"stop or complete existing runs first."
                )

            run_id = _new_id("run")
            eff_cfg = self._build_effective_config(params)
            run_type = params["run_type"]
            algo: SchedulingAlgorithm = params["algorithm"]
            plan: PhasePlanType = params["phase_plan"]
            duration_sec = float(params["duration_sec"])
            seed = int(params["seed"])
            obs_interval = float(params["observation_interval_sec"])

            topology_obj: NetworkTopology = params["network_topology"]
            network_topo_dict: Optional[Dict[str, Any]] = None
            intersections_meta: Optional[List[Dict[str, Any]]] = None
            links_meta: Optional[List[Dict[str, Any]]] = None

            if run_type == "single_intersection":
                scen = ArrivalScenario(params["scenario"])
                if precomputed_trace is not None:
                    trace: ArrivalTrace = precomputed_trace
                else:
                    trace = generate_arrival_trace(
                        eff_cfg,
                        intersection_id="I1",
                        duration_sec=duration_sec,
                        scenario=scen,
                        mode=ArrivalMode.POISSON,
                        seed=seed,
                        custom_rates_vpm=params["custom_rates_vpm"],
                    )
                trace_payload = trace.to_dict()
                trace_id, trace_hash = self._repo.save_arrival_trace(
                    trace_id=_new_id("trace"),
                    trace_type="single_intersection",
                    scenario=scen.value,
                    seed=seed,
                    duration_sec=duration_sec,
                    vehicle_count=len(trace.arrivals),
                    trace_payload=trace_payload,
                )
                sim: Any = SingleIntersectionSimulator(
                    eff_cfg,
                    intersection_id="I1",
                    algorithm=algo,
                    phase_plan=plan,
                    starvation_enabled=params["starvation_enabled"],
                    duration_sec=duration_sec,
                    tick_dt_sec=params["tick_dt_sec"],
                    adaptive_decision_interval_sec=params["adaptive_decision_interval_sec"],
                    seed=seed,
                    scenario=scen,
                    arrival_trace=trace,
                    lane_capacity_pcu=params["lane_capacity_pcu"],
                    max_transition_history=500,
                    max_starvation_event_history=500,
                )
                iid_list = ["I1"]
            else:
                nscen = NetworkScenario(params["scenario"])
                if precomputed_trace is not None:
                    ntrace: NetworkArrivalTrace = precomputed_trace
                else:
                    ntrace = generate_network_arrival_trace(
                        eff_cfg,
                        topology_obj,
                        duration_sec=duration_sec,
                        scenario=nscen,
                        mode=ArrivalMode.POISSON,
                        seed=seed,
                        through_probability=params["through_probability"],
                    )
                trace_payload = ntrace.to_dict()
                trace_id, trace_hash = self._repo.save_arrival_trace(
                    trace_id=_new_id("trace"),
                    trace_type="multi_intersection",
                    scenario=nscen.value,
                    seed=seed,
                    duration_sec=duration_sec,
                    vehicle_count=len(ntrace.arrivals),
                    trace_payload=trace_payload,
                )
                sim = MultiIntersectionSimulator(
                    eff_cfg,
                    topology=topology_obj,
                    algorithm=algo,
                    phase_plan=plan,
                    starvation_enabled=params["starvation_enabled"],
                    coordination_enabled=params["coordination_enabled"],
                    spillback_aware=params["spillback_aware"],
                    green_wave_enabled=params["green_wave_enabled"],
                    duration_sec=duration_sec,
                    tick_dt_sec=params["tick_dt_sec"],
                    adaptive_decision_interval_sec=params["adaptive_decision_interval_sec"],
                    seed=seed,
                    scenario=nscen,
                    through_probability=params["through_probability"],
                    arrival_trace=ntrace,
                    lane_capacity_pcu=params["lane_capacity_pcu"],
                    max_transition_history=500,
                    max_starvation_event_history=500,
                    max_coordination_event_history=500,
                )
                iid_list = list(sim.intersection_ids)
                intersections_meta = [
                    {
                        "intersection_id": n.intersection_id,
                        "label": n.label,
                        "grid_x": n.grid_pos[0] if n.grid_pos else None,
                        "grid_y": n.grid_pos[1] if n.grid_pos else None,
                        "arrival_rates_vpm": n.arrival_rates_vpm,
                    }
                    for n in topology_obj.intersections.values()
                ]
                links_meta = [
                    {
                        "link_id": lk.link_id,
                        "from_id": lk.from_id,
                        "from_approach": lk.from_approach,
                        "to_id": lk.to_id,
                        "to_approach": lk.to_approach,
                        "transit_time_sec": lk.transit_time_sec,
                        "capacity_pcu": lk.capacity_pcu,
                    }
                    for lk in topology_obj.links.values()
                ]
                network_topo_dict = {
                    "network_name": topology_obj.network_name,
                    "intersections": intersections_meta,
                    "links": links_meta,
                }

            eff_config_dict = {
                "run_type": run_type,
                "algorithm": algo.value,
                "phase_plan": plan.value,
                "scenario": params["scenario"],
                "seed": seed,
                "duration_sec": duration_sec,
                "tick_dt_sec": eff_cfg.simulation.tick_dt_sec,
                "adaptive_decision_interval_sec": eff_cfg.simulation.adaptive_decision_interval_sec,
                "observation_interval_sec": obs_interval,
                "saturation_flow_pcu_per_sec": eff_cfg.simulation.saturation_flow_pcu_per_sec,
                "starvation_enabled": params["starvation_enabled"],
                "coordination_enabled": params["coordination_enabled"],
                "spillback_aware": params["spillback_aware"],
                "green_wave_enabled": params["green_wave_enabled"],
                "through_probability": params["through_probability"],
            }
            starv_cfg_dict = {
                "enabled": eff_cfg.starvation.enabled,
                "max_wait_sec": eff_cfg.starvation.max_wait_sec,
                "aging_exponent": eff_cfg.starvation.aging_exponent,
                "trigger_mode": eff_cfg.starvation.trigger_mode,
            }
            coord_cfg_dict = {
                "enabled": eff_cfg.coordination.enabled,
                "spillback_threshold": eff_cfg.coordination.spillback_threshold,
                "backpressure_green_reduction_factor": eff_cfg.coordination.backpressure_green_reduction_factor,
                "green_wave_lookahead_sec": eff_cfg.coordination.green_wave_lookahead_sec,
            }
            lane_caps = {"default_lane_capacity_pcu": eff_cfg.density.default_lane_capacity_pcu}
            pcu_weights = dict(eff_cfg.density.pcu_weights)

            run_record = self._repo.create_run(
                run_id=run_id,
                run_type=run_type,
                status=RunLifecycleStatus.CREATED.value,
                algorithm=algo.value,
                scenario=params["scenario"],
                seed=seed,
                duration_sec=duration_sec,
                tick_dt_sec=eff_cfg.simulation.tick_dt_sec,
                adaptive_decision_interval_sec=eff_cfg.simulation.adaptive_decision_interval_sec,
                phase_plan=plan.value,
                starvation_enabled=params["starvation_enabled"],
                coordination_enabled=params["coordination_enabled"],
                spillback_aware=params["spillback_aware"],
                green_wave_enabled=params["green_wave_enabled"],
                saturation_flow_pcu_per_sec=eff_cfg.simulation.saturation_flow_pcu_per_sec,
                source_type=SourceType.SIMULATION.value,
                metric_precision=MetricPrecision.MEASURED.value,
                arrival_trace_id=trace_id,
                arrival_trace_hash=trace_hash,
                app_version=__version__,
                effective_config=eff_config_dict,
                starvation_config=starv_cfg_dict,
                coordination_config=coord_cfg_dict,
                lane_capacities=lane_caps,
                pcu_weights=pcu_weights,
                network_topology=network_topo_dict,
                intersections=intersections_meta,
                links=links_meta,
            )

            session = SimulationSession(
                run_id=run_id,
                run_type=run_type,
                params=dict(params, precomputed_trace_obj=sim.arrival_trace),
                simulator=sim,
                observation_interval_sec=obs_interval,
                transition_cursors={iid: 0 for iid in iid_list},
                starvation_cursors={iid: 0 for iid in iid_list},
                decision_cursors={iid: 0 for iid in iid_list},
                coordination_cursor=0,
            )
            self._flush_session_telemetry(session, force_obs=True, include_vehicles=False)
            self._sessions[run_id] = session

            if params.get("auto_start"):
                return self.start_run(run_id)
            return run_record

    def create_run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._create_run_internal(params)

    def _get_session_or_none(self, run_id: str) -> Optional[SimulationSession]:
        with self._manager_lock:
            return self._sessions.get(run_id)

    def _flush_session_telemetry(
        self,
        session: SimulationSession,
        *,
        force_obs: bool = False,
        include_vehicles: bool = False,
    ) -> None:
        """Flush incremental events and telemetry observations cleanly to SQLite.

        Must be called while holding `session.step_lock`.
        """
        sim = session.simulator
        run_id = session.run_id
        now_ts = sim.current_time_sec

        # 1. Sampled lane + link observations (decoupled from tick & scheduling cadence)
        if force_obs or now_ts >= session.next_obs_persist_ts - 1e-9:
            lane_rows: List[Tuple[Any, ...]] = []
            link_rows: List[Tuple[Any, ...]] = []
            if session.run_type == "single_intersection":
                lane_rows.extend(snapshot_to_lane_db_rows(run_id, sim.get_snapshot()))
            else:
                for snap in sim.get_snapshots().values():
                    lane_rows.extend(snapshot_to_lane_db_rows(run_id, snap))
                link_rows.extend(links_to_db_rows(run_id, now_ts, sim.get_link_states()))
            self._repo.record_observations_batch(run_id, lane_rows=lane_rows, link_rows=link_rows)
            while session.next_obs_persist_ts <= now_ts + 1e-9:
                session.next_obs_persist_ts += session.observation_interval_sec

        # 2. Lossless incremental event flushing via cursors (never sampled away!)
        trans_rows: List[Tuple[Any, ...]] = []
        starv_rows: List[Tuple[Any, ...]] = []
        dec_rows: List[Tuple[Any, ...]] = []
        coord_rows: List[Tuple[Any, ...]] = []

        if session.run_type == "single_intersection":
            iid = "I1"
            tb = sim.get_transition_batch_since(session.transition_cursors[iid])
            if tb.truncated:
                session.cursor_gaps_detected += tb.dropped_count
                LOGGER.warning("Run %s transition cursor truncated: dropped=%d", run_id, tb.dropped_count)
            trans_rows.extend(transitions_to_db_rows(run_id, iid, tb.events))
            session.transition_cursors[iid] = tb.next_cursor

            sb = sim.get_starvation_batch_since(session.starvation_cursors[iid])
            if sb.truncated:
                session.cursor_gaps_detected += sb.dropped_count
                LOGGER.warning("Run %s starvation cursor truncated: dropped=%d", run_id, sb.dropped_count)
            starv_rows.extend(starvation_events_to_db_rows(run_id, iid, sb.events))
            session.starvation_cursors[iid] = sb.next_cursor

            all_recs = sim.recommendations
            cur_dec = session.decision_cursors[iid]
            if len(all_recs) > cur_dec:
                new_recs = all_recs[cur_dec:]
                dec_rows.extend(recommendations_to_db_rows(run_id, iid, new_recs, start_seq=cur_dec + 1))
                session.decision_cursors[iid] = len(all_recs)
        else:
            for iid in sim.intersection_ids:
                tb = sim.get_transition_batch_since(iid, session.transition_cursors[iid])
                if tb.truncated:
                    session.cursor_gaps_detected += tb.dropped_count
                trans_rows.extend(transitions_to_db_rows(run_id, iid, tb.events))
                session.transition_cursors[iid] = tb.next_cursor

                sb = sim.get_starvation_batch_since(iid, session.starvation_cursors[iid])
                if sb.truncated:
                    session.cursor_gaps_detected += sb.dropped_count
                starv_rows.extend(starvation_events_to_db_rows(run_id, iid, sb.events))
                session.starvation_cursors[iid] = sb.next_cursor

            recs_map = sim.recommendations
            for iid, rec_list in recs_map.items():
                cur_dec = session.decision_cursors[iid]
                if len(rec_list) > cur_dec:
                    dec_rows.extend(
                        recommendations_to_db_rows(run_id, iid, rec_list[cur_dec:], start_seq=cur_dec + 1)
                    )
                    session.decision_cursors[iid] = len(rec_list)

            cb = sim.get_coordination_batch_since(session.coordination_cursor)
            if cb.truncated:
                session.cursor_gaps_detected += cb.dropped_count
            coord_rows.extend(coordination_events_to_db_rows(run_id, cb.events))
            session.coordination_cursor = cb.next_cursor

        self._repo.record_signal_transitions_batch(trans_rows)
        self._repo.record_starvation_events_batch(starv_rows)
        self._repo.record_scheduling_decisions_batch(dec_rows)
        self._repo.record_coordination_events_batch(coord_rows)

        if include_vehicles:
            if session.run_type == "single_intersection":
                v_rows, t_rows = single_vehicles_to_db_rows(run_id, sim.vehicles)
                met_payload = single_metrics_to_db_payload(sim.get_metrics())
            else:
                v_rows, t_rows = network_vehicles_to_db_rows(run_id, sim.vehicles)
                met_payload = network_metrics_to_db_payload(sim.get_metrics())
            self._repo.persist_vehicles_and_transfers(vehicle_rows=v_rows, transfer_rows=t_rows)
            self._repo.save_run_metrics(run_id=run_id, **met_payload)

    def _finalize_session(self, session: SimulationSession, target_status: RunLifecycleStatus, *, err_msg: Optional[str] = None) -> None:
        now_utc = utc_now_iso()
        session.status = target_status
        session.error_message = err_msg
        if target_status in {RunLifecycleStatus.COMPLETED, RunLifecycleStatus.STOPPED}:
            self._flush_session_telemetry(session, force_obs=True, include_vehicles=True)
            self._repo.update_run_status(
                session.run_id,
                status=target_status.value,
                current_sim_time_sec=session.simulator.current_time_sec,
                completed_at_utc=now_utc if target_status == RunLifecycleStatus.COMPLETED else None,
            )
        elif target_status == RunLifecycleStatus.FAILED:
            self._repo.update_run_status(
                session.run_id,
                status=RunLifecycleStatus.FAILED.value,
                current_sim_time_sec=session.simulator.current_time_sec,
                error_message=err_msg or "worker_execution_error",
            )

    def _worker_loop(self, session: SimulationSession) -> None:
        try:
            while True:
                if session.stop_event.is_set():
                    with session.step_lock:
                        if session.status == RunLifecycleStatus.RUNNING:
                            self._finalize_session(session, RunLifecycleStatus.STOPPED)
                    return

                if session.pause_event.is_set():
                    with session.step_lock:
                        if session.status == RunLifecycleStatus.RUNNING:
                            session.status = RunLifecycleStatus.PAUSED
                            self._flush_session_telemetry(session, force_obs=True, include_vehicles=True)
                            self._repo.update_run_status(
                                session.run_id,
                                status=RunLifecycleStatus.PAUSED.value,
                                current_sim_time_sec=session.simulator.current_time_sec,
                            )
                    return

                with session.step_lock:
                    if session.status != RunLifecycleStatus.RUNNING:
                        return
                    sim = session.simulator
                    rem = sim.duration_sec - sim.current_time_sec
                    if rem <= 1e-9:
                        self._finalize_session(session, RunLifecycleStatus.COMPLETED)
                        return
                    dt = min(float(session.params["tick_dt_sec"]), rem)
                    sim.step(dt)
                    if sim.current_time_sec >= session.next_obs_persist_ts - 1e-9:
                        self._flush_session_telemetry(session, force_obs=False, include_vehicles=False)
                        self._repo.update_run_status(
                            session.run_id,
                            current_sim_time_sec=sim.current_time_sec,
                        )
                    if sim.current_time_sec >= sim.duration_sec - 1e-9:
                        self._finalize_session(session, RunLifecycleStatus.COMPLETED)
                        return

                if self._step_sleep_sec > 0.0:
                    time.sleep(self._step_sleep_sec)
        except Exception as exc:
            LOGGER.exception("Simulation worker failed for run %s", session.run_id)
            with session.step_lock:
                self._finalize_session(session, RunLifecycleStatus.FAILED, err_msg=f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Lifecycle Control Endpoints
    # ------------------------------------------------------------------
    def _require_session(self, run_id: str) -> SimulationSession:
        s = self._get_session_or_none(run_id)
        if s is not None:
            return s
        hist = self._repo.get_run(run_id)
        if hist is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        raise ApiConflictError(
            f"Run '{run_id}' is historical ({hist['status']}) and has no active simulator session; call reset to launch a new session."
        )

    def start_run(self, run_id: str) -> Dict[str, Any]:
        s = self._require_session(run_id)
        with s.step_lock:
            if s.status not in {RunLifecycleStatus.CREATED, RunLifecycleStatus.PAUSED}:
                raise ApiConflictError(f"Cannot start run '{run_id}' from status {s.status.value}")
            s.pause_event.clear()
            s.stop_event.clear()
            s.status = RunLifecycleStatus.RUNNING
            self._repo.update_run_status(
                run_id,
                status=RunLifecycleStatus.RUNNING.value,
                started_at_utc=utc_now_iso(),
            )
            s.worker_future = self._executor.submit(self._worker_loop, s)
        return self.get_run_status(run_id)

    def pause_run(self, run_id: str) -> Dict[str, Any]:
        s = self._require_session(run_id)
        if s.status == RunLifecycleStatus.PAUSED:
            return self.get_run_status(run_id)
        if s.status != RunLifecycleStatus.RUNNING:
            raise ApiConflictError(f"Cannot pause run '{run_id}' from status {s.status.value}")
        s.pause_event.set()
        if s.worker_future is not None:
            s.worker_future.result(timeout=5.0)
        return self.get_run_status(run_id)

    def resume_run(self, run_id: str) -> Dict[str, Any]:
        s = self._require_session(run_id)
        if s.status != RunLifecycleStatus.PAUSED:
            raise ApiConflictError(f"Cannot resume run '{run_id}' from status {s.status.value}")
        return self.start_run(run_id)

    def step_run(
        self,
        run_id: str,
        *,
        steps: int = 1,
        dt_sec: Optional[float] = None,
        blocked_phases_by_intersection: Optional[Dict[str, Sequence[str]]] = None,
    ) -> Dict[str, Any]:
        s = self._require_session(run_id)
        with s.step_lock:
            if s.status == RunLifecycleStatus.RUNNING:
                raise ApiConflictError(f"Cannot manually step run '{run_id}' while RUNNING; pause first")
            if s.status in TERMINAL_STATUSES:
                raise ApiConflictError(f"Cannot step run '{run_id}' in terminal state {s.status.value}")
            if s.status == RunLifecycleStatus.CREATED:
                self._repo.update_run_status(run_id, started_at_utc=utc_now_iso())
            try:
                sim = s.simulator
                step_dt = float(s.params["tick_dt_sec"]) if dt_sec is None else float(dt_sec)
                for _ in range(steps):
                    rem = sim.duration_sec - sim.current_time_sec
                    if rem <= 1e-9:
                        break
                    cur_dt = min(step_dt, rem)
                    if s.run_type == "single_intersection":
                        blk = blocked_phases_by_intersection.get("I1") if blocked_phases_by_intersection else None
                        sim.step(cur_dt, blocked_phases=blk)
                    else:
                        sim.step(cur_dt, blocked_phases_by_intersection=blocked_phases_by_intersection)
                    self._flush_session_telemetry(s, force_obs=False, include_vehicles=False)

                if sim.current_time_sec >= sim.duration_sec - 1e-9:
                    self._finalize_session(s, RunLifecycleStatus.COMPLETED)
                else:
                    s.status = RunLifecycleStatus.PAUSED
                    self._flush_session_telemetry(s, force_obs=True, include_vehicles=True)
                    self._repo.update_run_status(
                        run_id,
                        status=RunLifecycleStatus.PAUSED.value,
                        current_sim_time_sec=sim.current_time_sec,
                    )
            except Exception as exc:
                self._finalize_session(s, RunLifecycleStatus.FAILED, err_msg=f"{type(exc).__name__}: {exc}")
                raise
        return self.get_snapshot(run_id)

    def stop_run(self, run_id: str) -> Dict[str, Any]:
        s = self._require_session(run_id)
        if s.status == RunLifecycleStatus.STOPPED:
            return self.get_run_status(run_id)
        if s.status == RunLifecycleStatus.COMPLETED:
            raise ApiConflictError(f"Run '{run_id}' is already COMPLETED")
        if s.status == RunLifecycleStatus.FAILED:
            raise ApiConflictError(f"Run '{run_id}' is already FAILED")
        if s.status == RunLifecycleStatus.RUNNING:
            s.stop_event.set()
            if s.worker_future is not None:
                s.worker_future.result(timeout=5.0)
            return self.get_run_status(run_id)
        with s.step_lock:
            self._finalize_session(s, RunLifecycleStatus.STOPPED)
        return self.get_run_status(run_id)

    def reset_run(self, run_id: str) -> Dict[str, Any]:
        """Preserve existing historical run and launch a fresh CREATED session from identical params/trace."""
        existing_session = self._get_session_or_none(run_id)
        if existing_session is not None:
            with existing_session.step_lock:
                if existing_session.status == RunLifecycleStatus.RUNNING:
                    raise ApiConflictError(f"Cannot reset run '{run_id}' while RUNNING; stop or pause first")
                params = dict(existing_session.params)
                trace_obj = params.pop("precomputed_trace_obj", None)
                # Free inactive completed slot so active_session_count reflects live work cleanly
                with self._manager_lock:
                    if existing_session.status in TERMINAL_STATUSES:
                        self._sessions.pop(run_id, None)
            new_run = self._create_run_internal(params, precomputed_trace=trace_obj)
            new_run["previous_run_id"] = run_id
            new_run["reset_policy"] = "preserved_previous_run_created_new_run"
            return new_run

        hist = self._repo.get_run(run_id)
        if hist is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        cfg_meta = hist.get("configuration", {}).get("effective_config", {})
        topo = self._default_topology
        if hist.get("configuration", {}).get("network_topology") is not None:
            nt = hist["configuration"]["network_topology"]
            topo = NetworkTopology.from_dict(
                {
                    "network_name": nt["network_name"],
                    "intersections": [
                        {
                            "id": n["intersection_id"],
                            "label": n["label"],
                            "grid_pos": [n["grid_x"], n["grid_y"]] if n["grid_x"] is not None else None,
                            "arrival_rates_vpm": n["arrival_rates_vpm"],
                        }
                        for n in nt["intersections"]
                    ],
                    "links": nt["links"],
                }
            )
        rebuilt_params = {
            "run_type": hist["run_type"],
            "algorithm": SchedulingAlgorithm(hist["algorithm"]),
            "phase_plan": PhasePlanType(hist["phase_plan"]),
            "scenario": hist["scenario"],
            "duration_sec": hist["duration_sec"],
            "tick_dt_sec": hist["tick_dt_sec"],
            "adaptive_decision_interval_sec": hist["adaptive_decision_interval_sec"],
            "observation_interval_sec": cfg_meta.get("observation_interval_sec", 1.0),
            "seed": hist["seed"],
            "starvation_enabled": hist["starvation_enabled"],
            "coordination_enabled": hist["coordination_enabled"],
            "spillback_aware": hist["spillback_aware"],
            "green_wave_enabled": hist["green_wave_enabled"],
            "lane_capacity_pcu": hist.get("configuration", {}).get("lane_capacities", {}).get(
                "default_lane_capacity_pcu", self._base_config.density.default_lane_capacity_pcu
            ),
            "saturation_flow_pcu_per_sec": hist["saturation_flow_pcu_per_sec"],
            "custom_rates_vpm": None,
            "network_topology": topo,
            "through_probability": cfg_meta.get("through_probability", 0.70),
            "auto_start": False,
        }
        new_run = self._create_run_internal(rebuilt_params)
        new_run["previous_run_id"] = run_id
        new_run["reset_policy"] = "preserved_previous_run_created_new_run"
        return new_run

    def wait_for_run(self, run_id: str, *, timeout_sec: float = 30.0) -> Dict[str, Any]:
        s = self._get_session_or_none(run_id)
        if s is not None and s.worker_future is not None:
            s.worker_future.result(timeout=timeout_sec)
        return self.get_run_status(run_id)

    def get_run_status(self, run_id: str) -> Dict[str, Any]:
        row = self._repo.get_run(run_id)
        if row is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        s = self._get_session_or_none(run_id)
        if s is not None:
            row["session_active"] = s.status not in TERMINAL_STATUSES
            row["cursor_gaps_detected"] = s.cursor_gaps_detected
        else:
            row["session_active"] = False
        return row

    def get_snapshot(self, run_id: str) -> Dict[str, Any]:
        s = self._get_session_or_none(run_id)
        if s is not None:
            with s.step_lock:
                if s.run_type == "single_intersection":
                    snap = serialize_snapshot(s.simulator.get_snapshot())
                    return {
                        "run_id": run_id,
                        "run_type": s.run_type,
                        "status": s.status.value,
                        "current_sim_time_sec": round(s.simulator.current_time_sec, 6),
                        "duration_sec": s.simulator.duration_sec,
                        "intersections": {"I1": snap},
                        "links": {},
                    }
                return {
                    "run_id": run_id,
                    "run_type": s.run_type,
                    "status": s.status.value,
                    "current_sim_time_sec": round(s.simulator.current_time_sec, 6),
                    "duration_sec": s.simulator.duration_sec,
                    "intersections": {iid: serialize_snapshot(sn) for iid, sn in s.simulator.get_snapshots().items()},
                    "links": {
                        lid: serialize_link_telemetry(lk)
                        for lid, lk in s.simulator.get_link_states().items()
                    },
                }

        # Historical fallback: build last persisted snapshot state cleanly
        run_row = self._repo.get_run(run_id)
        if run_row is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        ts = float(run_row["current_sim_time_sec"])
        lane_obs = self._repo.query_lane_observations(run_id, start_sec=ts, end_sec=ts, limit=500, offset=0)["items"]
        link_obs = self._repo.query_link_observations(run_id, start_sec=ts, end_sec=ts, limit=500, offset=0)["items"]
        return {
            "run_id": run_id,
            "run_type": run_row["run_type"],
            "status": run_row["status"],
            "current_sim_time_sec": ts,
            "duration_sec": run_row["duration_sec"],
            "intersections_from_archive": lane_obs,
            "links_from_archive": link_obs,
        }

    def get_metrics(self, run_id: str) -> Dict[str, Any]:
        s = self._get_session_or_none(run_id)
        if s is not None:
            with s.step_lock:
                if s.status in {RunLifecycleStatus.COMPLETED, RunLifecycleStatus.STOPPED}:
                    run_row = self._repo.get_run(run_id)
                    if run_row and "metrics" in run_row:
                        return {
                            "run_id": run_id,
                            "run_type": s.run_type,
                            "status": s.status.value,
                            **run_row["metrics"],
                        }
                if s.run_type == "single_intersection":
                    payload = single_metrics_to_db_payload(s.simulator.get_metrics())
                else:
                    payload = network_metrics_to_db_payload(s.simulator.get_metrics())
                return {
                    "run_id": run_id,
                    "run_type": s.run_type,
                    "status": s.status.value,
                    "summary": payload["summary"],
                    "per_intersection": payload["per_intersection"],
                    "per_link": payload["per_link"],
                    "conservation_verified": payload["conservation_verified"],
                }

        run_row = self._repo.get_run(run_id)
        if run_row is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        if "metrics" not in run_row:
            raise ApiConflictError(f"Metrics are not yet available for run '{run_id}' (status={run_row['status']})")
        return {
            "run_id": run_id,
            "run_type": run_row["run_type"],
            "status": run_row["status"],
            **run_row["metrics"],
        }

    def delete_run(self, run_id: str) -> None:
        s = self._get_session_or_none(run_id)
        if s is not None:
            with s.step_lock:
                if s.status == RunLifecycleStatus.RUNNING:
                    raise ApiConflictError(f"Cannot delete active RUNNING run '{run_id}'; stop it first")
            with self._manager_lock:
                self._sessions.pop(run_id, None)
        deleted = self._repo.delete_run(run_id)
        if not deleted:
            raise ApiNotFoundError(f"Run '{run_id}' not found")

    # ------------------------------------------------------------------
    # Synchronous Identical-Trace Comparisons (Section 12)
    # ------------------------------------------------------------------
    def create_and_run_comparison(self, req: Dict[str, Any]) -> Dict[str, Any]:
        base = dict(req["base"])
        algos: Sequence[SchedulingAlgorithm] = req["algorithms"]
        include_ablation = bool(req["include_coordination_ablation"])

        eff_cfg = self._build_effective_config(base)
        run_type = base["run_type"]
        duration_sec = float(base["duration_sec"])
        seed = int(base["seed"])
        topo: NetworkTopology = base["network_topology"]

        if run_type == "single_intersection":
            shared_trace: Any = generate_arrival_trace(
                eff_cfg,
                intersection_id="I1",
                duration_sec=duration_sec,
                scenario=ArrivalScenario(base["scenario"]),
                seed=seed,
                custom_rates_vpm=base["custom_rates_vpm"],
            )
        else:
            shared_trace = generate_network_arrival_trace(
                eff_cfg,
                topo,
                duration_sec=duration_sec,
                scenario=NetworkScenario(base["scenario"]),
                seed=seed,
                through_probability=base["through_probability"],
            )
        trace_hash = compute_content_hash(shared_trace.to_dict())
        comp_id = _new_id("comp")

        self._repo.create_comparison(
            comparison_id=comp_id,
            comparison_type="identical_trace_ablation" if include_ablation else "identical_trace_schedulers",
            run_type=run_type,
            scenario=base["scenario"],
            seed=seed,
            duration_sec=duration_sec,
            phase_plan=base["phase_plan"].value,
            arrival_trace_hash=trace_hash,
            config={
                "algorithms": [a.value for a in algos],
                "include_coordination_ablation": include_ablation,
                "tick_dt_sec": base["tick_dt_sec"],
                "adaptive_decision_interval_sec": base["adaptive_decision_interval_sec"],
            },
            status="RUNNING",
        )

        # Build member matrix cleanly
        member_specs: List[Tuple[str, SchedulingAlgorithm, bool, bool, bool]] = []
        for algo in algos:
            if run_type == "multi_intersection":
                coord_on = algo == SchedulingAlgorithm.HYBRID and base["coordination_enabled"]
                member_specs.append((algo.value, algo, coord_on, coord_on and base["spillback_aware"], coord_on and base["green_wave_enabled"]))
            else:
                member_specs.append((algo.value, algo, False, False, False))

        if include_ablation and run_type == "multi_intersection":
            ablation_specs = [
                ("ablation_hybrid_independent", SchedulingAlgorithm.HYBRID, False, False, False),
                ("ablation_hybrid_spillback_only", SchedulingAlgorithm.HYBRID, True, True, False),
                ("ablation_hybrid_greenwave_only", SchedulingAlgorithm.HYBRID, True, False, True),
                ("ablation_hybrid_full_coord", SchedulingAlgorithm.HYBRID, True, True, True),
            ]
            member_specs.extend(ablation_specs)

        try:
            for order_idx, (label, algo, coord_on, sp_on, gw_on) in enumerate(member_specs):
                m_params = dict(
                    base,
                    algorithm=algo,
                    coordination_enabled=coord_on,
                    spillback_aware=sp_on,
                    green_wave_enabled=gw_on,
                    auto_start=False,
                )
                created = self._create_run_internal(m_params, precomputed_trace=shared_trace)
                m_run_id = created["run_id"]
                sess = self._require_session(m_run_id)
                with sess.step_lock:
                    sess.simulator.run()
                    self._finalize_session(sess, RunLifecycleStatus.COMPLETED)
                with self._manager_lock:
                    self._sessions.pop(m_run_id, None)
                self._repo.add_comparison_member(
                    comparison_id=comp_id,
                    run_id=m_run_id,
                    label=label,
                    member_order=order_idx,
                )
            self._repo.update_comparison_status(comp_id, "COMPLETED")
        except Exception:
            self._repo.update_comparison_status(comp_id, "FAILED")
            raise

        result = self._repo.get_comparison(comp_id)
        if result is None:
            raise ApiNotFoundError(f"Comparison '{comp_id}' missing after creation")
        return result

    def shutdown(self, timeout_sec: float = 5.0) -> None:
        """Stop all active background workers and drain executor cleanly."""
        with self._manager_lock:
            self._shutdown_flag = True
            active = list(self._sessions.values())
        for s in active:
            if s.status == RunLifecycleStatus.RUNNING:
                s.stop_event.set()
        for s in active:
            if s.worker_future is not None:
                try:
                    s.worker_future.result(timeout=timeout_sec)
                except Exception:
                    pass
        self._executor.shutdown(wait=True)
