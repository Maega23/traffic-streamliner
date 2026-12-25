"""Thread-safe simulation session manager with atomic SQLite persistence and async comparisons.

Lifecycle States (Runs & Comparisons):
    CREATED -> RUNNING -> PAUSED -> RUNNING -> COMPLETED
                       -> STOPPED (from CREATED/RUNNING/PAUSED)
                       -> FAILED  (worker/persistence exception)

Guarantees:
- Atomic transactional telemetry & cursor commits: event cursors advance ONLY after SQLite commit
  succeeds, enabling retry safety without dropped or duplicated events.
- Bounded in-memory event histories are drained incrementally before exceeding retention limits,
  and any truncation gap marks `telemetry_complete=False` + `cursor_gaps_detected > 0` in SQLite.
- Terminal sessions (`COMPLETED`/`STOPPED`/`FAILED`) release simulator memory while keeping
  final snapshots, metrics, and event histories accessible across cleanup and app restarts.
- Identical-trace comparisons run asynchronously via a dedicated bounded comparison executor,
  using the exact same step-by-step telemetry collection path as standalone runs.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

from traffic_streamliner import __version__
from traffic_streamliner.config import AppConfig
from traffic_streamliner.core.models import (
    MetricPrecision,
    PhasePlanType,
    SchedulingAlgorithm,
    SourceType,
)
from traffic_streamliner.simulation.arrivals import (
    ArrivalMode,
    ArrivalScenario,
    ArrivalTrace,
    ScheduledArrival,
    generate_arrival_trace,
)
from traffic_streamliner.simulation.intersection_sim import SingleIntersectionSimulator
from traffic_streamliner.simulation.network_arrivals import (
    NetworkArrivalTrace,
    NetworkScenario,
    NetworkScheduledArrival,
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


@dataclass
class ComparisonTask:
    """Tracks asynchronous comparison worker handle and cooperative stop signal."""

    comparison_id: str
    fingerprint: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker_future: Optional[Future[None]] = None
    status: RunLifecycleStatus = RunLifecycleStatus.CREATED


class SimulationSessionManager:
    """Thread-safe orchestrator binding simulation engines, background workers, and SQLite."""

    def __init__(
        self,
        config: AppConfig,
        repo: TrafficRepository,
        *,
        default_topology: Optional[NetworkTopology] = None,
        limits: Optional[BackendLimits] = None,
        step_sleep_sec: float = 0.0,
        max_event_buffer_size: int = 500,
    ) -> None:
        self._base_config = config
        self._repo = repo
        self._default_topology = default_topology or load_network_topology()
        self._limits = limits or BackendLimits()
        self._step_sleep_sec = max(0.0, float(step_sleep_sec))
        self._max_event_buffer_size = max(5, int(max_event_buffer_size))

        self._manager_lock = threading.RLock()
        self._sessions: Dict[str, SimulationSession] = {}
        self._comparisons: Dict[str, ComparisonTask] = {}

        # Separate bounded executors guarantee comparison workers never deadlock simulation workers
        self._executor = ThreadPoolExecutor(
            max_workers=self._limits.max_active_sessions,
            thread_name_prefix="ts-sim-worker",
        )
        self._comparison_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="ts-comp-worker",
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
        """Mark leftover RUNNING runs/comparisons from prior crashed processes as FAILED safely."""
        stale_runs = self._repo.list_runs(status=RunLifecycleStatus.RUNNING.value, limit=200, offset=0)
        for item in stale_runs["items"]:
            self._repo.update_run_status(
                item["run_id"],
                status=RunLifecycleStatus.FAILED.value,
                error_message="interrupted_by_process_restart (background execution does not resume across restarts)",
            )
        stale_comps = self._repo.list_comparisons(status=RunLifecycleStatus.RUNNING.value, limit=200, offset=0)
        for comp in stale_comps["items"]:
            self._repo.update_comparison_progress(
                comp["comparison_id"],
                status=RunLifecycleStatus.FAILED.value,
                error_message="interrupted_by_process_restart (comparisons do not resume across restarts)",
            )

    def active_session_count(self) -> int:
        with self._manager_lock:
            return sum(
                1
                for s in self._sessions.values()
                if s.status in {RunLifecycleStatus.CREATED, RunLifecycleStatus.RUNNING, RunLifecycleStatus.PAUSED}
            )

    def active_comparison_count(self) -> int:
        with self._manager_lock:
            return sum(
                1 for c in self._comparisons.values() if c.status in {RunLifecycleStatus.CREATED, RunLifecycleStatus.RUNNING}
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
        allow_comparison_slot: bool = False,
    ) -> Dict[str, Any]:
        with self._manager_lock:
            if self._shutdown_flag:
                raise ApiConflictError("SessionManager has been shut down")
            cap = self._limits.max_active_sessions + (1 if allow_comparison_slot else 0)
            if self.active_session_count() >= cap:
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
                    max_transition_history=self._max_event_buffer_size,
                    max_starvation_event_history=self._max_event_buffer_size,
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
                    max_transition_history=self._max_event_buffer_size,
                    max_starvation_event_history=self._max_event_buffer_size,
                    max_coordination_event_history=self._max_event_buffer_size,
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
                params=dict(params),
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

    def _collect_queued_vehicle_types(self, session: SimulationSession) -> Dict[str, Dict[str, Dict[str, int]]]:
        """Collect read-only active queued/overflow vehicle type counts without mutating simulation state."""
        sim = session.simulator
        counts: Dict[str, Dict[str, Dict[str, int]]] = {}
        if sim is None:
            return counts
        if session.run_type == "single_intersection":
            for v in sim.vehicles:
                if v.status.value in {"queued", "overflow_upstream", "in_service"}:
                    lane_map = counts.setdefault(v.intersection_id, {}).setdefault(v.lane_id, {})
                    vt = v.vehicle_type.value
                    lane_map[vt] = lane_map.get(vt, 0) + 1
            return counts
        for v in sim.vehicles.values():
            if v.status.value in {"queued", "overflow_upstream", "in_service"} and v.current_intersection_id:
                app = v.route[v.hops_completed][1] if v.hops_completed < len(v.route) else None
                if app:
                    lane_map = counts.setdefault(v.current_intersection_id, {}).setdefault(app, {})
                    vt = v.vehicle_type.value
                    lane_map[vt] = lane_map.get(vt, 0) + 1
        return counts

    def _build_snapshot_payload(self, session: SimulationSession) -> Dict[str, Any]:
        sim = session.simulator
        vt_counts = self._collect_queued_vehicle_types(session)
        if session.run_type == "single_intersection":
            sn_dict = serialize_snapshot(sim.get_snapshot())
            for lid, lane_d in sn_dict.get("lanes", {}).items():
                lane_d["queued_vehicle_types"] = vt_counts.get("I1", {}).get(lid, {})
            met_payload = single_metrics_to_db_payload(sim.get_metrics())
            return {
                "run_id": session.run_id,
                "run_type": session.run_type,
                "status": session.status.value,
                "current_sim_time_sec": round(sim.current_time_sec, 6),
                "duration_sec": sim.duration_sec,
                "intersections": {"I1": sn_dict},
                "links": {},
                "live_summary": met_payload["summary"],
            }
        intersections_dict = {}
        for iid, sn in sim.get_snapshots().items():
            sn_dict = serialize_snapshot(sn)
            for lid, lane_d in sn_dict.get("lanes", {}).items():
                lane_d["queued_vehicle_types"] = vt_counts.get(iid, {}).get(lid, {})
            intersections_dict[iid] = sn_dict
        met_payload = network_metrics_to_db_payload(sim.get_metrics())
        return {
            "run_id": session.run_id,
            "run_type": session.run_type,
            "status": session.status.value,
            "current_sim_time_sec": round(sim.current_time_sec, 6),
            "duration_sec": sim.duration_sec,
            "intersections": intersections_dict,
            "links": {
                lid: serialize_link_telemetry(lk) for lid, lk in sim.get_link_states().items()
            },
            "live_summary": met_payload["summary"],
            "per_intersection": met_payload["per_intersection"],
        }

    def _pending_buffer_pressure(self, session: SimulationSession) -> bool:
        """Return True if any event deque is nearing capacity so we flush losslessly in time."""
        sim = session.simulator
        if sim is None:
            return False
        threshold = max(1, self._max_event_buffer_size // 2)
        if session.run_type == "single_intersection":
            iid = "I1"
            t_pend = sim.get_transition_batch_since(session.transition_cursors[iid])
            s_pend = sim.get_starvation_batch_since(session.starvation_cursors[iid])
            return len(t_pend.events) >= threshold or len(s_pend.events) >= threshold
        for iid in sim.intersection_ids:
            if len(sim.get_transition_batch_since(iid, session.transition_cursors[iid]).events) >= threshold:
                return True
            if len(sim.get_starvation_batch_since(iid, session.starvation_cursors[iid]).events) >= threshold:
                return True
        if len(sim.get_coordination_batch_since(session.coordination_cursor).events) >= threshold:
            return True
        return False

    def _flush_session_telemetry(
        self,
        session: SimulationSession,
        *,
        force_obs: bool = False,
        include_vehicles: bool = False,
        target_status: Optional[RunLifecycleStatus] = None,
        completed_at_utc: Optional[str] = None,
        err_msg: Optional[str] = None,
        update_run_time: bool = False,
    ) -> None:
        """Stage telemetry/events, commit atomically to SQLite, then advance cursors ONLY on commit.

        Must be called while holding `session.step_lock`.
        """
        sim = session.simulator
        if sim is None:
            return
        run_id = session.run_id
        now_ts = sim.current_time_sec

        # Stage cursor snapshots in locals; never mutate `session.*` until commit returns cleanly
        staged_trans = dict(session.transition_cursors)
        staged_starv = dict(session.starvation_cursors)
        staged_dec = dict(session.decision_cursors)
        staged_coord = session.coordination_cursor
        staged_next_obs = session.next_obs_persist_ts
        staged_gaps = session.cursor_gaps_detected

        lane_rows: List[Tuple[Any, ...]] = []
        link_rows: List[Tuple[Any, ...]] = []
        if force_obs or now_ts >= staged_next_obs - 1e-9:
            if session.run_type == "single_intersection":
                lane_rows.extend(snapshot_to_lane_db_rows(run_id, sim.get_snapshot()))
            else:
                for snap in sim.get_snapshots().values():
                    lane_rows.extend(snapshot_to_lane_db_rows(run_id, snap))
                link_rows.extend(links_to_db_rows(run_id, now_ts, sim.get_link_states()))
            while staged_next_obs <= now_ts + 1e-9:
                staged_next_obs += session.observation_interval_sec

        trans_rows: List[Tuple[Any, ...]] = []
        starv_rows: List[Tuple[Any, ...]] = []
        dec_rows: List[Tuple[Any, ...]] = []
        coord_rows: List[Tuple[Any, ...]] = []

        if session.run_type == "single_intersection":
            iid = "I1"
            tb = sim.get_transition_batch_since(staged_trans[iid])
            if tb.truncated:
                staged_gaps += tb.dropped_count
                LOGGER.warning("Run %s transition cursor truncated: dropped=%d", run_id, tb.dropped_count)
            trans_rows.extend(transitions_to_db_rows(run_id, iid, tb.events))
            staged_trans[iid] = tb.next_cursor

            sb = sim.get_starvation_batch_since(staged_starv[iid])
            if sb.truncated:
                staged_gaps += sb.dropped_count
                LOGGER.warning("Run %s starvation cursor truncated: dropped=%d", run_id, sb.dropped_count)
            starv_rows.extend(starvation_events_to_db_rows(run_id, iid, sb.events))
            staged_starv[iid] = sb.next_cursor

            all_recs = sim.recommendations
            cur_dec = staged_dec[iid]
            if len(all_recs) > cur_dec:
                dec_rows.extend(recommendations_to_db_rows(run_id, iid, all_recs[cur_dec:], start_seq=cur_dec + 1))
                staged_dec[iid] = len(all_recs)
        else:
            for iid in sim.intersection_ids:
                tb = sim.get_transition_batch_since(iid, staged_trans[iid])
                if tb.truncated:
                    staged_gaps += tb.dropped_count
                trans_rows.extend(transitions_to_db_rows(run_id, iid, tb.events))
                staged_trans[iid] = tb.next_cursor

                sb = sim.get_starvation_batch_since(iid, staged_starv[iid])
                if sb.truncated:
                    staged_gaps += sb.dropped_count
                starv_rows.extend(starvation_events_to_db_rows(run_id, iid, sb.events))
                staged_starv[iid] = sb.next_cursor

            recs_map = sim.recommendations
            for iid, rec_list in recs_map.items():
                cur_dec = staged_dec[iid]
                if len(rec_list) > cur_dec:
                    dec_rows.extend(recommendations_to_db_rows(run_id, iid, rec_list[cur_dec:], start_seq=cur_dec + 1))
                    staged_dec[iid] = len(rec_list)

            cb = sim.get_coordination_batch_since(staged_coord)
            if cb.truncated:
                staged_gaps += cb.dropped_count
            coord_rows.extend(coordination_events_to_db_rows(run_id, cb.events))
            staged_coord = cb.next_cursor

        v_rows: List[Tuple[Any, ...]] = []
        t_rows: List[Tuple[Any, ...]] = []
        met_payload: Optional[Dict[str, Any]] = None
        last_snap: Optional[Dict[str, Any]] = None

        if include_vehicles:
            if session.run_type == "single_intersection":
                v_rows, t_rows = single_vehicles_to_db_rows(run_id, sim.vehicles)
                met_payload = single_metrics_to_db_payload(sim.get_metrics())
            else:
                v_rows, t_rows = network_vehicles_to_db_rows(run_id, sim.vehicles)
                met_payload = network_metrics_to_db_payload(sim.get_metrics())
            last_snap = self._build_snapshot_payload(session)
            if target_status is not None:
                last_snap["status"] = target_status.value

        telemetry_complete = staged_gaps == 0

        # Atomic transaction: rollback preserves pre-failure cursors so caller can safely retry
        self._repo.persist_telemetry_atomically(
            run_id,
            lane_rows=lane_rows,
            link_rows=link_rows,
            decision_rows=dec_rows,
            transition_rows=trans_rows,
            starvation_rows=starv_rows,
            coordination_rows=coord_rows,
            vehicle_rows=v_rows,
            transfer_rows=t_rows,
            metrics_payload=met_payload,
            last_snapshot=last_snap,
            status=target_status.value if target_status is not None else None,
            current_sim_time_sec=now_ts if (update_run_time or target_status is not None or include_vehicles) else None,
            cursor_gaps_detected=staged_gaps,
            telemetry_complete=telemetry_complete,
            completed_at_utc=completed_at_utc,
            error_message=err_msg,
        )

        # Commit succeeded -> now advance in-memory cursors safely
        session.transition_cursors = staged_trans
        session.starvation_cursors = staged_starv
        session.decision_cursors = staged_dec
        session.coordination_cursor = staged_coord
        session.next_obs_persist_ts = staged_next_obs
        session.cursor_gaps_detected = staged_gaps

    def _release_terminal_session(self, session: SimulationSession) -> None:
        """Release heavy simulator objects after terminal DB flush to bound long-run memory."""
        session.simulator = None
        session.params.pop("precomputed_trace_obj", None)
        with self._manager_lock:
            self._sessions.pop(session.run_id, None)

    def _finalize_session(
        self,
        session: SimulationSession,
        target_status: RunLifecycleStatus,
        *,
        err_msg: Optional[str] = None,
    ) -> None:
        now_utc = utc_now_iso()
        prev_status = session.status
        session.status = target_status
        session.error_message = err_msg
        if target_status in {RunLifecycleStatus.COMPLETED, RunLifecycleStatus.STOPPED}:
            try:
                self._flush_session_telemetry(
                    session,
                    force_obs=True,
                    include_vehicles=True,
                    target_status=target_status,
                    completed_at_utc=now_utc if target_status == RunLifecycleStatus.COMPLETED else None,
                )
            except Exception:
                session.status = prev_status
                raise
            self._release_terminal_session(session)
        elif target_status == RunLifecycleStatus.FAILED:
            now_sim_ts = session.simulator.current_time_sec if session.simulator is not None else 0.0
            self._repo.update_run_status(
                session.run_id,
                status=RunLifecycleStatus.FAILED.value,
                current_sim_time_sec=now_sim_ts,
                cursor_gaps_detected=session.cursor_gaps_detected,
                telemetry_complete=(session.cursor_gaps_detected == 0),
                error_message=err_msg or "worker_execution_error",
            )
            self._release_terminal_session(session)

    def _advance_and_flush_step(
        self,
        session: SimulationSession,
        dt_sec: float,
        *,
        blocked_phases_by_intersection: Optional[Dict[str, Sequence[str]]] = None,
    ) -> bool:
        """Advance simulator by one step and flush observations/events atomically. Returns True when finished."""
        sim = session.simulator
        if session.run_type == "single_intersection":
            blk = blocked_phases_by_intersection.get("I1") if blocked_phases_by_intersection else None
            sim.step(dt_sec, blocked_phases=blk)
        else:
            sim.step(dt_sec, blocked_phases_by_intersection=blocked_phases_by_intersection)

        need_obs = sim.current_time_sec >= session.next_obs_persist_ts - 1e-9
        need_buf_drain = self._pending_buffer_pressure(session)
        if need_obs or need_buf_drain:
            self._flush_session_telemetry(
                session,
                force_obs=False,
                include_vehicles=False,
                update_run_time=need_obs,
            )
        return sim.current_time_sec >= sim.duration_sec - 1e-9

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
                            self._flush_session_telemetry(
                                session,
                                force_obs=True,
                                include_vehicles=True,
                                target_status=RunLifecycleStatus.PAUSED,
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
                    done = self._advance_and_flush_step(session, dt)
                    if done:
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
            # Preserves existing started_at_utc on resume via SQL COALESCE
            self._repo.update_run_status(
                run_id,
                status=RunLifecycleStatus.RUNNING.value,
                started_at_utc=utc_now_iso(),
            )
            s.worker_future = self._executor.submit(self._worker_loop, s)
        return self.get_run_status(run_id)

    def pause_run(self, run_id: str) -> Dict[str, Any]:
        s = self._require_session(run_id)
        with s.step_lock:
            if s.status == RunLifecycleStatus.PAUSED:
                return self.get_run_status(run_id)
            if s.status != RunLifecycleStatus.RUNNING:
                raise ApiConflictError(f"Cannot pause run '{run_id}' from status {s.status.value}")
            s.pause_event.set()
            fut = s.worker_future
        if fut is not None:
            fut.result(timeout=10.0)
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
                    self._advance_and_flush_step(s, cur_dt, blocked_phases_by_intersection=blocked_phases_by_intersection)

                if sim.current_time_sec >= sim.duration_sec - 1e-9:
                    self._finalize_session(s, RunLifecycleStatus.COMPLETED)
                else:
                    s.status = RunLifecycleStatus.PAUSED
                    self._flush_session_telemetry(
                        s,
                        force_obs=True,
                        include_vehicles=True,
                        target_status=RunLifecycleStatus.PAUSED,
                    )
            except Exception as exc:
                self._finalize_session(s, RunLifecycleStatus.FAILED, err_msg=f"{type(exc).__name__}: {exc}")
                raise
        return self.get_snapshot(run_id)

    def stop_run(self, run_id: str) -> Dict[str, Any]:
        s = self._get_session_or_none(run_id)
        if s is None:
            hist = self._repo.get_run(run_id)
            if hist is None:
                raise ApiNotFoundError(f"Run '{run_id}' not found")
            if hist["status"] == RunLifecycleStatus.STOPPED.value:
                return hist
            raise ApiConflictError(f"Run '{run_id}' is already {hist['status']}")

        with s.step_lock:
            if s.status == RunLifecycleStatus.STOPPED:
                return self.get_run_status(run_id)
            if s.status == RunLifecycleStatus.COMPLETED:
                raise ApiConflictError(f"Run '{run_id}' is already COMPLETED")
            if s.status == RunLifecycleStatus.FAILED:
                raise ApiConflictError(f"Run '{run_id}' is already FAILED")
            if s.status == RunLifecycleStatus.RUNNING:
                s.stop_event.set()
                fut = s.worker_future
            else:
                self._finalize_session(s, RunLifecycleStatus.STOPPED)
                return self.get_run_status(run_id)
        if fut is not None:
            fut.result(timeout=10.0)
        return self.get_run_status(run_id)

    def _rebuild_trace_from_db(self, run_row: Dict[str, Any]) -> Any:
        trace_id = run_row.get("arrival_trace_id")
        if not trace_id:
            return None
        tr = self._repo.get_arrival_trace(trace_id)
        if tr is None:
            return None
        payload = tr["trace_payload"]
        if tr["trace_type"] == "single_intersection":
            return ArrivalTrace(
                intersection_id=str(payload["intersection_id"]),
                scenario=ArrivalScenario(str(payload["scenario"])),
                mode=ArrivalMode(str(payload["mode"])),
                duration_sec=float(payload["duration_sec"]),
                seed=int(payload["seed"]),
                arrivals=tuple(ScheduledArrival.from_dict(it) for it in payload["arrivals"]),
            )
        return NetworkArrivalTrace(
            network_name=str(payload["network_name"]),
            scenario=NetworkScenario(str(payload["scenario"])),
            mode=ArrivalMode(str(payload["mode"])),
            duration_sec=float(payload["duration_sec"]),
            seed=int(payload["seed"]),
            through_probability=float(payload.get("through_probability", 0.7)),
            arrivals=tuple(NetworkScheduledArrival.from_dict(it) for it in payload["arrivals"]),
        )

    def reset_run(self, run_id: str) -> Dict[str, Any]:
        """Preserve existing run in DB and launch a fresh CREATED session from identical config & trace."""
        existing_session = self._get_session_or_none(run_id)
        if existing_session is not None:
            with existing_session.step_lock:
                if existing_session.status == RunLifecycleStatus.RUNNING:
                    raise ApiConflictError(f"Cannot reset run '{run_id}' while RUNNING; stop or pause first")
                params = dict(existing_session.params)
                trace_obj = existing_session.simulator.arrival_trace if existing_session.simulator is not None else None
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
        trace_obj = self._rebuild_trace_from_db(hist)
        new_run = self._create_run_internal(rebuilt_params, precomputed_trace=trace_obj)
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
            row["telemetry_complete"] = s.cursor_gaps_detected == 0
        else:
            row["session_active"] = False
        return row

    def get_snapshot(self, run_id: str) -> Dict[str, Any]:
        s = self._get_session_or_none(run_id)
        if s is not None:
            with s.step_lock:
                if s.simulator is not None:
                    return self._build_snapshot_payload(s)

        run_row = self._repo.get_run(run_id)
        if run_row is None:
            raise ApiNotFoundError(f"Run '{run_id}' not found")
        if "last_snapshot" in run_row and run_row["last_snapshot"] is not None:
            return run_row["last_snapshot"]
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
                if s.simulator is not None:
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
                        "cursor_gaps_detected": s.cursor_gaps_detected,
                        "telemetry_complete": s.cursor_gaps_detected == 0,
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
    # Asynchronous Identical-Trace Comparisons (Section 1 & 3)
    # ------------------------------------------------------------------
    def _comparison_worker(
        self,
        comp_task: ComparisonTask,
        base: Dict[str, Any],
        shared_trace: Any,
        member_specs: Sequence[Tuple[str, SchedulingAlgorithm, bool, bool, bool]],
    ) -> None:
        comp_id = comp_task.comparison_id
        total = len(member_specs)
        completed = 0
        failed = 0
        try:
            comp_task.status = RunLifecycleStatus.RUNNING
            self._repo.update_comparison_progress(
                comp_id,
                status=RunLifecycleStatus.RUNNING.value,
                started_at_utc=utc_now_iso(),
            )
            for order_idx, (label, algo, coord_on, sp_on, gw_on) in enumerate(member_specs):
                if comp_task.stop_event.is_set() or self._shutdown_flag:
                    comp_task.status = RunLifecycleStatus.STOPPED
                    self._repo.update_comparison_progress(
                        comp_id,
                        status=RunLifecycleStatus.STOPPED.value,
                        completed_members=completed,
                        failed_members=failed,
                        progress_pct=(100.0 * completed / total) if total else 100.0,
                    )
                    return

                m_params = dict(
                    base,
                    algorithm=algo,
                    coordination_enabled=coord_on,
                    spillback_aware=sp_on,
                    green_wave_enabled=gw_on,
                    auto_start=False,
                )
                created = self._create_run_internal(
                    m_params, precomputed_trace=shared_trace, allow_comparison_slot=True
                )
                m_run_id = created["run_id"]
                self._repo.add_comparison_member(
                    comparison_id=comp_id,
                    run_id=m_run_id,
                    label=label,
                    member_order=order_idx,
                )
                sess = self._require_session(m_run_id)
                try:
                    with sess.step_lock:
                        sess.status = RunLifecycleStatus.RUNNING
                        self._repo.update_run_status(
                            m_run_id,
                            status=RunLifecycleStatus.RUNNING.value,
                            started_at_utc=utc_now_iso(),
                        )
                        sim = sess.simulator
                        while sim.current_time_sec < sim.duration_sec - 1e-9:
                            if comp_task.stop_event.is_set() or self._shutdown_flag:
                                self._finalize_session(sess, RunLifecycleStatus.STOPPED)
                                comp_task.status = RunLifecycleStatus.STOPPED
                                self._repo.update_comparison_progress(
                                    comp_id,
                                    status=RunLifecycleStatus.STOPPED.value,
                                    completed_members=completed,
                                    failed_members=failed,
                                    progress_pct=(100.0 * completed / total) if total else 100.0,
                                )
                                return
                            rem = sim.duration_sec - sim.current_time_sec
                            dt = min(float(sess.params["tick_dt_sec"]), rem)
                            self._advance_and_flush_step(sess, dt)
                        self._finalize_session(sess, RunLifecycleStatus.COMPLETED)
                    completed += 1
                    self._repo.update_comparison_progress(
                        comp_id,
                        status=RunLifecycleStatus.RUNNING.value,
                        completed_members=completed,
                        failed_members=failed,
                        progress_pct=round((100.0 * completed / total) if total else 100.0, 2),
                    )
                except Exception as member_exc:
                    failed += 1
                    with sess.step_lock:
                        if self._get_session_or_none(m_run_id) is not None:
                            self._finalize_session(
                                sess,
                                RunLifecycleStatus.FAILED,
                                err_msg=f"{type(member_exc).__name__}: {member_exc}",
                            )
                    raise

            comp_task.status = RunLifecycleStatus.COMPLETED
            self._repo.update_comparison_progress(
                comp_id,
                status=RunLifecycleStatus.COMPLETED.value,
                completed_members=completed,
                failed_members=failed,
                progress_pct=100.0,
                completed_at_utc=utc_now_iso(),
            )
        except Exception as exc:
            LOGGER.exception("Async comparison %s failed", comp_id)
            comp_task.status = RunLifecycleStatus.FAILED
            self._repo.update_comparison_progress(
                comp_id,
                status=RunLifecycleStatus.FAILED.value,
                completed_members=completed,
                failed_members=failed,
                progress_pct=round((100.0 * completed / total) if total else 0.0, 2),
                error_message=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._manager_lock:
                self._comparisons.pop(comp_id, None)

    def create_comparison_async(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, persist shared arrival trace, and enqueue asynchronous comparison worker."""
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

        member_specs: List[Tuple[str, SchedulingAlgorithm, bool, bool, bool]] = []
        for algo in algos:
            if run_type == "multi_intersection":
                coord_on = algo == SchedulingAlgorithm.HYBRID and base["coordination_enabled"]
                member_specs.append(
                    (algo.value, algo, coord_on, coord_on and base["spillback_aware"], coord_on and base["green_wave_enabled"])
                )
            else:
                member_specs.append((algo.value, algo, False, False, False))

        if include_ablation and run_type == "multi_intersection":
            member_specs.extend(
                [
                    ("ablation_hybrid_independent", SchedulingAlgorithm.HYBRID, False, False, False),
                    ("ablation_hybrid_spillback_only", SchedulingAlgorithm.HYBRID, True, True, False),
                    ("ablation_hybrid_greenwave_only", SchedulingAlgorithm.HYBRID, True, False, True),
                    ("ablation_hybrid_full_coord", SchedulingAlgorithm.HYBRID, True, True, True),
                ]
            )

        fingerprint = compute_content_hash(
            {
                "trace_hash": trace_hash,
                "members": [m[0] for m in member_specs],
                "tick_dt_sec": base["tick_dt_sec"],
                "adaptive_decision_interval_sec": base["adaptive_decision_interval_sec"],
            }
        )

        with self._manager_lock:
            if self._shutdown_flag:
                raise ApiConflictError("SessionManager has been shut down")
            for existing in self._comparisons.values():
                if existing.fingerprint == fingerprint and existing.status in {
                    RunLifecycleStatus.CREATED,
                    RunLifecycleStatus.RUNNING,
                }:
                    raise ApiConflictError(
                        f"Identical comparison '{existing.comparison_id}' is already running"
                    )
            if self.active_comparison_count() >= 2:
                raise ApiPayloadTooLargeError("Maximum active comparisons (2) reached; wait for completion.")
            if self.active_session_count() >= self._limits.max_active_sessions:
                raise ApiPayloadTooLargeError("Maximum active sessions reached; cannot enqueue comparison.")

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
                total_members=len(member_specs),
                status=RunLifecycleStatus.CREATED.value,
            )
            task = ComparisonTask(comparison_id=comp_id, fingerprint=fingerprint)
            self._comparisons[comp_id] = task
            task.worker_future = self._comparison_executor.submit(
                self._comparison_worker, task, base, shared_trace, member_specs
            )

        res = self._repo.get_comparison(comp_id)
        if res is None:
            raise ApiNotFoundError(f"Comparison '{comp_id}' missing after creation")
        return res

    def stop_comparison(self, comparison_id: str) -> Dict[str, Any]:
        with self._manager_lock:
            task = self._comparisons.get(comparison_id)
        if task is None:
            comp = self._repo.get_comparison(comparison_id)
            if comp is None:
                raise ApiNotFoundError(f"Comparison '{comparison_id}' not found")
            if comp["status"] == RunLifecycleStatus.STOPPED.value:
                return comp
            raise ApiConflictError(f"Comparison '{comparison_id}' is already {comp['status']}")
        task.stop_event.set()
        if task.worker_future is not None:
            task.worker_future.result(timeout=15.0)
        return self._repo.get_comparison(comparison_id) or {}

    def wait_for_comparison(self, comparison_id: str, *, timeout_sec: float = 60.0) -> Dict[str, Any]:
        with self._manager_lock:
            task = self._comparisons.get(comparison_id)
        if task is not None and task.worker_future is not None:
            task.worker_future.result(timeout=timeout_sec)
        comp = self._repo.get_comparison(comparison_id)
        if comp is None:
            raise ApiNotFoundError(f"Comparison '{comparison_id}' not found")
        return comp

    def shutdown(self, timeout_sec: float = 10.0) -> None:
        """Stop active simulation and comparison workers and drain executors cleanly."""
        with self._manager_lock:
            self._shutdown_flag = True
            active_sims = list(self._sessions.values())
            active_comps = list(self._comparisons.values())
        for c in active_comps:
            c.stop_event.set()
        for s in active_sims:
            if s.status == RunLifecycleStatus.RUNNING:
                s.stop_event.set()
        for c in active_comps:
            if c.worker_future is not None:
                try:
                    c.worker_future.result(timeout=timeout_sec)
                except Exception:
                    pass
        for s in active_sims:
            if s.worker_future is not None:
                try:
                    s.worker_future.result(timeout=timeout_sec)
                except Exception:
                    pass
        self._comparison_executor.shutdown(wait=True)
        self._executor.shutdown(wait=True)
