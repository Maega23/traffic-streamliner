"""Synchronized, deterministic, vehicle-level 2x2 multi-intersection traffic simulator.

Integrates:
- `NetworkTopology` (`configs/network_2x2.json` default 2x2 grid with 8 directed links)
- `NetworkArrivalTrace` (scheduler-independent external arrivals + acyclic routes)
- `DensityAnalyzer` + `StarvationMonitor` + all five `BaseScheduler` strategies + `SignalController`
- `NetworkCoordinator` (downstream backpressure, spillback phase blockage, 12s green-wave lookahead)

Safety, Physical Constraints & Scope Notice:
- Research and simulation prototype only; simplified single-server-per-lane FIFO service model
  with deterministic link transit times (not continuous car-following or lane-changing).
- Enforces outbound link receiving capacity (`capacity_pcu`) physically for ALL schedulers
  (even when adaptive coordination is disabled or starvation overrides are active): vehicles
  whose next hop targets a full link hold safely behind the stop bar without discharge or loss.
- Synchronized global clock advances ALL intersections simultaneously across exact event
  boundaries; competing admissions and reservations resolve in deterministic arrival/ID order,
  preventing intersection iteration-order bias and tick-duration divergence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.analysis.density import DensityAnalyzer, DensitySnapshot
from traffic_streamliner.config import AppConfig
from traffic_streamliner.control.coordinator import (
    LinkTelemetryInput,
    NetworkCoordinator,
)
from traffic_streamliner.control.signal_controller import (
    GreenCommitmentPolicy,
    IncrementalTransitionBatch,
    RecommendationAuditRecord,
    SchedulingCadence,
    SignalController,
    SignalTransitionEvent,
    default_cadence_for_algorithm,
)
from traffic_streamliner.control.starvation import (
    IncrementalEventBatch,
    StarvationEvent,
    StarvationMonitor,
)
from traffic_streamliner.core.metrics import (
    compute_demand_normalized_jains_fairness,
    compute_jains_fairness_index,
    compute_throughput_vpm,
)
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    LaneObservation,
    LaneRole,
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
from traffic_streamliner.scheduling.base import BaseScheduler
from traffic_streamliner.simulation.arrivals import ArrivalMode
from traffic_streamliner.simulation.intersection_sim import ConservationError, SimulationError
from traffic_streamliner.simulation.metrics import _percentile
from traffic_streamliner.simulation.network_arrivals import (
    NetworkArrivalTrace,
    NetworkScenario,
    NetworkScheduledArrival,
    generate_network_arrival_trace,
)
from traffic_streamliner.simulation.network_topology import (
    DirectedLinkConfig,
    NetworkTopology,
    load_network_topology,
)


class NetworkVehicleStatus(str, Enum):
    """Explicit global lifecycle states of a vehicle traversing the road network."""

    OVERFLOW_UPSTREAM = "overflow_upstream"
    QUEUED = "queued"
    IN_SERVICE = "in_service"
    IN_TRANSIT_ON_LINK = "in_transit_on_link"
    WAITING_AT_LINK_END = "waiting_at_link_end"
    NETWORK_EXITED = "network_exited"


@dataclass
class NetworkVehicle:
    """Persistent multi-hop vehicle retaining identity and exact network time accounting."""

    vehicle_id: str
    vehicle_type: VehicleType
    pcu_weight: float
    route: Tuple[Tuple[str, str], ...]
    network_entry_time_sec: float
    hop_entry_time_sec: float
    current_intersection_id: Optional[str]
    current_approach: Optional[str]
    current_hop_idx: int = 0
    current_link_id: Optional[str] = None
    queue_entry_time_sec: Optional[float] = None
    service_start_time_sec: Optional[float] = None
    link_entry_time_sec: Optional[float] = None
    link_eta_sec: Optional[float] = None
    final_exit_time_sec: Optional[float] = None
    local_queued_wait_sec: float = 0.0
    total_network_wait_sec: float = 0.0
    accumulated_overflow_wait_sec: float = 0.0
    link_end_wait_sec: float = 0.0
    total_transit_sec: float = 0.0
    accumulated_service_sec: float = 0.0
    service_progress_pcu: float = 0.0
    hops_completed: int = 0
    status: NetworkVehicleStatus = NetworkVehicleStatus.QUEUED

    def total_system_time_sec(self, current_time_sec: float) -> float:
        """Total elapsed time since original external network entry."""
        end_ts = self.final_exit_time_sec if self.final_exit_time_sec is not None else current_time_sec
        return max(0.0, end_ts - self.network_entry_time_sec)

    def current_local_system_time_sec(self, current_time_sec: float) -> float:
        """Elapsed time since arriving at the current intersection hop."""
        return max(0.0, current_time_sec - self.hop_entry_time_sec)

    @property
    def next_hop(self) -> Optional[Tuple[str, str]]:
        if self.current_hop_idx + 1 < len(self.route):
            return self.route[self.current_hop_idx + 1]
        return None


@dataclass
class NetworkLaneQueue:
    """FIFO in-lane queue and external overflow queue for one intersection incoming approach."""

    intersection_id: str
    approach: str
    capacity_pcu: float
    max_in_lane_pcu: Optional[float]
    in_lane: Deque[NetworkVehicle]
    overflow: Deque[NetworkVehicle]
    cumulative_external_arrivals: int = 0
    cumulative_internal_arrivals: int = 0
    cumulative_departures: int = 0
    cumulative_internal_transfers_out: int = 0
    cumulative_boundary_exits: int = 0

    @property
    def cumulative_arrivals(self) -> int:
        return self.cumulative_external_arrivals + self.cumulative_internal_arrivals

    @property
    def in_lane_pcu(self) -> float:
        return sum(v.pcu_weight for v in self.in_lane)

    @property
    def overflow_pcu(self) -> float:
        return sum(v.pcu_weight for v in self.overflow)

    @property
    def in_lane_count(self) -> int:
        return len(self.in_lane)

    @property
    def overflow_count(self) -> int:
        return len(self.overflow)

    @property
    def waiting_count(self) -> int:
        return len(self.in_lane) + len(self.overflow)

    def can_admit_in_lane(self, pcu_weight: float) -> bool:
        if self.max_in_lane_pcu is None:
            return True
        if len(self.in_lane) == 0 and pcu_weight > self.max_in_lane_pcu + 1e-9:
            return True
        return (self.in_lane_pcu + pcu_weight) <= self.max_in_lane_pcu + 1e-9

    def active_vehicles(self) -> List[NetworkVehicle]:
        return list(self.in_lane) + list(self.overflow)

    def counts_by_type(self) -> Dict[VehicleType, int]:
        counts: Dict[VehicleType, int] = {}
        for v in self.in_lane:
            counts[v.vehicle_type] = counts.get(v.vehicle_type, 0) + 1
        return counts


class SimulatedRoadLink:
    """Directed FIFO connecting link between two intersections with explicit PCU reservation."""

    def __init__(self, config: DirectedLinkConfig) -> None:
        self.config = config
        self.vehicles: Deque[NetworkVehicle] = deque()
        self.reservations: Dict[str, float] = {}  # vehicle_id -> reserved pcu_weight
        self.cumulative_admissions: int = 0
        self.cumulative_removals: int = 0

    @property
    def link_id(self) -> str:
        return self.config.link_id

    @property
    def capacity_pcu(self) -> float:
        return self.config.capacity_pcu

    @property
    def transit_time_sec(self) -> float:
        return self.config.transit_time_sec

    @property
    def occupied_pcu(self) -> float:
        return sum(v.pcu_weight for v in self.vehicles)

    @property
    def reserved_pcu(self) -> float:
        return sum(self.reservations.values())

    @property
    def occupied_and_reserved_pcu(self) -> float:
        return self.occupied_pcu + self.reserved_pcu

    @property
    def available_receiving_pcu(self) -> float:
        return max(0.0, self.config.capacity_pcu - self.occupied_and_reserved_pcu)

    @property
    def occupancy_ratio(self) -> float:
        return self.occupied_and_reserved_pcu / self.config.capacity_pcu

    def can_reserve(self, pcu_weight: float, vehicle_id: Optional[str] = None) -> bool:
        if vehicle_id is not None and vehicle_id in self.reservations:
            return True
        return (self.occupied_and_reserved_pcu + pcu_weight) <= self.config.capacity_pcu + 1e-9

    def reserve(self, vehicle_id: str, pcu_weight: float) -> bool:
        if vehicle_id in self.reservations:
            return True
        if not self.can_reserve(pcu_weight):
            return False
        self.reservations[vehicle_id] = pcu_weight
        return True

    def release_reservation(self, vehicle_id: str) -> None:
        self.reservations.pop(vehicle_id, None)

    def admit_from_upstream(self, vehicle: NetworkVehicle, entry_ts: float) -> None:
        self.reservations.pop(vehicle.vehicle_id, None)
        if not self.can_reserve(vehicle.pcu_weight):
            raise ConservationError(
                f"Capacity overflow on link '{self.link_id}': occupied={self.occupied_pcu:.3f}, "
                f"reserved={self.reserved_pcu:.3f}, new={vehicle.pcu_weight:.3f}, cap={self.capacity_pcu:.3f}"
            )
        vehicle.current_intersection_id = None
        vehicle.current_approach = None
        vehicle.current_link_id = self.link_id
        vehicle.link_entry_time_sec = entry_ts
        vehicle.link_eta_sec = entry_ts + self.config.transit_time_sec
        vehicle.status = NetworkVehicleStatus.IN_TRANSIT_ON_LINK
        self.vehicles.append(vehicle)
        self.cumulative_admissions += 1

    def remove_vehicle(self, vehicle: NetworkVehicle) -> None:
        if self.vehicles and self.vehicles[0].vehicle_id == vehicle.vehicle_id:
            self.vehicles.popleft()
        else:
            self.vehicles.remove(vehicle)
        self.cumulative_removals += 1

    def to_telemetry(
        self,
        now_ts: float,
        *,
        next_required_pcu: float = 0.0,
    ) -> LinkTelemetryInput:
        waiting_pcu = 0.0
        etas: List[Tuple[float, float]] = []
        for v in self.vehicles:
            eta_abs = v.link_eta_sec if v.link_eta_sec is not None else now_ts
            eta_rem = max(0.0, eta_abs - now_ts)
            if eta_rem <= 1e-9:
                waiting_pcu += v.pcu_weight
            etas.append((eta_rem, v.pcu_weight))
        return LinkTelemetryInput(
            link_id=self.link_id,
            from_id=self.config.from_id,
            from_approach=self.config.from_approach,
            to_id=self.config.to_id,
            to_approach=self.config.to_approach,
            capacity_pcu=self.config.capacity_pcu,
            occupied_pcu=self.occupied_pcu,
            reserved_pcu=self.reserved_pcu,
            waiting_at_downstream_pcu=waiting_pcu,
            in_transit_arrival_etas_and_pcu=tuple(etas),
            next_required_pcu=next_required_pcu,
            observation_available=True,
        )


@dataclass(frozen=True)
class NetworkIntersectionMetrics:
    """Detailed per-intersection telemetry inside a synchronized network run."""

    intersection_id: str
    external_arrivals: int
    internal_arrivals: int
    total_arrivals: int
    intersection_departures: int
    internal_transfers_out: int
    boundary_exits: int
    remaining_waiting_count: int
    remaining_in_lane_count: int
    remaining_overflow_count: int
    throughput_vpm: float
    time_weighted_avg_queue_length: float
    time_weighted_avg_in_lane_queue_length: float
    time_weighted_avg_overflow_queue_length: float
    peak_density: float
    avg_density: float
    throughput_jains_fairness: Optional[float]
    demand_normalized_jains_fairness: Optional[float]
    starvation_event_count: int
    starvation_trigger_count: int
    starvation_resolution_count: int
    starvation_occlusion_count: int
    unresolved_starvation_episodes: int
    transition_count: int
    controller_override_count: int
    downstream_block_override_count: int
    spillback_block_seconds: float  # measurement unit: movement-seconds held at GREEN stop bar
    stop_bar_spillback_movement_seconds: float
    downstream_blocked_movement_seconds: float
    blocked_demand_vehicle_seconds: float
    green_wave_recommendation_count: int
    ordinary_green_link_admissions: int
    realized_green_wave_admissions: int
    realized_green_wave_immediate_service_count: int


@dataclass(frozen=True)
class NetworkSimulationMetrics:
    """Network-wide metrics strictly distinguishing exits, transfers, and wait horizons."""

    network_name: str
    algorithm: SchedulingAlgorithm
    phase_plan: PhasePlanType
    scenario: NetworkScenario
    seed: int
    duration_sec: float
    tick_dt_sec: float
    adaptive_decision_interval_sec: float
    starvation_enabled: bool
    coordination_enabled: bool
    spillback_aware: bool
    green_wave_enabled: bool
    # Strict conservation counts
    total_external_arrivals: int
    total_internal_arrivals: int
    total_intersection_departures: int
    total_internal_transfers: int
    final_network_exits: int
    remaining_at_intersections: int
    remaining_in_lanes_and_service: int
    remaining_overflow: int
    remaining_in_transit_on_links: int
    remaining_waiting_at_link_ends: int
    remaining_on_links: int
    # Throughput & waiting time
    network_exit_throughput_vpm: float
    total_intersection_throughput_vpm: float
    completed_avg_network_wait_sec: Optional[float]
    completed_p95_network_wait_sec: Optional[float]
    completed_max_network_wait_sec: Optional[float]
    completed_avg_transit_sec: Optional[float]
    completed_avg_travel_time_sec: Optional[float]
    unfinished_avg_network_wait_sec: Optional[float]
    observed_all_avg_network_wait_sec: float
    observed_all_max_network_wait_sec: float
    observed_all_avg_link_end_wait_sec: float
    # Queues, spillback & events
    network_time_weighted_avg_queue_length: float
    peak_link_occupancy_ratio: float
    link_peak_occupancy_ratios: Dict[str, float]
    spillback_block_seconds: float  # measurement unit: movement-seconds held at GREEN stop bar
    stop_bar_spillback_movement_seconds: float
    downstream_blocked_movement_seconds: float
    blocked_demand_vehicle_seconds: float
    total_link_end_wait_vehicle_seconds: float
    link_end_blocked_link_seconds: float
    downstream_block_override_count: int
    controller_override_count: int
    signal_transition_count: int
    starvation_event_count: int
    starvation_trigger_count: int
    starvation_resolution_count: int
    starvation_occlusion_count: int
    unresolved_starvation_episodes: int
    green_wave_recommendation_count: int
    ordinary_green_link_admissions: int
    realized_green_wave_admissions: int
    realized_green_wave_immediate_service_count: int
    intersections: Dict[str, NetworkIntersectionMetrics]
    conservation_verified: bool
    vehicles_exceeding_max_wait: int = 0
    source_type: SourceType = SourceType.SIMULATION
    metric_precision: MetricPrecision = MetricPrecision.MEASURED


@dataclass(frozen=True)
class CoordinationEvent:
    """Structured network coordination event recorded without per-tick duplication."""

    sequence_id: int
    timestamp_sec: float
    intersection_id: str
    event_type: str  # downstream_blockage_triggered | downstream_blockage_cleared | green_wave_recommendation | realized_green_wave_admission
    phase_id: Optional[str] = None
    approach: Optional[str] = None
    link_id: Optional[str] = None
    occupancy_ratio: Optional[float] = None
    green_wave_bonus: Optional[float] = None
    detail: str = ""


@dataclass(frozen=True)
class IncrementalCoordinationBatch:
    """Cursor-aware coordination event batch with truncation/gap metadata."""

    events: List[CoordinationEvent]
    next_cursor: int
    truncated: bool
    dropped_count: int
    earliest_retained_sequence_id: Optional[int]


@dataclass(frozen=True)
class NetworkRunResult:
    """Complete deterministic output bundle returned by `MultiIntersectionSimulator.run()`."""

    metrics: NetworkSimulationMetrics
    final_snapshots: Dict[str, IntersectionSnapshot]
    link_states: Dict[str, LinkTelemetryInput]
    transitions: Dict[str, List[SignalTransitionEvent]]
    starvation_events: Dict[str, List[StarvationEvent]]
    coordination_events: List[CoordinationEvent]
    recommendations: Dict[str, List[RecommendationAuditRecord]]
    arrival_trace: NetworkArrivalTrace
    vehicles: Dict[str, NetworkVehicle]


class MultiIntersectionSimulator:
    """Global-clock synchronized simulator for connected multi-intersection networks.

    Event Ordering at Atomic Sub-Interval `[s0, s1]`:
    1. Reserve outbound link capacity for idle `GREEN` head vehicles (sorted globally across
       intersections by `(hop_entry_time_sec, network_entry_time_sec, vehicle_id)` so iteration
       order has zero effect). Vehicles targeting full links stay safely behind stop bar.
    2. Compute `[s0, next_ts]` where `next_ts` splits at the earliest of: step target `target_ts`,
       next external arrival, next link transit ETA, any controller boundary, any adaptive decision
       checkpoint (`k * adaptive_decision_interval_sec`), or any active `IN_SERVICE` completion.
    3. Advance service progress, queued waits, exact piecewise-constant queue areas, and link
       transit/link-end waiting across `(s0, next_ts]`.
    4. Advance all `SignalController` clocks strictly up to `next_ts`, then apply any external
       blockage updates due right at `target_ts`.
    5. Process completed departures at `next_ts` sorted deterministically by
       `(network_entry_time_sec, vehicle_id)` -> either move to outbound link or count as
       `final_network_exits`, and spill local upstream overflow forward.
    6. Process downstream link admissions and external arrivals due at `next_ts`, sorted
       deterministically by `(ready_ts, network_entry_time_sec, vehicle_id)`. Link vehicles unable
       to enter a full downstream `in_lane` wait safely on the link as `WAITING_AT_LINK_END`.
    7. Verify global & per-intersection vehicle conservation + exact per-vehicle time accounting.
    8. Settle pending `YELLOW->ALL_RED` / `ALL_RED->GREEN` transitions across all intersections
       (releasing reservations if an approach exits `GREEN`).
    9. Synchronize snapshots & `NetworkCoordinator` telemetry across all intersections before any
       checkpoint scheduler queries; evaluate `StarvationMonitor`, apply coordination blockages
       (when `coordination_enabled`), query schedulers on mandatory/adaptive boundaries, submit
       decisions, and settle boundaries due at `next_ts`.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        topology: Optional[NetworkTopology] = None,
        algorithm: Optional[SchedulingAlgorithm] = None,
        phase_plan: Optional[PhasePlanType] = None,
        starvation_enabled: Optional[bool] = None,
        coordination_enabled: Optional[bool] = None,
        spillback_aware: Optional[bool] = None,
        green_wave_enabled: Optional[bool] = None,
        duration_sec: float = 180.0,
        tick_dt_sec: Optional[float] = None,
        adaptive_decision_interval_sec: Optional[float] = None,
        seed: Optional[int] = None,
        scenario: NetworkScenario = NetworkScenario.CONGESTED_DOWNSTREAM,
        arrival_mode: ArrivalMode = ArrivalMode.POISSON,
        through_probability: float = 0.70,
        arrival_trace: Optional[NetworkArrivalTrace] = None,
        lane_capacity_pcu: Optional[float] = None,
        max_in_lane_pcu: Optional[float] = 18.0,
        cadence: Optional[SchedulingCadence] = None,
        commitment_policy: GreenCommitmentPolicy = GreenCommitmentPolicy.AUTO,
        max_transition_history: Optional[int] = None,
        max_starvation_event_history: Optional[int] = None,
        max_coordination_event_history: Optional[int] = None,
    ) -> None:
        self._config = config
        self._topology = topology or load_network_topology()
        self._intersection_ids = tuple(sorted(self._topology.intersection_ids()))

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
            raise SimulationError(f"adaptive_decision_interval_sec must be finite and > 0, got {adaptive_decision_interval_sec!r}")

        self._duration_sec = float(duration_sec)
        self._tick_dt_sec = dt
        self._adaptive_decision_interval_sec = dec_interval
        self._seed = config.system.default_seed if seed is None else int(seed)
        self._scenario = scenario
        self._arrival_mode = arrival_mode
        self._algorithm = algorithm or config.scheduling.default_algorithm
        self._phase_plan = phase_plan or config.signal_control.phase_plan
        self._phases: Tuple[PhaseDefinition, ...] = config.signal_control.build_phases(self._phase_plan)
        self._starvation_enabled = config.starvation.enabled if starvation_enabled is None else bool(starvation_enabled)
        self._coordination_enabled = config.coordination.enabled if coordination_enabled is None else bool(coordination_enabled)
        self._spillback_aware = self._coordination_enabled if spillback_aware is None else bool(spillback_aware)
        self._green_wave_enabled = self._coordination_enabled if green_wave_enabled is None else bool(green_wave_enabled)

        self._sat_flow_pcu_per_sec = config.simulation.saturation_flow_pcu_per_sec
        self._lane_cap_pcu = (
            config.density.default_lane_capacity_pcu if lane_capacity_pcu is None else float(lane_capacity_pcu)
        )
        if not math.isfinite(self._lane_cap_pcu) or self._lane_cap_pcu <= 0.0:
            raise SimulationError(f"lane_capacity_pcu must be finite and > 0, got {self._lane_cap_pcu!r}")
        if max_in_lane_pcu is not None and (not math.isfinite(max_in_lane_pcu) or max_in_lane_pcu <= 0.0):
            raise SimulationError(f"max_in_lane_pcu must be None or > 0, got {max_in_lane_pcu!r}")
        self._max_in_lane_pcu = float(max_in_lane_pcu) if max_in_lane_pcu is not None else None

        self._cadence = cadence or default_cadence_for_algorithm(self._algorithm)
        self._commitment_policy = commitment_policy
        self._max_transition_history = max_transition_history
        self._max_starvation_event_history = max_starvation_event_history
        self._max_coordination_event_history = max_coordination_event_history

        if arrival_trace is not None:
            for arr in arrival_trace.arrivals:
                self._topology.validate_route(arr.route)
            self._arrival_trace = arrival_trace
        else:
            self._arrival_trace = generate_network_arrival_trace(
                config,
                self._topology,
                duration_sec=self._duration_sec,
                scenario=self._scenario,
                mode=self._arrival_mode,
                seed=self._seed,
                through_probability=through_probability,
            )

        self._coordinator = (
            NetworkCoordinator(
                config.coordination,
                spillback_aware=self._spillback_aware,
                green_wave_enabled=self._green_wave_enabled,
            )
            if self._coordination_enabled
            else None
        )

        # Build independent per-intersection controllers, schedulers, density analyzers, starvation monitors
        self._eff_starv_cfg = replace(config.starvation, enabled=self._starvation_enabled)
        self._schedulers: Dict[str, BaseScheduler] = {}
        self._controllers: Dict[str, SignalController] = {}
        self._densities: Dict[str, DensityAnalyzer] = {}
        self._starvations: Dict[str, StarvationMonitor] = {}

        for iid in self._intersection_ids:
            self._schedulers[iid] = create_scheduler(self._algorithm, config)
            self._controllers[iid] = SignalController(
                iid,
                self._phases,
                config.signal_control.timings,
                phase_plan=self._phase_plan,
                start_timestamp_sec=0.0,
                commitment_policy=self._commitment_policy,
                max_transition_history=self._max_transition_history,
            )
            self._densities[iid] = DensityAnalyzer(config.density)
            self._starvations[iid] = StarvationMonitor(
                iid,
                self._eff_starv_cfg,
                phases=self._phases,
                max_event_history=self._max_starvation_event_history,
            )

        self.reset()

    @property
    def current_time_sec(self) -> float:
        return self._current_ts

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    @property
    def intersection_ids(self) -> Tuple[str, ...]:
        return self._intersection_ids

    @property
    def vehicles(self) -> Dict[str, NetworkVehicle]:
        return dict(self._vehicles)

    @property
    def recommendations(self) -> Dict[str, List[RecommendationAuditRecord]]:
        return {iid: list(self._recommendations[iid]) for iid in self._intersection_ids}

    def get_snapshots(self) -> Dict[str, IntersectionSnapshot]:
        return dict(self._last_snapshots)

    def get_link_states(self) -> Dict[str, LinkTelemetryInput]:
        return {
            lid: link.to_telemetry(
                self._current_ts,
                next_required_pcu=(
                    self._lanes[(link.config.from_id, link.config.from_approach)].in_lane[0].pcu_weight
                    if self._lanes[(link.config.from_id, link.config.from_approach)].in_lane
                    else 0.0
                ),
            )
            for lid, link in sorted(self._links.items())
        }

    @property
    def arrival_trace(self) -> NetworkArrivalTrace:
        return self._arrival_trace

    def reset(self) -> Dict[str, IntersectionSnapshot]:
        """Reset network state deterministically for clean identical-trace comparisons."""
        self._current_ts = 0.0
        self._next_checkpoint_ts = self._adaptive_decision_interval_sec
        self._arrival_cursor = 0

        self._vehicles: Dict[str, NetworkVehicle] = {}
        self._exited_vehicles: List[NetworkVehicle] = []
        self._lanes: Dict[Tuple[str, str], NetworkLaneQueue] = {
            (iid, app): NetworkLaneQueue(
                intersection_id=iid,
                approach=app,
                capacity_pcu=self._lane_cap_pcu,
                max_in_lane_pcu=self._max_in_lane_pcu,
                in_lane=deque(),
                overflow=deque(),
            )
            for iid in self._intersection_ids
            for app in ("N", "S", "E", "W")
        }
        self._links: Dict[str, SimulatedRoadLink] = {
            lid: SimulatedRoadLink(link_cfg) for lid, link_cfg in sorted(self._topology.links.items())
        }
        self._external_blocked: Dict[str, Set[str]] = {iid: set() for iid in self._intersection_ids}
        self._last_decisions: Dict[str, Optional[SchedulingDecision]] = {iid: None for iid in self._intersection_ids}
        self._recommendations: Dict[str, List[RecommendationAuditRecord]] = {iid: [] for iid in self._intersection_ids}
        self._last_density_snapshots: Dict[str, Optional[DensitySnapshot]] = {iid: None for iid in self._intersection_ids}
        self._last_snapshots: Dict[str, IntersectionSnapshot] = {}

        self._exact_in_lane_waiting_area: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._exact_overflow_area: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._exact_total_waiting_area: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._exact_link_end_wait_area: float = 0.0

        self._density_samples: Dict[str, List[float]] = {iid: [] for iid in self._intersection_ids}
        self._peak_density: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._peak_link_occupancy_ratios: Dict[str, float] = {lid: 0.0 for lid in self._links}
        self._spillback_block_seconds: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._downstream_blocked_movement_seconds: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._blocked_demand_vehicle_seconds: Dict[str, float] = {iid: 0.0 for iid in self._intersection_ids}
        self._link_end_blocked_link_seconds: float = 0.0
        self._green_wave_rec_count: Dict[str, int] = {iid: 0 for iid in self._intersection_ids}
        self._ordinary_green_link_admissions: Dict[str, int] = {iid: 0 for iid in self._intersection_ids}
        self._realized_gw_admissions: Dict[str, int] = {iid: 0 for iid in self._intersection_ids}
        self._realized_gw_immediate: Dict[str, int] = {iid: 0 for iid in self._intersection_ids}
        self._gw_attributed_phase: Dict[str, Optional[str]] = {iid: None for iid in self._intersection_ids}
        self._coordination_blocked_phases: Dict[str, Set[str]] = {iid: set() for iid in self._intersection_ids}
        self._coordination_event_history: Deque[CoordinationEvent] = deque(maxlen=self._max_coordination_event_history)
        self._coordination_seq: int = 0

        for iid in self._intersection_ids:
            self._schedulers[iid].reset()
            self._controllers[iid].reset(start_timestamp_sec=0.0)
            self._densities[iid].reset()
            self._starvations[iid].reset()

        self._inject_initial_arrivals_and_bootstrap()
        return dict(self._last_snapshots)

    def _inject_initial_arrivals_and_bootstrap(self) -> None:
        self._admit_external_arrivals_at(0.0)
        snaps = self._synchronize_and_evaluate(0.0, run_starvation=True)
        for iid in self._intersection_ids:
            ctrl_st = self._controllers[iid].get_state()
            rec = self._schedulers[iid].select_phase(snaps[iid], self._phases, ctrl_st.current_phase_id, 0.0)
            self._last_decisions[iid] = rec
            self._recommendations[iid].append(
                RecommendationAuditRecord(
                    timestamp_sec=0.0,
                    controller_state_at_decision=ctrl_st.signal_state,
                    current_phase_at_decision=ctrl_st.current_phase_id,
                    decision=rec,
                )
            )
            self._controllers[iid].submit_recommendation(rec, timestamp_sec=0.0)
            ctrl_after = self._controllers[iid].settle_boundaries()
            self._last_snapshots[iid] = replace(
                snaps[iid],
                active_phase_id=ctrl_after.current_phase_id or "",
                signal_state=ctrl_after.signal_state,
                remaining_sec=ctrl_after.remaining_state_sec,
                assigned_green_sec=ctrl_after.committed_green_sec,
                approach_lights=ctrl_after.approach_lights,
                last_decision=rec,
                blocked_phases=ctrl_after.blocked_phases,
            )

    def _admit_external_arrivals_at(self, ts: float) -> None:
        while (
            self._arrival_cursor < len(self._arrival_trace.arrivals)
            and self._arrival_trace.arrivals[self._arrival_cursor].arrival_time_sec <= ts + 1e-9
        ):
            sched = self._arrival_trace.arrivals[self._arrival_cursor]
            self._arrival_cursor += 1
            entry_iid, entry_app = sched.entry_intersection_id, sched.entry_approach
            veh = NetworkVehicle(
                vehicle_id=sched.vehicle_id,
                vehicle_type=sched.vehicle_type,
                pcu_weight=sched.pcu_weight,
                route=sched.route,
                network_entry_time_sec=sched.arrival_time_sec,
                hop_entry_time_sec=sched.arrival_time_sec,
                current_intersection_id=entry_iid,
                current_approach=entry_app,
                queue_entry_time_sec=sched.arrival_time_sec,
            )
            self._vehicles[veh.vehicle_id] = veh
            q = self._lanes[(entry_iid, entry_app)]
            q.cumulative_external_arrivals += 1
            if q.can_admit_in_lane(veh.pcu_weight):
                veh.status = NetworkVehicleStatus.QUEUED
                q.in_lane.append(veh)
            else:
                veh.status = NetworkVehicleStatus.OVERFLOW_UPSTREAM
                q.overflow.append(veh)

    def _outbound_link_for(self, iid: str, app: str, veh: Optional[NetworkVehicle] = None) -> Optional[SimulatedRoadLink]:
        if veh is not None and veh.next_hop is None:
            return None  # Boundary exit
        cfg = self._topology.outbound_link(iid, app)
        if cfg is None:
            return None
        if veh is not None and veh.next_hop is not None:
            next_iid, next_app = veh.next_hop
            if cfg.to_id != next_iid or cfg.to_approach != next_app:
                raise ConservationError(
                    f"Vehicle {veh.vehicle_id} next hop {veh.next_hop} mismatches link {cfg.link_id}"
                )
        return self._links[cfg.link_id]

    def _reserve_green_service_heads(self) -> Set[Tuple[str, str]]:
        """Reserve outbound link capacity for idle GREEN head vehicles deterministically.

        Returns `(iid, approach)` pairs whose head vehicle is physically blocked by a full
        outbound link (so it stays behind stop bar rather than entering `IN_SERVICE`).
        """
        spillback_blocked_lanes: Set[Tuple[str, str]] = set()
        candidates: List[Tuple[float, float, str, str, str, NetworkVehicle]] = []

        for iid in self._intersection_ids:
            lights = self._controllers[iid].get_state().approach_lights
            for app in ("N", "S", "E", "W"):
                q = self._lanes[(iid, app)]
                if lights.get(app) != SignalLight.GREEN or not q.in_lane:
                    continue
                head = q.in_lane[0]
                if head.status == NetworkVehicleStatus.IN_SERVICE:
                    continue
                candidates.append(
                    (head.hop_entry_time_sec, head.network_entry_time_sec, head.vehicle_id, iid, app, head)
                )

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, iid, app, head in candidates:
            out_link = self._outbound_link_for(iid, app, head)
            if out_link is not None:
                if not out_link.reserve(head.vehicle_id, head.pcu_weight):
                    spillback_blocked_lanes.add((iid, app))
                    continue
            head.status = NetworkVehicleStatus.IN_SERVICE
            if head.service_start_time_sec is None:
                head.service_start_time_sec = self._current_ts
        return spillback_blocked_lanes

    def _release_non_green_reservations(self) -> None:
        """If an approach left GREEN, return partial IN_SERVICE head to QUEUED and release reservation."""
        for iid in self._intersection_ids:
            lights = self._controllers[iid].get_state().approach_lights
            for app in ("N", "S", "E", "W"):
                q = self._lanes[(iid, app)]
                if lights.get(app) != SignalLight.GREEN and q.in_lane:
                    head = q.in_lane[0]
                    if head.status == NetworkVehicleStatus.IN_SERVICE:
                        head.status = NetworkVehicleStatus.QUEUED
                        out_link = self._outbound_link_for(iid, app, head)
                        if out_link is not None:
                            out_link.release_reservation(head.vehicle_id)

    def _next_completion_timestamps(self) -> List[float]:
        out: List[float] = []
        for iid in self._intersection_ids:
            lights = self._controllers[iid].get_state().approach_lights
            for app in ("N", "S", "E", "W"):
                q = self._lanes[(iid, app)]
                if lights.get(app) == SignalLight.GREEN and q.in_lane:
                    head = q.in_lane[0]
                    if head.status == NetworkVehicleStatus.IN_SERVICE:
                        rem_pcu = max(0.0, head.pcu_weight - head.service_progress_pcu)
                        dt_rem = rem_pcu / self._sat_flow_pcu_per_sec
                        out.append(self._current_ts + dt_rem)
        return out

    def _emit_coordination_event(
        self,
        *,
        timestamp_sec: float,
        intersection_id: str,
        event_type: str,
        phase_id: Optional[str] = None,
        approach: Optional[str] = None,
        link_id: Optional[str] = None,
        occupancy_ratio: Optional[float] = None,
        green_wave_bonus: Optional[float] = None,
        detail: str = "",
    ) -> None:
        self._coordination_seq += 1
        self._coordination_event_history.append(
            CoordinationEvent(
                sequence_id=self._coordination_seq,
                timestamp_sec=timestamp_sec,
                intersection_id=intersection_id,
                event_type=event_type,
                phase_id=phase_id,
                approach=approach,
                link_id=link_id,
                occupancy_ratio=occupancy_ratio,
                green_wave_bonus=green_wave_bonus,
                detail=detail,
            )
        )

    def get_coordination_batch_since(self, last_sequence_id: int = 0) -> IncrementalCoordinationBatch:
        retained = list(self._coordination_event_history)
        earliest = retained[0].sequence_id if retained else None
        truncated = False
        dropped = 0
        if self._coordination_seq > last_sequence_id:
            if earliest is None:
                truncated = True
                dropped = self._coordination_seq - last_sequence_id
            elif last_sequence_id + 1 < earliest:
                truncated = True
                dropped = earliest - (last_sequence_id + 1)
        events = [ev for ev in retained if ev.sequence_id > last_sequence_id]
        return IncrementalCoordinationBatch(
            events=events,
            next_cursor=self._coordination_seq,
            truncated=truncated,
            dropped_count=dropped,
            earliest_retained_sequence_id=earliest,
        )

    def get_transition_batch_since(self, intersection_id: str, last_sequence_id: int = 0) -> IncrementalTransitionBatch:
        return self._controllers[intersection_id].get_transition_batch_since(last_sequence_id)

    def get_starvation_batch_since(self, intersection_id: str, last_sequence_id: int = 0) -> IncrementalEventBatch:
        return self._starvations[intersection_id].get_event_batch_since(last_sequence_id)

    def _advance_physics_subinterval(
        self,
        s0: float,
        s1: float,
        spillback_blocked_lanes: Set[Tuple[str, str]],
    ) -> None:
        sub_dt = s1 - s0
        if sub_dt <= 1e-12:
            return

        # Advance intersection queues & exact piecewise waiting areas
        for iid in self._intersection_ids:
            ctrl_st = self._controllers[iid].get_state()
            lights = ctrl_st.approach_lights
            blocked_phase_apps: Set[str] = set()
            for p in self._phases:
                if p.phase_id in ctrl_st.blocked_phases:
                    blocked_phase_apps.update(p.approaches)
            for app in ("N", "S", "E", "W"):
                q = self._lanes[(iid, app)]
                stop_bar_blocked = (iid, app) in spillback_blocked_lanes
                phase_ds_blocked = app in blocked_phase_apps
                if stop_bar_blocked:
                    self._spillback_block_seconds[iid] += sub_dt
                if stop_bar_blocked or phase_ds_blocked:
                    self._downstream_blocked_movement_seconds[iid] += sub_dt
                    if q.waiting_count > 0:
                        self._blocked_demand_vehicle_seconds[iid] += q.waiting_count * sub_dt
                if not q.in_lane and not q.overflow:
                    continue
                is_green = lights.get(app) == SignalLight.GREEN

                if is_green and q.in_lane and q.in_lane[0].status == NetworkVehicleStatus.IN_SERVICE:
                    head = q.in_lane[0]
                    head.service_progress_pcu += self._sat_flow_pcu_per_sec * sub_dt
                    head.accumulated_service_sec += sub_dt

                    in_lane_waiting_cnt = max(0, len(q.in_lane) - 1)
                    overflow_cnt = len(q.overflow)
                    self._exact_in_lane_waiting_area[iid] += in_lane_waiting_cnt * sub_dt
                    self._exact_overflow_area[iid] += overflow_cnt * sub_dt
                    self._exact_total_waiting_area[iid] += (in_lane_waiting_cnt + overflow_cnt) * sub_dt

                    for v in list(q.in_lane)[1:]:
                        v.local_queued_wait_sec += sub_dt
                        v.total_network_wait_sec += sub_dt
                    for v in q.overflow:
                        v.local_queued_wait_sec += sub_dt
                        v.total_network_wait_sec += sub_dt
                        v.accumulated_overflow_wait_sec += sub_dt
                else:
                    # Non-GREEN OR physically spillback-blocked stop bar -> ALL vehicles wait
                    in_lane_waiting_cnt = len(q.in_lane)
                    overflow_cnt = len(q.overflow)
                    self._exact_in_lane_waiting_area[iid] += in_lane_waiting_cnt * sub_dt
                    self._exact_overflow_area[iid] += overflow_cnt * sub_dt
                    self._exact_total_waiting_area[iid] += (in_lane_waiting_cnt + overflow_cnt) * sub_dt

                    for v in q.in_lane:
                        v.local_queued_wait_sec += sub_dt
                        v.total_network_wait_sec += sub_dt
                    for v in q.overflow:
                        v.local_queued_wait_sec += sub_dt
                        v.total_network_wait_sec += sub_dt
                        v.accumulated_overflow_wait_sec += sub_dt

        # Advance connecting link vehicles (transit vs downstream waiting at link end)
        for link in self._links.values():
            link_has_end_wait = False
            for v in link.vehicles:
                eta = v.link_eta_sec if v.link_eta_sec is not None else s0
                if eta >= s1 - 1e-12:
                    v.total_transit_sec += sub_dt
                elif eta <= s0 + 1e-12:
                    v.status = NetworkVehicleStatus.WAITING_AT_LINK_END
                    v.link_end_wait_sec += sub_dt
                    v.total_network_wait_sec += sub_dt
                    self._exact_link_end_wait_area += sub_dt
                    link_has_end_wait = True
                else:
                    t_tr = eta - s0
                    t_wt = s1 - eta
                    v.total_transit_sec += t_tr
                    v.status = NetworkVehicleStatus.WAITING_AT_LINK_END
                    v.link_end_wait_sec += t_wt
                    v.total_network_wait_sec += t_wt
                    self._exact_link_end_wait_area += t_wt
                    link_has_end_wait = True
            if link_has_end_wait:
                self._link_end_blocked_link_seconds += sub_dt

    def _spill_overflow_into_lane(self, q: NetworkLaneQueue) -> None:
        while q.overflow and q.can_admit_in_lane(q.overflow[0].pcu_weight):
            ov = q.overflow.popleft()
            ov.status = NetworkVehicleStatus.QUEUED
            q.in_lane.append(ov)

    def _process_departures_and_admissions(self, ts: float) -> bool:
        """Execute completed discharges, link transfers, link-end admissions, and new external arrivals.

        Returns True if any link occupancy / availability changed cleanly at `ts`.
        """
        link_changed = False

        # 1. Completed GREEN discharges sorted deterministically (entry_ts, vehicle_id)
        completed: List[Tuple[float, str, str, str, NetworkVehicle]] = []
        for iid in self._intersection_ids:
            for app in ("N", "S", "E", "W"):
                q = self._lanes[(iid, app)]
                if not q.in_lane:
                    continue
                head = q.in_lane[0]
                if head.status == NetworkVehicleStatus.IN_SERVICE and head.service_progress_pcu >= head.pcu_weight - 1e-8:
                    completed.append((head.network_entry_time_sec, head.vehicle_id, iid, app, head))

        completed.sort(key=lambda item: (item[0], item[1]))
        for _, _, iid, app, head in completed:
            q = self._lanes[(iid, app)]
            q.in_lane.popleft()
            q.cumulative_departures += 1
            head.service_progress_pcu = head.pcu_weight
            head.hops_completed += 1
            out_link = self._outbound_link_for(iid, app, head)
            if out_link is not None:
                q.cumulative_internal_transfers_out += 1
                out_link.admit_from_upstream(head, ts)
                link_changed = True
            else:
                q.cumulative_boundary_exits += 1
                head.current_intersection_id = None
                head.current_approach = None
                head.current_link_id = None
                head.final_exit_time_sec = ts
                head.status = NetworkVehicleStatus.NETWORK_EXITED
                self._exited_vehicles.append(head)
            self._spill_overflow_into_lane(q)

        # 2. Gather ready downstream link vehicles (eta <= ts) AND new external arrivals (arrival <= ts)
        #    grouped by target `(to_id, to_app)` and sorted strictly by `(ready_ts, entry_ts, vehicle_id)`.
        admission_candidates: List[Tuple[float, float, str, str, str, Optional[SimulatedRoadLink], NetworkVehicle, Optional[NetworkScheduledArrival]]] = []

        for lid, link in self._links.items():
            for v in link.vehicles:
                eta = v.link_eta_sec if v.link_eta_sec is not None else ts
                if eta <= ts + 1e-9:
                    admission_candidates.append(
                        (eta, v.network_entry_time_sec, v.vehicle_id, link.config.to_id, link.config.to_approach, link, v, None)
                    )

        while (
            self._arrival_cursor < len(self._arrival_trace.arrivals)
            and self._arrival_trace.arrivals[self._arrival_cursor].arrival_time_sec <= ts + 1e-9
        ):
            sched = self._arrival_trace.arrivals[self._arrival_cursor]
            self._arrival_cursor += 1
            entry_iid, entry_app = sched.entry_intersection_id, sched.entry_approach
            veh = NetworkVehicle(
                vehicle_id=sched.vehicle_id,
                vehicle_type=sched.vehicle_type,
                pcu_weight=sched.pcu_weight,
                route=sched.route,
                network_entry_time_sec=sched.arrival_time_sec,
                hop_entry_time_sec=sched.arrival_time_sec,
                current_intersection_id=entry_iid,
                current_approach=entry_app,
                queue_entry_time_sec=sched.arrival_time_sec,
            )
            self._vehicles[veh.vehicle_id] = veh
            admission_candidates.append(
                (sched.arrival_time_sec, sched.arrival_time_sec, sched.vehicle_id, entry_iid, entry_app, None, veh, sched)
            )

        admission_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, dst_iid, dst_app, src_link, veh, ext_sched in admission_candidates:
            q = self._lanes[(dst_iid, dst_app)]
            if src_link is not None:
                # Downstream link vehicle: must ONLY leave link if dst in_lane has room (else remain WAITING_AT_LINK_END)
                if q.can_admit_in_lane(veh.pcu_weight) and (
                    not src_link.vehicles or src_link.vehicles[0].vehicle_id == veh.vehicle_id
                ):
                    dst_ctrl_st = self._controllers[dst_iid].get_state()
                    dst_light = dst_ctrl_st.approach_lights.get(dst_app)
                    was_empty_lane = len(q.in_lane) == 0
                    src_link.remove_vehicle(veh)
                    veh.current_hop_idx += 1
                    veh.current_intersection_id = dst_iid
                    veh.current_approach = dst_app
                    veh.current_link_id = None
                    veh.hop_entry_time_sec = ts
                    veh.queue_entry_time_sec = ts
                    veh.service_start_time_sec = None
                    veh.local_queued_wait_sec = 0.0
                    veh.service_progress_pcu = 0.0
                    veh.status = NetworkVehicleStatus.QUEUED
                    q.cumulative_internal_arrivals += 1
                    q.in_lane.append(veh)
                    if dst_light == SignalLight.GREEN:
                        self._ordinary_green_link_admissions[dst_iid] += 1
                        if (
                            dst_ctrl_st.current_phase_id is not None
                            and dst_ctrl_st.current_phase_id == self._gw_attributed_phase.get(dst_iid)
                        ):
                            self._realized_gw_admissions[dst_iid] += 1
                            if was_empty_lane:
                                self._realized_gw_immediate[dst_iid] += 1
                            self._emit_coordination_event(
                                timestamp_sec=ts,
                                intersection_id=dst_iid,
                                event_type="realized_green_wave_admission",
                                phase_id=dst_ctrl_st.current_phase_id,
                                approach=dst_app,
                                link_id=src_link.link_id,
                                detail=(
                                    f"vehicle_{veh.vehicle_id}_admitted_on_gw_green"
                                    f"({'immediate' if was_empty_lane else 'queued_green'})"
                                ),
                            )
                    link_changed = True
                else:
                    veh.status = NetworkVehicleStatus.WAITING_AT_LINK_END
            else:
                q.cumulative_external_arrivals += 1
                if q.can_admit_in_lane(veh.pcu_weight):
                    veh.status = NetworkVehicleStatus.QUEUED
                    q.in_lane.append(veh)
                else:
                    veh.status = NetworkVehicleStatus.OVERFLOW_UPSTREAM
                    q.overflow.append(veh)

        for lid, link in self._links.items():
            self._peak_link_occupancy_ratios[lid] = max(
                self._peak_link_occupancy_ratios[lid], link.occupancy_ratio
            )
        return link_changed

    def verify_conservation(self) -> None:
        """Enforce exclusive single-location membership, per-link & lane conservation, reservations, and exact time accounting."""
        seen_locations: Dict[str, str] = {}

        def _claim(vid: str, loc: str) -> None:
            if vid in seen_locations:
                raise ConservationError(
                    f"Duplicate physical vehicle membership for {vid}: "
                    f"{seen_locations[vid]} and {loc} at t={self._current_ts:.4f}s"
                )
            seen_locations[vid] = loc

        # 1. Intersection lanes & overflows
        for (iid, app), q in self._lanes.items():
            for idx, v in enumerate(q.in_lane):
                _claim(v.vehicle_id, f"in_lane:{iid}:{app}")
                if v.status not in {NetworkVehicleStatus.QUEUED, NetworkVehicleStatus.IN_SERVICE}:
                    raise ConservationError(f"Vehicle {v.vehicle_id} in {iid}:{app} has invalid status {v.status}")
                if v.status == NetworkVehicleStatus.IN_SERVICE and idx != 0:
                    raise ConservationError(f"Non-head vehicle {v.vehicle_id} marked IN_SERVICE in {iid}:{app}")
            for v in q.overflow:
                _claim(v.vehicle_id, f"overflow:{iid}:{app}")
                if v.status != NetworkVehicleStatus.OVERFLOW_UPSTREAM:
                    raise ConservationError(f"Overflow vehicle {v.vehicle_id} has invalid status {v.status}")
            if q.cumulative_arrivals != q.cumulative_departures + q.waiting_count:
                raise ConservationError(
                    f"Lane ({iid}:{app}) conservation violated: arr={q.cumulative_arrivals} "
                    f"!= dep={q.cumulative_departures} + waiting={q.waiting_count}"
                )

        # 2. Per-link conservation, FIFO ETA ordering, capacity & reservation ownership
        reserved_vids_global: Dict[str, str] = {}
        for lid, link in self._links.items():
            if link.cumulative_admissions != link.cumulative_removals + len(link.vehicles):
                raise ConservationError(
                    f"Link '{lid}' conservation violated: adm={link.cumulative_admissions} "
                    f"!= rem={link.cumulative_removals} + on_link={len(link.vehicles)}"
                )
            prev_eta = -1.0
            for v in link.vehicles:
                _claim(v.vehicle_id, f"link:{lid}")
                if v.status not in {NetworkVehicleStatus.IN_TRANSIT_ON_LINK, NetworkVehicleStatus.WAITING_AT_LINK_END}:
                    raise ConservationError(f"Link vehicle {v.vehicle_id} on {lid} has invalid status {v.status}")
                eta = v.link_eta_sec if v.link_eta_sec is not None else 0.0
                if eta + 1e-9 < prev_eta:
                    raise ConservationError(f"FIFO ETA inversion on link '{lid}': {eta:.4f} < {prev_eta:.4f}")
                prev_eta = eta
            for r_vid, r_pcu in link.reservations.items():
                if r_vid in reserved_vids_global:
                    raise ConservationError(
                        f"Duplicate reservation for {r_vid} on links {reserved_vids_global[r_vid]} and {lid}"
                    )
                reserved_vids_global[r_vid] = lid
                src_q = self._lanes[(link.config.from_id, link.config.from_approach)]
                if (
                    not src_q.in_lane
                    or src_q.in_lane[0].vehicle_id != r_vid
                    or src_q.in_lane[0].status != NetworkVehicleStatus.IN_SERVICE
                    or abs(src_q.in_lane[0].pcu_weight - r_pcu) > 1e-6
                ):
                    raise ConservationError(
                        f"Orphan or mismatched reservation for {r_vid} ({r_pcu} PCU) on link '{lid}'"
                    )
            if link.occupied_pcu + link.reserved_pcu > link.capacity_pcu + 1e-9:
                raise ConservationError(
                    f"Link '{lid}' capacity exceeded: occ={link.occupied_pcu:.4f} + "
                    f"res={link.reserved_pcu:.4f} > cap={link.capacity_pcu:.4f}"
                )

        # 3. Exited vehicles
        for v in self._exited_vehicles:
            _claim(v.vehicle_id, "exited")
            if v.status != NetworkVehicleStatus.NETWORK_EXITED:
                raise ConservationError(f"Exited vehicle {v.vehicle_id} has invalid status {v.status}")

        # 4. Exact bijection with all created vehicles & exact per-vehicle time accounting
        if set(seen_locations.keys()) != set(self._vehicles.keys()):
            missing = set(self._vehicles.keys()) - set(seen_locations.keys())
            extra = set(seen_locations.keys()) - set(self._vehicles.keys())
            raise ConservationError(
                f"Vehicle set mismatch at t={self._current_ts:.4f}s: missing={missing}, extra={extra}"
            )

        for v in self._vehicles.values():
            elapsed = v.total_system_time_sec(self._current_ts)
            accounted = v.total_network_wait_sec + v.total_transit_sec + v.accumulated_service_sec
            if abs(elapsed - accounted) > 1e-4:
                raise ConservationError(
                    f"Time accounting mismatch for {v.vehicle_id} at t={self._current_ts:.4f}s: "
                    f"elapsed={elapsed:.6f} != wait({v.total_network_wait_sec:.6f}) + "
                    f"transit({v.total_transit_sec:.6f}) + service({v.accumulated_service_sec:.6f})"
                )

    def _build_lane_observations(self, iid: str, ts: float) -> List[LaneObservation]:
        obs: List[LaneObservation] = []
        for app in ("N", "S", "E", "W"):
            q = self._lanes[(iid, app)]
            waiting_all = q.active_vehicles()
            in_counts = q.counts_by_type()
            if waiting_all:
                oldest_arr = min(v.hop_entry_time_sec for v in waiting_all)
                waits = [v.local_queued_wait_sec for v in waiting_all]
                avg_w = sum(waits) / len(waits)
                max_w = max(waits)
                sys_times = [v.current_local_system_time_sec(ts) for v in waiting_all]
                avg_sys = sum(sys_times) / len(sys_times)
                max_sys = max(sys_times)
            else:
                oldest_arr = None
                avg_w = 0.0
                max_w = 0.0
                avg_sys = 0.0
                max_sys = 0.0
            ovf_w = [v.accumulated_overflow_wait_sec for v in q.overflow]
            obs.append(
                LaneObservation(
                    lane_id=app,
                    approach=app,
                    timestamp_sec=ts,
                    source_type=SourceType.SIMULATION,
                    metric_precision=MetricPrecision.MEASURED,
                    current_occupancy_count=q.in_lane_count,
                    queued_count=q.in_lane_count,
                    cumulative_count=q.cumulative_arrivals,
                    discharged_count=q.cumulative_departures,
                    vehicle_counts_by_type=in_counts,
                    queued_counts_by_type=in_counts,
                    oldest_queued_arrival_sec=oldest_arr,
                    measured_avg_queued_wait_sec=avg_w,
                    measured_max_queued_wait_sec=max_w,
                    measured_avg_travel_time_sec=avg_sys,
                    measured_max_travel_time_sec=max_sys,
                    estimated_wait_sec=avg_w,
                    overflow_count=q.overflow_count,
                    overflow_pcu=q.overflow_pcu,
                    overflow_avg_wait_sec=(sum(ovf_w) / len(ovf_w)) if ovf_w else 0.0,
                    overflow_max_wait_sec=max(ovf_w) if ovf_w else 0.0,
                    capacity_pcu=q.capacity_pcu,
                    lane_role=LaneRole.INCOMING,
                    scheduling_eligible=True,
                    observation_available=True,
                )
            )
        return obs

    def _synchronize_and_evaluate(
        self,
        ts: float,
        *,
        run_starvation: bool,
    ) -> Dict[str, IntersectionSnapshot]:
        """Synchronize snapshots, link telemetry, coordinator enrichments, and starvation simultaneously."""
        raw_snaps: Dict[str, IntersectionSnapshot] = {}
        for iid in self._intersection_ids:
            obs = self._build_lane_observations(iid, ts)
            dens = self._densities[iid].analyze_observations(obs, elapsed_sec=ts if ts > 0.0 else None)
            self._last_density_snapshots[iid] = dens
            self._peak_density[iid] = max(self._peak_density[iid], dens.avg_density_score)
            ctrl_st = self._controllers[iid].get_state()
            waits_all = [
                v.local_queued_wait_sec
                for app in ("N", "S", "E", "W")
                for v in self._lanes[(iid, app)].active_vehicles()
            ]
            total_dep = sum(self._lanes[(iid, app)].cumulative_departures for app in ("N", "S", "E", "W"))
            raw_snaps[iid] = IntersectionSnapshot(
                intersection_id=iid,
                timestamp_sec=ts,
                source_type=SourceType.SIMULATION,
                metric_precision=MetricPrecision.MEASURED,
                algorithm=self._algorithm,
                phase_plan=self._phase_plan,
                active_phase_id=ctrl_st.current_phase_id or "",
                signal_state=ctrl_st.signal_state,
                remaining_sec=ctrl_st.remaining_state_sec,
                assigned_green_sec=ctrl_st.committed_green_sec,
                lane_states=dens.lane_states,
                approach_lights=ctrl_st.approach_lights,
                total_discharged=total_dep,
                throughput_vpm=(total_dep / ts) * 60.0 if ts > 0.0 and total_dep > 0 else 0.0,
                avg_queued_wait_sec=(sum(waits_all) / len(waits_all)) if waits_all else 0.0,
                max_queued_wait_sec=max(waits_all) if waits_all else 0.0,
                most_congested_lane=dens.most_congested_eligible_lane,
                last_decision=self._last_decisions[iid],
                blocked_phases=ctrl_st.blocked_phases,
            )

        # Evaluate coordination BEFORE applying starvation / scheduling (synchronized network state)
        link_telemetry: Dict[str, LinkTelemetryInput] = {}
        for lid, link in self._links.items():
            q_src = self._lanes[(link.config.from_id, link.config.from_approach)]
            req_pcu = q_src.in_lane[0].pcu_weight if q_src.in_lane else 0.0
            link_telemetry[lid] = link.to_telemetry(ts, next_required_pcu=req_pcu)
            self._peak_link_occupancy_ratios[lid] = max(
                self._peak_link_occupancy_ratios[lid], link_telemetry[lid].occupancy_ratio
            )

        out_snaps: Dict[str, IntersectionSnapshot] = {}
        for iid in self._intersection_ids:
            ext_blocked = self._external_blocked[iid]
            if self._coordinator is not None:
                out_map: Dict[str, LinkTelemetryInput] = {}
                in_map: Dict[str, LinkTelemetryInput] = {}
                for app in ("N", "S", "E", "W"):
                    out_cfg = self._topology.outbound_link(iid, app)
                    if out_cfg is not None:
                        out_map[app] = link_telemetry[out_cfg.link_id]
                    in_cfg = self._topology.inbound_link(iid, app)
                    if in_cfg is not None:
                        in_map[app] = link_telemetry[in_cfg.link_id]
                coord_res = self._coordinator.coordinate_intersection(
                    raw_snaps[iid],
                    self._phases,
                    outbound_links=out_map,
                    inbound_links=in_map,
                    neighbor_snapshots=raw_snaps,
                    external_blocked_phases=ext_blocked,
                )
                eff_snap = coord_res.enriched_snapshot
                # Track meaningful coordination phase blockage transitions without per-tick duplication
                new_blocked = set(coord_res.blocked_phases)
                old_blocked = self._coordination_blocked_phases[iid]
                if new_blocked != old_blocked:
                    for added_ph in sorted(new_blocked - old_blocked):
                        self._emit_coordination_event(
                            timestamp_sec=ts,
                            intersection_id=iid,
                            event_type="downstream_blockage_triggered",
                            phase_id=added_ph,
                            detail=f"phase_{added_ph}_blocked_by_downstream_capacity",
                        )
                    for cleared_ph in sorted(old_blocked - new_blocked):
                        self._emit_coordination_event(
                            timestamp_sec=ts,
                            intersection_id=iid,
                            event_type="downstream_blockage_cleared",
                            phase_id=cleared_ph,
                            detail=f"phase_{cleared_ph}_downstream_blockage_cleared",
                        )
                    self._coordination_blocked_phases[iid] = new_blocked
                # Update controller's effective blocked phases cleanly at synchronization points
                self._controllers[iid].set_blocked_phases(new_blocked)
            else:
                eff_snap = replace(raw_snaps[iid], blocked_phases=tuple(sorted(ext_blocked)))

            if run_starvation:
                starv_res = self._starvations[iid].evaluate_snapshot(
                    eff_snap,
                    phases=self._phases,
                    blocked_phases=set(eff_snap.blocked_phases),
                )
                out_snaps[iid] = starv_res.enriched_snapshot
            else:
                out_snaps[iid] = eff_snap
            self._last_snapshots[iid] = out_snaps[iid]
        return out_snaps

    def _at_mandatory_decision_boundary(self, iid: str) -> bool:
        st = self._controllers[iid].get_state()
        if st.signal_state == SignalLight.ALL_RED:
            return st.pending_phase_id is None and st.remaining_state_sec <= 1e-9
        if st.signal_state == SignalLight.GREEN:
            return st.pending_phase_id is None and st.remaining_state_sec <= 1e-9
        return False

    def step(
        self,
        dt_sec: Optional[float] = None,
        *,
        blocked_phases_by_intersection: Optional[Dict[str, Sequence[str]]] = None,
    ) -> Dict[str, IntersectionSnapshot]:
        """Advance ALL intersections synchronously by `dt_sec` across exact event boundaries."""
        dt = self._tick_dt_sec if dt_sec is None else float(dt_sec)
        if isinstance(dt_sec, bool) or not math.isfinite(dt) or dt <= 0.0:
            raise SimulationError(f"step dt_sec must be finite and > 0, got {dt_sec!r}")

        target_ts = self._current_ts + dt
        if blocked_phases_by_intersection:
            for iid in blocked_phases_by_intersection:
                if iid not in self._controllers:
                    raise SimulationError(f"Unknown intersection '{iid}' in blocked_phases_by_intersection")

        while self._current_ts < target_ts - 1e-9:
            spillback_blocked_lanes = self._reserve_green_service_heads()

            candidates: List[float] = [target_ts]
            if self._arrival_cursor < len(self._arrival_trace.arrivals):
                next_arr = self._arrival_trace.arrivals[self._arrival_cursor].arrival_time_sec
                if next_arr > self._current_ts + 1e-9:
                    candidates.append(min(target_ts, next_arr))

            for link in self._links.values():
                for v in link.vehicles:
                    if v.link_eta_sec is not None and v.link_eta_sec > self._current_ts + 1e-9:
                        candidates.append(min(target_ts, v.link_eta_sec))

            for iid in self._intersection_ids:
                bound_t = self._controllers[iid]._next_scheduled_boundary_ts()
                if bound_t is not None and bound_t > self._current_ts + 1e-9:
                    candidates.append(min(target_ts, bound_t))

            if self._next_checkpoint_ts > self._current_ts + 1e-9:
                candidates.append(min(target_ts, self._next_checkpoint_ts))

            for comp_t in self._next_completion_timestamps():
                if comp_t > self._current_ts + 1e-9:
                    candidates.append(min(target_ts, comp_t))

            next_ts = min(candidates)
            if next_ts <= self._current_ts + 1e-9:
                next_ts = target_ts

            self._advance_physics_subinterval(self._current_ts, next_ts, spillback_blocked_lanes)
            for iid in self._intersection_ids:
                self._controllers[iid]._advance_clock_strictly_before_target(next_ts)
            self._current_ts = next_ts

            is_tick_boundary = abs(next_ts - target_ts) <= 1e-9
            if blocked_phases_by_intersection is not None and is_tick_boundary:
                for iid in self._intersection_ids:
                    if iid in blocked_phases_by_intersection:
                        self._external_blocked[iid] = set(blocked_phases_by_intersection[iid])
                        self._controllers[iid].set_blocked_phases(set(self._external_blocked[iid]))

            link_changed = self._process_departures_and_admissions(next_ts)
            self.verify_conservation()

            for iid in self._intersection_ids:
                st_mid = self._controllers[iid].get_state()
                if (
                    (st_mid.signal_state in {SignalLight.YELLOW, SignalLight.ALL_RED} and st_mid.pending_phase_id is not None)
                    or st_mid.signal_state == SignalLight.YELLOW
                ):
                    self._controllers[iid].settle_boundaries()
            self._release_non_green_reservations()

            is_checkpoint = abs(next_ts - self._next_checkpoint_ts) <= 1e-9
            if is_checkpoint:
                while self._next_checkpoint_ts <= next_ts + 1e-9:
                    self._next_checkpoint_ts += self._adaptive_decision_interval_sec

            due_iids: List[str] = []
            for iid in self._intersection_ids:
                mandatory = self._at_mandatory_decision_boundary(iid)
                adaptive_due = (
                    self._cadence == SchedulingCadence.ADAPTIVE_INTERVAL
                    and is_checkpoint
                    and self._controllers[iid].needs_scheduling_decision(self._cadence)
                )
                if mandatory or adaptive_due:
                    due_iids.append(iid)

            if due_iids or is_checkpoint or (link_changed and self._coordinator is not None):
                snaps = self._synchronize_and_evaluate(next_ts, run_starvation=(bool(due_iids) or is_checkpoint))
                # Re-check due_iids in case coordination blockage just cleared or triggered
                for iid in due_iids:
                    ctrl_st = self._controllers[iid].get_state()
                    rec = self._schedulers[iid].select_phase(
                        snaps[iid],
                        self._phases,
                        ctrl_st.current_phase_id,
                        next_ts,
                    )
                    self._last_decisions[iid] = rec
                    if (
                        self._coordination_enabled
                        and self._green_wave_enabled
                        and rec.algorithm == SchedulingAlgorithm.HYBRID
                    ):
                        sel_apps = next(
                            (p.approaches for p in self._phases if p.phase_id == rec.selected_phase_id),
                            (),
                        )
                        max_gw = max(
                            (
                                snaps[iid].lane_states[a].green_wave_bonus
                                for a in sel_apps
                                if a in snaps[iid].lane_states
                            ),
                            default=0.0,
                        )
                        if max_gw > 1e-9:
                            self._green_wave_rec_count[iid] += 1
                            self._gw_attributed_phase[iid] = rec.selected_phase_id
                            self._emit_coordination_event(
                                timestamp_sec=next_ts,
                                intersection_id=iid,
                                event_type="green_wave_recommendation",
                                phase_id=rec.selected_phase_id,
                                green_wave_bonus=max_gw,
                                detail=f"hybrid_selected_{rec.selected_phase_id}_gw={max_gw:.4f}",
                            )
                        elif self._gw_attributed_phase[iid] == ctrl_st.current_phase_id and rec.selected_phase_id != ctrl_st.current_phase_id:
                            self._gw_attributed_phase[iid] = None
                    else:
                        self._gw_attributed_phase[iid] = None
                    self._recommendations[iid].append(
                        RecommendationAuditRecord(
                            timestamp_sec=next_ts,
                            controller_state_at_decision=ctrl_st.signal_state,
                            current_phase_at_decision=ctrl_st.current_phase_id,
                            decision=rec,
                        )
                    )
                    self._controllers[iid].submit_recommendation(rec, timestamp_sec=next_ts)
                    ctrl_after = self._controllers[iid].settle_boundaries()
                    if (
                        ctrl_after.signal_state == SignalLight.GREEN
                        and ctrl_after.current_phase_id != self._gw_attributed_phase[iid]
                    ):
                        self._gw_attributed_phase[iid] = None
                    self._last_snapshots[iid] = replace(
                        snaps[iid],
                        active_phase_id=ctrl_after.current_phase_id or "",
                        signal_state=ctrl_after.signal_state,
                        remaining_sec=ctrl_after.remaining_state_sec,
                        assigned_green_sec=ctrl_after.committed_green_sec,
                        approach_lights=ctrl_after.approach_lights,
                        last_decision=rec,
                        blocked_phases=ctrl_after.blocked_phases,
                    )
                self._release_non_green_reservations()
            elif is_tick_boundary:
                for iid in self._intersection_ids:
                    self._controllers[iid].settle_boundaries()
                self._synchronize_and_evaluate(next_ts, run_starvation=False)

        for iid in self._intersection_ids:
            dens = self._last_density_snapshots[iid]
            if dens is not None:
                self._density_samples[iid].append(dens.avg_density_score)
        return dict(self._last_snapshots)

    def run(
        self,
        *,
        duration_sec: Optional[float] = None,
        on_step: Optional[Callable[[float, Dict[str, IntersectionSnapshot]], None]] = None,
    ) -> NetworkRunResult:
        """Run complete synchronized network simulation horizon deterministically."""
        target_dur = self._duration_sec if duration_sec is None else float(duration_sec)
        if isinstance(duration_sec, bool) or not math.isfinite(target_dur) or target_dur <= 0.0:
            raise SimulationError(f"duration_sec must be finite and > 0, got {duration_sec!r}")

        while self._current_ts < target_dur - 1e-9:
            step_dt = min(self._tick_dt_sec, target_dur - self._current_ts)
            snaps = self.step(step_dt)
            if on_step is not None:
                on_step(self._current_ts, snaps)

        metrics = self.get_metrics()
        final_links = {
            lid: link.to_telemetry(
                self._current_ts,
                next_required_pcu=(
                    self._lanes[(link.config.from_id, link.config.from_approach)].in_lane[0].pcu_weight
                    if self._lanes[(link.config.from_id, link.config.from_approach)].in_lane
                    else 0.0
                ),
            )
            for lid, link in sorted(self._links.items())
        }
        return NetworkRunResult(
            metrics=metrics,
            final_snapshots=dict(self._last_snapshots),
            link_states=final_links,
            transitions={iid: self._controllers[iid].transition_history for iid in self._intersection_ids},
            starvation_events={iid: self._starvations[iid].event_history for iid in self._intersection_ids},
            coordination_events=list(self._coordination_event_history),
            recommendations={iid: list(self._recommendations[iid]) for iid in self._intersection_ids},
            arrival_trace=self._arrival_trace,
            vehicles=dict(self._vehicles),
        )

    def get_metrics(self) -> NetworkSimulationMetrics:
        self.verify_conservation()
        dur = self._current_ts if self._current_ts > 0.0 else self._duration_sec

        intersection_metrics: Dict[str, NetworkIntersectionMetrics] = {}
        total_ext_arr = 0
        total_int_arr = 0
        total_dep = 0
        total_int_transfers = 0
        total_exits = 0
        total_in_lanes = 0
        total_overflow = 0
        total_block_overrides = 0
        total_overrides = 0
        total_transitions = 0
        total_starv = 0
        total_starv_triggers = 0
        total_starv_resolutions = 0
        total_starv_occlusions = 0
        total_unresolved_starv = 0
        total_spill_sec = 0.0
        total_ds_blocked_mv_sec = 0.0
        total_blocked_demand_sec = 0.0
        total_gw_recs = 0
        total_ord_green = 0
        total_realized_gw = 0
        total_realized_gw_imm = 0
        sum_tw_q = 0.0

        for iid in self._intersection_ids:
            ext_a = sum(self._lanes[(iid, a)].cumulative_external_arrivals for a in ("N", "S", "E", "W"))
            int_a = sum(self._lanes[(iid, a)].cumulative_internal_arrivals for a in ("N", "S", "E", "W"))
            tot_a = ext_a + int_a
            dep = sum(self._lanes[(iid, a)].cumulative_departures for a in ("N", "S", "E", "W"))
            tr_out = sum(self._lanes[(iid, a)].cumulative_internal_transfers_out for a in ("N", "S", "E", "W"))
            b_exit = sum(self._lanes[(iid, a)].cumulative_boundary_exits for a in ("N", "S", "E", "W"))
            in_cnt = sum(self._lanes[(iid, a)].in_lane_count for a in ("N", "S", "E", "W"))
            ovf_cnt = sum(self._lanes[(iid, a)].overflow_count for a in ("N", "S", "E", "W"))
            rem_w = in_cnt + ovf_cnt

            arr_by_app_map = {a: self._lanes[(iid, a)].cumulative_arrivals for a in ("N", "S", "E", "W")}
            dep_by_app_map = {a: self._lanes[(iid, a)].cumulative_departures for a in ("N", "S", "E", "W")}
            tp_fair = compute_jains_fairness_index([float(v) for v in dep_by_app_map.values()])
            dm_fair = compute_demand_normalized_jains_fairness(arr_by_app_map, dep_by_app_map)

            d_samples = self._density_samples[iid]
            avg_d = (sum(d_samples) / len(d_samples)) if d_samples else 0.0
            tw_in = self._exact_in_lane_waiting_area[iid] / dur
            tw_ovf = self._exact_overflow_area[iid] / dur
            tw_tot = self._exact_total_waiting_area[iid] / dur

            ctrl = self._controllers[iid]
            mon = self._starvations[iid]
            trans_cnt = ctrl.total_transition_count
            ovr_cnt = ctrl.total_override_count
            blk_ovr = ctrl.total_blockage_override_count
            starv_cnt = mon.total_event_count
            starv_trig = mon.total_trigger_count
            starv_res = mon.total_resolution_count
            starv_occ = mon.total_occlusion_count
            starv_unres = mon.unresolved_episode_count
            spill_s = self._spillback_block_seconds[iid]
            ds_blk_mv_s = self._downstream_blocked_movement_seconds[iid]
            blk_dem_s = self._blocked_demand_vehicle_seconds[iid]
            gw_recs = self._green_wave_rec_count[iid]
            ord_green = self._ordinary_green_link_admissions[iid]
            real_gw = self._realized_gw_admissions[iid]
            real_gw_imm = self._realized_gw_immediate[iid]

            intersection_metrics[iid] = NetworkIntersectionMetrics(
                intersection_id=iid,
                external_arrivals=ext_a,
                internal_arrivals=int_a,
                total_arrivals=tot_a,
                intersection_departures=dep,
                internal_transfers_out=tr_out,
                boundary_exits=b_exit,
                remaining_waiting_count=rem_w,
                remaining_in_lane_count=in_cnt,
                remaining_overflow_count=ovf_cnt,
                throughput_vpm=compute_throughput_vpm(dep, dur),
                time_weighted_avg_queue_length=tw_tot,
                time_weighted_avg_in_lane_queue_length=tw_in,
                time_weighted_avg_overflow_queue_length=tw_ovf,
                peak_density=self._peak_density[iid],
                avg_density=avg_d,
                throughput_jains_fairness=tp_fair,
                demand_normalized_jains_fairness=dm_fair,
                starvation_event_count=starv_cnt,
                starvation_trigger_count=starv_trig,
                starvation_resolution_count=starv_res,
                starvation_occlusion_count=starv_occ,
                unresolved_starvation_episodes=starv_unres,
                transition_count=trans_cnt,
                controller_override_count=ovr_cnt,
                downstream_block_override_count=blk_ovr,
                spillback_block_seconds=spill_s,
                stop_bar_spillback_movement_seconds=spill_s,
                downstream_blocked_movement_seconds=ds_blk_mv_s,
                blocked_demand_vehicle_seconds=blk_dem_s,
                green_wave_recommendation_count=gw_recs,
                ordinary_green_link_admissions=ord_green,
                realized_green_wave_admissions=real_gw,
                realized_green_wave_immediate_service_count=real_gw_imm,
            )

            total_ext_arr += ext_a
            total_int_arr += int_a
            total_dep += dep
            total_int_transfers += tr_out
            total_exits += b_exit
            total_in_lanes += in_cnt
            total_overflow += ovf_cnt
            total_block_overrides += blk_ovr
            total_overrides += ovr_cnt
            total_transitions += trans_cnt
            total_starv += starv_cnt
            total_starv_triggers += starv_trig
            total_starv_resolutions += starv_res
            total_starv_occlusions += starv_occ
            total_unresolved_starv += starv_unres
            total_spill_sec += spill_s
            total_ds_blocked_mv_sec += ds_blk_mv_s
            total_blocked_demand_sec += blk_dem_s
            total_gw_recs += gw_recs
            total_ord_green += ord_green
            total_realized_gw += real_gw
            total_realized_gw_imm += real_gw_imm
            sum_tw_q += tw_tot

        in_transit_cnt = sum(
            1
            for link in self._links.values()
            for v in link.vehicles
            if v.status == NetworkVehicleStatus.IN_TRANSIT_ON_LINK
        )
        link_end_cnt = sum(
            1
            for link in self._links.values()
            for v in link.vehicles
            if v.status == NetworkVehicleStatus.WAITING_AT_LINK_END
        )

        comp = list(self._exited_vehicles)
        unf = [v for v in self._vehicles.values() if v.status != NetworkVehicleStatus.NETWORK_EXITED]
        all_v = list(self._vehicles.values())

        comp_waits = [v.total_network_wait_sec for v in comp]
        comp_transits = [v.total_transit_sec for v in comp]
        comp_travels = [v.total_system_time_sec(self._current_ts) for v in comp]
        unf_waits = [v.total_network_wait_sec for v in unf]
        all_waits = [v.total_network_wait_sec for v in all_v]
        all_link_end = [v.link_end_wait_sec for v in all_v]
        exceeding_max_wait = sum(
            1
            for w in all_waits
            if float(w) + 1e-9 >= float(self._config.starvation.max_wait_sec)
        )

        return NetworkSimulationMetrics(
            network_name=self._topology.network_name,
            algorithm=self._algorithm,
            phase_plan=self._phase_plan,
            scenario=self._scenario,
            seed=self._seed,
            duration_sec=dur,
            tick_dt_sec=self._tick_dt_sec,
            adaptive_decision_interval_sec=self._adaptive_decision_interval_sec,
            starvation_enabled=self._starvation_enabled,
            coordination_enabled=self._coordination_enabled,
            spillback_aware=self._spillback_aware,
            green_wave_enabled=self._green_wave_enabled,
            total_external_arrivals=total_ext_arr,
            total_internal_arrivals=total_int_arr,
            total_intersection_departures=total_dep,
            total_internal_transfers=total_int_transfers,
            final_network_exits=total_exits,
            remaining_at_intersections=total_in_lanes + total_overflow,
            remaining_in_lanes_and_service=total_in_lanes,
            remaining_overflow=total_overflow,
            remaining_in_transit_on_links=in_transit_cnt,
            remaining_waiting_at_link_ends=link_end_cnt,
            remaining_on_links=in_transit_cnt + link_end_cnt,
            network_exit_throughput_vpm=compute_throughput_vpm(total_exits, dur),
            total_intersection_throughput_vpm=compute_throughput_vpm(total_dep, dur),
            completed_avg_network_wait_sec=(sum(comp_waits) / len(comp_waits)) if comp_waits else None,
            completed_p95_network_wait_sec=_percentile(comp_waits, 0.95) if comp_waits else None,
            completed_max_network_wait_sec=max(comp_waits) if comp_waits else None,
            completed_avg_transit_sec=(sum(comp_transits) / len(comp_transits)) if comp_transits else None,
            completed_avg_travel_time_sec=(sum(comp_travels) / len(comp_travels)) if comp_travels else None,
            unfinished_avg_network_wait_sec=(sum(unf_waits) / len(unf_waits)) if unf_waits else None,
            observed_all_avg_network_wait_sec=(sum(all_waits) / len(all_waits)) if all_waits else 0.0,
            observed_all_max_network_wait_sec=max(all_waits) if all_waits else 0.0,
            observed_all_avg_link_end_wait_sec=(sum(all_link_end) / len(all_link_end)) if all_link_end else 0.0,
            network_time_weighted_avg_queue_length=sum_tw_q + (self._exact_link_end_wait_area / dur),
            peak_link_occupancy_ratio=max(self._peak_link_occupancy_ratios.values()) if self._peak_link_occupancy_ratios else 0.0,
            link_peak_occupancy_ratios=dict(self._peak_link_occupancy_ratios),
            spillback_block_seconds=total_spill_sec,
            stop_bar_spillback_movement_seconds=total_spill_sec,
            downstream_blocked_movement_seconds=total_ds_blocked_mv_sec,
            blocked_demand_vehicle_seconds=total_blocked_demand_sec,
            total_link_end_wait_vehicle_seconds=sum(all_link_end),
            link_end_blocked_link_seconds=self._link_end_blocked_link_seconds,
            downstream_block_override_count=total_block_overrides,
            controller_override_count=total_overrides,
            signal_transition_count=total_transitions,
            starvation_event_count=total_starv,
            starvation_trigger_count=total_starv_triggers,
            starvation_resolution_count=total_starv_resolutions,
            starvation_occlusion_count=total_starv_occlusions,
            unresolved_starvation_episodes=total_unresolved_starv,
            green_wave_recommendation_count=total_gw_recs,
            ordinary_green_link_admissions=total_ord_green,
            realized_green_wave_admissions=total_realized_gw,
            realized_green_wave_immediate_service_count=total_realized_gw_imm,
            intersections=intersection_metrics,
            conservation_verified=True,
            vehicles_exceeding_max_wait=exceeding_max_wait,
        )
