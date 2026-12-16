"""Reusable multi-intersection coordinator for spillback prevention and green-wave offsets.

Safety & Scope Notice:
- Research and simulation prototype module; enriches standardized `IntersectionSnapshot` inputs
  with downstream occupancy ratios, backpressure penalties, green-wave bonuses, and blocked-phase
  sets prior to scheduling decisions.
- Physical capacity constraints (e.g., outbound link capacity `capacity_pcu`) are separated cleanly
  from adaptive scheduling interventions and enforced physically by the simulator even when
  adaptive coordination is disabled or starvation triggers are active.
- Does not guarantee uninterrupted green-wave progression across all intersections.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import AbstractSet, Dict, List, Optional, Sequence, Set, Tuple

from traffic_streamliner.config import CoordinationConfig
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    LaneRole,
    LaneState,
    PhaseDefinition,
)


class DownstreamCondition(str, Enum):
    """Availability/congestion status of an outbound receiving link or movement."""

    AVAILABLE = "available"
    CONGESTED = "congested"
    FULLY_BLOCKED = "fully_blocked"
    UNAVAILABLE = "unavailable"
    BOUNDARY_EXIT = "boundary_exit"


class PhaseFeasibilityStatus(str, Enum):
    """Distinguishes unblocked, partially blocked, and fully blocked signal phases."""

    UNBLOCKED = "unblocked"
    PARTIALLY_BLOCKED = "partially_blocked"
    FULLY_BLOCKED = "fully_blocked"


@dataclass(frozen=True)
class LinkTelemetryInput:
    """Standardized point-in-time state of one directed connecting link."""

    link_id: str
    from_id: str
    from_approach: str
    to_id: str
    to_approach: str
    capacity_pcu: float
    occupied_pcu: float
    reserved_pcu: float
    waiting_at_downstream_pcu: float
    in_transit_arrival_etas_and_pcu: Tuple[Tuple[float, float], ...]  # ((eta_sec, pcu_weight), ...)
    next_required_pcu: float = 0.0
    observation_available: bool = True

    @property
    def occupied_and_reserved_pcu(self) -> float:
        return self.occupied_pcu + self.reserved_pcu

    @property
    def available_receiving_pcu(self) -> float:
        return max(0.0, self.capacity_pcu - self.occupied_and_reserved_pcu)

    @property
    def occupancy_ratio(self) -> float:
        return (self.occupied_and_reserved_pcu / self.capacity_pcu) if self.capacity_pcu > 0.0 else 1.0


@dataclass(frozen=True)
class MovementCoordinationSummary:
    """Computed spillback, blockage, and green-wave metrics for one incoming `(intersection, approach)`."""

    intersection_id: str
    approach: str
    outbound_link_id: Optional[str]
    outbound_condition: DownstreamCondition
    downstream_occupancy_ratio: float
    backpressure_score: float
    available_receiving_pcu: Optional[float]
    physically_blocked: bool
    inbound_link_id: Optional[str]
    platoon_lookahead_pcu: float
    green_wave_bonus: float
    neighbor_intersection_id: Optional[str]
    neighbor_signal_state: Optional[str]


@dataclass(frozen=True)
class PhaseFeasibility:
    """Aggregated feasibility for one signal phase across all its member approaches."""

    phase_id: str
    approaches: Tuple[str, ...]
    status: PhaseFeasibilityStatus
    blocked_approaches: Tuple[str, ...]
    unblocked_approaches: Tuple[str, ...]


@dataclass(frozen=True)
class CoordinatedIntersectionResult:
    """Synchronized coordination package produced for one intersection at timestamp `t`."""

    intersection_id: str
    timestamp_sec: float
    movement_summaries: Dict[str, MovementCoordinationSummary]
    phase_feasibilities: Dict[str, PhaseFeasibility]
    blocked_phases: Tuple[str, ...]
    enriched_snapshot: IntersectionSnapshot


def compute_backpressure(occupancy_ratio: float, spillback_threshold: float) -> float:
    """Normalized backpressure in [0.0, 1.0]:

        backpressure = clamp((occupancy_ratio - threshold) / (1.0 - threshold), 0.0, 1.0)
    """
    if not math.isfinite(occupancy_ratio) or occupancy_ratio <= spillback_threshold:
        return 0.0
    if spillback_threshold >= 1.0 - 1e-12:
        return 1.0
    return max(0.0, min(1.0, (occupancy_ratio - spillback_threshold) / (1.0 - spillback_threshold)))


class NetworkCoordinator:
    """Synchronized multi-intersection coordinator supplying spillback and green-wave inputs.

    Exact Formulas:
    - Occupancy ratio: `occupied_and_reserved_pcu / link_capacity_pcu`
    - Backpressure: `clamp((occupancy_ratio - threshold) / (1.0 - threshold), 0.0, 1.0)`
    - Green-wave lookahead bonus (within lookahead window `W_gw = 12.0s`):
        * For each vehicle on incoming link with `remaining_eta_sec <= W_gw` (including those
          already waiting at the link end with `eta = 0.0`), weight:
            `w_v = 1.0 - 0.5 * (eta_sec / W_gw)`  in `[0.5, 1.0]`
        * Weighted approaching PCU: `platoon_pcu = sum(v.pcu * w_v)`
        * Downstream damping factor: `(1.0 - outbound_backpressure)` (0.0 if outbound fully blocked)
        * Normalized bonus:
            `gw_bonus = 0.0` if movement is `FULLY_BLOCKED`, else
            `clamp(platoon_pcu / max(1.0, inbound_link_capacity_pcu), 0.0, 1.0) * (1.0 - outbound_bp)`
    """

    def __init__(
        self,
        coordination_config: CoordinationConfig,
        *,
        spillback_aware: Optional[bool] = None,
        green_wave_enabled: Optional[bool] = None,
    ) -> None:
        self._cfg = coordination_config
        self._spillback_aware = (
            coordination_config.enabled if spillback_aware is None else bool(spillback_aware)
        )
        self._green_wave_enabled = (
            coordination_config.enabled if green_wave_enabled is None else bool(green_wave_enabled)
        )

    @property
    def spillback_aware(self) -> bool:
        return self._spillback_aware

    @property
    def green_wave_enabled(self) -> bool:
        return self._green_wave_enabled

    def coordinate_intersection(
        self,
        snapshot: IntersectionSnapshot,
        phases: Sequence[PhaseDefinition],
        *,
        outbound_links: Optional[Dict[str, LinkTelemetryInput]] = None,
        inbound_links: Optional[Dict[str, LinkTelemetryInput]] = None,
        neighbor_snapshots: Optional[Dict[str, IntersectionSnapshot]] = None,
        external_blocked_phases: Optional[AbstractSet[str]] = None,
        force_block_spillback_movements: bool = False,
    ) -> CoordinatedIntersectionResult:
        """Compute movement/phase feasibility, backpressure, green-wave, and enriched snapshot.

        Separates physical blockage (`force_block_spillback_movements` or outbound physical full)
        from adaptive `spillback_aware` / `green_wave_enabled` scheduling hints:
        - When `force_block_spillback_movements` is True or a lane has a queued vehicle blocked at
          head-of-line by a full outbound link, `physically_blocked` is flagged.
        - `blocked_phases` excludes a phase ONLY when ALL active/relevant member movements are blocked
          (distinguishing `PARTIALLY_BLOCKED` in 2_phase from `FULLY_BLOCKED`).
        - Note on `green_wave_only` (`spillback_aware=False, green_wave_enabled=True`): physical
          receiving-capacity constraints at stop bars still apply, and `green_wave_bonus` still
          includes local downstream damping `raw_gw * (1 - backpressure_score)` when outbound link
          telemetry is provided, while `downstream_occupancy` scheduling penalties/phase-blocking remain off.
        - Does not guarantee uninterrupted platoon progression across multiple intersections.
        """
        neighbors = neighbor_snapshots or {}
        out_links = outbound_links or {}
        in_links = inbound_links or {}
        movement_summaries: Dict[str, MovementCoordinationSummary] = {}
        enriched_lanes: Dict[str, LaneState] = {}
        lookahead = self._cfg.green_wave_lookahead_sec
        thresh = self._cfg.spillback_threshold

        # Group lanes by approach
        lanes_by_app: Dict[str, List[LaneState]] = {"N": [], "S": [], "E": [], "W": []}
        for lid in sorted(snapshot.lane_states.keys()):
            st = snapshot.lane_states[lid]
            if st.approach in lanes_by_app:
                lanes_by_app[st.approach].append(st)

        for app in ("N", "S", "E", "W"):
            out_link = out_links.get(app)
            in_link = in_links.get(app)

            if out_link is None:
                out_cond = DownstreamCondition.BOUNDARY_EXIT
                occ_ratio = 0.0
                bp_score = 0.0
                avail_pcu: Optional[float] = None
                phys_blocked = False
                nbr_id = None
                nbr_sig = None
            else:
                nbr_id = out_link.to_id
                nbr_snap = neighbors.get(nbr_id)
                nbr_sig = nbr_snap.signal_state.value if nbr_snap is not None else None
                if not out_link.observation_available:
                    out_cond = DownstreamCondition.UNAVAILABLE
                    occ_ratio = 0.0
                    bp_score = 0.0
                    avail_pcu = None
                    phys_blocked = False
                else:
                    occ_ratio = min(1.5, out_link.occupancy_ratio)
                    avail_pcu = out_link.available_receiving_pcu
                    req_pcu = out_link.next_required_pcu
                    link_full = (avail_pcu + 1e-9 < max(0.5, req_pcu)) or (occ_ratio >= 1.0 - 1e-9)
                    if link_full:
                        out_cond = DownstreamCondition.FULLY_BLOCKED
                        bp_score = 1.0
                        phys_blocked = True
                    elif occ_ratio >= thresh:
                        out_cond = DownstreamCondition.CONGESTED
                        bp_score = compute_backpressure(occ_ratio, thresh)
                        phys_blocked = False
                    else:
                        out_cond = DownstreamCondition.AVAILABLE
                        bp_score = 0.0
                        phys_blocked = False

            # Green-wave calculation on incoming feeder link within lookahead window
            platoon_pcu = 0.0
            gw_bonus = 0.0
            if in_link is not None and in_link.observation_available:
                for eta_sec, v_pcu in in_link.in_transit_arrival_etas_and_pcu:
                    if 0.0 <= eta_sec <= lookahead + 1e-9:
                        weight = 1.0 - 0.5 * (eta_sec / lookahead) if lookahead > 0.0 else 1.0
                        platoon_pcu += v_pcu * weight
                if not phys_blocked and self._green_wave_enabled:
                    norm_denom = max(1.0, in_link.capacity_pcu)
                    raw_gw = min(1.0, platoon_pcu / norm_denom)
                    gw_bonus = raw_gw * (1.0 - bp_score)

            movement_summaries[app] = MovementCoordinationSummary(
                intersection_id=snapshot.intersection_id,
                approach=app,
                outbound_link_id=out_link.link_id if out_link else None,
                outbound_condition=out_cond,
                downstream_occupancy_ratio=occ_ratio,
                backpressure_score=bp_score,
                available_receiving_pcu=avail_pcu,
                physically_blocked=phys_blocked,
                inbound_link_id=in_link.link_id if in_link else None,
                platoon_lookahead_pcu=platoon_pcu,
                green_wave_bonus=gw_bonus,
                neighbor_intersection_id=nbr_id,
                neighbor_signal_state=nbr_sig,
            )

        # Evaluate phase-level feasibility (distinguish PARTIALLY_BLOCKED from FULLY_BLOCKED in 2_phase)
        phase_feas: Dict[str, PhaseFeasibility] = {}
        blocked_phase_set: Set[str] = set(snapshot.blocked_phases)
        if external_blocked_phases:
            blocked_phase_set.update(external_blocked_phases)

        for phase in phases:
            blocked_apps = tuple(a for a in phase.approaches if movement_summaries[a].physically_blocked)
            unblocked_apps = tuple(a for a in phase.approaches if not movement_summaries[a].physically_blocked)

            if phase.phase_id in blocked_phase_set:
                p_status = PhaseFeasibilityStatus.FULLY_BLOCKED
            elif len(blocked_apps) == len(phase.approaches):
                # Every movement in this phase is blocked -> phase is fully blocked
                p_status = PhaseFeasibilityStatus.FULLY_BLOCKED
                if force_block_spillback_movements or self._spillback_aware:
                    blocked_phase_set.add(phase.phase_id)
            elif len(blocked_apps) > 0:
                # Partially blocked (e.g. 2_phase where N blocked but S can safely clear to boundary!)
                # Check if ALL queued demand in this phase sits exclusively on blocked approach(es)
                queued_on_unblocked = sum(
                    st.queued_count for app in unblocked_apps for st in lanes_by_app.get(app, ())
                    if st.lane_role == LaneRole.INCOMING and st.scheduling_eligible and st.observation_available
                )
                queued_on_blocked = sum(
                    st.queued_count for app in blocked_apps for st in lanes_by_app.get(app, ())
                    if st.lane_role == LaneRole.INCOMING and st.scheduling_eligible and st.observation_available
                )
                if (force_block_spillback_movements or self._spillback_aware) and queued_on_unblocked == 0 and queued_on_blocked > 0:
                    p_status = PhaseFeasibilityStatus.PARTIALLY_BLOCKED
                    blocked_phase_set.add(phase.phase_id)
                else:
                    p_status = PhaseFeasibilityStatus.PARTIALLY_BLOCKED
            else:
                p_status = PhaseFeasibilityStatus.UNBLOCKED

            phase_feas[phase.phase_id] = PhaseFeasibility(
                phase_id=phase.phase_id,
                approaches=phase.approaches,
                status=p_status,
                blocked_approaches=blocked_apps,
                unblocked_approaches=unblocked_apps,
            )

        # Enrich incoming LaneStates without mutating originals
        for lid, st in snapshot.lane_states.items():
            ms = movement_summaries.get(st.approach)
            if ms is None or not (st.lane_role == LaneRole.INCOMING and st.scheduling_eligible):
                enriched_lanes[lid] = st
                continue
            ds_occ = ms.downstream_occupancy_ratio if self._spillback_aware else 0.0
            gw_val = ms.green_wave_bonus if self._green_wave_enabled else 0.0
            enriched_lanes[lid] = replace(
                st,
                downstream_occupancy=ds_occ,
                green_wave_bonus=gw_val,
            )

        effective_blocked = tuple(sorted(blocked_phase_set))
        enriched_snap = replace(
            snapshot,
            lane_states=enriched_lanes,
            blocked_phases=effective_blocked,
        )
        return CoordinatedIntersectionResult(
            intersection_id=snapshot.intersection_id,
            timestamp_sec=snapshot.timestamp_sec,
            movement_summaries=movement_summaries,
            phase_feasibilities=phase_feas,
            blocked_phases=effective_blocked,
            enriched_snapshot=enriched_snap,
        )
