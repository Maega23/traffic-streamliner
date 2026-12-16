"""Core domain models, enums, and standardized data contracts for Traffic Streamliner.

Both the YOLOv8 computer-vision pipeline and the discrete-time simulator emit
these shared structures so scheduling, starvation prevention, signal control,
and multi-intersection coordination execute identically across both modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple


class SourceType(str, Enum):
    """Identifies whether traffic telemetry originated from real video or simulation."""

    VIDEO = "video"
    SIMULATION = "simulation"


class MetricPrecision(str, Enum):
    """Distinguishes exact per-vehicle simulation metrics from CV-estimated metrics."""

    MEASURED = "measured"
    ESTIMATED = "estimated"


class VehicleType(str, Enum):
    """Supported vehicle classes matching COCO traffic categories."""

    CAR = "car"
    MOTORCYCLE = "motorcycle"
    BUS = "bus"
    TRUCK = "truck"


class CongestionLevel(str, Enum):
    """Discrete congestion bands derived from PCU-weighted lane density."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class SignalLight(str, Enum):
    """Traffic signal states enforced by the SignalController FSM."""

    RED = "RED"
    YELLOW = "YELLOW"
    ALL_RED = "ALL_RED"
    GREEN = "GREEN"


class SchedulingAlgorithm(str, Enum):
    """Available traffic signal scheduling strategies."""

    FIXED_TIME = "fixed_time"
    FCFS = "fcfs"
    ROUND_ROBIN = "round_robin"
    PRIORITY = "priority"
    HYBRID = "hybrid"


class PhasePlanType(str, Enum):
    """Supported intersection signal phase plans."""

    FOUR_APPROACH = "4_approach"
    TWO_PHASE = "2_phase"


class Approach(str, Enum):
    """Standard four-way intersection approaches."""

    NORTH = "N"
    SOUTH = "S"
    EAST = "E"
    WEST = "W"


class LaneRole(str, Enum):
    """Operational role determining whether a monitored lane may request green time."""

    INCOMING = "incoming"
    OUTGOING = "outgoing"
    MONITORING_ONLY = "monitoring_only"


class AnchorPoint(str, Enum):
    """Bounding-box reference point used for lane ROI containment."""

    BOTTOM_CENTER = "bottom_center"
    CENTER = "center"


class TerminationReason(str, Enum):
    """Explicit outcome reason for a video or camera pipeline session."""

    NORMAL_EOF = "normal_eof"
    USER_STOPPED = "user_stopped"
    MAX_FRAMES_REACHED = "max_frames_reached"
    PREMATURE_DECODE_FAILURE = "premature_decode_failure"
    STREAM_ERROR = "stream_error"


@dataclass(frozen=True)
class VehicleDetection:
    """Single tracked or untracked vehicle bounding box emitted by the vision pipeline.

    `track_id` is `None` when the tracker could not assign a persistent ID; callers
    must never fabricate IDs or count `track_id is None` entries as unique vehicles.
    `raw_vehicle_type` preserves the single-frame YOLO prediction while `vehicle_type`
    holds the temporally stabilized classification (equal to `raw_vehicle_type` when
    stabilization is disabled or unavailable).
    """

    track_id: Optional[int]
    vehicle_type: VehicleType
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    lane_id: Optional[str] = None
    raw_vehicle_type: Optional[VehicleType] = None

    def __post_init__(self) -> None:
        if self.raw_vehicle_type is None:
            object.__setattr__(self, "raw_vehicle_type", self.vehicle_type)

    @property
    def is_tracked(self) -> bool:
        """Return True only when a valid persistent tracking ID was assigned."""
        return self.track_id is not None

    @property
    def bottom_center_xy(self) -> Tuple[float, float]:
        """Return bounding-box bottom-center coordinate (preferred for perspective views)."""
        x1, _, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, float(y2))

    def anchor_xy(self, mode: AnchorPoint = AnchorPoint.BOTTOM_CENTER) -> Tuple[float, float]:
        """Return the configured anchor coordinate for lane ROI mapping."""
        if mode == AnchorPoint.CENTER:
            return self.center_xy
        return self.bottom_center_xy


@dataclass(frozen=True)
class PhaseDefinition:
    """Signal phase mapping allowed approaches and conflicting phases."""

    phase_id: str
    approaches: Tuple[str, ...]
    conflicting_phases: Tuple[str, ...] = ()


@dataclass
class LaneObservation:
    """Raw per-lane observation produced by either CV ROI analysis or simulation.

    Explicitly separates:
    - current_occupancy_count: vehicles currently inside the lane ROI/segment.
    - queued_count: stopped/waiting vehicles behind the stop line.
    - cumulative_count: total unique vehicles observed/entered since start.
    - discharged_count: total vehicles cleared past the stop line since start.
    - queued wait time (stopped in queue) vs total travel time (entry to exit).
    """

    lane_id: str
    approach: str
    timestamp_sec: float
    source_type: SourceType
    metric_precision: MetricPrecision
    current_occupancy_count: int = 0
    queued_count: int = 0
    cumulative_count: int = 0
    discharged_count: int = 0
    vehicle_counts_by_type: Dict[VehicleType, int] = field(default_factory=dict)
    queued_counts_by_type: Dict[VehicleType, int] = field(default_factory=dict)
    oldest_queued_arrival_sec: Optional[float] = None
    measured_avg_queued_wait_sec: Optional[float] = None
    measured_max_queued_wait_sec: Optional[float] = None
    measured_avg_travel_time_sec: Optional[float] = None
    measured_max_travel_time_sec: Optional[float] = None
    estimated_wait_sec: float = 0.0
    estimated_max_queued_wait_sec: Optional[float] = None
    overflow_count: int = 0
    overflow_pcu: float = 0.0
    overflow_avg_wait_sec: float = 0.0
    overflow_max_wait_sec: float = 0.0
    capacity_pcu: float = 12.0
    lane_role: LaneRole = LaneRole.INCOMING
    scheduling_eligible: bool = True
    observation_available: bool = True

    def __post_init__(self) -> None:
        if self.lane_role != LaneRole.INCOMING:
            self.scheduling_eligible = False


@dataclass
class LaneState:
    """Enriched per-lane state consumed by coordinator, schedulers, and dashboard."""

    lane_id: str
    approach: str
    timestamp_sec: float
    source_type: SourceType
    metric_precision: MetricPrecision
    current_occupancy_count: int
    queued_count: int
    cumulative_count: int
    discharged_count: int
    vehicle_counts_by_type: Dict[VehicleType, int]
    pcu_load: float
    queued_pcu: float
    density_score: float
    congestion_level: CongestionLevel
    queued_wait_time_sec: float
    aging_score: float
    starvation_triggered: bool
    throughput_vpm: float
    oldest_queued_arrival_sec: Optional[float] = None
    downstream_occupancy: float = 0.0
    green_wave_bonus: float = 0.0
    measured_avg_queued_wait_sec: Optional[float] = None
    measured_max_queued_wait_sec: Optional[float] = None
    measured_avg_travel_time_sec: Optional[float] = None
    measured_max_travel_time_sec: Optional[float] = None
    estimated_max_queued_wait_sec: Optional[float] = None
    oldest_queued_wait_sec: Optional[float] = None
    overflow_count: int = 0
    overflow_pcu: float = 0.0
    overflow_avg_wait_sec: float = 0.0
    overflow_max_wait_sec: float = 0.0
    lane_role: LaneRole = LaneRole.INCOMING
    scheduling_eligible: bool = True
    observation_available: bool = True

    def __post_init__(self) -> None:
        if self.lane_role != LaneRole.INCOMING:
            self.scheduling_eligible = False


@dataclass
class SchedulingDecision:
    """Output produced by a scheduling algorithm for the SignalController FSM."""

    selected_phase_id: str
    green_duration_sec: float
    algorithm: SchedulingAlgorithm
    priority_score: float
    candidate_scores: Dict[str, float] = field(default_factory=dict)
    score_breakdown: Dict[str, Optional[float]] = field(default_factory=dict)
    input_metrics: Dict[str, Dict[str, object]] = field(default_factory=dict)
    source_type: SourceType = SourceType.SIMULATION
    metric_precision: MetricPrecision = MetricPrecision.MEASURED
    starvation_override: bool = False
    blocked_phases_excluded: Tuple[str, ...] = ()
    coordination_note: str = ""
    reason: str = ""

    @property
    def scheduler_name(self) -> str:
        """Return canonical scheduler name string."""
        return self.algorithm.value


@dataclass
class IntersectionSnapshot:
    """Complete point-in-time state snapshot for telemetry, DB persistence, and UI."""

    intersection_id: str
    timestamp_sec: float
    source_type: SourceType
    metric_precision: MetricPrecision
    algorithm: SchedulingAlgorithm
    phase_plan: PhasePlanType
    active_phase_id: str
    signal_state: SignalLight
    remaining_sec: float
    assigned_green_sec: float
    lane_states: Dict[str, LaneState]
    approach_lights: Dict[str, SignalLight]
    total_discharged: int
    throughput_vpm: float
    avg_queued_wait_sec: float
    max_queued_wait_sec: float
    avg_travel_time_sec: Optional[float] = None
    max_travel_time_sec: Optional[float] = None
    most_congested_lane: Optional[str] = None
    last_decision: Optional[SchedulingDecision] = None
    blocked_phases: Tuple[str, ...] = ()
    error_message: Optional[str] = None
