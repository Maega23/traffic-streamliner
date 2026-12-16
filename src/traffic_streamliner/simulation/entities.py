"""Vehicle and lane queue entities for deterministic queue-based traffic simulation.

Scope & Simplifications Notice:
- Research and simulation prototype only; models single-server FIFO lane discharge in
  Passenger Car Units per second (`saturation_flow_pcu_per_sec`) rather than continuous
  microscopic car-following, lane-changing, or multi-lane turning trajectories.
- Strictly separates:
  - `accumulated_queued_wait_sec`: time waiting behind head-of-line, in upstream overflow,
    or stopped during RED/YELLOW/ALL_RED intervals.
  - `accumulated_service_sec`: time spent actively discharging at head-of-line during GREEN.
  - `total_system_time_sec`: `current_or_departure_ts - arrival_time_sec`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Deque, Dict, Optional

from traffic_streamliner.core.models import VehicleType


class VehicleStatus(str, Enum):
    """Explicit lifecycle state of a simulated vehicle inside an intersection lane."""

    OVERFLOW_UPSTREAM = "overflow_upstream"
    QUEUED = "queued"
    IN_SERVICE = "in_service"
    DEPARTED = "departed"


@dataclass
class SimulatedVehicle:
    """Individual vehicle record tracked across arrival, overflow/queueing, service, and departure."""

    vehicle_id: str
    vehicle_type: VehicleType
    pcu_weight: float
    intersection_id: str
    approach: str
    lane_id: str
    arrival_time_sec: float
    queue_entry_time_sec: Optional[float] = None
    service_start_time_sec: Optional[float] = None
    departure_time_sec: Optional[float] = None
    accumulated_queued_wait_sec: float = 0.0
    accumulated_overflow_wait_sec: float = 0.0
    accumulated_service_sec: float = 0.0
    service_progress_pcu: float = 0.0
    status: VehicleStatus = VehicleStatus.QUEUED

    def __post_init__(self) -> None:
        if not self.vehicle_id:
            raise ValueError("vehicle_id must be non-empty")
        if not math.isfinite(self.pcu_weight) or self.pcu_weight <= 0.0:
            raise ValueError(f"pcu_weight must be > 0, got {self.pcu_weight!r}")
        if not math.isfinite(self.arrival_time_sec) or self.arrival_time_sec < 0.0:
            raise ValueError(f"arrival_time_sec must be finite >= 0, got {self.arrival_time_sec!r}")

    def total_system_time_sec(self, current_time_sec: float) -> float:
        """Return total time spent in the intersection system (`arrival` to `departure` or `now`)."""
        end_ts = self.departure_time_sec if self.departure_time_sec is not None else current_time_sec
        return max(0.0, end_ts - self.arrival_time_sec)

    def to_dict(self, current_time_sec: float) -> Dict[str, object]:
        """Serialize vehicle state cleanly for diagnostics and JSON/CSV inspection."""
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type.value,
            "pcu_weight": self.pcu_weight,
            "intersection_id": self.intersection_id,
            "approach": self.approach,
            "lane_id": self.lane_id,
            "arrival_time_sec": round(self.arrival_time_sec, 6),
            "queue_entry_time_sec": (
                round(self.queue_entry_time_sec, 6) if self.queue_entry_time_sec is not None else None
            ),
            "service_start_time_sec": (
                round(self.service_start_time_sec, 6) if self.service_start_time_sec is not None else None
            ),
            "departure_time_sec": (
                round(self.departure_time_sec, 6) if self.departure_time_sec is not None else None
            ),
            "accumulated_queued_wait_sec": round(self.accumulated_queued_wait_sec, 6),
            "accumulated_overflow_wait_sec": round(self.accumulated_overflow_wait_sec, 6),
            "accumulated_service_sec": round(self.accumulated_service_sec, 6),
            "total_system_time_sec": round(self.total_system_time_sec(current_time_sec), 6),
            "status": self.status.value,
        }


@dataclass
class SimulatedLaneQueue:
    """FIFO in-lane queue and explicit upstream overflow FIFO queue for one incoming lane.

    When `max_in_lane_pcu` is `None`, the in-lane queue accepts unlimited vehicles (preserving
    oversaturated `density_score > 1.0` directly). When `max_in_lane_pcu` is set >= nominal
    `capacity_pcu`, arrivals beyond `max_in_lane_pcu` wait cleanly in `overflow_queue` without
    discarding vehicles and spill forward FIFO as in-lane vehicles depart.
    """

    lane_id: str
    approach: str
    capacity_pcu: float
    max_in_lane_pcu: Optional[float] = None
    in_lane: Deque[SimulatedVehicle] = field(default_factory=deque)
    overflow: Deque[SimulatedVehicle] = field(default_factory=deque)
    cumulative_arrivals: int = 0
    cumulative_departures: int = 0
    departed_vehicles: list[SimulatedVehicle] = field(default_factory=list)

    @property
    def in_lane_count(self) -> int:
        return len(self.in_lane)

    @property
    def overflow_count(self) -> int:
        return len(self.overflow)

    @property
    def waiting_count(self) -> int:
        return len(self.in_lane) + len(self.overflow)

    @property
    def in_lane_pcu(self) -> float:
        return sum(v.pcu_weight for v in self.in_lane)

    @property
    def overflow_pcu(self) -> float:
        return sum(v.pcu_weight for v in self.overflow)

    @property
    def density_score(self) -> float:
        """Raw PCU density (`in_lane_pcu / capacity_pcu`); preserves values > 1.0."""
        return self.in_lane_pcu / self.capacity_pcu if self.capacity_pcu > 0.0 else 0.0

    def counts_by_type(self) -> Dict[VehicleType, int]:
        counts: Dict[VehicleType, int] = {vt: 0 for vt in VehicleType}
        for veh in self.in_lane:
            counts[veh.vehicle_type] += 1
        return counts

    def active_vehicles(self) -> list[SimulatedVehicle]:
        return list(self.in_lane) + list(self.overflow)

    def clear(self) -> None:
        self.in_lane.clear()
        self.overflow.clear()
        self.cumulative_arrivals = 0
        self.cumulative_departures = 0
        self.departed_vehicles.clear()
