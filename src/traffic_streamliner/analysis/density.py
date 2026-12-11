"""PCU-weighted lane traffic density calculation, congestion classification, and history."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from traffic_streamliner.config import DensityConfig
from traffic_streamliner.core.metrics import compute_throughput_vpm
from traffic_streamliner.core.models import (
    CongestionLevel,
    LaneObservation,
    LaneState,
    VehicleType,
)


@dataclass(frozen=True)
class DensityHistoryPoint:
    """Single historical traffic density record for a lane."""

    timestamp_sec: float
    pcu_load: float
    queued_pcu: float
    density_score: float
    congestion_level: CongestionLevel
    occupancy_count: int
    queued_count: int


@dataclass
class DensitySnapshot:
    """Aggregated lane states and network-level summary from DensityAnalyzer."""

    timestamp_sec: float
    lane_states: Dict[str, LaneState]
    most_congested_lane: Optional[str]
    max_density_score: float
    avg_density_score: float


class DensityAnalyzer:
    """Computes independent PCU-weighted density, congestion levels, and history per lane.

    Operates identically on `LaneObservation` objects produced by either the
    computer-vision ROI pipeline or the traffic simulator. Preserves raw density
    ratios above 1.0 to expose oversaturated lanes; downstream schedulers normalize
    separately when combining factors.
    """

    def __init__(self, density_config: DensityConfig) -> None:
        self._cfg = density_config
        self._history: Dict[str, Deque[DensityHistoryPoint]] = defaultdict(
            lambda: deque(maxlen=self._cfg.history_window_size)
        )

    def reset(self) -> None:
        """Clear accumulated historical density records."""
        self._history.clear()

    def compute_pcu(self, counts_by_type: Dict[VehicleType, int]) -> float:
        """Compute total Passenger Car Units from vehicle counts by type."""
        total = 0.0
        for vtype, count in counts_by_type.items():
            if count <= 0:
                continue
            weight = self._cfg.pcu_weights.get(vtype.value)
            if weight is None:
                raise ValueError(f"Missing PCU weight for vehicle type '{vtype.value}'")
            total += weight * float(count)
        return total

    def classify_congestion(self, density_score: float) -> CongestionLevel:
        """Classify raw density into LOW, MODERATE, or HIGH using configured thresholds."""
        if density_score < self._cfg.low_max:
            return CongestionLevel.LOW
        if density_score < self._cfg.moderate_max:
            return CongestionLevel.MODERATE
        return CongestionLevel.HIGH

    def get_history(self, lane_id: str) -> List[DensityHistoryPoint]:
        """Return historical density records for a given lane (oldest to newest)."""
        return list(self._history.get(lane_id, ()))

    def analyze_observations(
        self,
        observations: Iterable[LaneObservation],
        *,
        elapsed_sec: Optional[float] = None,
    ) -> DensitySnapshot:
        """Transform LaneObservations into enriched LaneStates and identify max congestion."""
        obs_list = list(observations)
        lane_states: Dict[str, LaneState] = {}
        latest_ts = 0.0

        for obs in obs_list:
            latest_ts = max(latest_ts, obs.timestamp_sec)
            capacity = obs.capacity_pcu if obs.capacity_pcu > 0.0 else self._cfg.default_lane_capacity_pcu
            pcu_load = self.compute_pcu(obs.vehicle_counts_by_type)
            queued_pcu = self.compute_pcu(obs.queued_counts_by_type)
            density_score = pcu_load / capacity  # Preserves > 1.0 for oversaturated lanes
            congestion = self.classify_congestion(density_score)

            effective_elapsed = elapsed_sec if elapsed_sec is not None else obs.timestamp_sec
            throughput = compute_throughput_vpm(obs.discharged_count, effective_elapsed)

            wait_sec = (
                obs.measured_avg_queued_wait_sec
                if obs.measured_avg_queued_wait_sec is not None
                else obs.estimated_wait_sec
            )

            state = LaneState(
                lane_id=obs.lane_id,
                approach=obs.approach,
                timestamp_sec=obs.timestamp_sec,
                source_type=obs.source_type,
                metric_precision=obs.metric_precision,
                current_occupancy_count=obs.current_occupancy_count,
                queued_count=obs.queued_count,
                cumulative_count=obs.cumulative_count,
                discharged_count=obs.discharged_count,
                vehicle_counts_by_type=dict(obs.vehicle_counts_by_type),
                pcu_load=pcu_load,
                queued_pcu=queued_pcu,
                density_score=density_score,
                congestion_level=congestion,
                queued_wait_time_sec=wait_sec,
                aging_score=0.0,
                starvation_triggered=False,
                throughput_vpm=throughput,
                oldest_queued_arrival_sec=obs.oldest_queued_arrival_sec,
                measured_avg_queued_wait_sec=obs.measured_avg_queued_wait_sec,
                measured_max_queued_wait_sec=obs.measured_max_queued_wait_sec,
                measured_avg_travel_time_sec=obs.measured_avg_travel_time_sec,
                measured_max_travel_time_sec=obs.measured_max_travel_time_sec,
            )
            lane_states[obs.lane_id] = state

            self._history[obs.lane_id].append(
                DensityHistoryPoint(
                    timestamp_sec=obs.timestamp_sec,
                    pcu_load=pcu_load,
                    queued_pcu=queued_pcu,
                    density_score=density_score,
                    congestion_level=congestion,
                    occupancy_count=obs.current_occupancy_count,
                    queued_count=obs.queued_count,
                )
            )

        most_congested: Optional[str] = None
        max_density = 0.0
        if lane_states:
            # Identify highest-density lane when traffic is present (> 0)
            best_key: Optional[Tuple[float, float, str]] = None
            for lid, st in lane_states.items():
                if st.density_score <= 0.0:
                    continue
                key = (st.density_score, st.queued_pcu, lid)
                if best_key is None or (key[0], key[1]) > (best_key[0], best_key[1]) or (
                    key[0] == best_key[0] and key[1] == best_key[1] and key[2] < best_key[2]
                ):
                    best_key = key
                    most_congested = lid
                    max_density = st.density_score

        avg_density = (
            sum(st.density_score for st in lane_states.values()) / len(lane_states)
            if lane_states
            else 0.0
        )

        return DensitySnapshot(
            timestamp_sec=latest_ts,
            lane_states=lane_states,
            most_congested_lane=most_congested,
            max_density_score=max_density,
            avg_density_score=avg_density,
        )
