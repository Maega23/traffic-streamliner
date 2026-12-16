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
    LaneRole,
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
class SessionLanePeak:
    """Independent full-session peak statistics retained regardless of rolling window expiry."""

    lane_id: str
    peak_density_score: float = 0.0
    peak_pcu_load: float = 0.0
    peak_queued_pcu: float = 0.0
    peak_occupancy_count: int = 0
    peak_queued_count: int = 0
    peak_timestamp_sec: Optional[float] = None


@dataclass
class DensitySnapshot:
    """Aggregated lane states, full-session peaks, and congestion summary."""

    timestamp_sec: float
    lane_states: Dict[str, LaneState]
    most_congested_lane: Optional[str]
    most_congested_eligible_lane: Optional[str]
    max_density_score: float
    avg_density_score: float
    session_peaks: Dict[str, SessionLanePeak]


class DensityAnalyzer:
    """Computes independent PCU-weighted density, congestion levels, rolling charts, and session peaks.

    Separates:
    - Rolling `history` (`deque(maxlen=history_window_size)`) for recent chart trends.
    - Full-session `session_peaks` (`SessionLanePeak`) preserved across the entire session
      and cleared only on `reset()`.
    """

    def __init__(self, density_config: DensityConfig) -> None:
        self._cfg = density_config
        self._history: Dict[str, Deque[DensityHistoryPoint]] = defaultdict(
            lambda: deque(maxlen=self._cfg.history_window_size)
        )
        self._session_peaks: Dict[str, SessionLanePeak] = {}

    def reset(self) -> None:
        """Clear both rolling historical records and full-session peak statistics."""
        self._history.clear()
        self._session_peaks.clear()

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
        """Return rolling historical density records for a given lane (oldest to newest)."""
        return list(self._history.get(lane_id, ()))

    def get_session_peak(self, lane_id: str) -> SessionLanePeak:
        """Return independent full-session peak metrics for `lane_id`."""
        return self._session_peaks.get(lane_id, SessionLanePeak(lane_id=lane_id))

    def get_all_session_peaks(self) -> Dict[str, SessionLanePeak]:
        """Return shallow copies of full-session peak records for all observed lanes."""
        return {
            lid: SessionLanePeak(
                lane_id=pk.lane_id,
                peak_density_score=pk.peak_density_score,
                peak_pcu_load=pk.peak_pcu_load,
                peak_queued_pcu=pk.peak_queued_pcu,
                peak_occupancy_count=pk.peak_occupancy_count,
                peak_queued_count=pk.peak_queued_count,
                peak_timestamp_sec=pk.peak_timestamp_sec,
            )
            for lid, pk in self._session_peaks.items()
        }

    def analyze_observations(
        self,
        observations: Iterable[LaneObservation],
        *,
        elapsed_sec: Optional[float] = None,
    ) -> DensitySnapshot:
        """Transform LaneObservations into LaneStates while updating rolling & full-session peaks."""
        obs_list = list(observations)
        lane_states: Dict[str, LaneState] = {}
        latest_ts = 0.0

        for obs in obs_list:
            latest_ts = max(latest_ts, obs.timestamp_sec)
            capacity = obs.capacity_pcu if obs.capacity_pcu > 0.0 else self._cfg.default_lane_capacity_pcu

            if obs.observation_available:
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
            else:
                pcu_load = 0.0
                queued_pcu = 0.0
                density_score = 0.0
                congestion = CongestionLevel.LOW
                throughput = 0.0
                wait_sec = 0.0

            eligible = obs.scheduling_eligible and (obs.lane_role == LaneRole.INCOMING)

            state = LaneState(
                lane_id=obs.lane_id,
                approach=obs.approach,
                timestamp_sec=obs.timestamp_sec,
                source_type=obs.source_type,
                metric_precision=obs.metric_precision,
                current_occupancy_count=obs.current_occupancy_count if obs.observation_available else 0,
                queued_count=obs.queued_count if obs.observation_available else 0,
                cumulative_count=obs.cumulative_count if obs.observation_available else 0,
                discharged_count=obs.discharged_count if obs.observation_available else 0,
                vehicle_counts_by_type=dict(obs.vehicle_counts_by_type) if obs.observation_available else {},
                pcu_load=pcu_load,
                queued_pcu=queued_pcu,
                density_score=density_score,
                congestion_level=congestion,
                queued_wait_time_sec=wait_sec,
                aging_score=0.0,
                starvation_triggered=False,
                throughput_vpm=throughput,
                oldest_queued_arrival_sec=obs.oldest_queued_arrival_sec if obs.observation_available else None,
                measured_avg_queued_wait_sec=obs.measured_avg_queued_wait_sec,
                measured_max_queued_wait_sec=obs.measured_max_queued_wait_sec,
                measured_avg_travel_time_sec=obs.measured_avg_travel_time_sec,
                measured_max_travel_time_sec=obs.measured_max_travel_time_sec,
                estimated_max_queued_wait_sec=obs.estimated_max_queued_wait_sec if obs.observation_available else None,
                oldest_queued_wait_sec=(
                    obs.measured_max_queued_wait_sec
                    if (obs.observation_available and obs.measured_max_queued_wait_sec is not None)
                    else (obs.estimated_max_queued_wait_sec if obs.observation_available else None)
                ),
                overflow_count=obs.overflow_count if obs.observation_available else 0,
                overflow_pcu=obs.overflow_pcu if obs.observation_available else 0.0,
                overflow_avg_wait_sec=obs.overflow_avg_wait_sec if obs.observation_available else 0.0,
                overflow_max_wait_sec=obs.overflow_max_wait_sec if obs.observation_available else 0.0,
                lane_role=obs.lane_role,
                scheduling_eligible=eligible,
                observation_available=obs.observation_available,
            )
            lane_states[obs.lane_id] = state

            if obs.observation_available:
                self._history[obs.lane_id].append(
                    DensityHistoryPoint(
                        timestamp_sec=obs.timestamp_sec,
                        pcu_load=pcu_load,
                        queued_pcu=queued_pcu,
                        density_score=density_score,
                        congestion_level=congestion,
                        occupancy_count=state.current_occupancy_count,
                        queued_count=state.queued_count,
                    )
                )

                peak = self._session_peaks.setdefault(obs.lane_id, SessionLanePeak(lane_id=obs.lane_id))
                if density_score > peak.peak_density_score or peak.peak_timestamp_sec is None:
                    peak.peak_density_score = density_score
                    peak.peak_timestamp_sec = obs.timestamp_sec
                if pcu_load > peak.peak_pcu_load:
                    peak.peak_pcu_load = pcu_load
                if queued_pcu > peak.peak_queued_pcu:
                    peak.peak_queued_pcu = queued_pcu
                if state.current_occupancy_count > peak.peak_occupancy_count:
                    peak.peak_occupancy_count = state.current_occupancy_count
                if state.queued_count > peak.peak_queued_count:
                    peak.peak_queued_count = state.queued_count

        def _pick_most_congested(only_eligible: bool) -> Tuple[Optional[str], float]:
            best_lane: Optional[str] = None
            best_density = 0.0
            best_key: Optional[Tuple[float, float, str]] = None
            for lid, st in lane_states.items():
                if not st.observation_available or st.density_score <= 0.0:
                    continue
                if only_eligible and not st.scheduling_eligible:
                    continue
                key = (st.density_score, st.queued_pcu, lid)
                if best_key is None or (key[0], key[1]) > (best_key[0], best_key[1]) or (
                    key[0] == best_key[0] and key[1] == best_key[1] and key[2] < best_key[2]
                ):
                    best_key = key
                    best_lane = lid
                    best_density = st.density_score
            return best_lane, best_density

        most_congested, max_density = _pick_most_congested(only_eligible=False)
        most_congested_eligible, _ = _pick_most_congested(only_eligible=True)

        available_states = [st for st in lane_states.values() if st.observation_available]
        avg_density = (
            sum(st.density_score for st in available_states) / len(available_states)
            if available_states
            else 0.0
        )

        return DensitySnapshot(
            timestamp_sec=latest_ts,
            lane_states=lane_states,
            most_congested_lane=most_congested,
            most_congested_eligible_lane=most_congested_eligible,
            max_density_score=max_density,
            avg_density_score=avg_density,
            session_peaks=self.get_all_session_peaks(),
        )
