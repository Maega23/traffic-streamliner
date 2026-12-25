"""Hybrid Adaptive traffic signal scheduler combining density, queue, aging, and coordination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Dict, Optional, Sequence, Tuple

from traffic_streamliner.config import (
    CoordinationConfig,
    SchedulingConfig,
    SignalTimingsConfig,
    StarvationConfig,
)
from traffic_streamliner.core.models import (
    IntersectionSnapshot,
    PhaseDefinition,
    SchedulingAlgorithm,
    SchedulingDecision,
)
from traffic_streamliner.scheduling.base import (
    BaseScheduler,
    PhaseDemand,
    SchedulingHistory,
    aggregate_phase_demands,
    build_input_metrics_map,
    clamp_green_duration,
    has_sensed_unblocked_observations,
    resolve_blocked_phases,
    resolve_fallback_phase,
    summarize_availability_status,
    validate_scheduler_inputs,
)


@dataclass(frozen=True)
class HybridFactorBreakdown:
    """Normalized [0.0, 1.0] hybrid factor values and final weighted score for one phase."""

    density_norm: float
    queue_norm: float
    aging_norm: float
    backpressure_norm: float
    green_wave_norm: float
    weighted_score: float
    starvation_triggered: bool


class HybridAdaptiveScheduler(BaseScheduler):
    """Adaptive scheduler combining normalized traffic demand, aging, and coordination signals.

    Scoring formula (all factors normalized to [0.0, 1.0]):
        Score(p) = w_d * D_norm + w_q * Q_norm + w_w * Aging - w_b * Backpressure + w_gw * GreenWave
    Dynamic green duration:
        T_base  = clamp(T_min + k_pcu * PCU_p + k_w * min(W_p, W_max), T_min, T_max)
        T_final = clamp(T_base * (1.0 - beta * Backpressure), T_min, T_max)

    Limitations prior to Phase 9 coordinator:
    - Downstream occupancy penalty treats `downstream_occupancy` as a phase-level external input
      without differentiating turn-specific downstream capacities or multi-hop spillback paths.
    - Blocked-phase eligibility (`blocked_phases`) always overrides starvation triggers; controller
      safety constraints (Phase 6) remain authoritative.
    """

    def __init__(
        self,
        timings: SignalTimingsConfig,
        scheduling_config: SchedulingConfig,
        starvation_config: StarvationConfig,
        coordination_config: CoordinationConfig,
    ) -> None:
        self._timings = timings
        self._sched_cfg = scheduling_config
        self._starv_cfg = starvation_config
        self._coord_cfg = coordination_config

    @property
    def algorithm(self) -> SchedulingAlgorithm:
        return SchedulingAlgorithm.HYBRID

    def compute_factors(self, demand: PhaseDemand) -> HybridFactorBreakdown:
        """Compute normalized [0.0, 1.0] scheduling factors and weighted score for `demand`."""
        norm_cfg = self._sched_cfg.normalization
        weights = self._sched_cfg.weights

        density_norm = min(1.0, demand.max_density_score / norm_cfg.max_density_norm)
        queue_norm = min(1.0, demand.queued_pcu / norm_cfg.max_queued_pcu_norm)

        if self._starv_cfg.enabled:
            if demand.max_aging_score > 0.0:
                aging_norm = min(1.0, demand.max_aging_score)
            else:
                wait_ratio = min(1.0, demand.max_oldest_queued_wait_sec / self._starv_cfg.max_wait_sec)
                aging_norm = min(1.0, wait_ratio ** self._starv_cfg.aging_exponent)
        else:
            aging_norm = 0.0

        if self._coord_cfg.enabled:
            thresh = self._coord_cfg.spillback_threshold
            ds_occ = demand.max_downstream_occupancy
            if ds_occ < thresh:
                bp_norm = 0.0
            elif thresh >= 1.0:
                bp_norm = 1.0
            else:
                bp_norm = min(1.0, (ds_occ - thresh) / (1.0 - thresh))
            gw_norm = min(1.0, demand.max_green_wave_bonus)
        else:
            bp_norm = 0.0
            gw_norm = 0.0

        score = (
            weights.density * density_norm
            + weights.queue * queue_norm
            + weights.aging * aging_norm
            - weights.backpressure * bp_norm
            + weights.green_wave * gw_norm
        )

        return HybridFactorBreakdown(
            density_norm=density_norm,
            queue_norm=queue_norm,
            aging_norm=aging_norm,
            backpressure_norm=bp_norm,
            green_wave_norm=gw_norm,
            weighted_score=score,
            starvation_triggered=(
                self._starv_cfg.enabled
                and (not demand.is_blocked)
                and demand.any_starvation_triggered
            ),
        )

    def compute_green_duration(self, demand: PhaseDemand, backpressure_norm: float) -> float:
        """Compute bounded dynamic green duration adjusted for downstream backpressure."""
        capped_wait = min(demand.max_oldest_queued_wait_sec, self._starv_cfg.max_wait_sec)
        base_duration = clamp_green_duration(
            self._timings.min_green_sec
            + self._timings.pcu_green_gain_sec * demand.pcu_load
            + self._timings.wait_green_gain_sec * capped_wait,
            self._timings,
        )
        beta = (
            self._coord_cfg.backpressure_green_reduction_factor
            if self._coord_cfg.enabled
            else 0.0
        )
        adjusted = base_duration * (1.0 - beta * backpressure_norm)
        return clamp_green_duration(adjusted, self._timings)

    def _rank_key(
        self,
        demand: PhaseDemand,
        factors: HybridFactorBreakdown,
    ) -> Tuple[int, float, float, float, float, int]:
        starved_rank = 0 if factors.starvation_triggered else 1
        wait_rank = -demand.max_oldest_queued_wait_sec if factors.starvation_triggered else 0.0
        return (
            starved_rank,
            wait_rank,
            -factors.weighted_score,
            -demand.pcu_load,
            -demand.max_oldest_queued_wait_sec,
            demand.phase_order_idx,
        )

    def select_phase(
        self,
        snapshot: IntersectionSnapshot,
        phases: Sequence[PhaseDefinition],
        current_phase_id: Optional[str],
        timestamp_sec: float,
        history: Optional[SchedulingHistory] = None,
        *,
        blocked_phases: Optional[AbstractSet[str]] = None,
    ) -> SchedulingDecision:
        validate_scheduler_inputs(snapshot, phases, timestamp_sec)
        blocked_set = resolve_blocked_phases(snapshot, blocked_phases)
        demands = aggregate_phase_demands(snapshot, phases, blocked_phases=blocked_set)

        candidate_scores: Dict[str, float] = {}
        active: list[Tuple[PhaseDemand, HybridFactorBreakdown]] = []

        for d in demands:
            if (not d.is_blocked) and d.has_available_observation and d.has_demand:
                fb = self.compute_factors(d)
                candidate_scores[d.phase_id] = fb.weighted_score
                active.append((d, fb))
            else:
                candidate_scores[d.phase_id] = 0.0

        excluded = tuple(sorted(d.phase_id for d in demands if d.is_blocked))

        if not active:
            fallback = resolve_fallback_phase(
                phases, current_phase_id, blocked_phases=blocked_set, demands=demands
            )
            status_note = summarize_availability_status(demands)
            has_sensed = has_sensed_unblocked_observations(demands)
            prefix = (
                "idle confirmed-empty fallback (NOT density-based)"
                if has_sensed
                else "unsensed fallback (NOT density-based)"
            )
            return SchedulingDecision(
                selected_phase_id=fallback.phase_id,
                green_duration_sec=self._timings.min_green_sec,
                algorithm=self.algorithm,
                priority_score=0.0,
                candidate_scores=candidate_scores,
                score_breakdown={
                    "min_green_sec": self._timings.min_green_sec,
                    "is_density_based": 0.0,
                    "has_sensed_observations": 1.0 if has_sensed else 0.0,
                },
                input_metrics=build_input_metrics_map(demands),
                source_type=snapshot.source_type,
                metric_precision=snapshot.metric_precision,
                blocked_phases_excluded=excluded,
                reason=f"Hybrid {prefix} to {fallback.phase_id} ({status_note}).",
            )

        winner_demand, winner_factors = min(active, key=lambda pair: self._rank_key(pair[0], pair[1]))
        green_sec = self.compute_green_duration(winner_demand, winner_factors.backpressure_norm)

        coord_note = ""
        if winner_factors.backpressure_norm > 0.0:
            coord_note += f"backpressure={winner_factors.backpressure_norm:.2f} "
        if winner_factors.green_wave_norm > 0.0:
            coord_note += f"green_wave={winner_factors.green_wave_norm:.2f}"
        coord_note = coord_note.strip()

        reason = (
            f"Hybrid selected {winner_demand.phase_id} (score={winner_factors.weighted_score:.3f}, "
            f"D~={winner_factors.density_norm:.2f}, Q~={winner_factors.queue_norm:.2f}, "
            f"Aging={winner_factors.aging_norm:.2f}, B={winner_factors.backpressure_norm:.2f}, "
            f"GW={winner_factors.green_wave_norm:.2f}, status={winner_demand.observation_status.value}, "
            f"green={green_sec:.1f}s"
            + (", STARVATION_TRIGGERED" if winner_factors.starvation_triggered else "")
            + ")."
        )

        return SchedulingDecision(
            selected_phase_id=winner_demand.phase_id,
            green_duration_sec=green_sec,
            algorithm=self.algorithm,
            priority_score=winner_factors.weighted_score,
            candidate_scores=candidate_scores,
            score_breakdown={
                "density_norm": winner_factors.density_norm,
                "queue_norm": winner_factors.queue_norm,
                "aging_norm": winner_factors.aging_norm,
                "backpressure_norm": winner_factors.backpressure_norm,
                "green_wave_norm": winner_factors.green_wave_norm,
                "weighted_score": winner_factors.weighted_score,
                "green_duration_sec": green_sec,
                "is_density_based": 1.0,
                "has_sensed_observations": 1.0,
            },
            input_metrics=build_input_metrics_map(demands),
            source_type=snapshot.source_type,
            metric_precision=snapshot.metric_precision,
            starvation_override=winner_factors.starvation_triggered,
            blocked_phases_excluded=excluded,
            coordination_note=coord_note,
            reason=reason,
        )
