"""OS-inspired traffic signal scheduling algorithms and factory helpers."""

from traffic_streamliner.config import AppConfig
from traffic_streamliner.core.models import SchedulingAlgorithm
from traffic_streamliner.scheduling.base import (
    BaseScheduler,
    ObservationStatus,
    PhaseDemand,
    SchedulerInputError,
    SchedulingHistory,
    aggregate_phase_demands,
    clamp_green_duration,
    has_sensed_unblocked_observations,
    validate_scheduler_inputs,
)
from traffic_streamliner.scheduling.fcfs import FCFSScheduler
from traffic_streamliner.scheduling.fixed_time import FixedTimeScheduler
from traffic_streamliner.scheduling.hybrid import HybridAdaptiveScheduler, HybridFactorBreakdown
from traffic_streamliner.scheduling.priority import PriorityScheduler
from traffic_streamliner.scheduling.round_robin import RoundRobinScheduler


def create_scheduler(algorithm: SchedulingAlgorithm, config: AppConfig) -> BaseScheduler:
    """Instantiate an independent scheduler instance for `algorithm` from `AppConfig`."""
    timings = config.signal_control.timings
    if algorithm == SchedulingAlgorithm.FIXED_TIME:
        return FixedTimeScheduler(timings)
    if algorithm == SchedulingAlgorithm.FCFS:
        return FCFSScheduler(timings)
    if algorithm == SchedulingAlgorithm.ROUND_ROBIN:
        return RoundRobinScheduler(
            timings,
            skip_empty=config.scheduling.round_robin_skip_empty,
            unknown_policy=config.scheduling.round_robin_unknown_policy,
        )
    if algorithm == SchedulingAlgorithm.PRIORITY:
        return PriorityScheduler(timings)
    if algorithm == SchedulingAlgorithm.HYBRID:
        return HybridAdaptiveScheduler(
            timings=timings,
            scheduling_config=config.scheduling,
            starvation_config=config.starvation,
            coordination_config=config.coordination,
        )
    raise SchedulerInputError(f"Unsupported scheduling algorithm: {algorithm!r}")


__all__ = [
    "BaseScheduler",
    "FCFSScheduler",
    "FixedTimeScheduler",
    "HybridAdaptiveScheduler",
    "HybridFactorBreakdown",
    "ObservationStatus",
    "PhaseDemand",
    "PriorityScheduler",
    "RoundRobinScheduler",
    "SchedulerInputError",
    "SchedulingHistory",
    "aggregate_phase_demands",
    "clamp_green_duration",
    "create_scheduler",
    "validate_scheduler_inputs",
]
