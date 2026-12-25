"""Phase 12 reproducible statistical benchmarking, ablation studies, and chart generation."""

from traffic_streamliner.evaluation.runner import (
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkVariant,
    load_benchmark_config,
)
from traffic_streamliner.evaluation.statistics import (
    PairedComparisonSummary,
    SampleSummary,
    paired_comparison,
    summarize_samples,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkRunner",
    "BenchmarkVariant",
    "PairedComparisonSummary",
    "SampleSummary",
    "load_benchmark_config",
    "paired_comparison",
    "summarize_samples",
]
