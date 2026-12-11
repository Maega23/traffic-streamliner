"""Shared traffic metrics and fairness calculations."""

from __future__ import annotations

import math
from typing import Optional, Sequence


def compute_throughput_vpm(discharged_count: int, elapsed_sec: float) -> float:
    """Return vehicle throughput in vehicles per minute."""
    if elapsed_sec <= 0.0 or discharged_count <= 0:
        return 0.0
    return (discharged_count / elapsed_sec) * 60.0


def compute_jains_fairness_index(values: Sequence[float]) -> Optional[float]:
    """Compute Jain's Fairness Index in (0, 1] across per-lane service metrics.

    Edge-case handling:
    - Empty input (`len(values) == 0`): returns `None` because fairness across zero
      lanes is undefined.
    - Zero-service scenario (`sum(values) == 0`): returns `None` rather than `1.0`.
      Serving zero vehicles on every lane indicates complete inactivity or gridlock,
      not fair traffic service, and must never be reported as 100% fairness.
    - Negative or non-finite values: raises `ValueError`.
    """
    n = len(values)
    if n == 0:
        return None

    cleaned = []
    for val in values:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Fairness input must be finite, got {val!r}")
        if fval < 0.0:
            raise ValueError(f"Fairness input cannot be negative, got {val!r}")
        cleaned.append(fval)

    total = sum(cleaned)
    if total == 0.0:
        return None

    sq_sum = sum(v * v for v in cleaned)
    return (total * total) / (n * sq_sum)
