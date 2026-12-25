"""Descriptive statistics, qualified confidence intervals, and paired algorithm comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Sequence

# Exact two-sided Student's t critical values (alpha = 0.05, 95% CI) for df = 1..30
_T_CRIT_95: Dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}


def t_critical_95(df: int) -> float:
    """Return 95% two-sided t critical value (exact for df<=30, normal approximation above)."""
    if df <= 0:
        raise ValueError("Degrees of freedom must be positive")
    return _T_CRIT_95.get(df, 1.959963984540054)


def _extract_finite(values: Sequence[Optional[float]]) -> List[float]:
    clean: List[float] = []
    for v in values:
        if v is None or isinstance(v, bool):
            continue
        f = float(v)
        if math.isfinite(f):
            clean.append(f)
    return clean


@dataclass(frozen=True)
class SampleSummary:
    """Summary statistics explicitly distinguishing sample availability from true zeros."""

    total_n: int
    available_n: int
    mean: Optional[float]
    std: Optional[float]
    median: Optional[float]
    min_val: Optional[float]
    max_val: Optional[float]
    ci95_halfwidth: Optional[float]
    ci95_low: Optional[float]
    ci95_high: Optional[float]
    ci_note: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def summarize_samples(values: Sequence[Optional[float]]) -> SampleSummary:
    """Compute mean, sample SD (ddof=1), median, min/max, and qualified 95% t-CI."""
    total_n = len(values)
    clean = _extract_finite(values)
    n = len(clean)
    if n == 0:
        return SampleSummary(
            total_n=total_n,
            available_n=0,
            mean=None,
            std=None,
            median=None,
            min_val=None,
            max_val=None,
            ci95_halfwidth=None,
            ci95_low=None,
            ci95_high=None,
            ci_note="Unavailable across all seeds.",
        )

    ordered = sorted(clean)
    mean_v = sum(clean) / n
    if n % 2 == 1:
        med_v = ordered[n // 2]
    else:
        med_v = 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])

    if n < 2:
        return SampleSummary(
            total_n=total_n,
            available_n=n,
            mean=round(mean_v, 6),
            std=None,
            median=round(med_v, 6),
            min_val=round(ordered[0], 6),
            max_val=round(ordered[-1], 6),
            ci95_halfwidth=None,
            ci95_low=None,
            ci95_high=None,
            ci_note=f"Insufficient sample count (n={n}) for SD or CI.",
        )

    var_v = sum((x - mean_v) ** 2 for x in clean) / (n - 1)
    std_v = math.sqrt(max(0.0, var_v))
    se = std_v / math.sqrt(n)
    half = t_critical_95(n - 1) * se
    note = (
        f"Exploratory 95% Student-t CI (n={n}, df={n - 1}); interpret cautiously with small seed count."
        if n < 10
        else f"95% Student-t CI (n={n}, df={n - 1})."
    )
    return SampleSummary(
        total_n=total_n,
        available_n=n,
        mean=round(mean_v, 6),
        std=round(std_v, 6),
        median=round(med_v, 6),
        min_val=round(ordered[0], 6),
        max_val=round(ordered[-1], 6),
        ci95_halfwidth=round(half, 6),
        ci95_low=round(mean_v - half, 6),
        ci95_high=round(mean_v + half, 6),
        ci_note=note,
    )


@dataclass(frozen=True)
class PairedComparisonSummary:
    """Paired identical-seed difference & mathematically valid percentage change vs baseline."""

    paired_n: int
    candidate_mean: Optional[float]
    baseline_mean: Optional[float]
    mean_diff: Optional[float]
    std_diff: Optional[float]
    ci95_diff_halfwidth: Optional[float]
    pct_improvement_vs_baseline: Optional[float]
    lower_is_better: bool
    validity_note: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def paired_comparison(
    candidate_by_seed: Dict[int, Optional[float]],
    baseline_by_seed: Dict[int, Optional[float]],
    *,
    lower_is_better: bool = True,
) -> PairedComparisonSummary:
    """Compare identical-seed pairs cleanly; omit % change when baseline mean <= 1e-9."""
    common_seeds = sorted(set(candidate_by_seed.keys()) & set(baseline_by_seed.keys()))
    pairs: List[tuple[float, float]] = []
    for sd in common_seeds:
        c_val = candidate_by_seed[sd]
        b_val = baseline_by_seed[sd]
        if c_val is None or b_val is None or isinstance(c_val, bool) or isinstance(b_val, bool):
            continue
        cf, bf = float(c_val), float(b_val)
        if math.isfinite(cf) and math.isfinite(bf):
            pairs.append((cf, bf))

    n = len(pairs)
    if n == 0:
        return PairedComparisonSummary(
            paired_n=0,
            candidate_mean=None,
            baseline_mean=None,
            mean_diff=None,
            std_diff=None,
            ci95_diff_halfwidth=None,
            pct_improvement_vs_baseline=None,
            lower_is_better=lower_is_better,
            validity_note="No valid paired observations across identical seeds.",
        )

    c_mean = sum(c for c, _ in pairs) / n
    b_mean = sum(b for _, b in pairs) / n
    diffs = [c - b for c, b in pairs]
    d_mean = sum(diffs) / n
    d_std: Optional[float] = None
    d_half: Optional[float] = None
    if n >= 2:
        d_var = sum((d - d_mean) ** 2 for d in diffs) / (n - 1)
        d_std = math.sqrt(max(0.0, d_var))
        d_half = t_critical_95(n - 1) * (d_std / math.sqrt(n))

    if abs(b_mean) <= 1e-9:
        pct_imp = None
        note = "Percentage improvement undefined because baseline mean is zero."
    elif b_mean < 0.0:
        pct_imp = None
        note = "Percentage improvement omitted for negative baseline mean."
    else:
        raw_imp = ((b_mean - c_mean) / b_mean) * 100.0 if lower_is_better else ((c_mean - b_mean) / b_mean) * 100.0
        pct_imp = round(raw_imp, 4)
        note = (
            f"Paired mean across n={n} identical traces (positive = improvement for "
            f"{'lower' if lower_is_better else 'higher'} is better)."
        )

    return PairedComparisonSummary(
        paired_n=n,
        candidate_mean=round(c_mean, 6),
        baseline_mean=round(b_mean, 6),
        mean_diff=round(d_mean, 6),
        std_diff=round(d_std, 6) if d_std is not None else None,
        ci95_diff_halfwidth=round(d_half, 6) if d_half is not None else None,
        pct_improvement_vs_baseline=pct_imp,
        lower_is_better=lower_is_better,
        validity_note=note,
    )
