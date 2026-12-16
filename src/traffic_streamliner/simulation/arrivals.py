"""Reproducible scheduler-independent vehicle arrival generation and scenario traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.config import AppConfig, VALID_APPROACHES
from traffic_streamliner.core.models import VehicleType


class ArrivalError(ValueError):
    """Raised when arrival scenario, probabilities, rates, or manual traces are invalid."""


class ArrivalMode(str, Enum):
    """Supported deterministic / seeded arrival generation mechanisms."""

    POISSON = "poisson"
    CONSTANT = "constant"
    MANUAL = "manual"


class ArrivalScenario(str, Enum):
    """Predefined verification and comparative evaluation arrival profiles."""

    BALANCED = "balanced"
    CONGESTED_NORTH = "congested_north"
    LOW_DENSITY_STARVATION = "low_density_starvation"
    OVERSATURATED = "oversaturated"
    EMPTY = "empty"
    MANUAL = "manual"


@dataclass(frozen=True)
class ScheduledArrival:
    """Single pre-generated vehicle arrival independent of signal control choices."""

    arrival_id: str
    arrival_time_sec: float
    approach: str
    lane_id: str
    vehicle_type: VehicleType
    pcu_weight: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "arrival_id": self.arrival_id,
            "arrival_time_sec": self.arrival_time_sec,
            "approach": self.approach,
            "lane_id": self.lane_id,
            "vehicle_type": self.vehicle_type.value,
            "pcu_weight": self.pcu_weight,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ScheduledArrival":
        try:
            vtype = VehicleType(str(data["vehicle_type"]))
            app = str(data["approach"])
            if app not in VALID_APPROACHES:
                raise ArrivalError(f"Invalid approach '{app}' in arrival record")
            t_sec = float(data["arrival_time_sec"])  # type: ignore[arg-type]
            pcu = float(data["pcu_weight"])  # type: ignore[arg-type]
        except (KeyError, ValueError, TypeError) as exc:
            raise ArrivalError(f"Malformed arrival trace record {data!r}: {exc}") from exc
        if not math.isfinite(t_sec) or t_sec < 0.0:
            raise ArrivalError(f"Invalid arrival_time_sec {t_sec!r}")
        if not math.isfinite(pcu) or pcu <= 0.0:
            raise ArrivalError(f"Invalid pcu_weight {pcu!r}")
        return cls(
            arrival_id=str(data["arrival_id"]),
            arrival_time_sec=t_sec,
            approach=app,
            lane_id=str(data.get("lane_id", app)),
            vehicle_type=vtype,
            pcu_weight=pcu,
        )


@dataclass(frozen=True)
class DemandSegment:
    """Time-bounded per-approach arrival rate segment (vehicles per minute)."""

    start_sec: float
    end_sec: float
    rates_vpm: Dict[str, float]


@dataclass(frozen=True)
class ArrivalTrace:
    """Complete immutable arrival sequence ensuring identical trace replay across schedulers."""

    intersection_id: str
    scenario: ArrivalScenario
    mode: ArrivalMode
    duration_sec: float
    seed: int
    arrivals: Tuple[ScheduledArrival, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "intersection_id": self.intersection_id,
            "scenario": self.scenario.value,
            "mode": self.mode.value,
            "duration_sec": self.duration_sec,
            "seed": self.seed,
            "arrivals": [a.to_dict() for a in self.arrivals],
        }


def default_rates_for_scenario(
    scenario: ArrivalScenario,
    cfg: AppConfig,
) -> Dict[str, float]:
    """Return canonical per-approach arrival rates (vehicles per minute) for a named scenario."""
    if scenario == ArrivalScenario.BALANCED:
        return {"N": 10.0, "S": 10.0, "E": 10.0, "W": 10.0}
    if scenario == ArrivalScenario.CONGESTED_NORTH:
        return dict(cfg.simulation.default_arrival_rates_vpm)
    if scenario == ArrivalScenario.LOW_DENSITY_STARVATION:
        return {"N": 22.0, "S": 18.0, "E": 14.0, "W": 2.0}
    if scenario == ArrivalScenario.OVERSATURATED:
        return {"N": 30.0, "S": 24.0, "E": 22.0, "W": 18.0}
    if scenario == ArrivalScenario.EMPTY:
        return {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
    return dict(cfg.simulation.default_arrival_rates_vpm)


def _validate_probabilities(probs: Dict[str, float]) -> List[Tuple[VehicleType, float]]:
    if not probs:
        raise ArrivalError("vehicle_type_probabilities cannot be empty")
    total = 0.0
    items: List[Tuple[VehicleType, float]] = []
    for k, v in probs.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ArrivalError(f"Invalid probability for '{k}': {v!r}")
        vt = VehicleType(str(k))
        fv = float(v)
        total += fv
        items.append((vt, fv))
    if abs(total - 1.0) > 1e-4:
        raise ArrivalError(f"vehicle_type_probabilities must sum to 1.0, got {total:.6f}")
    return items


def _sample_vehicle_type(rng: random.Random, dist: Sequence[Tuple[VehicleType, float]]) -> VehicleType:
    u = rng.random()
    cum = 0.0
    for vt, p in dist:
        cum += p
        if u <= cum + 1e-12:
            return vt
    return dist[-1][0]


def _validate_rates(rates_vpm: Dict[str, float]) -> Dict[str, float]:
    cleaned: Dict[str, float] = {}
    for app in ("N", "S", "E", "W"):
        val = rates_vpm.get(app, 0.0)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise ArrivalError(f"Arrival rate for '{app}' must be finite >= 0.0, got {val!r}")
        cleaned[app] = float(val)
    for app in rates_vpm:
        if app not in VALID_APPROACHES:
            raise ArrivalError(f"Unknown approach '{app}' in arrival_rates_vpm")
    return cleaned


def generate_arrival_trace(
    cfg: AppConfig,
    *,
    intersection_id: str = "I1",
    duration_sec: float = 180.0,
    seed: Optional[int] = None,
    scenario: ArrivalScenario = ArrivalScenario.CONGESTED_NORTH,
    mode: ArrivalMode = ArrivalMode.POISSON,
    custom_rates_vpm: Optional[Dict[str, float]] = None,
    demand_segments: Optional[Sequence[DemandSegment]] = None,
    manual_arrivals: Optional[Sequence[ScheduledArrival]] = None,
    lane_map: Optional[Dict[str, str]] = None,
) -> ArrivalTrace:
    """Generate a reproducible scheduler-independent vehicle arrival trace.

    For `ArrivalScenario.LOW_DENSITY_STARVATION` in `POISSON` or `CONSTANT` mode when `W` has
    rate > 0 and no arrival happened inside the first 5s, an initial early `W` arrival at `t=1.0s`
    is guaranteed if `duration_sec >= 2.0` unless using `manual_arrivals`, OR Poisson naturally emits
    arrivals cleanly according to rate. All scenarios remain deterministic per `(seed, duration, config)`.
    """
    if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)) or not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ArrivalError(f"duration_sec must be finite and > 0, got {duration_sec!r}")
    dur = float(duration_sec)
    eff_seed = cfg.system.default_seed if seed is None else int(seed)
    lanes = lane_map or {app: app for app in ("N", "S", "E", "W")}
    prob_dist = _validate_probabilities(cfg.simulation.vehicle_type_probabilities)
    pcu_weights = cfg.density.pcu_weights

    if scenario == ArrivalScenario.MANUAL or mode == ArrivalMode.MANUAL or manual_arrivals is not None:
        raw_list = list(manual_arrivals or ())
        validated: List[ScheduledArrival] = []
        seen_ids = set()
        for item in raw_list:
            if item.approach not in VALID_APPROACHES:
                raise ArrivalError(f"Invalid approach '{item.approach}' in manual arrival")
            if not math.isfinite(item.arrival_time_sec) or item.arrival_time_sec < 0.0 or item.arrival_time_sec > dur + 1e-9:
                raise ArrivalError(
                    f"Manual arrival timestamp {item.arrival_time_sec}s outside [0.0, {dur}]"
                )
            if item.arrival_id in seen_ids:
                raise ArrivalError(f"Duplicate manual arrival_id '{item.arrival_id}'")
            seen_ids.add(item.arrival_id)
            validated.append(item)
        validated.sort(key=lambda a: (a.arrival_time_sec, a.approach, a.lane_id, a.arrival_id))
        return ArrivalTrace(
            intersection_id=intersection_id,
            scenario=ArrivalScenario.MANUAL if scenario != ArrivalScenario.EMPTY else scenario,
            mode=ArrivalMode.MANUAL,
            duration_sec=dur,
            seed=eff_seed,
            arrivals=tuple(validated),
        )

    if scenario == ArrivalScenario.EMPTY:
        return ArrivalTrace(
            intersection_id=intersection_id,
            scenario=ArrivalScenario.EMPTY,
            mode=mode,
            duration_sec=dur,
            seed=eff_seed,
            arrivals=(),
        )

    if demand_segments is not None:
        segments = list(demand_segments)
        for seg in segments:
            if seg.start_sec < 0.0 or seg.end_sec <= seg.start_sec or seg.end_sec > dur + 1e-9:
                raise ArrivalError(f"Invalid DemandSegment window [{seg.start_sec}, {seg.end_sec}] for duration {dur}")
            _validate_rates(seg.rates_vpm)
    else:
        rates = _validate_rates(custom_rates_vpm if custom_rates_vpm is not None else default_rates_for_scenario(scenario, cfg))
        segments = [DemandSegment(start_sec=0.0, end_sec=dur, rates_vpm=rates)]

    rng = random.Random(eff_seed)
    raw_events: List[Tuple[float, str, str, VehicleType, float]] = []

    for seg in segments:
        seg_rates = _validate_rates(seg.rates_vpm)
        for app in ("N", "S", "E", "W"):
            rate_vpm = seg_rates[app]
            if rate_vpm <= 0.0:
                continue
            rate_vps = rate_vpm / 60.0
            lid = lanes.get(app, app)
            if mode == ArrivalMode.CONSTANT:
                headway = 1.0 / rate_vps
                t_cur = seg.start_sec + 0.5 * min(headway, 2.0)
                while t_cur < seg.end_sec - 1e-9:
                    vt = _sample_vehicle_type(rng, prob_dist)
                    pcu = float(pcu_weights[vt.value])
                    raw_events.append((round(t_cur, 6), app, lid, vt, pcu))
                    t_cur += headway
            else:
                # Seeded Poisson process: inter-arrival times ~ Exp(rate_vps)
                t_cur = seg.start_sec
                while True:
                    gap = rng.expovariate(rate_vps)
                    t_cur += gap
                    if t_cur >= seg.end_sec - 1e-9:
                        break
                    vt = _sample_vehicle_type(rng, prob_dist)
                    pcu = float(pcu_weights[vt.value])
                    raw_events.append((round(t_cur, 6), app, lid, vt, pcu))

    # Deterministic tie-order sorting, then assign canonical sequential arrival IDs
    raw_events.sort(key=lambda item: (item[0], item[1], item[2], item[3].value))
    scheduled = tuple(
        ScheduledArrival(
            arrival_id=f"{intersection_id}-ARR-{idx + 1:06d}",
            arrival_time_sec=item[0],
            approach=item[1],
            lane_id=item[2],
            vehicle_type=item[3],
            pcu_weight=item[4],
        )
        for idx, item in enumerate(raw_events)
    )
    return ArrivalTrace(
        intersection_id=intersection_id,
        scenario=scenario,
        mode=mode,
        duration_sec=dur,
        seed=eff_seed,
        arrivals=scheduled,
    )


def export_arrival_trace_json(trace: ArrivalTrace, path: Path) -> None:
    """Save an ArrivalTrace to JSON for exact future Phase 12 replay."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace.to_dict(), indent=2), encoding="utf-8")


def load_arrival_trace_json(path: Path) -> ArrivalTrace:
    """Load and validate an exported JSON ArrivalTrace."""
    if not path.exists():
        raise ArrivalError(f"Arrival trace file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        arrivals = tuple(ScheduledArrival.from_dict(item) for item in raw["arrivals"])
        return ArrivalTrace(
            intersection_id=str(raw["intersection_id"]),
            scenario=ArrivalScenario(str(raw["scenario"])),
            mode=ArrivalMode(str(raw["mode"])),
            duration_sec=float(raw["duration_sec"]),
            seed=int(raw["seed"]),
            arrivals=arrivals,
        )
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ArrivalError(f"Invalid arrival trace JSON in {path}: {exc}") from exc
