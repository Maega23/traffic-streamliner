"""Scheduler-independent network arrival and acyclic route generation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.config import AppConfig
from traffic_streamliner.core.models import VehicleType
from traffic_streamliner.simulation.arrivals import ArrivalMode, _sample_vehicle_type, _validate_probabilities
from traffic_streamliner.simulation.network_topology import NetworkTopology, NetworkTopologyError


class NetworkArrivalError(ValueError):
    """Raised when network scenarios, arrivals, or manual routes are invalid."""


class NetworkScenario(str, Enum):
    """Deterministic multi-intersection test & comparison scenarios (Section 13)."""

    BALANCED = "balanced"
    CONGESTED_DOWNSTREAM = "congested_downstream"
    SPILLBACK = "spillback"
    PLATOON = "platoon"
    STARVATION = "starvation"
    OVERSATURATED = "oversaturated"
    EMPTY = "empty"
    MANUAL = "manual"
    SIMULTANEOUS_TRANSFER = "simultaneous_transfer"


@dataclass(frozen=True)
class NetworkScheduledArrival:
    """Single external network entry event retaining globally unique ID and loop-free route."""

    vehicle_id: str
    arrival_time_sec: float
    vehicle_type: VehicleType
    pcu_weight: float
    route: Tuple[Tuple[str, str], ...]

    @property
    def entry_intersection_id(self) -> str:
        return self.route[0][0]

    @property
    def entry_approach(self) -> str:
        return self.route[0][1]

    def to_dict(self) -> Dict[str, object]:
        return {
            "vehicle_id": self.vehicle_id,
            "arrival_time_sec": self.arrival_time_sec,
            "vehicle_type": self.vehicle_type.value,
            "pcu_weight": self.pcu_weight,
            "route": [[iid, app] for iid, app in self.route],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "NetworkScheduledArrival":
        try:
            vt = VehicleType(str(raw["vehicle_type"]))
            route = tuple((str(pair[0]), str(pair[1])) for pair in raw["route"])  # type: ignore[index,union-attr]
            t_sec = float(raw["arrival_time_sec"])  # type: ignore[arg-type]
            pcu = float(raw["pcu_weight"])  # type: ignore[arg-type]
            vid = str(raw["vehicle_id"])
        except (KeyError, ValueError, TypeError) as exc:
            raise NetworkArrivalError(f"Malformed network arrival {raw!r}: {exc}") from exc
        if not vid or not route or not math.isfinite(t_sec) or t_sec < 0.0 or not math.isfinite(pcu) or pcu <= 0.0:
            raise NetworkArrivalError(f"Invalid network arrival fields in {raw!r}")
        return cls(
            vehicle_id=vid,
            arrival_time_sec=t_sec,
            vehicle_type=vt,
            pcu_weight=pcu,
            route=route,
        )


@dataclass(frozen=True)
class NetworkArrivalTrace:
    """Immutable external arrival & route trace guaranteeing identical inputs across algorithms."""

    network_name: str
    scenario: NetworkScenario
    mode: ArrivalMode
    duration_sec: float
    seed: int
    through_probability: float
    arrivals: Tuple[NetworkScheduledArrival, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "network_name": self.network_name,
            "scenario": self.scenario.value,
            "mode": self.mode.value,
            "duration_sec": self.duration_sec,
            "seed": self.seed,
            "through_probability": self.through_probability,
            "arrivals": [a.to_dict() for a in self.arrivals],
        }


def _scenario_entry_rates(
    topology: NetworkTopology,
    scenario: NetworkScenario,
) -> Dict[Tuple[str, str], float]:
    """Return external arrival rates (vpm) keyed by `(intersection_id, approach)`."""
    if scenario == NetworkScenario.EMPTY:
        return {}
    if scenario == NetworkScenario.BALANCED:
        # Uniform perimeter inflow across outer boundary corridors
        return {
            (iid, app): (10.0 if topology.inbound_link(iid, app) is None else 2.0)
            for iid in topology.intersection_ids()
            for app in ("N", "S", "E", "W")
        }
    if scenario == NetworkScenario.CONGESTED_DOWNSTREAM:
        # Heavy entry toward I2 (W corridor from I1->I2 plus local heavy I2 demand)
        rates = {
            (iid, app): 4.0
            for iid in topology.intersection_ids()
            for app in ("N", "S", "E", "W")
        }
        rates[("I1", "W")] = 22.0
        rates[("I2", "N")] = 20.0
        rates[("I2", "E")] = 18.0
        return rates
    if scenario == NetworkScenario.SPILLBACK:
        # Heavy I1->I2 stream combined with heavy cross traffic at I2 to back up the connecting link
        rates: Dict[Tuple[str, str], float] = {}
        rates[("I1", "W")] = 28.0
        rates[("I2", "N")] = 24.0
        rates[("I2", "S")] = 22.0
        rates[("I2", "E")] = 16.0
        rates[("I3", "S")] = 6.0
        rates[("I4", "E")] = 6.0
        return rates
    if scenario == NetworkScenario.PLATOON:
        # Structured arrival platoons from I1:W -> I2:W and I3:W -> I4:W
        return {
            ("I1", "W"): 18.0,
            ("I1", "N"): 8.0,
            ("I3", "W"): 16.0,
            ("I2", "N"): 6.0,
            ("I4", "E"): 6.0,
        }
    if scenario == NetworkScenario.STARVATION:
        # Heavy N/S/E at I2 plus heavy N at I1 while I1:E has sparse 1.5 vpm demand
        return {
            ("I1", "N"): 22.0,
            ("I1", "W"): 18.0,
            ("I1", "S"): 16.0,
            ("I1", "E"): 1.5,
            ("I2", "N"): 18.0,
            ("I2", "E"): 14.0,
            ("I3", "S"): 12.0,
            ("I4", "E"): 12.0,
        }
    if scenario == NetworkScenario.OVERSATURATED:
        return {
            (iid, app): (24.0 if topology.inbound_link(iid, app) is None else 10.0)
            for iid in topology.intersection_ids()
            for app in ("N", "S", "E", "W")
        }
    # Default from topology JSON
    return {
        (iid, app): node.arrival_rates_vpm[app]
        for iid, node in topology.intersections.items()
        for app in ("N", "S", "E", "W")
    }


def generate_network_arrival_trace(
    cfg: AppConfig,
    topology: NetworkTopology,
    *,
    duration_sec: float = 180.0,
    seed: Optional[int] = None,
    scenario: NetworkScenario = NetworkScenario.BALANCED,
    mode: ArrivalMode = ArrivalMode.POISSON,
    through_probability: float = 0.70,
    manual_arrivals: Optional[Sequence[NetworkScheduledArrival]] = None,
) -> NetworkArrivalTrace:
    """Generate a reproducible scheduler-independent NetworkArrivalTrace for `topology`."""
    if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)) or not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise NetworkArrivalError(f"duration_sec must be finite and > 0, got {duration_sec!r}")
    if isinstance(through_probability, bool) or not isinstance(through_probability, (int, float)) or not (0.0 <= float(through_probability) <= 1.0):
        raise NetworkArrivalError(f"through_probability must be in [0, 1], got {through_probability!r}")

    dur = float(duration_sec)
    eff_seed = cfg.system.default_seed if seed is None else int(seed)
    prob_dist = _validate_probabilities(cfg.simulation.vehicle_type_probabilities)
    pcu_weights = cfg.density.pcu_weights

    if scenario == NetworkScenario.MANUAL or mode == ArrivalMode.MANUAL or manual_arrivals is not None:
        raw_list = list(manual_arrivals or ())
        seen_ids: set[str] = set()
        for arr in raw_list:
            if arr.vehicle_id in seen_ids:
                raise NetworkArrivalError(f"Duplicate vehicle_id '{arr.vehicle_id}' in manual arrivals")
            seen_ids.add(arr.vehicle_id)
            if arr.arrival_time_sec < 0.0 or arr.arrival_time_sec > dur + 1e-9:
                raise NetworkArrivalError(f"Manual arrival {arr.vehicle_id} time {arr.arrival_time_sec} outside [0, {dur}]")
            try:
                topology.validate_route(arr.route)
            except NetworkTopologyError as exc:
                raise NetworkArrivalError(f"Invalid route for vehicle '{arr.vehicle_id}': {exc}") from exc

        ordered = tuple(sorted(raw_list, key=lambda a: (a.arrival_time_sec, a.entry_intersection_id, a.entry_approach, a.vehicle_id)))
        return NetworkArrivalTrace(
            network_name=topology.network_name,
            scenario=NetworkScenario.MANUAL if scenario != NetworkScenario.SIMULTANEOUS_TRANSFER else scenario,
            mode=ArrivalMode.MANUAL,
            duration_sec=dur,
            seed=eff_seed,
            through_probability=float(through_probability),
            arrivals=ordered,
        )

    if scenario == NetworkScenario.EMPTY:
        return NetworkArrivalTrace(
            network_name=topology.network_name,
            scenario=NetworkScenario.EMPTY,
            mode=mode,
            duration_sec=dur,
            seed=eff_seed,
            through_probability=float(through_probability),
            arrivals=(),
        )

    rng = random.Random(eff_seed)
    raw_items: List[Tuple[float, VehicleType, float, Tuple[Tuple[str, str], ...]]] = []

    if scenario == NetworkScenario.PLATOON:
        # Deterministic bursts at t=2, 32, 62... feeding I1:W -> I2:W and background cross traffic
        burst_times = [float(b) for b in range(2, int(dur), 30)]
        for bt in burst_times:
            for offset in (0.0, 1.0, 2.0, 3.0):
                t_a = bt + offset
                if t_a < dur - 1e-9:
                    raw_items.append((t_a, VehicleType.CAR, float(pcu_weights["car"]), (("I1", "W"), ("I2", "W"))))
        # Add modest seeded cross demand
        rates = {("I2", "N"): 8.0, ("I1", "N"): 6.0, ("I3", "W"): 8.0, ("I4", "E"): 6.0}
    elif scenario == NetworkScenario.SIMULTANEOUS_TRANSFER:
        # Exact simultaneous arrivals creating competing transfers onto I2:N / I2:W link ends at same instant
        for idx_t in (1.0, 1.0, 2.0, 20.0):
            pass
        fixed_events = [
            (1.0, VehicleType.CAR, (("I1", "W"), ("I2", "W"))),
            (1.0, VehicleType.CAR, (("I2", "N"), ("I4", "N"))),
            (1.0, VehicleType.BUS, (("I1", "N"), ("I3", "N"))),
            (1.0, VehicleType.CAR, (("I4", "E"), ("I3", "E"))),
            (15.0, VehicleType.CAR, (("I1", "W"), ("I2", "W"))),
            (15.0, VehicleType.CAR, (("I3", "S"), ("I1", "S"))),
        ]
        for t_a, vt, rt in fixed_events:
            if t_a < dur - 1e-9:
                topology.validate_route(rt)
                raw_items.append((t_a, vt, float(pcu_weights[vt.value]), rt))
        rates = {}
    else:
        rates = _scenario_entry_rates(topology, scenario)

    eff_through = 1.0 if scenario == NetworkScenario.SPILLBACK else float(through_probability)

    for (iid, app) in sorted(rates.keys()):
        rate_vpm = rates[(iid, app)]
        if rate_vpm <= 0.0:
            continue
        rate_vps = rate_vpm / 60.0
        outbound = topology.outbound_link(iid, app)

        def _make_route() -> Tuple[Tuple[str, str], ...]:
            if outbound is not None and rng.random() < eff_through:
                rt = ((iid, app), (outbound.to_id, outbound.to_approach))
            else:
                rt = ((iid, app),)
            topology.validate_route(rt)
            return rt

        if mode == ArrivalMode.CONSTANT:
            hw = 1.0 / rate_vps
            t_cur = 0.5 * min(hw, 2.0)
            while t_cur < dur - 1e-9:
                vt = _sample_vehicle_type(rng, prob_dist)
                raw_items.append((round(t_cur, 6), vt, float(pcu_weights[vt.value]), _make_route()))
                t_cur += hw
        else:
            t_cur = 0.0
            while True:
                t_cur += rng.expovariate(rate_vps)
                if t_cur >= dur - 1e-9:
                    break
                vt = _sample_vehicle_type(rng, prob_dist)
                raw_items.append((round(t_cur, 6), vt, float(pcu_weights[vt.value]), _make_route()))

    raw_items.sort(key=lambda it: (it[0], it[3][0][0], it[3][0][1], it[1].value, len(it[3])))
    scheduled = tuple(
        NetworkScheduledArrival(
            vehicle_id=f"{topology.network_name.upper()}-{idx + 1:06d}",
            arrival_time_sec=it[0],
            vehicle_type=it[1],
            pcu_weight=it[2],
            route=it[3],
        )
        for idx, it in enumerate(raw_items)
    )
    return NetworkArrivalTrace(
        network_name=topology.network_name,
        scenario=scenario,
        mode=mode,
        duration_sec=dur,
        seed=eff_seed,
        through_probability=eff_through,
        arrivals=scheduled,
    )


def export_network_trace_json(trace: NetworkArrivalTrace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace.to_dict(), indent=2), encoding="utf-8")


def load_network_trace_json(path: Path, topology: Optional[NetworkTopology] = None) -> NetworkArrivalTrace:
    if not path.exists():
        raise NetworkArrivalError(f"Network arrival trace not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        arrivals = tuple(NetworkScheduledArrival.from_dict(item) for item in raw["arrivals"])
        if topology is not None:
            for arr in arrivals:
                topology.validate_route(arr.route)
        return NetworkArrivalTrace(
            network_name=str(raw["network_name"]),
            scenario=NetworkScenario(str(raw["scenario"])),
            mode=ArrivalMode(str(raw["mode"])),
            duration_sec=float(raw["duration_sec"]),
            seed=int(raw["seed"]),
            through_probability=float(raw.get("through_probability", 0.7)),
            arrivals=arrivals,
        )
    except (KeyError, ValueError, TypeError, json.JSONDecodeError, NetworkTopologyError) as exc:
        raise NetworkArrivalError(f"Invalid network arrival trace in {path}: {exc}") from exc
