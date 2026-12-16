"""Network topology loader and strict graph validator for multi-intersection coordination."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from traffic_streamliner.config import VALID_APPROACHES


class NetworkTopologyError(ValueError):
    """Raised when a multi-intersection topology JSON or link definition is invalid."""


# Compass movement delta per straight-through incoming approach in standard grid layout:
# X increases West->East (0 -> 1); Y increases North->South (0 -> 1).
_EXPECTED_GRID_DELTA: Dict[str, Tuple[int, int]] = {
    "W": (1, 0),   # Incoming from West travels East (+x), arriving on downstream West approach
    "E": (-1, 0),  # Incoming from East travels West (-x), arriving on downstream East approach
    "N": (0, 1),   # Incoming from North travels South (+y), arriving on downstream North approach
    "S": (0, -1),  # Incoming from South travels North (-y), arriving on downstream South approach
}


@dataclass(frozen=True)
class IntersectionNodeConfig:
    """Single signalized intersection vertex within a network topology."""

    intersection_id: str
    label: str
    grid_pos: Optional[Tuple[int, int]]
    arrival_rates_vpm: Dict[str, float]


@dataclass(frozen=True)
class DirectedLinkConfig:
    """Directed connecting link feeding downstream intersection `to_id` from `from_id`.

    Convention: `from_approach` is the incoming approach at `from_id` whose straight-through
    discharge travels onto this link and arrives at `to_id`'s `to_approach` incoming lane.
    """

    link_id: str
    from_id: str
    from_approach: str
    to_id: str
    to_approach: str
    transit_time_sec: float
    capacity_pcu: float


@dataclass(frozen=True)
class NetworkTopology:
    """Validated multi-intersection network graph supporting route connectivity queries."""

    network_name: str
    description: str
    intersections: Dict[str, IntersectionNodeConfig]
    links: Dict[str, DirectedLinkConfig]
    outbound_link_by_node_approach: Dict[Tuple[str, str], DirectedLinkConfig]
    inbound_link_by_node_approach: Dict[Tuple[str, str], DirectedLinkConfig]

    def outbound_link(self, intersection_id: str, approach: str) -> Optional[DirectedLinkConfig]:
        return self.outbound_link_by_node_approach.get((intersection_id, approach))

    def inbound_link(self, intersection_id: str, approach: str) -> Optional[DirectedLinkConfig]:
        return self.inbound_link_by_node_approach.get((intersection_id, approach))

    def intersection_ids(self) -> Tuple[str, ...]:
        return tuple(self.intersections.keys())

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "NetworkTopology":
        if not isinstance(raw, dict):
            raise NetworkTopologyError("Network topology root must be a JSON object")

        network_name = str(raw.get("network_name", "")).strip()
        if not network_name:
            raise NetworkTopologyError("network_name must be a non-empty string")
        description = str(raw.get("description", ""))

        raw_nodes = raw.get("intersections")
        if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
            raise NetworkTopologyError("Topology must contain a non-empty 'intersections' list")

        nodes: Dict[str, IntersectionNodeConfig] = {}
        seen_positions: set[Tuple[int, int]] = set()
        for idx, item in enumerate(raw_nodes):
            if not isinstance(item, dict):
                raise NetworkTopologyError(f"intersections[{idx}] must be an object")
            iid = str(item.get("id", "")).strip()
            if not iid:
                raise NetworkTopologyError(f"intersections[{idx}].id must be non-empty")
            if iid in nodes:
                raise NetworkTopologyError(f"Duplicate intersection id '{iid}'")
            label = str(item.get("label", iid))

            grid_pos: Optional[Tuple[int, int]] = None
            if "grid_pos" in item and item["grid_pos"] is not None:
                gp = item["grid_pos"]
                if (
                    not isinstance(gp, list)
                    or len(gp) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in gp)
                ):
                    raise NetworkTopologyError(f"Intersection '{iid}' grid_pos must be [int, int]")
                grid_pos = (gp[0], gp[1])
                if grid_pos in seen_positions:
                    raise NetworkTopologyError(f"Duplicate grid_pos {grid_pos} at intersection '{iid}'")
                seen_positions.add(grid_pos)

            rates_raw = item.get("arrival_rates_vpm", {})
            if not isinstance(rates_raw, dict):
                raise NetworkTopologyError(f"Intersection '{iid}' arrival_rates_vpm must be a mapping")
            rates: Dict[str, float] = {}
            for app in ("N", "S", "E", "W"):
                val = rates_raw.get(app, 0.0)
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                    raise NetworkTopologyError(
                        f"Intersection '{iid}' arrival_rates_vpm.{app} must be finite >= 0, got {val!r}"
                    )
                rates[app] = float(val)
            for k in rates_raw:
                if k not in VALID_APPROACHES:
                    raise NetworkTopologyError(
                        f"Intersection '{iid}' has unknown approach '{k}' in arrival_rates_vpm"
                    )

            nodes[iid] = IntersectionNodeConfig(
                intersection_id=iid,
                label=label,
                grid_pos=grid_pos,
                arrival_rates_vpm=rates,
            )

        raw_links = raw.get("links")
        if not isinstance(raw_links, list):
            raise NetworkTopologyError("Topology must define a 'links' list")

        links: Dict[str, DirectedLinkConfig] = {}
        outbound_map: Dict[Tuple[str, str], DirectedLinkConfig] = {}
        inbound_map: Dict[Tuple[str, str], DirectedLinkConfig] = {}

        for idx, item in enumerate(raw_links):
            if not isinstance(item, dict):
                raise NetworkTopologyError(f"links[{idx}] must be an object")
            from_id = str(item.get("from_id", "")).strip()
            to_id = str(item.get("to_id", "")).strip()
            from_app = str(item.get("from_approach", "")).strip()
            to_app = str(item.get("to_approach", "")).strip()

            if from_id not in nodes:
                raise NetworkTopologyError(f"links[{idx}] references unknown from_id '{from_id}'")
            if to_id not in nodes:
                raise NetworkTopologyError(f"links[{idx}] references unknown to_id '{to_id}'")
            if from_id == to_id:
                raise NetworkTopologyError(f"links[{idx}] self-loop on intersection '{from_id}' is invalid")
            if from_app not in VALID_APPROACHES or to_app not in VALID_APPROACHES:
                raise NetworkTopologyError(
                    f"links[{idx}] must use valid approaches in {sorted(VALID_APPROACHES)}, "
                    f"got from='{from_app}', to='{to_app}'"
                )

            # Verify straight-through straight-corridor consistency
            if from_app != to_app:
                raise NetworkTopologyError(
                    f"links[{idx}] ({from_id}:{from_app}->{to_id}:{to_app}): straight-through "
                    f"link must preserve corridor approach label (from_approach == to_approach)"
                )
            src_pos = nodes[from_id].grid_pos
            dst_pos = nodes[to_id].grid_pos
            if src_pos is not None and dst_pos is not None:
                expected_dx, expected_dy = _EXPECTED_GRID_DELTA[from_app]
                actual_delta = (dst_pos[0] - src_pos[0], dst_pos[1] - src_pos[1])
                if actual_delta != (expected_dx, expected_dy):
                    raise NetworkTopologyError(
                        f"links[{idx}] ({from_id}:{from_app}->{to_id}:{to_app}) direction mismatch: "
                        f"grid delta {actual_delta} != expected {(expected_dx, expected_dy)} for approach '{from_app}'"
                    )

            t_raw = item.get("transit_time_sec")
            c_raw = item.get("capacity_pcu")
            if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)) or not math.isfinite(float(t_raw)) or float(t_raw) <= 0.0:
                raise NetworkTopologyError(f"links[{idx}].transit_time_sec must be finite > 0, got {t_raw!r}")
            if isinstance(c_raw, bool) or not isinstance(c_raw, (int, float)) or not math.isfinite(float(c_raw)) or float(c_raw) <= 0.0:
                raise NetworkTopologyError(f"links[{idx}].capacity_pcu must be finite > 0, got {c_raw!r}")

            link_id = str(item.get("link_id", f"{from_id}:{from_app}->{to_id}:{to_app}")).strip()
            if not link_id or link_id in links:
                raise NetworkTopologyError(f"Duplicate or empty link_id '{link_id}'")
            if (from_id, from_app) in outbound_map:
                raise NetworkTopologyError(f"Duplicate outbound link from ({from_id}, {from_app})")
            if (to_id, to_app) in inbound_map:
                raise NetworkTopologyError(f"Duplicate inbound link to ({to_id}, {to_app})")

            link = DirectedLinkConfig(
                link_id=link_id,
                from_id=from_id,
                from_approach=from_app,
                to_id=to_id,
                to_approach=to_app,
                transit_time_sec=float(t_raw),
                capacity_pcu=float(c_raw),
            )
            links[link_id] = link
            outbound_map[(from_id, from_app)] = link
            inbound_map[(to_id, to_app)] = link

        return cls(
            network_name=network_name,
            description=description,
            intersections=nodes,
            links=links,
            outbound_link_by_node_approach=outbound_map,
            inbound_link_by_node_approach=inbound_map,
        )

    def validate_route(self, route: Sequence[Tuple[str, str]]) -> None:
        """Verify that a multi-intersection route is connected, valid, and strictly loop-free."""
        if not route:
            raise NetworkTopologyError("Vehicle route must contain at least one (intersection_id, approach) hop")
        visited_intersections: set[str] = set()
        for idx, (iid, app) in enumerate(route):
            if iid not in self.intersections:
                raise NetworkTopologyError(f"Route hop {idx} references unknown intersection '{iid}'")
            if app not in VALID_APPROACHES:
                raise NetworkTopologyError(f"Route hop {idx} has invalid approach '{app}'")
            if iid in visited_intersections:
                raise NetworkTopologyError(
                    f"Infinite/cyclic route detected: intersection '{iid}' visited multiple times in {route}"
                )
            visited_intersections.add(iid)
            if idx + 1 < len(route):
                next_iid, next_app = route[idx + 1]
                link = self.outbound_link(iid, app)
                if link is None or link.to_id != next_iid or link.to_approach != next_app:
                    raise NetworkTopologyError(
                        f"Disconnected route step ({iid}:{app}) -> ({next_iid}:{next_app}): no directed link"
                    )


def load_network_topology(path: Optional[Path] = None) -> NetworkTopology:
    """Load and strictly validate a network topology JSON file (defaults to configs/network_2x2.json)."""
    if path is None:
        path = Path(__file__).resolve().parents[3] / "configs" / "network_2x2.json"
    if not path.exists():
        raise NetworkTopologyError(f"Network topology file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NetworkTopologyError(f"Invalid JSON in network topology {path}: {exc}") from exc
    return NetworkTopology.from_dict(raw)
