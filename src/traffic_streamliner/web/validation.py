"""Strict request validation and safety limits for the Flask REST API."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm
from traffic_streamliner.simulation.arrivals import ArrivalScenario
from traffic_streamliner.simulation.network_arrivals import NetworkScenario
from traffic_streamliner.simulation.network_topology import NetworkTopology, NetworkTopologyError

VALID_RUN_TYPES = {"single_intersection", "multi_intersection"}
VALID_ALGORITHMS = {a.value for a in SchedulingAlgorithm}
VALID_SINGLE_SCENARIOS = {s.value for s in ArrivalScenario if s != ArrivalScenario.MANUAL}
VALID_NETWORK_SCENARIOS = {s.value for s in NetworkScenario if s != NetworkScenario.MANUAL}
VALID_PHASE_PLANS = {p.value for p in PhasePlanType}
VALID_APPROACH_SET = {"N", "S", "E", "W"}
SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ApiValidationError(ValueError):
    """HTTP 400 validation failure for malformed or out-of-range client inputs."""

    def __init__(self, message: str, *, code: str = "validation_error", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class ApiNotFoundError(LookupError):
    """HTTP 404 when a requested run, trace, comparison, or resource does not exist."""


class ApiConflictError(RuntimeError):
    """HTTP 409 when an operation violates session lifecycle state or concurrency rules."""


class ApiPayloadTooLargeError(ValueError):
    """HTTP 413 when request size or requested work exceeds configured backend limits."""


@dataclass(frozen=True)
class BackendLimits:
    """Configurable safety bounds protecting the local backend server."""

    max_duration_sec: float = 3600.0
    min_tick_dt_sec: float = 0.05
    max_tick_dt_sec: float = 10.0
    min_observation_interval_sec: float = 0.25
    max_observation_interval_sec: float = 60.0
    max_active_sessions: int = 8
    max_page_limit: int = 500
    max_step_calls_per_request: int = 200
    max_request_bytes: int = 1_048_576  # 1 MiB


def _check_finite_number(val: Any, name: str, *, min_val: Optional[float] = None, max_val: Optional[float] = None, exclusive_min: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ApiValidationError(f"'{name}' must be a finite number", details={"field": name})
    num = float(val)
    if min_val is not None:
        if (exclusive_min and num <= min_val) or (not exclusive_min and num < min_val):
            op = ">" if exclusive_min else ">="
            raise ApiValidationError(f"'{name}' must be {op} {min_val}", details={"field": name})
    if max_val is not None and num > max_val:
        raise ApiValidationError(f"'{name}' must be <= {max_val}", details={"field": name})
    return num


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ApiValidationError(f"'{name}' must be a boolean", details={"field": name})
    return val


def validate_identifier(raw: Any, name: str) -> str:
    s = str(raw or "").strip()
    if not SAFE_ID_PATTERN.match(s):
        raise ApiValidationError(
            f"Invalid {name}: must match ^[A-Za-z0-9_-]{{1,64}}$",
            details={"field": name},
        )
    return s


def validate_safe_filename(raw: str, default_ext: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not clean or ".." in clean:
        clean = "traffic_streamliner_export"
    if not clean.endswith(f".{default_ext}"):
        clean = f"{clean}.{default_ext}"
    return clean


def validate_create_run_payload(
    payload: Any,
    default_cfg: Any,
    default_topology: NetworkTopology,
    limits: BackendLimits,
) -> Dict[str, Any]:
    """Validate `POST /api/v1/runs` body cleanly and apply safe defaults."""
    if not isinstance(payload, dict):
        raise ApiValidationError("Request body must be a JSON object")

    run_type = str(payload.get("run_type", "single_intersection")).strip()
    if run_type not in VALID_RUN_TYPES:
        raise ApiValidationError(
            f"Unsupported run_type '{run_type}'. Allowed: {sorted(VALID_RUN_TYPES)}",
            details={"field": "run_type"},
        )

    algo_str = str(payload.get("algorithm", payload.get("scheduler", default_cfg.scheduling.default_algorithm.value))).strip()
    if algo_str not in VALID_ALGORITHMS:
        raise ApiValidationError(
            f"Unsupported scheduling algorithm '{algo_str}'. Allowed: {sorted(VALID_ALGORITHMS)}",
            details={"field": "algorithm"},
        )

    phase_plan_str = str(payload.get("phase_plan", default_cfg.signal_control.phase_plan.value)).strip()
    if phase_plan_str not in VALID_PHASE_PLANS:
        raise ApiValidationError(
            f"Unsupported phase_plan '{phase_plan_str}'. Allowed: {sorted(VALID_PHASE_PLANS)}",
            details={"field": "phase_plan"},
        )

    default_scen = "congested_north" if run_type == "single_intersection" else "spillback"
    scenario_str = str(payload.get("scenario", default_scen)).strip()
    allowed_scens = VALID_SINGLE_SCENARIOS if run_type == "single_intersection" else VALID_NETWORK_SCENARIOS
    if scenario_str not in allowed_scens:
        raise ApiValidationError(
            f"Unsupported scenario '{scenario_str}' for {run_type}. Allowed: {sorted(allowed_scens)}",
            details={"field": "scenario"},
        )

    duration_sec = _check_finite_number(
        payload.get("duration_sec", 180.0), "duration_sec", min_val=1.0, max_val=limits.max_duration_sec
    )
    tick_dt_sec = _check_finite_number(
        payload.get("tick_dt_sec", default_cfg.simulation.tick_dt_sec),
        "tick_dt_sec",
        min_val=limits.min_tick_dt_sec,
        max_val=limits.max_tick_dt_sec,
    )
    adaptive_interval_sec = _check_finite_number(
        payload.get("adaptive_decision_interval_sec", default_cfg.simulation.adaptive_decision_interval_sec),
        "adaptive_decision_interval_sec",
        min_val=0.1,
        max_val=60.0,
    )
    obs_interval_sec = _check_finite_number(
        payload.get("observation_interval_sec", 1.0),
        "observation_interval_sec",
        min_val=limits.min_observation_interval_sec,
        max_val=limits.max_observation_interval_sec,
    )

    raw_seed = payload.get("seed", default_cfg.system.default_seed)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ApiValidationError("'seed' must be an integer", details={"field": "seed"})
    seed = int(raw_seed)
    if seed < 0 or seed > 2_147_483_647:
        raise ApiValidationError("'seed' must be within [0, 2147483647]", details={"field": "seed"})

    starvation_enabled = _check_bool(
        payload.get("starvation_enabled", default_cfg.starvation.enabled), "starvation_enabled"
    )
    coordination_enabled = _check_bool(
        payload.get("coordination_enabled", default_cfg.coordination.enabled if run_type == "multi_intersection" else False),
        "coordination_enabled",
    )
    spillback_aware = _check_bool(
        payload.get("spillback_aware", coordination_enabled),
        "spillback_aware",
    )
    green_wave_enabled = _check_bool(
        payload.get("green_wave_enabled", coordination_enabled),
        "green_wave_enabled",
    )

    lane_cap_pcu = _check_finite_number(
        payload.get("lane_capacity_pcu", default_cfg.density.default_lane_capacity_pcu),
        "lane_capacity_pcu",
        min_val=0.0,
        exclusive_min=True,
        max_val=500.0,
    )
    sat_flow = _check_finite_number(
        payload.get("saturation_flow_pcu_per_sec", default_cfg.simulation.saturation_flow_pcu_per_sec),
        "saturation_flow_pcu_per_sec",
        min_val=0.0,
        exclusive_min=True,
        max_val=20.0,
    )

    custom_rates: Optional[Dict[str, float]] = None
    if payload.get("custom_rates_vpm") is not None:
        raw_rates = payload["custom_rates_vpm"]
        if not isinstance(raw_rates, dict):
            raise ApiValidationError("'custom_rates_vpm' must be an object mapping N/S/E/W to rates")
        custom_rates = {}
        for k, v in raw_rates.items():
            if k not in VALID_APPROACH_SET:
                raise ApiValidationError(f"Unknown approach '{k}' in custom_rates_vpm")
            custom_rates[k] = _check_finite_number(v, f"custom_rates_vpm.{k}", min_val=0.0, max_val=240.0)

    topology_obj = default_topology
    if payload.get("network_topology") is not None:
        if run_type != "multi_intersection":
            raise ApiValidationError("'network_topology' is only valid when run_type is 'multi_intersection'")
        raw_topo = payload["network_topology"]
        if not isinstance(raw_topo, dict):
            raise ApiValidationError("'network_topology' must be a JSON object (filesystem paths are not accepted)")
        try:
            topology_obj = NetworkTopology.from_dict(raw_topo)
        except NetworkTopologyError as exc:
            raise ApiValidationError(f"Invalid network_topology: {exc}", details={"field": "network_topology"}) from exc

    through_prob = _check_finite_number(payload.get("through_probability", 0.70), "through_probability", min_val=0.0, max_val=1.0)
    auto_start = _check_bool(payload.get("auto_start", False), "auto_start")

    return {
        "run_type": run_type,
        "algorithm": SchedulingAlgorithm(algo_str),
        "phase_plan": PhasePlanType(phase_plan_str),
        "scenario": scenario_str,
        "duration_sec": duration_sec,
        "tick_dt_sec": tick_dt_sec,
        "adaptive_decision_interval_sec": adaptive_interval_sec,
        "observation_interval_sec": obs_interval_sec,
        "seed": seed,
        "starvation_enabled": starvation_enabled,
        "coordination_enabled": coordination_enabled,
        "spillback_aware": spillback_aware,
        "green_wave_enabled": green_wave_enabled,
        "lane_capacity_pcu": lane_cap_pcu,
        "saturation_flow_pcu_per_sec": sat_flow,
        "custom_rates_vpm": custom_rates,
        "network_topology": topology_obj,
        "through_probability": through_prob,
        "auto_start": auto_start,
    }


def validate_step_payload(
    payload: Any,
    *,
    default_dt: float,
    valid_phase_ids: set[str],
    valid_intersection_ids: set[str],
    limits: BackendLimits,
) -> Dict[str, Any]:
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ApiValidationError("Step body must be a JSON object")
    steps = payload.get("steps", 1)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > limits.max_step_calls_per_request:
        raise ApiValidationError(
            f"'steps' must be an integer in [1, {limits.max_step_calls_per_request}]",
            details={"field": "steps"},
        )
    dt_sec = _check_finite_number(
        payload.get("dt_sec", default_dt),
        "dt_sec",
        min_val=limits.min_tick_dt_sec,
        max_val=limits.max_tick_dt_sec,
    )
    blocked_by_iid: Optional[Dict[str, List[str]]] = None
    if payload.get("blocked_phases_by_intersection") is not None:
        raw_blk = payload["blocked_phases_by_intersection"]
        if not isinstance(raw_blk, dict):
            raise ApiValidationError("'blocked_phases_by_intersection' must be an object")
        blocked_by_iid = {}
        for iid, plist in raw_blk.items():
            if iid not in valid_intersection_ids:
                raise ApiValidationError(f"Unknown intersection '{iid}' in blocked_phases_by_intersection")
            if not isinstance(plist, list):
                raise ApiValidationError(f"blocked_phases_by_intersection.{iid} must be a list of phase IDs")
            for pid in plist:
                if pid not in valid_phase_ids:
                    raise ApiValidationError(f"Unknown phase '{pid}' for intersection '{iid}'")
            blocked_by_iid[iid] = [str(p) for p in plist]
    elif payload.get("blocked_phases") is not None:
        raw_list = payload["blocked_phases"]
        if not isinstance(raw_list, list):
            raise ApiValidationError("'blocked_phases' must be a list of phase IDs")
        for pid in raw_list:
            if pid not in valid_phase_ids:
                raise ApiValidationError(f"Unknown phase '{pid}' in blocked_phases")
        default_iid = sorted(valid_intersection_ids)[0]
        blocked_by_iid = {default_iid: [str(p) for p in raw_list]}

    return {"steps": steps, "dt_sec": dt_sec, "blocked_phases_by_intersection": blocked_by_iid}


def validate_comparison_payload(
    payload: Any,
    default_cfg: Any,
    default_topology: NetworkTopology,
    limits: BackendLimits,
) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ApiValidationError("Comparison body must be a JSON object")
    base = validate_create_run_payload(payload, default_cfg, default_topology, limits)
    raw_algos = payload.get("algorithms", [a.value for a in SchedulingAlgorithm])
    if not isinstance(raw_algos, list) or not raw_algos:
        raise ApiValidationError("'algorithms' must be a non-empty list")
    algos: List[SchedulingAlgorithm] = []
    for raw_a in raw_algos:
        s = str(raw_a).strip()
        if s not in VALID_ALGORITHMS:
            raise ApiValidationError(f"Unknown algorithm '{s}' in comparison request")
        algo_enum = SchedulingAlgorithm(s)
        if algo_enum not in algos:
            algos.append(algo_enum)

    include_ablation = _check_bool(
        payload.get("include_coordination_ablation", base["run_type"] == "multi_intersection"),
        "include_coordination_ablation",
    )
    if include_ablation and base["run_type"] != "multi_intersection":
        raise ApiValidationError("'include_coordination_ablation' requires run_type='multi_intersection'")

    return {
        "base": base,
        "algorithms": algos,
        "include_coordination_ablation": include_ablation,
    }


def validate_pagination_and_filters(
    args: Dict[str, Any],
    limits: BackendLimits,
) -> Tuple[int, int, Optional[float], Optional[float]]:
    raw_limit = args.get("limit", 100)
    raw_offset = args.get("offset", 0)
    try:
        limit = int(raw_limit)
        offset = int(raw_offset)
    except (ValueError, TypeError) as exc:
        raise ApiValidationError("'limit' and 'offset' must be integers") from exc
    if limit < 1 or limit > limits.max_page_limit:
        raise ApiValidationError(f"'limit' must be within [1, {limits.max_page_limit}]")
    if offset < 0:
        raise ApiValidationError("'offset' must be >= 0")

    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    if args.get("start_sec") is not None:
        try:
            start_sec = float(args["start_sec"])
        except (ValueError, TypeError) as exc:
            raise ApiValidationError("'start_sec' must be numeric") from exc
        start_sec = _check_finite_number(start_sec, "start_sec", min_val=0.0)
    if args.get("end_sec") is not None:
        try:
            end_sec = float(args["end_sec"])
        except (ValueError, TypeError) as exc:
            raise ApiValidationError("'end_sec' must be numeric") from exc
        end_sec = _check_finite_number(end_sec, "end_sec", min_val=0.0)
    if start_sec is not None and end_sec is not None and end_sec < start_sec:
        raise ApiValidationError("'end_sec' must be >= 'start_sec'")
    return limit, offset, start_sec, end_sec
