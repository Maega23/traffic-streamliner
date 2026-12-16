"""Configuration loader and strict schema validator for Traffic Streamliner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

from traffic_streamliner.core.models import (
    AnchorPoint,
    Approach,
    PhaseDefinition,
    PhasePlanType,
    SchedulingAlgorithm,
    VehicleType,
)

VALID_APPROACHES: Set[str] = {a.value for a in Approach}
VALID_VEHICLE_TYPES: Set[str] = {v.value for v in VehicleType}
VALID_STARVATION_MODES: Set[str] = {"safe_priority_trigger"}
VALID_RR_UNKNOWN_POLICIES: Set[str] = {"skip_if_known_demand", "include", "always_skip"}


class ConfigError(ValueError):
    """Raised when a configuration file is missing or contains invalid parameters."""


def load_raw_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file using PyYAML's safe_load with explicit error handling."""
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root must be a mapping in {path}")
    return data


def load_json_file(path: Path) -> Dict[str, Any]:
    """Load and validate a JSON configuration file."""
    if not path.exists():
        raise ConfigError(f"JSON configuration file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"JSON root must be an object in {path}")
    return data


def _require_mapping(parent: Dict[str, Any], key: str, path: str) -> Dict[str, Any]:
    if key not in parent:
        raise ConfigError(f"Missing required configuration key '{path}.{key}'")
    value = parent[key]
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration '{path}.{key}' must be a mapping")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Configuration parameter '{name}' must be a boolean, got {value!r}")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(
            f"Configuration parameter '{name}' must be a positive integer (> 0), got {value!r}"
        )
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Configuration parameter '{name}' must be numeric, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ConfigError(f"Configuration parameter '{name}' must be finite, got {value!r}")
    return fval


def _require_positive_float(value: Any, name: str) -> float:
    fval = _require_finite_float(value, name)
    if fval <= 0.0:
        raise ConfigError(f"Configuration parameter '{name}' must be > 0, got {fval}")
    return fval


def _require_non_negative_float(value: Any, name: str) -> float:
    fval = _require_finite_float(value, name)
    if fval < 0.0:
        raise ConfigError(f"Configuration parameter '{name}' must be >= 0, got {fval}")
    return fval


def _require_unit_interval(value: Any, name: str, *, allow_zero: bool = True) -> float:
    fval = _require_finite_float(value, name)
    lower_ok = fval >= 0.0 if allow_zero else fval > 0.0
    if not (lower_ok and fval <= 1.0):
        bound_str = "[0.0, 1.0]" if allow_zero else "(0.0, 1.0]"
        raise ConfigError(f"Configuration parameter '{name}' must be within {bound_str}, got {fval}")
    return fval


@dataclass(frozen=True)
class SystemConfig:
    project_name: str
    prototype_mode: bool
    device: str
    default_seed: int
    benchmark_seeds: List[int]


@dataclass(frozen=True)
class ByteTrackConfig:
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    track_buffer: int
    match_thresh: float
    fuse_score: bool


@dataclass(frozen=True)
class ClassStabilizationConfig:
    enabled: bool
    window_size: int


@dataclass(frozen=True)
class LaneAnalysisConfig:
    anchor_point: AnchorPoint
    stationary_speed_px_per_sec: float
    min_stationary_sec: float
    stop_line_proximity_px: float
    queue_max_distance_px: Optional[float]
    track_history_size: int
    max_occlusion_gap_sec: float
    track_expiry_sec: float
    max_lane_overlap_ratio: float


@dataclass(frozen=True)
class VisionConfig:
    model_name: str
    confidence_threshold: float
    iou_threshold: float
    frame_stride: int
    resize_width: int
    resize_height: int
    tracker: str
    fail_on_stream_error: bool
    target_classes: Dict[str, int]
    bytetrack: ByteTrackConfig
    class_stabilization: ClassStabilizationConfig
    lane_analysis: LaneAnalysisConfig


@dataclass(frozen=True)
class DensityConfig:
    pcu_weights: Dict[str, float]
    default_lane_capacity_pcu: float
    low_max: float
    moderate_max: float
    history_window_size: int


@dataclass(frozen=True)
class SignalTimingsConfig:
    min_green_sec: float
    max_green_sec: float
    fixed_green_sec: float
    rr_quantum_sec: float
    yellow_sec: float
    all_red_sec: float
    initial_all_red_sec: float
    pcu_green_gain_sec: float
    wait_green_gain_sec: float


@dataclass(frozen=True)
class SignalControlConfig:
    phase_plan: PhasePlanType
    timings: SignalTimingsConfig
    phase_definitions: Dict[str, Dict[str, List[str]]]
    max_transition_history: Optional[int] = 1000

    def build_phases(self, plan_override: Optional[PhasePlanType] = None) -> List[PhaseDefinition]:
        """Build ordered PhaseDefinition objects with explicit conflict lists."""
        selected_plan = plan_override or self.phase_plan
        raw_phases = self.phase_definitions.get(selected_plan.value)
        if not raw_phases:
            raise ConfigError(f"No phase definitions found for plan '{selected_plan.value}'")

        phase_names = list(raw_phases.keys())
        definitions: List[PhaseDefinition] = []
        for phase_id in phase_names:
            approaches = tuple(raw_phases[phase_id])
            conflicts = tuple(other_id for other_id in phase_names if other_id != phase_id)
            definitions.append(
                PhaseDefinition(
                    phase_id=phase_id,
                    approaches=approaches,
                    conflicting_phases=conflicts,
                )
            )
        return definitions


@dataclass(frozen=True)
class StarvationConfig:
    enabled: bool
    max_wait_sec: float
    aging_exponent: float
    trigger_mode: str


@dataclass(frozen=True)
class HybridWeightsConfig:
    density: float
    queue: float
    aging: float
    backpressure: float
    green_wave: float


@dataclass(frozen=True)
class HybridNormalizationConfig:
    max_density_norm: float
    max_queued_pcu_norm: float


@dataclass(frozen=True)
class SchedulingConfig:
    default_algorithm: SchedulingAlgorithm
    round_robin_skip_empty: bool
    round_robin_unknown_policy: str
    normalization: HybridNormalizationConfig
    weights: HybridWeightsConfig


@dataclass(frozen=True)
class CoordinationConfig:
    enabled: bool
    spillback_threshold: float
    backpressure_green_reduction_factor: float
    green_wave_lookahead_sec: float


@dataclass(frozen=True)
class SimulationConfig:
    tick_dt_sec: float
    adaptive_decision_interval_sec: float
    saturation_flow_pcu_per_sec: float
    default_arrival_rates_vpm: Dict[str, float]
    vehicle_type_probabilities: Dict[str, float]


@dataclass(frozen=True)
class StorageConfig:
    db_path: str


@dataclass(frozen=True)
class WebConfig:
    host: str
    port: int
    debug: bool


@dataclass(frozen=True)
class AppConfig:
    """Validated top-level application configuration."""

    system: SystemConfig
    vision: VisionConfig
    density: DensityConfig
    signal_control: SignalControlConfig
    starvation: StarvationConfig
    scheduling: SchedulingConfig
    coordination: CoordinationConfig
    simulation: SimulationConfig
    storage: StorageConfig
    web: WebConfig


def _validate_phase_definitions(raw_defs: Dict[str, Any]) -> Dict[str, Dict[str, List[str]]]:
    """Validate phase plans: phase counts, valid approaches, no duplicates, complete coverage."""
    expected_counts = {
        PhasePlanType.FOUR_APPROACH.value: 4,
        PhasePlanType.TWO_PHASE.value: 2,
    }
    validated: Dict[str, Dict[str, List[str]]] = {}

    for plan_name, expected_phase_count in expected_counts.items():
        if plan_name not in raw_defs or not isinstance(raw_defs[plan_name], dict):
            raise ConfigError(
                f"signal_control.phase_definitions must define mapping for '{plan_name}'"
            )
        plan_map = raw_defs[plan_name]
        if len(plan_map) != expected_phase_count:
            raise ConfigError(
                f"Phase plan '{plan_name}' must contain exactly {expected_phase_count} phases, "
                f"got {len(plan_map)}"
            )

        seen_approaches: List[str] = []
        validated_plan: Dict[str, List[str]] = {}
        for phase_id, approaches in plan_map.items():
            if not isinstance(approaches, list) or len(approaches) == 0:
                raise ConfigError(
                    f"Phase '{phase_id}' in plan '{plan_name}' must list at least one approach"
                )
            clean_apps: List[str] = []
            for app in approaches:
                app_str = str(app)
                if app_str not in VALID_APPROACHES:
                    raise ConfigError(
                        f"Invalid approach '{app_str}' in phase '{phase_id}' of plan '{plan_name}'. "
                        f"Allowed approaches: {sorted(VALID_APPROACHES)}"
                    )
                if app_str in seen_approaches:
                    raise ConfigError(
                        f"Duplicate approach '{app_str}' across/within phases in plan '{plan_name}'"
                    )
                seen_approaches.append(app_str)
                clean_apps.append(app_str)
            validated_plan[str(phase_id)] = clean_apps

        missing = VALID_APPROACHES - set(seen_approaches)
        if missing:
            raise ConfigError(
                f"Phase plan '{plan_name}' does not cover all approaches; missing {sorted(missing)}"
            )

        if plan_name == PhasePlanType.TWO_PHASE.value:
            phase_sets = {frozenset(apps) for apps in validated_plan.values()}
            expected_opposing = {frozenset({"N", "S"}), frozenset({"E", "W"})}
            if phase_sets != expected_opposing:
                raise ConfigError(
                    "Phase plan '2_phase' must contain exact opposing approach groups "
                    "{N, S} and {E, W}; adjacent pairs or unequal phase memberships are not allowed."
                )

        validated[plan_name] = validated_plan

    return validated


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """Load, parse, and strictly validate the YAML configuration into typed dataclasses."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "default_config.yaml"

    raw = load_raw_yaml(Path(config_path))

    sys_raw = _require_mapping(raw, "system", "root")
    vis_raw = _require_mapping(raw, "vision", "root")
    den_raw = _require_mapping(raw, "density", "root")
    sig_raw = _require_mapping(raw, "signal_control", "root")
    tim_raw = _require_mapping(sig_raw, "timings", "signal_control")
    phs_raw = _require_mapping(sig_raw, "phase_definitions", "signal_control")
    stv_raw = _require_mapping(raw, "starvation", "root")
    sch_raw = _require_mapping(raw, "scheduling", "root")
    hyb_raw = _require_mapping(sch_raw, "hybrid", "scheduling")
    hyb_norm_raw = _require_mapping(hyb_raw, "normalization", "scheduling.hybrid")
    hyb_w_raw = _require_mapping(hyb_raw, "weights", "scheduling.hybrid")
    crd_raw = _require_mapping(raw, "coordination", "root")
    sim_raw = _require_mapping(raw, "simulation", "root")
    sto_raw = _require_mapping(raw, "storage", "root")
    web_raw = _require_mapping(raw, "web", "root")

    # System validation
    seeds_raw = sys_raw.get("benchmark_seeds")
    if not isinstance(seeds_raw, list) or len(seeds_raw) == 0:
        raise ConfigError("system.benchmark_seeds must be a non-empty list of integers")
    benchmark_seeds = []
    for idx, s in enumerate(seeds_raw):
        if isinstance(s, bool) or not isinstance(s, int):
            raise ConfigError(f"system.benchmark_seeds[{idx}] must be an integer, got {s!r}")
        benchmark_seeds.append(s)
    default_seed = sys_raw.get("default_seed")
    if isinstance(default_seed, bool) or not isinstance(default_seed, int):
        raise ConfigError(f"system.default_seed must be an integer, got {default_seed!r}")

    # Vision validation
    conf_thresh = _require_unit_interval(vis_raw.get("confidence_threshold"), "vision.confidence_threshold")
    iou_thresh = _require_unit_interval(vis_raw.get("iou_threshold"), "vision.iou_threshold")
    frame_stride = _require_positive_int(vis_raw.get("frame_stride"), "vision.frame_stride")
    resize_width = _require_positive_int(vis_raw.get("resize_width"), "vision.resize_width")
    resize_height = _require_positive_int(vis_raw.get("resize_height"), "vision.resize_height")
    target_classes_raw = _require_mapping(vis_raw, "target_classes", "vision")
    if set(target_classes_raw.keys()) != VALID_VEHICLE_TYPES:
        raise ConfigError(
            f"vision.target_classes must cover exactly {sorted(VALID_VEHICLE_TYPES)}, "
            f"got {sorted(target_classes_raw.keys())}"
        )
    target_classes: Dict[str, int] = {}
    for k, v in target_classes_raw.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ConfigError(f"vision.target_classes.{k} must be a non-negative integer, got {v!r}")
        target_classes[str(k)] = v

    bt_raw = _require_mapping(vis_raw, "bytetrack", "vision")
    bt_high = _require_unit_interval(bt_raw.get("track_high_thresh"), "vision.bytetrack.track_high_thresh")
    bt_low = _require_unit_interval(bt_raw.get("track_low_thresh"), "vision.bytetrack.track_low_thresh")
    if bt_low > bt_high:
        raise ConfigError(
            f"vision.bytetrack.track_low_thresh ({bt_low}) cannot exceed track_high_thresh ({bt_high})"
        )
    bt_new = _require_unit_interval(bt_raw.get("new_track_thresh"), "vision.bytetrack.new_track_thresh")
    bt_buffer = _require_positive_int(bt_raw.get("track_buffer"), "vision.bytetrack.track_buffer")
    bt_match = _require_unit_interval(bt_raw.get("match_thresh"), "vision.bytetrack.match_thresh")
    bt_fuse = _require_bool(bt_raw.get("fuse_score"), "vision.bytetrack.fuse_score")

    stab_raw = _require_mapping(vis_raw, "class_stabilization", "vision")
    stab_enabled = _require_bool(stab_raw.get("enabled"), "vision.class_stabilization.enabled")
    stab_window = _require_positive_int(stab_raw.get("window_size"), "vision.class_stabilization.window_size")

    lane_raw = _require_mapping(vis_raw, "lane_analysis", "vision")
    try:
        anchor_point = AnchorPoint(str(lane_raw.get("anchor_point")))
    except ValueError as exc:
        raise ConfigError(
            f"Invalid vision.lane_analysis.anchor_point: {lane_raw.get('anchor_point')!r}"
        ) from exc
    stat_speed = _require_non_negative_float(
        lane_raw.get("stationary_speed_px_per_sec"), "vision.lane_analysis.stationary_speed_px_per_sec"
    )
    min_stat_sec = _require_non_negative_float(
        lane_raw.get("min_stationary_sec"), "vision.lane_analysis.min_stationary_sec"
    )
    stop_prox = _require_non_negative_float(
        lane_raw.get("stop_line_proximity_px"), "vision.lane_analysis.stop_line_proximity_px"
    )
    raw_q_dist = lane_raw.get("queue_max_distance_px", None)
    queue_max_dist = (
        _require_positive_float(raw_q_dist, "vision.lane_analysis.queue_max_distance_px")
        if raw_q_dist is not None
        else None
    )
    hist_size = _require_positive_int(
        lane_raw.get("track_history_size"), "vision.lane_analysis.track_history_size"
    )
    occ_gap = _require_positive_float(
        lane_raw.get("max_occlusion_gap_sec", 1.0), "vision.lane_analysis.max_occlusion_gap_sec"
    )
    expiry_sec = _require_positive_float(
        lane_raw.get("track_expiry_sec"), "vision.lane_analysis.track_expiry_sec"
    )
    if occ_gap > expiry_sec:
        raise ConfigError(
            f"vision.lane_analysis.max_occlusion_gap_sec ({occ_gap}) cannot exceed track_expiry_sec ({expiry_sec})"
        )
    max_overlap = _require_unit_interval(
        lane_raw.get("max_lane_overlap_ratio"), "vision.lane_analysis.max_lane_overlap_ratio"
    )

    # Density validation
    pcu_raw = _require_mapping(den_raw, "pcu_weights", "density")
    if set(pcu_raw.keys()) != VALID_VEHICLE_TYPES:
        raise ConfigError(
            f"density.pcu_weights must define all vehicle types {sorted(VALID_VEHICLE_TYPES)}, "
            f"got {sorted(pcu_raw.keys())}"
        )
    pcu_weights = {
        str(k): _require_positive_float(v, f"density.pcu_weights.{k}") for k, v in pcu_raw.items()
    }
    default_cap_pcu = _require_positive_float(
        den_raw.get("default_lane_capacity_pcu"), "density.default_lane_capacity_pcu"
    )
    thresh_raw = _require_mapping(den_raw, "congestion_thresholds", "density")
    low_max = _require_positive_float(thresh_raw.get("low_max"), "density.congestion_thresholds.low_max")
    mod_max = _require_positive_float(
        thresh_raw.get("moderate_max"), "density.congestion_thresholds.moderate_max"
    )
    if not (0.0 < low_max < mod_max):
        raise ConfigError(
            f"density.congestion_thresholds must satisfy 0 < low_max ({low_max}) < moderate_max ({mod_max})"
        )
    history_window_size = _require_positive_int(
        den_raw.get("history_window_size"), "density.history_window_size"
    )

    # Signal timings & phase definitions validation
    try:
        phase_plan = PhasePlanType(str(sig_raw.get("phase_plan")))
    except ValueError as exc:
        raise ConfigError(
            f"Invalid signal_control.phase_plan: {sig_raw.get('phase_plan')!r}"
        ) from exc

    min_green = _require_positive_float(tim_raw.get("min_green_sec"), "signal_control.timings.min_green_sec")
    max_green = _require_positive_float(tim_raw.get("max_green_sec"), "signal_control.timings.max_green_sec")
    if min_green > max_green:
        raise ConfigError(
            f"signal_control.timings.min_green_sec ({min_green}) cannot exceed max_green_sec ({max_green})"
        )
    fixed_green = _require_positive_float(tim_raw.get("fixed_green_sec"), "signal_control.timings.fixed_green_sec")
    if not (min_green <= fixed_green <= max_green):
        raise ConfigError(
            f"signal_control.timings.fixed_green_sec ({fixed_green}) must be within "
            f"[min_green_sec={min_green}, max_green_sec={max_green}]"
        )
    rr_quantum = _require_positive_float(tim_raw.get("rr_quantum_sec"), "signal_control.timings.rr_quantum_sec")
    if not (min_green <= rr_quantum <= max_green):
        raise ConfigError(
            f"signal_control.timings.rr_quantum_sec ({rr_quantum}) must be within "
            f"[min_green_sec={min_green}, max_green_sec={max_green}]"
        )
    yellow_sec = _require_positive_float(tim_raw.get("yellow_sec"), "signal_control.timings.yellow_sec")
    all_red_sec = _require_positive_float(tim_raw.get("all_red_sec"), "signal_control.timings.all_red_sec")
    initial_all_red_sec = _require_non_negative_float(
        tim_raw.get("initial_all_red_sec", all_red_sec),
        "signal_control.timings.initial_all_red_sec",
    )
    pcu_gain = _require_non_negative_float(
        tim_raw.get("pcu_green_gain_sec"), "signal_control.timings.pcu_green_gain_sec"
    )
    wait_gain = _require_non_negative_float(
        tim_raw.get("wait_green_gain_sec"), "signal_control.timings.wait_green_gain_sec"
    )
    validated_phase_defs = _validate_phase_definitions(phs_raw)
    raw_max_trans_hist = sig_raw.get("max_transition_history", 1000)
    max_transition_history = (
        _require_positive_int(raw_max_trans_hist, "signal_control.max_transition_history")
        if raw_max_trans_hist is not None
        else None
    )

    # Starvation validation
    starvation_enabled = _require_bool(stv_raw.get("enabled"), "starvation.enabled")
    max_wait_sec = _require_positive_float(stv_raw.get("max_wait_sec"), "starvation.max_wait_sec")
    aging_exp = _require_positive_float(stv_raw.get("aging_exponent"), "starvation.aging_exponent")
    trigger_mode = str(stv_raw.get("trigger_mode", ""))
    if trigger_mode not in VALID_STARVATION_MODES:
        raise ConfigError(
            f"starvation.trigger_mode must be one of {sorted(VALID_STARVATION_MODES)}, got {trigger_mode!r}"
        )

    # Scheduling validation
    try:
        default_algo = SchedulingAlgorithm(str(sch_raw.get("default_algorithm")))
    except ValueError as exc:
        raise ConfigError(
            f"Invalid scheduling.default_algorithm: {sch_raw.get('default_algorithm')!r}"
        ) from exc
    rr_skip_empty = _require_bool(sch_raw.get("round_robin_skip_empty"), "scheduling.round_robin_skip_empty")
    rr_unknown_policy = str(sch_raw.get("round_robin_unknown_policy", "skip_if_known_demand"))
    if rr_unknown_policy not in VALID_RR_UNKNOWN_POLICIES:
        raise ConfigError(
            f"scheduling.round_robin_unknown_policy must be one of {sorted(VALID_RR_UNKNOWN_POLICIES)}, "
            f"got {rr_unknown_policy!r}"
        )

    max_density_norm = _require_positive_float(
        hyb_norm_raw.get("max_density_norm"), "scheduling.hybrid.normalization.max_density_norm"
    )
    max_queued_pcu_norm = _require_positive_float(
        hyb_norm_raw.get("max_queued_pcu_norm"), "scheduling.hybrid.normalization.max_queued_pcu_norm"
    )
    w_density = _require_non_negative_float(hyb_w_raw.get("density"), "scheduling.hybrid.weights.density")
    w_queue = _require_non_negative_float(hyb_w_raw.get("queue"), "scheduling.hybrid.weights.queue")
    w_aging = _require_non_negative_float(hyb_w_raw.get("aging"), "scheduling.hybrid.weights.aging")
    w_backpressure = _require_non_negative_float(
        hyb_w_raw.get("backpressure"), "scheduling.hybrid.weights.backpressure"
    )
    w_green_wave = _require_non_negative_float(
        hyb_w_raw.get("green_wave"), "scheduling.hybrid.weights.green_wave"
    )
    if (w_density + w_queue + w_aging) <= 0.0:
        raise ConfigError(
            "scheduling.hybrid.weights (density + queue + aging) must sum to > 0.0"
        )

    # Coordination validation
    coord_enabled = _require_bool(crd_raw.get("enabled"), "coordination.enabled")
    spillback_threshold = _require_unit_interval(
        crd_raw.get("spillback_threshold"), "coordination.spillback_threshold", allow_zero=False
    )
    bp_reduction = _require_unit_interval(
        crd_raw.get("backpressure_green_reduction_factor"),
        "coordination.backpressure_green_reduction_factor",
        allow_zero=True,
    )
    gw_lookahead = _require_non_negative_float(
        crd_raw.get("green_wave_lookahead_sec"), "coordination.green_wave_lookahead_sec"
    )

    # Simulation validation
    tick_dt = _require_positive_float(sim_raw.get("tick_dt_sec"), "simulation.tick_dt_sec")
    adaptive_decision_interval = _require_positive_float(
        sim_raw.get("adaptive_decision_interval_sec", 1.0),
        "simulation.adaptive_decision_interval_sec",
    )
    sat_flow = _require_positive_float(
        sim_raw.get("saturation_flow_pcu_per_sec"), "simulation.saturation_flow_pcu_per_sec"
    )
    arr_raw = _require_mapping(sim_raw, "default_arrival_rates_vpm", "simulation")
    if set(arr_raw.keys()) != VALID_APPROACHES:
        raise ConfigError(
            f"simulation.default_arrival_rates_vpm must define approaches {sorted(VALID_APPROACHES)}, "
            f"got {sorted(arr_raw.keys())}"
        )
    arrival_rates = {
        str(k): _require_non_negative_float(v, f"simulation.default_arrival_rates_vpm.{k}")
        for k, v in arr_raw.items()
    }
    prob_raw = _require_mapping(sim_raw, "vehicle_type_probabilities", "simulation")
    if set(prob_raw.keys()) != VALID_VEHICLE_TYPES:
        raise ConfigError(
            f"simulation.vehicle_type_probabilities must define vehicle types {sorted(VALID_VEHICLE_TYPES)}, "
            f"got {sorted(prob_raw.keys())}"
        )
    veh_probs = {
        str(k): _require_unit_interval(v, f"simulation.vehicle_type_probabilities.{k}", allow_zero=True)
        for k, v in prob_raw.items()
    }
    prob_sum = sum(veh_probs.values())
    if abs(prob_sum - 1.0) > 1e-4:
        raise ConfigError(
            f"simulation.vehicle_type_probabilities must sum to 1.0, got {prob_sum:.6f}"
        )

    # Web port validation
    web_port = _require_positive_int(web_raw.get("port"), "web.port")
    if web_port > 65535:
        raise ConfigError(f"web.port must be <= 65535, got {web_port}")

    return AppConfig(
        system=SystemConfig(
            project_name=str(sys_raw.get("project_name", "Traffic Streamliner")),
            prototype_mode=_require_bool(sys_raw.get("prototype_mode"), "system.prototype_mode"),
            device=str(sys_raw.get("device", "cpu")),
            default_seed=default_seed,
            benchmark_seeds=benchmark_seeds,
        ),
        vision=VisionConfig(
            model_name=str(vis_raw.get("model_name", "yolov8n.pt")),
            confidence_threshold=conf_thresh,
            iou_threshold=iou_thresh,
            frame_stride=frame_stride,
            resize_width=resize_width,
            resize_height=resize_height,
            tracker=str(vis_raw.get("tracker", "bytetrack.yaml")),
            fail_on_stream_error=_require_bool(
                vis_raw.get("fail_on_stream_error"), "vision.fail_on_stream_error"
            ),
            target_classes=target_classes,
            bytetrack=ByteTrackConfig(
                track_high_thresh=bt_high,
                track_low_thresh=bt_low,
                new_track_thresh=bt_new,
                track_buffer=bt_buffer,
                match_thresh=bt_match,
                fuse_score=bt_fuse,
            ),
            class_stabilization=ClassStabilizationConfig(
                enabled=stab_enabled,
                window_size=stab_window,
            ),
            lane_analysis=LaneAnalysisConfig(
                anchor_point=anchor_point,
                stationary_speed_px_per_sec=stat_speed,
                min_stationary_sec=min_stat_sec,
                stop_line_proximity_px=stop_prox,
                queue_max_distance_px=queue_max_dist,
                track_history_size=hist_size,
                max_occlusion_gap_sec=occ_gap,
                track_expiry_sec=expiry_sec,
                max_lane_overlap_ratio=max_overlap,
            ),
        ),
        density=DensityConfig(
            pcu_weights=pcu_weights,
            default_lane_capacity_pcu=default_cap_pcu,
            low_max=low_max,
            moderate_max=mod_max,
            history_window_size=history_window_size,
        ),
        signal_control=SignalControlConfig(
            phase_plan=phase_plan,
            timings=SignalTimingsConfig(
                min_green_sec=min_green,
                max_green_sec=max_green,
                fixed_green_sec=fixed_green,
                rr_quantum_sec=rr_quantum,
                yellow_sec=yellow_sec,
                all_red_sec=all_red_sec,
                initial_all_red_sec=initial_all_red_sec,
                pcu_green_gain_sec=pcu_gain,
                wait_green_gain_sec=wait_gain,
            ),
            phase_definitions=validated_phase_defs,
            max_transition_history=max_transition_history,
        ),
        starvation=StarvationConfig(
            enabled=starvation_enabled,
            max_wait_sec=max_wait_sec,
            aging_exponent=aging_exp,
            trigger_mode=trigger_mode,
        ),
        scheduling=SchedulingConfig(
            default_algorithm=default_algo,
            round_robin_skip_empty=rr_skip_empty,
            round_robin_unknown_policy=rr_unknown_policy,
            normalization=HybridNormalizationConfig(
                max_density_norm=max_density_norm,
                max_queued_pcu_norm=max_queued_pcu_norm,
            ),
            weights=HybridWeightsConfig(
                density=w_density,
                queue=w_queue,
                aging=w_aging,
                backpressure=w_backpressure,
                green_wave=w_green_wave,
            ),
        ),
        coordination=CoordinationConfig(
            enabled=coord_enabled,
            spillback_threshold=spillback_threshold,
            backpressure_green_reduction_factor=bp_reduction,
            green_wave_lookahead_sec=gw_lookahead,
        ),
        simulation=SimulationConfig(
            tick_dt_sec=tick_dt,
            adaptive_decision_interval_sec=adaptive_decision_interval,
            saturation_flow_pcu_per_sec=sat_flow,
            default_arrival_rates_vpm=arrival_rates,
            vehicle_type_probabilities=veh_probs,
        ),
        storage=StorageConfig(db_path=str(sto_raw.get("db_path", "data/traffic_streamliner.db"))),
        web=WebConfig(
            host=str(web_raw.get("host", "127.0.0.1")),
            port=web_port,
            debug=_require_bool(web_raw.get("debug"), "web.debug"),
        ),
    )
