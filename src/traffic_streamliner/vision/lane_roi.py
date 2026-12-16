"""Configurable polygon lane ROI mapping, queue estimation, and directional stop-line counting."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from traffic_streamliner.config import LaneAnalysisConfig, load_json_file
from traffic_streamliner.core.models import (
    Approach,
    LaneObservation,
    LaneRole,
    LaneState,
    MetricPrecision,
    SourceType,
    VehicleDetection,
    VehicleType,
)

VALID_APPROACHES: Set[str] = {a.value for a in Approach}


class LaneConfigError(ValueError):
    """Raised when a lane ROI JSON file has invalid geometry, dimensions, or overlaps."""


@dataclass(frozen=True)
class LaneDefinition:
    """Validated geometric and operational definition of a monitored traffic lane."""

    lane_id: str
    approach: str
    capacity_pcu: float
    polygon: Tuple[Tuple[float, float], ...]
    stop_line: Tuple[Tuple[float, float], Tuple[float, float]]
    centroid_xy: Tuple[float, float]
    forward_unit: Tuple[float, float]
    polygon_np: np.ndarray = field(repr=False, compare=False)
    lane_role: LaneRole = LaneRole.INCOMING
    scheduling_eligible: bool = True
    observation_available: bool = True
    queue_polygon: Optional[Tuple[Tuple[float, float], ...]] = None
    queue_polygon_np: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LaneROIConfig:
    """Collection of validated lane polygons and stop lines for a fixed frame geometry."""

    frame_width: int
    frame_height: int
    lanes: Dict[str, LaneDefinition]
    description: str = ""


@dataclass(frozen=True)
class LaneAssignment:
    """Per-detection lane mapping, motion status, and stop-line event for a single frame."""

    detection: VehicleDetection
    anchor_xy: Tuple[float, float]
    lane_id: Optional[str]
    is_queued: bool
    queued_wait_sec: float
    speed_px_per_sec: float
    crossed_stop_line_now: bool


@dataclass
class LaneFrameAnalysis:
    """Output of LaneAnalyzer.update() for a single processed timestamp."""

    timestamp_sec: float
    observations: Dict[str, LaneObservation]
    assignments: List[LaneAssignment]
    expired_track_ids: List[int]


@dataclass
class _TrackMotionState:
    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    last_anchor_xy: Tuple[float, float]
    current_lane_id: Optional[str]
    history: Deque[Tuple[float, Tuple[float, float]]]
    verified_stationary_sec: float = 0.0
    stationary_started_ts: Optional[float] = None
    seen_in_prev_update: bool = True
    speed_px_per_sec: float = 0.0
    seen_in_lanes: Set[str] = field(default_factory=set)
    discharged_lanes: Set[str] = field(default_factory=set)


def _polygon_area(points: Sequence[Tuple[float, float]]) -> float:
    """Compute polygon area via shoelace formula."""
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += (x1 * y2) - (x2 * y1)
    return abs(area) * 0.5


def _polygon_centroid(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _validate_point(raw_pt: object, name: str, max_w: int, max_h: int) -> Tuple[float, float]:
    if not isinstance(raw_pt, (list, tuple)) or len(raw_pt) != 2:
        raise LaneConfigError(f"{name} must be a [x, y] coordinate pair, got {raw_pt!r}")
    x_raw, y_raw = raw_pt
    if (
        isinstance(x_raw, bool)
        or isinstance(y_raw, bool)
        or not isinstance(x_raw, (int, float))
        or not isinstance(y_raw, (int, float))
    ):
        raise LaneConfigError(f"{name} coordinates must be numeric, got {raw_pt!r}")
    x, y = float(x_raw), float(y_raw)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise LaneConfigError(f"{name} coordinates must be finite, got {raw_pt!r}")
    if x < 0.0 or x > float(max_w) or y < 0.0 or y > float(max_h):
        raise LaneConfigError(
            f"{name} point ({x}, {y}) falls outside frame bounds [0, {max_w}] x [0, {max_h}]"
        )
    return (x, y)


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    """Return True if closed segment a1-a2 intersects closed segment b1-b2."""

    def _orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_seg(p, q, r) -> bool:
        return (
            min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
            and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
        )

    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    if ((o1 > 1e-6 and o2 < -1e-6) or (o1 < -1e-6 and o2 > 1e-6)) and (
        (o3 > 1e-6 and o4 < -1e-6) or (o3 < -1e-6 and o4 > 1e-6)
    ):
        return True
    if abs(o1) <= 1e-6 and _on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-6 and _on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-6 and _on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-6 and _on_seg(b1, a2, b2):
        return True
    return False


def _point_to_segment_distance(
    pt: Tuple[float, float],
    s1: Tuple[float, float],
    s2: Tuple[float, float],
) -> float:
    dx = s2[0] - s1[0]
    dy = s2[1] - s1[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-9:
        return math.hypot(pt[0] - s1[0], pt[1] - s1[1])
    t = max(0.0, min(1.0, ((pt[0] - s1[0]) * dx + (pt[1] - s1[1]) * dy) / seg_len_sq))
    proj_x = s1[0] + t * dx
    proj_y = s1[1] + t * dy
    return math.hypot(pt[0] - proj_x, pt[1] - proj_y)


def load_lane_roi_config(
    json_path: Path,
    *,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    max_overlap_ratio: float = 0.0,
) -> LaneROIConfig:
    """Load, validate, and construct a LaneROIConfig from a JSON specification."""
    try:
        raw = load_json_file(Path(json_path))
    except Exception as exc:
        raise LaneConfigError(str(exc)) from exc

    fw = raw.get("frame_width")
    fh = raw.get("frame_height")
    if isinstance(fw, bool) or not isinstance(fw, int) or fw <= 0:
        raise LaneConfigError(f"frame_width must be a positive integer, got {fw!r}")
    if isinstance(fh, bool) or not isinstance(fh, int) or fh <= 0:
        raise LaneConfigError(f"frame_height must be a positive integer, got {fh!r}")

    if expected_width is not None and fw != expected_width:
        raise LaneConfigError(
            f"Lane ROI frame_width ({fw}) does not match configured resize_width ({expected_width})"
        )
    if expected_height is not None and fh != expected_height:
        raise LaneConfigError(
            f"Lane ROI frame_height ({fh}) does not match configured resize_height ({expected_height})"
        )

    lanes_raw = raw.get("lanes")
    if not isinstance(lanes_raw, dict) or len(lanes_raw) == 0:
        raise LaneConfigError("Lane ROI config must define a non-empty 'lanes' mapping")

    lanes: Dict[str, LaneDefinition] = {}
    masks: Dict[str, np.ndarray] = {}

    for lane_key, item in lanes_raw.items():
        lane_id = str(lane_key).strip()
        if not lane_id:
            raise LaneConfigError("Lane identifier cannot be empty")
        if not isinstance(item, dict):
            raise LaneConfigError(f"Lane '{lane_id}' definition must be an object")

        approach = str(item.get("approach", "")).strip()
        if approach not in VALID_APPROACHES:
            raise LaneConfigError(
                f"Lane '{lane_id}' has invalid approach '{approach}'; allowed: {sorted(VALID_APPROACHES)}"
            )

        raw_role = str(item.get("lane_role", LaneRole.INCOMING.value)).strip()
        try:
            lane_role = LaneRole(raw_role)
        except ValueError as exc:
            raise LaneConfigError(
                f"Lane '{lane_id}' has invalid lane_role '{raw_role}'; "
                f"allowed: {[r.value for r in LaneRole]}"
            ) from exc

        default_eligible = lane_role == LaneRole.INCOMING
        raw_eligible = item.get("scheduling_eligible", default_eligible)
        if not isinstance(raw_eligible, bool):
            raise LaneConfigError(
                f"Lane '{lane_id}' scheduling_eligible must be boolean, got {raw_eligible!r}"
            )
        if lane_role != LaneRole.INCOMING and raw_eligible:
            raise LaneConfigError(
                f"Lane '{lane_id}' with role '{lane_role.value}' cannot be scheduling_eligible=true"
            )
        scheduling_eligible = raw_eligible and (lane_role == LaneRole.INCOMING)

        raw_obs_avail = item.get("observation_available", True)
        if not isinstance(raw_obs_avail, bool):
            raise LaneConfigError(
                f"Lane '{lane_id}' observation_available must be boolean, got {raw_obs_avail!r}"
            )

        cap_raw = item.get("capacity_pcu")
        if isinstance(cap_raw, bool) or not isinstance(cap_raw, (int, float)):
            raise LaneConfigError(f"Lane '{lane_id}' capacity_pcu must be numeric, got {cap_raw!r}")
        capacity_pcu = float(cap_raw)
        if not math.isfinite(capacity_pcu) or capacity_pcu <= 0.0:
            raise LaneConfigError(f"Lane '{lane_id}' capacity_pcu must be > 0, got {capacity_pcu}")

        poly_raw = item.get("polygon")
        if not isinstance(poly_raw, list) or len(poly_raw) < 3:
            raise LaneConfigError(f"Lane '{lane_id}' polygon must have at least 3 vertices")
        polygon = tuple(
            _validate_point(pt, f"lanes.{lane_id}.polygon[{i}]", fw, fh)
            for i, pt in enumerate(poly_raw)
        )
        if _polygon_area(polygon) <= 1e-3:
            raise LaneConfigError(f"Lane '{lane_id}' polygon has degenerate zero area")

        q_poly: Optional[Tuple[Tuple[float, float], ...]] = None
        q_poly_np: Optional[np.ndarray] = None
        if "queue_polygon" in item and item["queue_polygon"] is not None:
            q_raw = item["queue_polygon"]
            if not isinstance(q_raw, list) or len(q_raw) < 3:
                raise LaneConfigError(
                    f"Lane '{lane_id}' queue_polygon must have at least 3 vertices"
                )
            q_poly = tuple(
                _validate_point(pt, f"lanes.{lane_id}.queue_polygon[{i}]", fw, fh)
                for i, pt in enumerate(q_raw)
            )
            if _polygon_area(q_poly) <= 1e-3:
                raise LaneConfigError(f"Lane '{lane_id}' queue_polygon has degenerate zero area")
            q_poly_np = np.array(q_poly, dtype=np.int32).reshape((-1, 1, 2))

        stop_raw = item.get("stop_line")
        if not isinstance(stop_raw, list) or len(stop_raw) != 2:
            raise LaneConfigError(f"Lane '{lane_id}' stop_line must have exactly 2 endpoints")
        s1 = _validate_point(stop_raw[0], f"lanes.{lane_id}.stop_line[0]", fw, fh)
        s2 = _validate_point(stop_raw[1], f"lanes.{lane_id}.stop_line[1]", fw, fh)
        if math.hypot(s2[0] - s1[0], s2[1] - s1[1]) <= 1e-3:
            raise LaneConfigError(f"Lane '{lane_id}' stop_line endpoints cannot be identical")

        centroid = _polygon_centroid(polygon)
        custom_dir = item.get("discharge_direction")
        if custom_dir is not None:
            if (
                not isinstance(custom_dir, list)
                or len(custom_dir) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in custom_dir)
            ):
                raise LaneConfigError(f"Lane '{lane_id}' discharge_direction must be [dx, dy]")
            fdx, fdy = float(custom_dir[0]), float(custom_dir[1])
        else:
            stop_mid = ((s1[0] + s2[0]) / 2.0, (s1[1] + s2[1]) / 2.0)
            fdx = stop_mid[0] - centroid[0]
            fdy = stop_mid[1] - centroid[1]
        norm = math.hypot(fdx, fdy)
        if norm <= 1e-6:
            raise LaneConfigError(
                f"Lane '{lane_id}' cannot infer discharge direction (stop line matches centroid); "
                "specify 'discharge_direction' explicitly."
            )
        forward_unit = (fdx / norm, fdy / norm)

        poly_np = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_np], 1)
        if int(mask.sum()) == 0:
            raise LaneConfigError(f"Lane '{lane_id}' polygon covers zero pixels")

        lanes[lane_id] = LaneDefinition(
            lane_id=lane_id,
            approach=approach,
            capacity_pcu=capacity_pcu,
            polygon=polygon,
            stop_line=(s1, s2),
            centroid_xy=centroid,
            forward_unit=forward_unit,
            polygon_np=poly_np,
            lane_role=lane_role,
            scheduling_eligible=scheduling_eligible,
            observation_available=raw_obs_avail,
            queue_polygon=q_poly,
            queue_polygon_np=q_poly_np,
        )
        masks[lane_id] = mask

    # Pairwise overlap validation to prevent ambiguous lane regions
    lane_ids = sorted(lanes.keys())
    for i in range(len(lane_ids)):
        for j in range(i + 1, len(lane_ids)):
            la, lb = lane_ids[i], lane_ids[j]
            inter_px = int(np.logical_and(masks[la], masks[lb]).sum())
            if inter_px > 0:
                min_area = min(int(masks[la].sum()), int(masks[lb].sum()))
                ratio = inter_px / max(1, min_area)
                if ratio > max_overlap_ratio + 1e-9:
                    raise LaneConfigError(
                        f"Ambiguous overlapping lane regions between '{la}' and '{lb}' "
                        f"(overlap={inter_px} px, ratio={ratio:.3f} > max_allowed={max_overlap_ratio:.3f})"
                    )

    return LaneROIConfig(
        frame_width=fw,
        frame_height=fh,
        lanes=lanes,
        description=str(raw.get("description", "")),
    )


class LaneAnalyzer:
    """Assigns vehicles to lanes, estimates queue dwell times, and counts stop-line crossings.

    Key design guarantees:
    - Extended queue support: evaluates stationary speed across the configured `queue_polygon`
      (or within `queue_max_distance_px` of stop line, or the entire lane polygon by default)
      without requiring vehicles to touch the stop line.
    - Explicit occlusion & gap handling: unobserved intervals never accrue verified stationary
      duration. Short gaps (`<= max_occlusion_gap_sec`) preserve previously verified dwell if
      displacement stays below threshold; long gaps (`> max_occlusion_gap_sec`) reset dwell.
    - Lane roles: propagates `lane_role`, `scheduling_eligible`, and `observation_available`.
    """

    def __init__(
        self,
        roi_config: LaneROIConfig,
        analysis_config: LaneAnalysisConfig,
    ) -> None:
        self._roi = roi_config
        self._cfg = analysis_config
        self._sorted_lane_ids = sorted(roi_config.lanes.keys())

        self._active_tracks: Dict[int, _TrackMotionState] = {}
        self._lane_cumulative_ids: Dict[str, Set[int]] = defaultdict(set)
        self._lane_discharged_ids: Dict[str, Set[int]] = defaultdict(set)

    @property
    def roi_config(self) -> LaneROIConfig:
        return self._roi

    def reset(self) -> None:
        """Reset all per-track motion history and cumulative lane counters."""
        self._active_tracks.clear()
        self._lane_cumulative_ids.clear()
        self._lane_discharged_ids.clear()

    def assign_lane(self, anchor_xy: Tuple[float, float]) -> Optional[str]:
        """Deterministically assign an anchor point to at most one lane polygon."""
        candidates: List[Tuple[float, str]] = []
        for lane_id in self._sorted_lane_ids:
            lane = self._roi.lanes[lane_id]
            inside = cv2.pointPolygonTest(lane.polygon_np, anchor_xy, False)
            if inside >= 0.0:
                dist = math.hypot(
                    anchor_xy[0] - lane.centroid_xy[0],
                    anchor_xy[1] - lane.centroid_xy[1],
                )
                candidates.append((dist, lane_id))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][1]

    def _in_queue_zone(self, lane: LaneDefinition, anchor_xy: Tuple[float, float]) -> bool:
        """Return True if the anchor lies within the lane's queue-eligible region."""
        if lane.queue_polygon_np is not None:
            return cv2.pointPolygonTest(lane.queue_polygon_np, anchor_xy, False) >= 0.0
        if self._cfg.queue_max_distance_px is not None:
            dist = _point_to_segment_distance(anchor_xy, lane.stop_line[0], lane.stop_line[1])
            return dist <= self._cfg.queue_max_distance_px
        return True

    def _check_stop_line_crossing(
        self,
        lane: LaneDefinition,
        prev_pt: Tuple[float, float],
        curr_pt: Tuple[float, float],
    ) -> bool:
        """Return True if movement prev_pt -> curr_pt crosses lane's stop line forward."""
        dx = curr_pt[0] - prev_pt[0]
        dy = curr_pt[1] - prev_pt[1]
        step_dist = math.hypot(dx, dy)
        if step_dist <= 1e-4:
            return False

        forward_dot = dx * lane.forward_unit[0] + dy * lane.forward_unit[1]
        if forward_dot <= 0.0:
            return False

        s1, s2 = lane.stop_line
        if _segments_intersect(prev_pt, curr_pt, s1, s2):
            return True

        stop_mid = ((s1[0] + s2[0]) / 2.0, (s1[1] + s2[1]) / 2.0)
        prev_signed = (
            (prev_pt[0] - stop_mid[0]) * lane.forward_unit[0]
            + (prev_pt[1] - stop_mid[1]) * lane.forward_unit[1]
        )
        curr_signed = (
            (curr_pt[0] - stop_mid[0]) * lane.forward_unit[0]
            + (curr_pt[1] - stop_mid[1]) * lane.forward_unit[1]
        )
        if prev_signed <= 0.0 < curr_signed:
            prox = min(
                _point_to_segment_distance(prev_pt, s1, s2),
                _point_to_segment_distance(curr_pt, s1, s2),
            )
            if prox <= self._cfg.stop_line_proximity_px:
                return True
        return False

    def update(
        self,
        detections: Sequence[VehicleDetection],
        timestamp_sec: float,
    ) -> LaneFrameAnalysis:
        """Process one timestamp's VehicleDetections and emit per-lane LaneObservations."""
        # 1. Expire stale tracks exceeding track_expiry_sec
        expired_ids = [
            tid
            for tid, st in self._active_tracks.items()
            if (timestamp_sec - st.last_seen_ts) > self._cfg.track_expiry_sec
        ]
        for tid in expired_ids:
            del self._active_tracks[tid]

        occupancy_counts: Dict[str, int] = defaultdict(int)
        queued_counts: Dict[str, int] = defaultdict(int)
        occupancy_by_type: Dict[str, Dict[VehicleType, int]] = defaultdict(
            lambda: {vt: 0 for vt in VehicleType}
        )
        queued_by_type: Dict[str, Dict[VehicleType, int]] = defaultdict(
            lambda: {vt: 0 for vt in VehicleType}
        )
        queued_waits: Dict[str, List[float]] = defaultdict(list)
        oldest_queued_ts: Dict[str, Optional[float]] = {lid: None for lid in self._sorted_lane_ids}

        assignments: List[LaneAssignment] = []
        seen_track_ids_this_frame: Set[int] = set()

        for det in detections:
            anchor = det.anchor_xy(self._cfg.anchor_point)
            lane_id = self.assign_lane(anchor)
            # If assigned to a lane marked observation_available=False, ignore observations
            if lane_id is not None and not self._roi.lanes[lane_id].observation_available:
                lane_id = None

            if det.track_id is None:
                if lane_id is not None:
                    occupancy_counts[lane_id] += 1
                    occupancy_by_type[lane_id][det.vehicle_type] += 1
                assignments.append(
                    LaneAssignment(
                        detection=det,
                        anchor_xy=anchor,
                        lane_id=lane_id,
                        is_queued=False,
                        queued_wait_sec=0.0,
                        speed_px_per_sec=0.0,
                        crossed_stop_line_now=False,
                    )
                )
                continue

            tid = det.track_id
            if tid in seen_track_ids_this_frame:
                continue
            seen_track_ids_this_frame.add(tid)

            crossed_now = False
            if tid not in self._active_tracks:
                state = _TrackMotionState(
                    track_id=tid,
                    first_seen_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                    last_anchor_xy=anchor,
                    current_lane_id=lane_id,
                    history=deque([(timestamp_sec, anchor)], maxlen=self._cfg.track_history_size),
                    verified_stationary_sec=0.0,
                    stationary_started_ts=timestamp_sec if lane_id is not None else None,
                    seen_in_prev_update=True,
                    speed_px_per_sec=0.0,
                )
                self._active_tracks[tid] = state
            else:
                state = self._active_tracks[tid]
                prev_lane_id = state.current_lane_id
                prev_anchor = state.last_anchor_xy
                dt = max(1e-6, timestamp_sec - state.last_seen_ts)
                dist = math.hypot(anchor[0] - prev_anchor[0], anchor[1] - prev_anchor[1])
                speed = dist / dt
                state.speed_px_per_sec = speed
                state.history.append((timestamp_sec, anchor))

                # Directional stop-line crossing check (for incoming/outgoing transition)
                candidate_lane_ids = []
                if prev_lane_id is not None:
                    candidate_lane_ids.append(prev_lane_id)
                if lane_id is not None and lane_id not in candidate_lane_ids:
                    candidate_lane_ids.append(lane_id)

                for cand_lid in candidate_lane_ids:
                    if cand_lid in state.discharged_lanes:
                        continue
                    cand_lane = self._roi.lanes[cand_lid]
                    if self._check_stop_line_crossing(cand_lane, prev_anchor, anchor):
                        state.discharged_lanes.add(cand_lid)
                        self._lane_discharged_ids[cand_lid].add(tid)
                        crossed_now = True

                # Queue / stationary verification with explicit short & long gap handling
                if lane_id is None:
                    state.verified_stationary_sec = 0.0
                    state.stationary_started_ts = None
                else:
                    lane_def = self._roi.lanes[lane_id]
                    in_q_zone = self._in_queue_zone(lane_def, anchor)
                    is_slow = speed <= self._cfg.stationary_speed_px_per_sec

                    if lane_id != prev_lane_id or not in_q_zone or not is_slow:
                        state.verified_stationary_sec = 0.0
                        state.stationary_started_ts = timestamp_sec if (in_q_zone and is_slow) else None
                    elif not state.seen_in_prev_update:
                        # Returned after missing frame(s): never treat unobserved dt as verified stationary time
                        if dt > self._cfg.max_occlusion_gap_sec + 1e-6:
                            # Long gap: reset continuity
                            state.verified_stationary_sec = 0.0
                            state.stationary_started_ts = timestamp_sec
                        else:
                            # Short gap: keep prior verified_stationary_sec unchanged
                            if state.stationary_started_ts is None:
                                state.stationary_started_ts = timestamp_sec
                    else:
                        # Consecutive observation: add observed dt to verified stationary time
                        if dt > self._cfg.max_occlusion_gap_sec + 1e-6:
                            state.verified_stationary_sec = 0.0
                            state.stationary_started_ts = timestamp_sec
                        else:
                            state.verified_stationary_sec += dt
                            if state.stationary_started_ts is None:
                                state.stationary_started_ts = timestamp_sec

                state.last_seen_ts = timestamp_sec
                state.last_anchor_xy = anchor
                state.current_lane_id = lane_id

            is_queued = False
            queued_wait = 0.0
            if lane_id is not None:
                occupancy_counts[lane_id] += 1
                occupancy_by_type[lane_id][det.vehicle_type] += 1
                if lane_id not in state.seen_in_lanes:
                    state.seen_in_lanes.add(lane_id)
                    self._lane_cumulative_ids[lane_id].add(tid)

                if state.verified_stationary_sec + 1e-6 >= self._cfg.min_stationary_sec:
                    is_queued = True
                    queued_wait = state.verified_stationary_sec
                    queued_counts[lane_id] += 1
                    queued_by_type[lane_id][det.vehicle_type] += 1
                    queued_waits[lane_id].append(queued_wait)
                    start_ts = state.stationary_started_ts
                    if start_ts is not None:
                        cur_oldest = oldest_queued_ts[lane_id]
                        if cur_oldest is None or start_ts < cur_oldest:
                            oldest_queued_ts[lane_id] = start_ts

            assignments.append(
                LaneAssignment(
                    detection=det,
                    anchor_xy=anchor,
                    lane_id=lane_id,
                    is_queued=is_queued,
                    queued_wait_sec=queued_wait,
                    speed_px_per_sec=state.speed_px_per_sec,
                    crossed_stop_line_now=crossed_now,
                )
            )

        # Mark active tracks absent in this frame so next return knows an occlusion gap occurred
        for tid, st in self._active_tracks.items():
            st.seen_in_prev_update = tid in seen_track_ids_this_frame

        observations: Dict[str, LaneObservation] = {}
        for lane_id in self._sorted_lane_ids:
            lane = self._roi.lanes[lane_id]
            waits = queued_waits.get(lane_id, [])
            avg_est_wait = (sum(waits) / len(waits)) if waits else 0.0
            max_est_wait = max(waits) if waits else None
            observations[lane_id] = LaneObservation(
                lane_id=lane_id,
                approach=lane.approach,
                timestamp_sec=timestamp_sec,
                source_type=SourceType.VIDEO,
                metric_precision=MetricPrecision.ESTIMATED,
                current_occupancy_count=occupancy_counts.get(lane_id, 0) if lane.observation_available else 0,
                queued_count=queued_counts.get(lane_id, 0) if lane.observation_available else 0,
                cumulative_count=len(self._lane_cumulative_ids.get(lane_id, set())) if lane.observation_available else 0,
                discharged_count=len(self._lane_discharged_ids.get(lane_id, set())) if lane.observation_available else 0,
                vehicle_counts_by_type=dict(occupancy_by_type[lane_id]),
                queued_counts_by_type=dict(queued_by_type[lane_id]),
                oldest_queued_arrival_sec=oldest_queued_ts[lane_id],
                estimated_wait_sec=avg_est_wait,
                estimated_max_queued_wait_sec=max_est_wait,
                capacity_pcu=lane.capacity_pcu,
                lane_role=lane.lane_role,
                scheduling_eligible=lane.scheduling_eligible,
                observation_available=lane.observation_available,
            )

        return LaneFrameAnalysis(
            timestamp_sec=timestamp_sec,
            observations=observations,
            assignments=assignments,
            expired_track_ids=expired_ids,
        )


def annotate_lane_analysis(
    frame: np.ndarray,
    roi_config: LaneROIConfig,
    analysis: LaneFrameAnalysis,
    lane_states: Optional[Dict[str, LaneState]] = None,
) -> np.ndarray:
    """Overlay lane ROI polygons, roles, stop lines, vehicle tags, and density stats."""
    canvas = frame.copy()
    overlay = canvas.copy()

    for lane_id, lane in roi_config.lanes.items():
        state = lane_states.get(lane_id) if lane_states else None
        if not lane.observation_available:
            fill_color = (80, 80, 80)
            border_color = (160, 160, 160)
        elif state is None:
            fill_color = (90, 90, 90)
            border_color = (200, 200, 200)
        elif state.congestion_level.value == "high":
            fill_color = (40, 40, 200)
            border_color = (60, 60, 255)
        elif state.congestion_level.value == "moderate":
            fill_color = (30, 165, 230)
            border_color = (40, 200, 255)
        else:
            fill_color = (45, 160, 60)
            border_color = (60, 220, 90)

        cv2.fillPoly(overlay, [lane.polygon_np], fill_color)
        cv2.polylines(canvas, [lane.polygon_np], isClosed=True, color=border_color, thickness=2)

        if lane.queue_polygon_np is not None:
            cv2.polylines(canvas, [lane.queue_polygon_np], isClosed=True, color=(255, 200, 0), thickness=1)

        s1 = (int(round(lane.stop_line[0][0])), int(round(lane.stop_line[0][1])))
        s2 = (int(round(lane.stop_line[1][0])), int(round(lane.stop_line[1][1])))
        cv2.line(canvas, s1, s2, (0, 255, 255), 3)
        stop_mid = (int(round((s1[0] + s2[0]) / 2.0)), int(round((s1[1] + s2[1]) / 2.0)))
        arrow_tip = (
            int(round(stop_mid[0] + lane.forward_unit[0] * 18.0)),
            int(round(stop_mid[1] + lane.forward_unit[1] * 18.0)),
        )
        cv2.arrowedLine(canvas, stop_mid, arrow_tip, (0, 255, 255), 2, tipLength=0.35)

    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, dst=canvas)

    frame_h, frame_w = canvas.shape[:2]

    for item in analysis.assignments:
        ax = max(0, min(int(round(item.anchor_xy[0])), frame_w - 1))
        ay = max(0, min(int(round(item.anchor_xy[1])), frame_h - 1))
        dot_color = (0, 0, 255) if item.is_queued else (255, 255, 0)
        cv2.circle(canvas, (ax, ay), 4, dot_color, -1)

        if item.lane_id is not None:
            tag = f"{item.lane_id}"
            if item.is_queued:
                tag += f" Q:{item.queued_wait_sec:.1f}s"
            else:
                tag += " MOV"
            if item.crossed_stop_line_now:
                tag += " +PASS"
            tx = max(4, min(ax + 6, frame_w - 110))
            ty = max(18, min(ay - 4, frame_h - 6))
            cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                tag,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (20, 20, 20) if not item.is_queued else (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    sorted_ids = sorted(roi_config.lanes.keys())
    panel_h = 18 * len(sorted_ids) + 12
    panel_y1 = max(34, frame_h - panel_h - 6)
    cv2.rectangle(canvas, (4, panel_y1), (min(frame_w - 4, 470), frame_h - 4), (18, 18, 18), -1)

    for idx, lid in enumerate(sorted_ids):
        obs = analysis.observations[lid]
        st = lane_states.get(lid) if lane_states else None
        role_tag = "IN" if obs.lane_role == LaneRole.INCOMING else (
            "OUT" if obs.lane_role == LaneRole.OUTGOING else "MON"
        )
        if not obs.observation_available:
            line = f"{lid}({obs.approach}/{role_tag}): UNAVAILABLE"
        elif st is not None:
            line = (
                f"{lid}({obs.approach}/{role_tag}): occ={obs.current_occupancy_count} q={obs.queued_count} "
                f"cum={obs.cumulative_count} out={obs.discharged_count} "
                f"PCU={st.pcu_load:.1f} d={st.density_score:.2f}[{st.congestion_level.value}]"
            )
        else:
            line = (
                f"{lid}({obs.approach}/{role_tag}): occ={obs.current_occupancy_count} q={obs.queued_count} "
                f"cum={obs.cumulative_count} out={obs.discharged_count}"
            )
        cv2.putText(
            canvas,
            line,
            (10, panel_y1 + 16 + idx * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    return canvas
