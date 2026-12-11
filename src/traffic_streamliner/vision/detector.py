"""YOLOv8 vehicle detection, temporal class stabilization, and ByteTrack wrapper for CPU."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import yaml

from traffic_streamliner.config import VisionConfig
from traffic_streamliner.core.models import VehicleDetection, VehicleType


class VisionError(RuntimeError):
    """Base exception for computer-vision pipeline failures."""


class ModelLoadError(VisionError):
    """Raised when the YOLOv8 model weights cannot be loaded or initialized."""


class InferenceError(VisionError):
    """Raised when YOLOv8 detection or ByteTrack tracking fails on a frame."""


_CLASS_COLORS_BGR: Dict[VehicleType, Tuple[int, int, int]] = {
    VehicleType.CAR: (46, 204, 113),        # Emerald green
    VehicleType.MOTORCYCLE: (241, 196, 15), # Amber yellow
    VehicleType.BUS: (52, 152, 219),        # Orange/amber-blue
    VehicleType.TRUCK: (231, 76, 60),       # Coral red
}


@dataclass
class DetectionFrameResult:
    """Structured per-frame detection & tracking output."""

    detections: List[VehicleDetection]
    inference_latency_ms: float
    untracked_count: int
    unique_track_ids: Set[int] = field(default_factory=set)
    annotated_frame: Optional[np.ndarray] = None

    @property
    def tracked_detections(self) -> List[VehicleDetection]:
        """Return only detections that carry a valid persistent tracking ID."""
        return [d for d in self.detections if d.track_id is not None]


class TemporalClassStabilizer:
    """Confidence-weighted sliding-window vehicle-class stabilizer per track ID.

    Smooths transient single-frame misclassifications (e.g., an overhead sedan
    briefly predicted as a bus on entry) using recent observations and confidence
    scores, while preserving `raw_vehicle_type` on every VehicleDetection.
    """

    def __init__(self, *, enabled: bool = True, window_size: int = 5) -> None:
        self._enabled = enabled
        self._window_size = max(1, int(window_size))
        self._history: Dict[int, Deque[Tuple[VehicleType, float]]] = defaultdict(
            lambda: deque(maxlen=self._window_size)
        )

    def reset(self) -> None:
        """Clear accumulated track-class observations."""
        self._history.clear()

    def stabilize(
        self,
        track_id: Optional[int],
        raw_type: VehicleType,
        confidence: float,
    ) -> VehicleType:
        """Return stabilized VehicleType for `track_id` without modifying `raw_type`."""
        if not self._enabled or track_id is None:
            return raw_type

        window = self._history[track_id]
        window.append((raw_type, max(0.0, float(confidence))))

        scores: Dict[VehicleType, float] = {}
        for vtype, conf in window:
            scores[vtype] = scores.get(vtype, 0.0) + conf

        # Pick highest cumulative confidence; break ties in favor of current raw_type
        best_type = raw_type
        best_score = scores.get(raw_type, -1.0)
        for vtype, total_conf in scores.items():
            if total_conf > best_score + 1e-9:
                best_type = vtype
                best_score = total_conf
        return best_type


def _default_model_factory(model_name: str) -> Any:
    """Load an Ultralytics YOLO model instance."""
    from ultralytics import YOLO

    return YOLO(model_name)


def _to_numpy(tensor_or_array: Any) -> np.ndarray:
    """Convert a PyTorch tensor or array-like object into a NumPy ndarray."""
    if hasattr(tensor_or_array, "detach"):
        tensor_or_array = tensor_or_array.detach()
    if hasattr(tensor_or_array, "cpu"):
        tensor_or_array = tensor_or_array.cpu()
    if hasattr(tensor_or_array, "numpy"):
        return np.asarray(tensor_or_array.numpy())
    return np.asarray(tensor_or_array)


def annotate_detections(
    frame: np.ndarray,
    detections: List[VehicleDetection],
    *,
    timestamp_sec: Optional[float] = None,
    fps: Optional[float] = None,
) -> np.ndarray:
    """Draw bounding boxes, labels, confidence scores, and track IDs safely within bounds."""
    annotated = frame.copy()
    frame_h, frame_w = annotated.shape[:2]

    # Draw HUD bar first and adapt its width to frame dimensions
    hud_bottom = 0
    if timestamp_sec is not None or fps is not None:
        hud_parts = []
        if timestamp_sec is not None:
            hud_parts.append(f"t={timestamp_sec:.2f}s")
        if fps is not None:
            hud_parts.append(f"proc={fps:.1f} FPS")
        tracked = sum(1 for d in detections if d.track_id is not None)
        hud_parts.append(f"veh={len(detections)} (tracked={tracked})")
        hud_text = " | ".join(hud_parts)
        (hud_w, hud_h), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        hud_x2 = min(frame_w - 4, 18 + hud_w)
        hud_bottom = min(frame_h - 4, 12 + hud_h)
        cv2.rectangle(annotated, (4, 4), (hud_x2, hud_bottom), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            hud_text,
            (10, hud_bottom - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        x1_c = max(0, min(x1, frame_w - 1))
        y1_c = max(0, min(y1, frame_h - 1))
        x2_c = max(0, min(x2, frame_w - 1))
        y2_c = max(0, min(y2, frame_h - 1))

        color = _CLASS_COLORS_BGR.get(det.vehicle_type, (255, 255, 255))
        cv2.rectangle(annotated, (x1_c, y1_c), (x2_c, y2_c), color, 2)

        cx = max(0, min(int(round(det.center_xy[0])), frame_w - 1))
        cy = max(0, min(int(round(det.center_xy[1])), frame_h - 1))
        cv2.circle(annotated, (cx, cy), 3, color, -1)

        id_text = f"ID:{det.track_id}" if det.track_id is not None else "UNTRACKED"
        label = f"{det.vehicle_type.value} {det.confidence:.2f} | {id_text}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1
        )
        box_w = text_w + 6
        box_h = text_h + baseline + 4

        # Clamp horizontally inside frame
        bg_x1 = max(2, min(x1_c, max(2, frame_w - box_w - 2)))
        bg_x2 = min(frame_w - 2, bg_x1 + box_w)

        # Prefer above box if clear of top edge and HUD; otherwise place inside box / below HUD
        min_safe_top = (hud_bottom + 4) if hud_bottom > 0 else 2
        above_top = y1_c - box_h - 2
        if above_top >= min_safe_top:
            bg_y1 = above_top
        else:
            bg_y1 = max(min_safe_top, min(y1_c + 2, frame_h - box_h - 2))
        bg_y2 = min(frame_h - 2, bg_y1 + box_h)
        text_y = max(bg_y1 + text_h + 1, bg_y2 - baseline - 1)

        cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (bg_x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    return annotated


class VehicleDetector:
    """CPU-ready YOLOv8n vehicle detector paired with configurable ByteTrack tracking.

    Filters strictly to configured COCO vehicle classes, applies optional temporal
    confidence-weighted class stabilization while preserving raw YOLO classes, keeps
    missing track IDs explicitly as `None`, and resets tracker state between sessions.
    """

    def __init__(
        self,
        vision_config: VisionConfig,
        *,
        device: str = "cpu",
        model_factory: Optional[Callable[[str], Any]] = None,
        eager_load: bool = False,
    ) -> None:
        self._config = vision_config
        self._device = device
        self._model_factory = model_factory or _default_model_factory
        self._model: Any = None
        self._runtime_tracker_path: Optional[Path] = None

        self._stabilizer = TemporalClassStabilizer(
            enabled=vision_config.class_stabilization.enabled,
            window_size=vision_config.class_stabilization.window_size,
        )

        self._class_id_to_vehicle: Dict[int, VehicleType] = {}
        for name, coco_id in vision_config.target_classes.items():
            self._class_id_to_vehicle[int(coco_id)] = VehicleType(name)
        self._target_class_ids: List[int] = sorted(self._class_id_to_vehicle.keys())

        if eager_load:
            self.load_model()

    @property
    def target_class_map(self) -> Dict[int, VehicleType]:
        """Return the COCO class ID -> VehicleType mapping."""
        return dict(self._class_id_to_vehicle)

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying YOLO model has been loaded."""
        return self._model is not None

    def _resolve_tracker_arg(self) -> str:
        """Return configured tracker YAML path, materializing custom ByteTrack params."""
        if self._config.tracker != "bytetrack.yaml":
            return self._config.tracker
        if self._runtime_tracker_path is None or not self._runtime_tracker_path.exists():
            bt = self._config.bytetrack
            payload = {
                "tracker_type": "bytetrack",
                "track_high_thresh": bt.track_high_thresh,
                "track_low_thresh": bt.track_low_thresh,
                "new_track_thresh": bt.new_track_thresh,
                "track_buffer": bt.track_buffer,
                "match_thresh": bt.match_thresh,
                "fuse_score": bt.fuse_score,
            }
            fd, tmp_name = tempfile.mkstemp(prefix="ts_bytetrack_", suffix=".yaml")
            with open(fd, "w", encoding="utf-8") as handle:
                yaml.safe_dump(payload, handle, sort_keys=False)
            self._runtime_tracker_path = Path(tmp_name)
        return str(self._runtime_tracker_path)

    def close(self) -> None:
        """Clean up temporary runtime tracker configuration files."""
        if self._runtime_tracker_path is not None:
            try:
                self._runtime_tracker_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._runtime_tracker_path = None

    def __del__(self) -> None:
        self.close()

    def load_model(self) -> None:
        """Load the configured YOLOv8 weights; raises ModelLoadError on failure."""
        if self._model is not None:
            return
        try:
            self._model = self._model_factory(self._config.model_name)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLOv8 model '{self._config.model_name}' on device '{self._device}': {exc}"
            ) from exc

    def reset_tracker(self) -> None:
        """Reset ByteTrack predictor state and temporal class stabilizer between sessions."""
        self._stabilizer.reset()
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None:
            if hasattr(predictor, "trackers"):
                predictor.trackers = []
            self._model.predictor = None

    def _extract_detections(self, result: Any) -> Tuple[List[VehicleDetection], int]:
        """Convert Ultralytics tracking boxes into stabilized VehicleDetection instances."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return [], 0

        xyxy_arr = _to_numpy(boxes.xyxy)
        conf_arr = _to_numpy(boxes.conf)
        cls_arr = _to_numpy(boxes.cls)

        raw_ids = getattr(boxes, "id", None)
        ids_arr: Optional[np.ndarray] = _to_numpy(raw_ids) if raw_ids is not None else None

        detections: List[VehicleDetection] = []
        untracked_count = 0

        for idx in range(len(xyxy_arr)):
            coco_cls = int(round(float(cls_arr[idx])))
            raw_vehicle_type = self._class_id_to_vehicle.get(coco_cls)
            if raw_vehicle_type is None:
                continue

            x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy_arr[idx][:4])
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            confidence = float(conf_arr[idx])

            track_id: Optional[int] = None
            if ids_arr is not None and idx < len(ids_arr):
                raw_id = float(ids_arr[idx])
                if math.isfinite(raw_id) and raw_id >= 0:
                    track_id = int(round(raw_id))

            if track_id is None:
                untracked_count += 1

            stabilized_type = self._stabilizer.stabilize(track_id, raw_vehicle_type, confidence)

            detections.append(
                VehicleDetection(
                    track_id=track_id,
                    vehicle_type=stabilized_type,
                    raw_vehicle_type=raw_vehicle_type,
                    confidence=confidence,
                    bbox_xyxy=(x1, y1, x2, y2),
                    center_xy=(center_x, center_y),
                )
            )

        return detections, untracked_count

    def detect_and_track(
        self,
        frame: np.ndarray,
        *,
        persist: bool = True,
        annotate: bool = True,
        timestamp_sec: Optional[float] = None,
        processing_fps: Optional[float] = None,
    ) -> DetectionFrameResult:
        """Run YOLOv8 detection + ByteTrack tracking on a single BGR frame."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            raise InferenceError("Input frame must be a non-empty 3D BGR numpy.ndarray.")

        self.load_model()
        tracker_arg = self._resolve_tracker_arg()

        t_start = time.perf_counter()
        try:
            results = self._model.track(
                source=frame,
                persist=persist,
                tracker=tracker_arg,
                conf=self._config.confidence_threshold,
                iou=self._config.iou_threshold,
                classes=self._target_class_ids,
                device=self._device,
                verbose=False,
            )
        except Exception as exc:
            raise InferenceError(f"YOLOv8/ByteTrack inference failed: {exc}") from exc
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        if not results:
            detections: List[VehicleDetection] = []
            untracked_count = 0
        else:
            detections, untracked_count = self._extract_detections(results[0])

        unique_ids = {d.track_id for d in detections if d.track_id is not None}
        annotated = (
            annotate_detections(
                frame,
                detections,
                timestamp_sec=timestamp_sec,
                fps=processing_fps,
            )
            if annotate
            else None
        )

        return DetectionFrameResult(
            detections=detections,
            inference_latency_ms=latency_ms,
            untracked_count=untracked_count,
            unique_track_ids=unique_ids,
            annotated_frame=annotated,
        )
