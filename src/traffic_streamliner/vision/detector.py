"""YOLOv8 vehicle detection and ByteTrack tracking wrapper for CPU execution."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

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
    VehicleType.BUS: (52, 152, 219),        # Sky blue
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
    """Draw bounding boxes, vehicle labels, confidence scores, and track IDs onto a copy of frame."""
    annotated = frame.copy()

    # Draw HUD bar first so detection labels can avoid overlapping it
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
        hud_bottom = 28
        cv2.rectangle(annotated, (6, 6), (min(annotated.shape[1] - 6, 460), hud_bottom), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            hud_text,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = _CLASS_COLORS_BGR.get(det.vehicle_type, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        cx, cy = int(round(det.center_xy[0])), int(round(det.center_xy[1]))
        cv2.circle(annotated, (cx, cy), 3, color, -1)

        id_text = f"ID:{det.track_id}" if det.track_id is not None else "UNTRACKED"
        label = f"{det.vehicle_type.value} {det.confidence:.2f} | {id_text}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        # Place label above box unless it would clip off-screen or collide with the HUD
        if y1 - (text_h + 8) > hud_bottom:
            label_y = y1 - 4
        else:
            label_y = min(y1 + text_h + 6, max(y2 - 4, text_h + 6))

        cv2.rectangle(
            annotated,
            (x1, label_y - text_h - 4),
            (x1 + text_w + 6, label_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    return annotated


class VehicleDetector:
    """CPU-ready YOLOv8n vehicle detector paired with ByteTrack multi-object tracking.

    Filters strictly to the configured COCO vehicle classes (car, motorcycle, bus, truck),
    preserves persistent track IDs across consecutive frames, and resets tracker state
    cleanly between separate video sessions.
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
        """Reset ByteTrack predictor state when starting a new video session."""
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None:
            if hasattr(predictor, "trackers"):
                predictor.trackers = []
            self._model.predictor = None

    def _extract_detections(self, result: Any) -> Tuple[List[VehicleDetection], int]:
        """Convert Ultralytics prediction/tracking boxes into VehicleDetection instances."""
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
            vehicle_type = self._class_id_to_vehicle.get(coco_cls)
            if vehicle_type is None:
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

            detections.append(
                VehicleDetection(
                    track_id=track_id,
                    vehicle_type=vehicle_type,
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

        t_start = time.perf_counter()
        try:
            results = self._model.track(
                source=frame,
                persist=persist,
                tracker=self._config.tracker,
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
