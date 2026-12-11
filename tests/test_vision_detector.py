"""Unit tests for VehicleDetector (network-free using mock YOLO results)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np
import pytest

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import VehicleType
from traffic_streamliner.vision import (
    InferenceError,
    ModelLoadError,
    VehicleDetector,
    annotate_detections,
)


@dataclass
class _FakeBoxes:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray
    id: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass
class _FakeResult:
    boxes: Optional[_FakeBoxes]


class _FakeYOLO:
    def __init__(self, scripted_results: List[List[_FakeResult]], fail_infer: bool = False) -> None:
        self._scripted = list(scripted_results)
        self._fail_infer = fail_infer
        self.calls: List[dict] = []
        self.predictor: Any = type("_Pred", (), {"trackers": ["dummy_tracker"]})()

    def track(self, **kwargs) -> List[_FakeResult]:
        self.calls.append(kwargs)
        if self._fail_infer:
            raise RuntimeError("Simulated inference failure")
        if self._scripted:
            return self._scripted.pop(0)
        return [_FakeResult(boxes=None)]


def _dummy_frame() -> np.ndarray:
    return np.zeros((360, 640, 3), dtype=np.uint8)


def test_coco_class_filtering_and_detection_conversion() -> None:
    cfg = load_config().vision
    boxes = _FakeBoxes(
        xyxy=np.array(
            [
                [10, 20, 110, 120],   # car (2)
                [150, 50, 200, 140],  # motorcycle (3)
                [220, 60, 340, 200],  # bus (5)
                [360, 80, 500, 240],  # truck (7)
                [5, 5, 30, 60],       # person (0) -> must be filtered out
            ],
            dtype=np.float32,
        ),
        conf=np.array([0.92, 0.81, 0.77, 0.88, 0.95], dtype=np.float32),
        cls=np.array([2, 3, 5, 7, 0], dtype=np.float32),
        id=np.array([101, 102, 103, 104, 999], dtype=np.float32),
    )
    fake_model = _FakeYOLO([[_FakeResult(boxes=boxes)]])
    detector = VehicleDetector(cfg, device="cpu", model_factory=lambda _: fake_model)

    res = detector.detect_and_track(_dummy_frame())
    assert len(res.detections) == 4
    assert [d.vehicle_type for d in res.detections] == [
        VehicleType.CAR,
        VehicleType.MOTORCYCLE,
        VehicleType.BUS,
        VehicleType.TRUCK,
    ]
    assert [d.track_id for d in res.detections] == [101, 102, 103, 104]
    assert res.detections[0].bbox_xyxy == (10, 20, 110, 120)
    assert res.detections[0].center_xy == (60.0, 70.0)
    assert res.unique_track_ids == {101, 102, 103, 104}
    assert res.untracked_count == 0
    assert fake_model.calls[0]["classes"] == [2, 3, 5, 7]
    assert fake_model.calls[0]["device"] == "cpu"


def test_missing_track_ids_are_not_fabricated_or_counted_as_unique() -> None:
    cfg = load_config().vision
    boxes = _FakeBoxes(
        xyxy=np.array([[10, 20, 60, 80], [100, 20, 180, 90]], dtype=np.float32),
        conf=np.array([0.80, 0.75], dtype=np.float32),
        cls=np.array([2, 7], dtype=np.float32),
        id=None,  # Tracker returned no IDs
    )
    fake_model = _FakeYOLO([[_FakeResult(boxes=boxes)]])
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model)

    res = detector.detect_and_track(_dummy_frame())
    assert len(res.detections) == 2
    assert all(d.track_id is None and not d.is_tracked for d in res.detections)
    assert res.untracked_count == 2
    assert len(res.tracked_detections) == 0
    assert res.unique_track_ids == set()

    # Also test NaN ID element
    boxes_nan = _FakeBoxes(
        xyxy=np.array([[10, 20, 60, 80], [100, 20, 180, 90]], dtype=np.float32),
        conf=np.array([0.80, 0.75], dtype=np.float32),
        cls=np.array([2, 2], dtype=np.float32),
        id=np.array([7.0, float("nan")], dtype=np.float32),
    )
    fake_model2 = _FakeYOLO([[_FakeResult(boxes=boxes_nan)]])
    detector2 = VehicleDetector(cfg, model_factory=lambda _: fake_model2)
    res2 = detector2.detect_and_track(_dummy_frame())
    assert res2.unique_track_ids == {7}
    assert res2.untracked_count == 1
    assert len(res2.tracked_detections) == 1


def test_reset_tracker_clears_predictor_state() -> None:
    cfg = load_config().vision
    fake_model = _FakeYOLO([])
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model, eager_load=True)
    assert fake_model.predictor is not None
    detector.reset_tracker()
    assert fake_model.predictor is None


def test_annotation_draws_on_frame_copy() -> None:
    cfg = load_config().vision
    boxes = _FakeBoxes(
        xyxy=np.array([[40, 40, 140, 120]], dtype=np.float32),
        conf=np.array([0.90], dtype=np.float32),
        cls=np.array([2], dtype=np.float32),
        id=np.array([12], dtype=np.float32),
    )
    fake_model = _FakeYOLO([[_FakeResult(boxes=boxes)]])
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model)
    frame = _dummy_frame()
    res = detector.detect_and_track(frame, annotate=True, timestamp_sec=1.5, processing_fps=10.0)
    assert res.annotated_frame is not None
    assert res.annotated_frame.shape == frame.shape
    assert np.any(res.annotated_frame != frame)
    assert np.all(frame == 0)  # Original frame untouched

    # Direct annotate_detections check for untracked label safety
    untracked_copy = annotate_detections(frame, res.detections)
    assert untracked_copy.shape == frame.shape


def test_model_load_and_inference_error_handling() -> None:
    cfg = load_config().vision

    def broken_factory(_):
        raise OSError("Weights corrupt")

    bad_detector = VehicleDetector(cfg, model_factory=broken_factory)
    with pytest.raises(ModelLoadError):
        bad_detector.load_model()

    failing_model = _FakeYOLO([], fail_infer=True)
    det_infer_err = VehicleDetector(cfg, model_factory=lambda _: failing_model)
    with pytest.raises(InferenceError):
        det_infer_err.detect_and_track(_dummy_frame())

    with pytest.raises(InferenceError):
        det_infer_err.detect_and_track(np.zeros((0, 0, 3), dtype=np.uint8))


def test_temporal_class_stabilizer_preserves_raw_type_and_resets() -> None:
    cfg = load_config().vision  # class_stabilization.enabled = True, window_size = 5
    # Track 10 seen as car (0.85), car (0.88), then transient bus (0.46)
    r0 = _FakeResult(
        _FakeBoxes(
            xyxy=np.array([[20, 20, 120, 120]], dtype=np.float32),
            conf=np.array([0.85], dtype=np.float32),
            cls=np.array([2], dtype=np.float32),
            id=np.array([10], dtype=np.float32),
        )
    )
    r1 = _FakeResult(
        _FakeBoxes(
            xyxy=np.array([[22, 22, 122, 122]], dtype=np.float32),
            conf=np.array([0.88], dtype=np.float32),
            cls=np.array([2], dtype=np.float32),
            id=np.array([10], dtype=np.float32),
        )
    )
    r2 = _FakeResult(
        _FakeBoxes(
            xyxy=np.array([[24, 24, 124, 124]], dtype=np.float32),
            conf=np.array([0.46], dtype=np.float32),
            cls=np.array([5], dtype=np.float32),  # transient bus prediction
            id=np.array([10], dtype=np.float32),
        )
    )
    fake_model = _FakeYOLO([[r0], [r1], [r2]])
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model)

    detector.detect_and_track(_dummy_frame(), annotate=False)
    detector.detect_and_track(_dummy_frame(), annotate=False)
    res2 = detector.detect_and_track(_dummy_frame(), annotate=False)
    det = res2.detections[0]
    assert det.raw_vehicle_type == VehicleType.BUS
    assert det.vehicle_type == VehicleType.CAR  # stabilized by history

    detector.reset_tracker()
    # After reset, track 10 starts fresh
    fake_model._scripted.append([r2])
    res3 = detector.detect_and_track(_dummy_frame(), annotate=False)
    assert res3.detections[0].vehicle_type == VehicleType.BUS


def test_annotation_stays_within_frame_bounds_and_below_hud() -> None:
    cfg = load_config().vision
    # Detection right at top-right corner and bottom-right corner
    boxes = _FakeBoxes(
        xyxy=np.array([[580, 2, 639, 50], [590, 320, 638, 359]], dtype=np.float32),
        conf=np.array([0.92, 0.85], dtype=np.float32),
        cls=np.array([2, 7], dtype=np.float32),
        id=np.array([1, 2], dtype=np.float32),
    )
    fake_model = _FakeYOLO([[_FakeResult(boxes=boxes)]])
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model)
    frame = _dummy_frame()
    res = detector.detect_and_track(frame, annotate=True, timestamp_sec=1.0, processing_fps=5.0)
    assert res.annotated_frame is not None
    assert res.annotated_frame.shape == frame.shape
    # Top HUD bar region (x=10..180, y=6..24) must not be painted with bright green label fill
    hud_patch = res.annotated_frame[8:22, 10:120]
    # Green box color is (46, 204, 113); ensure green channel isn't dominated by label fill
    assert not np.any((hud_patch[:, :, 1] == 204) & (hud_patch[:, :, 0] == 46))

