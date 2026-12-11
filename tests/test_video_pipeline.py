"""Unit tests for VideoPipeline (file/camera handling, timestamps, stride, cleanup)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import TerminationReason
from traffic_streamliner.vision import VehicleDetector, VideoPipeline, VideoSourceError
from tests.test_vision_detector import _FakeBoxes, _FakeResult, _FakeYOLO


def _create_temp_video(path: Path, num_frames: int = 8, fps: float = 20.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((180, 320, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_missing_and_invalid_video_file_raises_video_source_error(tmp_path: Path) -> None:
    cfg = load_config().vision
    detector = VehicleDetector(cfg, model_factory=lambda _: _FakeYOLO([]))

    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoSourceError):
        with VideoPipeline(missing, cfg, detector):
            pass

    invalid_file = tmp_path / "not_a_video.mp4"
    invalid_file.write_text("corrupted bytes", encoding="utf-8")
    with pytest.raises(VideoSourceError):
        with VideoPipeline(invalid_file, cfg, detector) as pipe:
            list(pipe.iter_frames())


def test_camera_open_failure_and_midstream_disconnect(tmp_path: Path) -> None:
    cfg = load_config().vision
    detector = VehicleDetector(cfg, model_factory=lambda _: _FakeYOLO([]))

    class _ClosedCam:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            self.released = True

    with pytest.raises(VideoSourceError):
        with VideoPipeline(0, cfg, detector, capture_factory=lambda _: _ClosedCam()):
            pass

    class _FlakyCam:
        def __init__(self) -> None:
            self.reads = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 30.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

        def read(self):
            self.reads += 1
            if self.reads <= 2:
                return True, np.zeros((180, 320, 3), dtype=np.uint8)
            return False, None

        def release(self) -> None:
            self.released = True

    flaky = _FlakyCam()
    with pytest.raises(VideoSourceError):
        with VideoPipeline(0, cfg, detector, capture_factory=lambda _: flaky) as pipe:
            list(pipe.iter_frames())
    assert flaky.released is True


def test_frame_stride_timestamps_unique_tracking_and_session_reset(tmp_path: Path) -> None:
    cfg = load_config().vision  # default frame_stride = 2, resize = 640x360
    video_path = tmp_path / "sample.mp4"
    _create_temp_video(video_path, num_frames=6, fps=20.0)

    # 3 processed frames (raw 0, 2, 4): track IDs 1 & 2 persist across frames
    box_f0 = _FakeBoxes(
        xyxy=np.array([[20, 20, 80, 80], [100, 30, 170, 90]], dtype=np.float32),
        conf=np.array([0.9, 0.85], dtype=np.float32),
        cls=np.array([2, 5], dtype=np.float32),
        id=np.array([1, 2], dtype=np.float32),
    )
    box_f1 = _FakeBoxes(
        xyxy=np.array([[25, 20, 85, 80], [105, 30, 175, 90]], dtype=np.float32),
        conf=np.array([0.91, 0.86], dtype=np.float32),
        cls=np.array([2, 5], dtype=np.float32),
        id=np.array([1, 2], dtype=np.float32),
    )
    box_f2 = _FakeBoxes(
        xyxy=np.array([[30, 20, 90, 80]], dtype=np.float32),
        conf=np.array([0.88], dtype=np.float32),
        cls=np.array([2], dtype=np.float32),
        id=np.array([1], dtype=np.float32),
    )

    fake_model = _FakeYOLO(
        [[_FakeResult(box_f0)], [_FakeResult(box_f1)], [_FakeResult(box_f2)]]
    )
    detector = VehicleDetector(cfg, model_factory=lambda _: fake_model, eager_load=True)
    out_vid = tmp_path / "annotated_out.mp4"

    timestamps: List[float] = []
    raw_indices: List[int] = []

    with VideoPipeline(video_path, cfg, detector) as pipe:
        # open() must reset predictor state for new session
        assert fake_model.predictor is None
        summary = pipe.run(
            output_video_path=out_vid,
            on_frame=lambda pkt: (
                timestamps.append(pkt.timestamp_sec),
                raw_indices.append(pkt.raw_frame_index),
            ),
        )

    assert raw_indices == [0, 2, 4]
    # Monotonically advancing timestamps reflecting skipped frames (0.0s, 0.1s, 0.2s at 20fps stride=2)
    assert len(timestamps) == 3
    assert timestamps[0] < timestamps[1] < timestamps[2]
    assert summary.raw_frames_read == 6
    assert summary.processed_frames == 3
    assert summary.unique_tracked_vehicles == 2  # IDs 1 and 2, NOT counted 5 times
    assert summary.unique_track_ids_observed == 2
    assert summary.estimated_unique_physical_vehicles == 2
    assert summary.termination_reason == TerminationReason.NORMAL_EOF
    assert summary.used_fallback_fps is False
    assert summary.vehicle_type_unique_counts["car"] == 1
    assert summary.vehicle_type_unique_counts["bus"] == 1
    assert summary.ended_normally is True
    assert out_vid.exists() and out_vid.stat().st_size > 0


def test_videowriter_failure_and_cleanup_on_errors(tmp_path: Path) -> None:
    cfg = load_config().vision
    video_path = tmp_path / "sample.mp4"
    _create_temp_video(video_path, num_frames=4, fps=20.0)
    detector = VehicleDetector(cfg, model_factory=lambda _: _FakeYOLO([]))

    class _BadWriter:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            self.released = True

    bad_writer = _BadWriter()
    with pytest.raises(VideoSourceError, match="VideoWriter"):
        with VideoPipeline(
            video_path, cfg, detector, writer_factory=lambda *args: bad_writer
        ) as pipe:
            list(pipe.iter_frames(output_video_path=tmp_path / "bad.mp4"))
    assert bad_writer.released is True
    assert pipe._cap is None


def test_fallback_fps_and_termination_reasons(tmp_path: Path) -> None:
    cfg = load_config().vision
    detector = VehicleDetector(cfg, model_factory=lambda _: _FakeYOLO([]))

    class _MockCapture:
        def __init__(self, total_reported: int, actual_frames: int, fps: float) -> None:
            self.total_reported = total_reported
            self.actual_frames = actual_frames
            self.fps = fps
            self.reads = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return self.fps
            if prop_id == cv2.CAP_PROP_FRAME_COUNT:
                return float(self.total_reported)
            return 0.0  # missing POS_MSEC -> estimated timestamps

        def read(self):
            if self.reads < self.actual_frames:
                self.reads += 1
                return True, np.zeros((180, 320, 3), dtype=np.uint8)
            return False, None

        def release(self) -> None:
            self.released = True

    # 1) Fallback FPS + max_frames termination
    (tmp_path / "fake.mp4").write_bytes(b"123")
    cap1 = _MockCapture(total_reported=20, actual_frames=20, fps=0.0)
    with VideoPipeline(tmp_path / "fake.mp4", cfg, detector, capture_factory=lambda _: cap1) as p1:
        s1 = p1.run(max_processed_frames=2)
    assert s1.used_fallback_fps is True
    assert s1.source_fps == 30.0
    assert s1.timestamp_source == "frame_index_estimated"
    assert s1.termination_reason == TerminationReason.MAX_FRAMES_REACHED
    assert s1.ended_normally is True
    assert cap1.released is True

    # 2) User-requested termination via StopIteration
    cap2 = _MockCapture(total_reported=20, actual_frames=20, fps=25.0)
    def _stop_after_one(pkt):
        if pkt.processed_index >= 0:
            raise StopIteration()
    with VideoPipeline(tmp_path / "fake.mp4", cfg, detector, capture_factory=lambda _: cap2) as p2:
        s2 = p2.run(on_frame=_stop_after_one)
    assert s2.termination_reason == TerminationReason.USER_STOPPED
    assert s2.ended_normally is True
    assert cap2.released is True

    # 3) Premature decode failure (reported 100 frames, failed after 4)
    cap3 = _MockCapture(total_reported=100, actual_frames=4, fps=25.0)
    with VideoPipeline(tmp_path / "fake.mp4", cfg, detector, capture_factory=lambda _: cap3) as p3:
        s3 = p3.run()
    assert s3.termination_reason == TerminationReason.PREMATURE_DECODE_FAILURE
    assert s3.ended_normally is False
    assert s3.error_message is not None
    assert cap3.released is True

