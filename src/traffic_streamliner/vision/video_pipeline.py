"""OpenCV video & webcam ingestion pipeline paired with VehicleDetector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable, Dict, Iterator, List, Optional, Union

import cv2
import numpy as np

from traffic_streamliner.config import VisionConfig
from traffic_streamliner.core.models import VehicleDetection, VehicleType
from traffic_streamliner.vision.detector import (
    DetectionFrameResult,
    VehicleDetector,
    VisionError,
    annotate_detections,
)


class VideoSourceError(VisionError):
    """Raised when a video file or camera stream cannot be opened or read."""


@dataclass
class ProcessedFramePacket:
    """Single processed video frame output including timestamp and tracking counts."""

    raw_frame_index: int
    processed_index: int
    timestamp_sec: float
    source_fps: float
    detections: List[VehicleDetection]
    tracked_count: int
    untracked_count: int
    unique_track_ids_so_far: int
    inference_latency_ms: float
    annotated_frame: np.ndarray


@dataclass
class VideoPipelineSummary:
    """Aggregate execution statistics for a completed video or camera session."""

    source_label: str
    is_live_camera: bool
    source_fps: float
    raw_frames_read: int
    processed_frames: int
    total_elapsed_sec: float
    processing_fps: float
    avg_inference_latency_ms: float
    unique_tracked_vehicles: int
    total_untracked_detections: int
    vehicle_type_unique_counts: Dict[str, int] = field(default_factory=dict)
    ended_normally: bool = True
    error_message: Optional[str] = None


class VideoPipeline:
    """Reads video files or webcam streams, applies frame stride/resizing, and tracks vehicles.

    Maintains accurate source timestamps across skipped frames and guarantees capture/writer
    resource cleanup via context management (`with VideoPipeline(...) as p:`).
    """

    def __init__(
        self,
        source: Union[str, Path, int],
        vision_config: VisionConfig,
        detector: VehicleDetector,
        *,
        capture_factory: Optional[Callable[[Union[str, int]], AnyCapture]] = None,
    ) -> None:
        self._source = source
        self._is_live_camera = isinstance(source, int) and not isinstance(source, bool)
        self._config = vision_config
        self._detector = detector
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._cap: Optional[AnyCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._source_fps: float = 30.0
        self._last_timestamp_sec: float = -1.0
        self._session_start_wall: float = 0.0
        self._raw_frames_read: int = 0
        self._unique_tracks: Dict[int, VehicleType] = {}

    def __enter__(self) -> "VideoPipeline":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def source_label(self) -> str:
        return f"camera:{self._source}" if self._is_live_camera else str(self._source)

    @property
    def source_fps(self) -> float:
        return self._source_fps

    def open(self) -> None:
        """Open video/camera source, validate readability, and reset detector tracker state."""
        if self._cap is not None:
            return

        if not self._is_live_camera:
            source_path = Path(str(self._source))
            if not source_path.exists() or not source_path.is_file():
                raise VideoSourceError(f"Video file does not exist: {source_path}")
            capture_arg: Union[str, int] = str(source_path)
        else:
            capture_arg = int(self._source)

        cap = self._capture_factory(capture_arg)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise VideoSourceError(
                f"Failed to open {'camera stream' if self._is_live_camera else 'video file'}: "
                f"{self.source_label}"
            )

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._source_fps = fps if fps > 0.0 and fps < 240.0 else 30.0
        self._cap = cap
        self._last_timestamp_sec = -1.0
        self._session_start_wall = time.perf_counter()
        self._raw_frames_read = 0
        self._unique_tracks.clear()
        self._detector.reset_tracker()

    def close(self) -> None:
        """Release any open VideoCapture and VideoWriter handles."""
        if self._writer is not None:
            try:
                self._writer.release()
            finally:
                self._writer = None
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def _compute_timestamp_sec(self, raw_frame_index: int) -> float:
        """Return accurate monotonic source video timestamp accounting for frame skipping."""
        if self._is_live_camera:
            ts = time.perf_counter() - self._session_start_wall
        else:
            assert self._cap is not None
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            frame_based_sec = raw_frame_index / self._source_fps
            if pos_msec > 0.0:
                candidate = pos_msec / 1000.0
                # Some codecs report 0 or freeze POS_MSEC; prefer strictly advancing clock
                ts = candidate if candidate > self._last_timestamp_sec else frame_based_sec
            else:
                ts = frame_based_sec

        if ts <= self._last_timestamp_sec:
            ts = self._last_timestamp_sec + (1.0 / self._source_fps)
        self._last_timestamp_sec = ts
        return ts

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        target_w = self._config.resize_width
        target_h = self._config.resize_height
        if frame.shape[1] == target_w and frame.shape[0] == target_h:
            return frame
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def iter_frames(
        self,
        *,
        max_processed_frames: Optional[int] = None,
        output_video_path: Optional[Union[str, Path]] = None,
    ) -> Iterator[ProcessedFramePacket]:
        """Yield ProcessedFramePacket items across the video or camera stream."""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        if output_video_path is not None and self._writer is None:
            out_path = Path(output_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_fps = max(1.0, self._source_fps / self._config.frame_stride)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(out_path),
                fourcc,
                out_fps,
                (self._config.resize_width, self._config.resize_height),
            )

        raw_idx = 0
        self._raw_frames_read = 0
        processed_idx = 0
        stride = self._config.frame_stride
        run_start_wall = time.perf_counter()

        try:
            while True:
                if max_processed_frames is not None and processed_idx >= max_processed_frames:
                    break

                ret, frame = self._cap.read()
                if not ret or frame is None:
                    if raw_idx == 0:
                        raise VideoSourceError(
                            f"Source '{self.source_label}' opened but yielded no readable frames "
                            "(corrupted video, unsupported codec, or disconnected camera)."
                        )
                    if self._is_live_camera and self._config.fail_on_stream_error:
                        raise VideoSourceError(
                            f"Camera stream '{self.source_label}' disconnected mid-session at frame {raw_idx}."
                        )
                    # Normal end-of-video stream
                    break

                self._raw_frames_read += 1
                if raw_idx % stride != 0:
                    raw_idx += 1
                    continue

                timestamp_sec = self._compute_timestamp_sec(raw_idx)
                resized = self._resize_frame(frame)

                elapsed_wall = max(1e-6, time.perf_counter() - run_start_wall)
                running_fps = (processed_idx + 1) / elapsed_wall

                det_res: DetectionFrameResult = self._detector.detect_and_track(
                    resized,
                    persist=True,
                    annotate=False,
                )

                for det in det_res.detections:
                    if det.track_id is not None:
                        self._unique_tracks[det.track_id] = det.vehicle_type

                annotated = annotate_detections(
                    resized,
                    det_res.detections,
                    timestamp_sec=timestamp_sec,
                    fps=running_fps,
                )

                if self._writer is not None:
                    self._writer.write(annotated)

                packet = ProcessedFramePacket(
                    raw_frame_index=raw_idx,
                    processed_index=processed_idx,
                    timestamp_sec=timestamp_sec,
                    source_fps=self._source_fps,
                    detections=det_res.detections,
                    tracked_count=len(det_res.tracked_detections),
                    untracked_count=det_res.untracked_count,
                    unique_track_ids_so_far=len(self._unique_tracks),
                    inference_latency_ms=det_res.inference_latency_ms,
                    annotated_frame=annotated,
                )
                raw_idx += 1
                processed_idx += 1
                yield packet
        finally:
            self.close()

    def run(
        self,
        *,
        max_processed_frames: Optional[int] = None,
        output_video_path: Optional[Union[str, Path]] = None,
        on_frame: Optional[Callable[[ProcessedFramePacket], None]] = None,
    ) -> VideoPipelineSummary:
        """Process the stream to completion (or max_processed_frames) and return summary stats."""
        wall_start = time.perf_counter()
        latencies: List[float] = []
        raw_frames_read = 0
        processed_frames = 0
        total_untracked = 0

        for packet in self.iter_frames(
            max_processed_frames=max_processed_frames,
            output_video_path=output_video_path,
        ):
            raw_frames_read = packet.raw_frame_index + 1
            processed_frames += 1
            latencies.append(packet.inference_latency_ms)
            total_untracked += packet.untracked_count
            if on_frame is not None:
                on_frame(packet)

        total_elapsed = max(1e-6, time.perf_counter() - wall_start)
        type_counts: Dict[str, int] = {vt.value: 0 for vt in VehicleType}
        for vtype in self._unique_tracks.values():
            type_counts[vtype.value] = type_counts.get(vtype.value, 0) + 1

        return VideoPipelineSummary(
            source_label=self.source_label,
            is_live_camera=self._is_live_camera,
            source_fps=self._source_fps,
            raw_frames_read=self._raw_frames_read,
            processed_frames=processed_frames,
            total_elapsed_sec=total_elapsed,
            processing_fps=processed_frames / total_elapsed,
            avg_inference_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
            unique_tracked_vehicles=len(self._unique_tracks),
            total_untracked_detections=total_untracked,
            vehicle_type_unique_counts=type_counts,
            ended_normally=True,
            error_message=None,
        )


# Type protocol helper for capture_factory
class AnyCapture:
    """Minimal OpenCV VideoCapture interface protocol for type annotations."""

    def isOpened(self) -> bool: ...
    def read(self): ...
    def get(self, prop_id: int) -> float: ...
    def release(self) -> None: ...
