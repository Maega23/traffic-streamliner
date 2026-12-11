"""OpenCV video & webcam ingestion pipeline paired with VehicleDetector."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Callable, Dict, Iterator, List, Optional, Union

import cv2
import numpy as np

from traffic_streamliner.config import VisionConfig
from traffic_streamliner.core.models import TerminationReason, VehicleDetection, VehicleType
from traffic_streamliner.vision.detector import (
    DetectionFrameResult,
    VehicleDetector,
    VisionError,
    annotate_detections,
)


class VideoSourceError(VisionError):
    """Raised when a video file, camera stream, or output VideoWriter fails."""


@dataclass
class ProcessedFramePacket:
    """Single processed video frame output including timestamp and tracking metadata."""

    raw_frame_index: int
    processed_index: int
    timestamp_sec: float
    source_fps: float
    fps_is_fallback: bool
    timestamp_mode: str
    detections: List[VehicleDetection]
    tracked_count: int
    untracked_count: int
    unique_track_ids_so_far: int
    inference_latency_ms: float
    annotated_frame: np.ndarray


@dataclass
class VideoPipelineSummary:
    """Aggregate execution statistics for a completed video or camera session.

    Clearly distinguishes `unique_track_ids_observed` (distinct ByteTrack IDs assigned)
    from `estimated_unique_physical_vehicles` (a tracking-ID-based proxy, not a corrected
    physical vehicle count; subject to overcounting from ID switches and undercounting from
    missed detections. Callers must not sum lane-level cumulative counts across lanes to
    estimate global unique vehicles).
    """

    source_label: str
    is_live_camera: bool
    source_fps: float
    used_fallback_fps: bool
    timestamp_source: str
    raw_frames_read: int
    processed_frames: int
    total_elapsed_sec: float
    processing_fps: float
    avg_inference_latency_ms: float
    unique_track_ids_observed: int
    estimated_unique_physical_vehicles: int
    total_untracked_detections: int
    vehicle_type_unique_counts: Dict[str, int] = field(default_factory=dict)
    termination_reason: TerminationReason = TerminationReason.NORMAL_EOF
    ended_normally: bool = True
    error_message: Optional[str] = None

    @property
    def unique_tracked_vehicles(self) -> int:
        """Backward-compatible alias for `unique_track_ids_observed`."""
        return self.unique_track_ids_observed


class VideoPipeline:
    """Reads video files or webcam streams, applies frame stride/resizing, and tracks vehicles.

    Maintains accurate source timestamps across skipped frames, flags fallback FPS /
    estimated timestamps explicitly, validates VideoWriter creation, and releases
    capture/writer resources on all success and failure paths.
    """

    DEFAULT_FALLBACK_FPS: float = 30.0

    def __init__(
        self,
        source: Union[str, Path, int],
        vision_config: VisionConfig,
        detector: VehicleDetector,
        *,
        capture_factory: Optional[Callable[[Union[str, int]], AnyCapture]] = None,
        writer_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._source = source
        self._is_live_camera = isinstance(source, int) and not isinstance(source, bool)
        self._config = vision_config
        self._detector = detector
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._writer_factory = writer_factory or cv2.VideoWriter

        self._cap: Optional[AnyCapture] = None
        self._writer: Optional[Any] = None
        self._source_fps: float = self.DEFAULT_FALLBACK_FPS
        self._used_fallback_fps: bool = False
        self._expected_frame_count: int = 0
        self._timestamp_source: str = "source_pts"
        self._last_timestamp_sec: float = -1.0
        self._session_start_wall: float = 0.0
        self._raw_frames_read: int = 0
        self._termination_reason: TerminationReason = TerminationReason.NORMAL_EOF
        self._error_message: Optional[str] = None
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

    @property
    def used_fallback_fps(self) -> bool:
        return self._used_fallback_fps

    def open(self) -> None:
        """Open video/camera source, validate readability, and reset tracker state safely."""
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
                try:
                    cap.release()
                except Exception:
                    pass
            raise VideoSourceError(
                f"Failed to open {'camera stream' if self._is_live_camera else 'video file'}: "
                f"{self.source_label}"
            )

        self._cap = cap
        try:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if math.isfinite(raw_fps) and 0.0 < raw_fps < 240.0:
                self._source_fps = raw_fps
                self._used_fallback_fps = False
            else:
                self._source_fps = self.DEFAULT_FALLBACK_FPS
                self._used_fallback_fps = True

            raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            self._expected_frame_count = (
                int(raw_count) if (not self._is_live_camera and math.isfinite(raw_count) and raw_count > 0) else 0
            )
            self._timestamp_source = "wall_clock" if self._is_live_camera else "source_pts"
            self._last_timestamp_sec = -1.0
            self._session_start_wall = time.perf_counter()
            self._raw_frames_read = 0
            self._termination_reason = TerminationReason.NORMAL_EOF
            self._error_message = None
            self._unique_tracks.clear()
            self._detector.reset_tracker()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Release any open VideoCapture and VideoWriter handles safely."""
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

    def _compute_timestamp_sec(self, raw_frame_index: int) -> Tuple[float, str]:
        """Return monotonic timestamp and timestamp provenance mode."""
        if self._is_live_camera:
            ts = time.perf_counter() - self._session_start_wall
            mode = "wall_clock"
        else:
            assert self._cap is not None
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            frame_based_sec = raw_frame_index / self._source_fps
            if math.isfinite(pos_msec) and pos_msec > 0.0:
                candidate = pos_msec / 1000.0
                if candidate > self._last_timestamp_sec:
                    ts = candidate
                    mode = "source_pts"
                else:
                    ts = frame_based_sec
                    mode = "frame_index_estimated"
            else:
                ts = frame_based_sec
                mode = "source_pts" if raw_frame_index == 0 else "frame_index_estimated"

        if ts <= self._last_timestamp_sec:
            ts = self._last_timestamp_sec + (1.0 / self._source_fps)
            if not self._is_live_camera:
                mode = "frame_index_estimated"
        self._last_timestamp_sec = ts
        self._timestamp_source = mode
        return ts, mode

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        target_w = self._config.resize_width
        target_h = self._config.resize_height
        if frame.shape[1] == target_w and frame.shape[0] == target_h:
            return frame
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def _init_writer(self, output_video_path: Union[str, Path]) -> None:
        out_path = Path(output_video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(1.0, self._source_fps / self._config.frame_stride)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = self._writer_factory(
            str(out_path),
            fourcc,
            out_fps,
            (self._config.resize_width, self._config.resize_height),
        )
        if writer is None or not writer.isOpened():
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            raise VideoSourceError(
                f"Failed to initialize VideoWriter for output file '{out_path}' "
                f"(codec='mp4v', size=({self._config.resize_width}, {self._config.resize_height}))."
            )
        self._writer = writer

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

        try:
            if output_video_path is not None and self._writer is None:
                self._init_writer(output_video_path)

            raw_idx = 0
            self._raw_frames_read = 0
            processed_idx = 0
            stride = self._config.frame_stride
            run_start_wall = time.perf_counter()

            while True:
                if max_processed_frames is not None and processed_idx >= max_processed_frames:
                    self._termination_reason = TerminationReason.MAX_FRAMES_REACHED
                    break

                ret, frame = self._cap.read()
                if not ret or frame is None:
                    if raw_idx == 0:
                        self._termination_reason = TerminationReason.STREAM_ERROR
                        raise VideoSourceError(
                            f"Source '{self.source_label}' opened but yielded no readable frames "
                            "(corrupted video, unsupported codec, or disconnected camera)."
                        )
                    if self._is_live_camera and self._config.fail_on_stream_error:
                        self._termination_reason = TerminationReason.STREAM_ERROR
                        raise VideoSourceError(
                            f"Camera stream '{self.source_label}' disconnected mid-session at frame {raw_idx}."
                        )
                    if (
                        not self._is_live_camera
                        and self._expected_frame_count > 10
                        and raw_idx < int(0.85 * self._expected_frame_count)
                    ):
                        self._termination_reason = TerminationReason.PREMATURE_DECODE_FAILURE
                        self._error_message = (
                            f"Stream ended prematurely at raw frame {raw_idx} of "
                            f"expected {self._expected_frame_count}."
                        )
                    else:
                        self._termination_reason = TerminationReason.NORMAL_EOF
                    break

                self._raw_frames_read += 1
                if raw_idx % stride != 0:
                    raw_idx += 1
                    continue

                timestamp_sec, ts_mode = self._compute_timestamp_sec(raw_idx)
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
                    fps_is_fallback=self._used_fallback_fps,
                    timestamp_mode=ts_mode,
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
        except GeneratorExit:
            if self._termination_reason == TerminationReason.NORMAL_EOF:
                self._termination_reason = TerminationReason.USER_STOPPED
            raise
        except Exception as exc:
            if self._termination_reason == TerminationReason.NORMAL_EOF:
                self._termination_reason = TerminationReason.STREAM_ERROR
                self._error_message = str(exc)
            raise
        finally:
            self.close()

    def run(
        self,
        *,
        max_processed_frames: Optional[int] = None,
        output_video_path: Optional[Union[str, Path]] = None,
        on_frame: Optional[Callable[[ProcessedFramePacket], None]] = None,
    ) -> VideoPipelineSummary:
        """Process the stream and return explicit provenance, termination, and count stats."""
        wall_start = time.perf_counter()
        latencies: List[float] = []
        processed_frames = 0
        total_untracked = 0

        try:
            for packet in self.iter_frames(
                max_processed_frames=max_processed_frames,
                output_video_path=output_video_path,
            ):
                processed_frames += 1
                latencies.append(packet.inference_latency_ms)
                total_untracked += packet.untracked_count
                if on_frame is not None:
                    on_frame(packet)
        except StopIteration:
            self._termination_reason = TerminationReason.USER_STOPPED

        total_elapsed = max(1e-6, time.perf_counter() - wall_start)
        type_counts: Dict[str, int] = {vt.value: 0 for vt in VehicleType}
        for vtype in self._unique_tracks.values():
            type_counts[vtype.value] = type_counts.get(vtype.value, 0) + 1

        ended_normally = self._termination_reason in {
            TerminationReason.NORMAL_EOF,
            TerminationReason.MAX_FRAMES_REACHED,
            TerminationReason.USER_STOPPED,
        }

        return VideoPipelineSummary(
            source_label=self.source_label,
            is_live_camera=self._is_live_camera,
            source_fps=self._source_fps,
            used_fallback_fps=self._used_fallback_fps,
            timestamp_source=self._timestamp_source,
            raw_frames_read=self._raw_frames_read,
            processed_frames=processed_frames,
            total_elapsed_sec=total_elapsed,
            processing_fps=processed_frames / total_elapsed,
            avg_inference_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
            unique_track_ids_observed=len(self._unique_tracks),
            estimated_unique_physical_vehicles=len(self._unique_tracks),
            total_untracked_detections=total_untracked,
            vehicle_type_unique_counts=type_counts,
            termination_reason=self._termination_reason,
            ended_normally=ended_normally,
            error_message=self._error_message,
        )


class AnyCapture:
    """Minimal OpenCV VideoCapture interface protocol for type annotations."""

    def isOpened(self) -> bool: ...
    def read(self): ...
    def get(self, prop_id: int) -> float: ...
    def release(self) -> None: ...
