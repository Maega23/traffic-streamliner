"""YOLOv8 vehicle detection, ByteTrack tracking, and video ingestion pipeline."""

from traffic_streamliner.vision.detector import (
    DetectionFrameResult,
    InferenceError,
    ModelLoadError,
    VehicleDetector,
    VisionError,
    annotate_detections,
)
from traffic_streamliner.vision.video_pipeline import (
    ProcessedFramePacket,
    VideoPipeline,
    VideoPipelineSummary,
    VideoSourceError,
)

__all__ = [
    "DetectionFrameResult",
    "InferenceError",
    "ModelLoadError",
    "ProcessedFramePacket",
    "VehicleDetector",
    "VideoPipeline",
    "VideoPipelineSummary",
    "VideoSourceError",
    "VisionError",
    "annotate_detections",
]
