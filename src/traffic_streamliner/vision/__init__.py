"""YOLOv8 vehicle detection, ByteTrack tracking, lane ROI mapping, and video pipeline."""

from traffic_streamliner.vision.detector import (
    DetectionFrameResult,
    InferenceError,
    ModelLoadError,
    TemporalClassStabilizer,
    VehicleDetector,
    VisionError,
    annotate_detections,
)
from traffic_streamliner.vision.lane_roi import (
    LaneAnalyzer,
    LaneAssignment,
    LaneConfigError,
    LaneDefinition,
    LaneFrameAnalysis,
    LaneROIConfig,
    annotate_lane_analysis,
    load_lane_roi_config,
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
    "LaneAnalyzer",
    "LaneAssignment",
    "LaneConfigError",
    "LaneDefinition",
    "LaneFrameAnalysis",
    "LaneROIConfig",
    "ModelLoadError",
    "ProcessedFramePacket",
    "TemporalClassStabilizer",
    "VehicleDetector",
    "VideoPipeline",
    "VideoPipelineSummary",
    "VideoSourceError",
    "VisionError",
    "annotate_detections",
    "annotate_lane_analysis",
    "load_lane_roi_config",
]
