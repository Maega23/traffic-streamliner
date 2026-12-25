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
from traffic_streamliner.vision.video_signal_bridge import (
    DEPLOYMENT_DISCLAIMER,
    VideoSignalBridge,
    VideoSignalStep,
    annotate_virtual_signal_hud,
)

__all__ = [
    "DEPLOYMENT_DISCLAIMER",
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
    "VideoSignalBridge",
    "VideoSignalStep",
    "VideoSourceError",
    "VisionError",
    "annotate_detections",
    "annotate_lane_analysis",
    "annotate_virtual_signal_hud",
    "load_lane_roi_config",
]
