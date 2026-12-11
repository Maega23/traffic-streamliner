"""Command-line demonstration for YOLOv8n vehicle detection and ByteTrack tracking.

Example usage:
    python scripts/demo_detection.py --source data/samples/car-detection.mp4 --max-frames 60 --save-frames-dir data/outputs/frames
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Union

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.vision import VehicleDetector, VideoPipeline, VisionError


def _parse_source(raw: str) -> Union[Path, int]:
    if raw.isdigit():
        return int(raw)
    return Path(raw)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner Phase 3 CLI Vehicle Detection & Tracking Demo"
    )
    parser.add_argument(
        "--source",
        default="data/samples/car-detection.mp4",
        help="Path to video file or integer webcam index (e.g., 0).",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default_config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum processed frames (optional).",
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional output path to save annotated MP4 video.",
    )
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional directory to save key annotated PNG frames.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames in an OpenCV window (press 'q' to stop).",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))
    detector = VehicleDetector(config.vision, device=config.system.device)
    source = _parse_source(args.source)

    frames_dir = Path(args.save_frames_dir) if args.save_frames_dir else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    saved_with_detections = 0
    latencies_ms = []

    def on_frame(packet) -> None:
        nonlocal saved_with_detections
        latencies_ms.append(packet.inference_latency_ms)
        ids_preview = sorted(d.track_id for d in packet.detections if d.track_id is not None)
        if packet.detections or packet.processed_index % 25 == 0:
            print(
                f"[frame raw={packet.raw_frame_index:03d} proc={packet.processed_index:03d} "
                f"t={packet.timestamp_sec:6.2f}s] det={len(packet.detections)} "
                f"tracked={packet.tracked_count} untracked={packet.untracked_count} "
                f"unique_so_far={packet.unique_track_ids_so_far} "
                f"latency={packet.inference_latency_ms:6.1f}ms ids={ids_preview}"
            )
        if frames_dir is not None and packet.detections and saved_with_detections < 6:
            out_img = frames_dir / f"detected_proc_{packet.processed_index:03d}_raw_{packet.raw_frame_index:03d}.png"
            cv2.imwrite(str(out_img), packet.annotated_frame)
            saved_with_detections += 1
        if args.show:
            cv2.imshow("Traffic Streamliner - Detection Demo", packet.annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise StopIteration("User pressed 'q' to stop preview.")

    try:
        with VideoPipeline(source, config.vision, detector) as pipeline:
            summary = pipeline.run(
                max_processed_frames=args.max_frames,
                output_video_path=args.save_video,
                on_frame=on_frame,
            )
    except StopIteration:
        print("\nPreview stopped by user.")
        if args.show:
            cv2.destroyAllWindows()
        return 0
    except VisionError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        if args.show:
            cv2.destroyAllWindows()
        return 1

    if args.show:
        cv2.destroyAllWindows()

    print("\n=== Phase 3 Detection & Tracking Summary ===")
    print(f"Source:                           {summary.source_label}")
    print(f"Source FPS:                       {summary.source_fps:.2f} (fallback={summary.used_fallback_fps})")
    print(f"Timestamp Mode:                   {summary.timestamp_source}")
    print(f"Termination Reason:               {summary.termination_reason.value}")
    print(f"Raw Frames Read:                  {summary.raw_frames_read}")
    print(f"Processed Frames:                 {summary.processed_frames}")
    print(f"Total Elapsed (wall):             {summary.total_elapsed_sec:.2f} s")
    print(f"Processing Speed:                 {summary.processing_fps:.2f} FPS")
    print(f"Avg Inference Latency:            {summary.avg_inference_latency_ms:.2f} ms/frame")
    if len(latencies_ms) > 1:
        steady_avg = sum(latencies_ms[1:]) / len(latencies_ms[1:])
        print(f"Steady-State Latency:             {steady_avg:.2f} ms/frame (excluding frame 0 warmup)")
    print(f"Unique Track IDs Observed:        {summary.unique_track_ids_observed}")
    print(f"Estimated Unique Vehicles:        {summary.estimated_unique_physical_vehicles} (estimate; affected by ID switches/misses)")
    print(f"Untracked Detections:             {summary.total_untracked_detections}")
    print(f"Unique Tracked Counts by Class:   {summary.vehicle_type_unique_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
