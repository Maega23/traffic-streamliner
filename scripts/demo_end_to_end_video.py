"""Phase 13 End-to-End Offline Video-Driven Adaptive Signal Control Demonstration.

Connects the complete pipeline strictly causally (zero future-frame leakage):
  YOLOv8 -> ByteTrack -> Lane ROI Analysis -> PCU Density -> StarvationMonitor -> Scheduler -> Virtual SignalController

IMPORTANT: Offline research demonstration only; uses VIDEO/ESTIMATED telemetry and a virtual FSM,
NOT a physical road signal controller.

Example:
  python scripts/demo_end_to_end_video.py --source data/samples/chiang_mai_intersection.ogv --lanes-config configs/lanes_intersection_chiangmai.json --scheduler hybrid --export-json data/outputs/end_to_end_video_demo.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional, Union

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import SchedulingAlgorithm
from traffic_streamliner.vision import (
    DEPLOYMENT_DISCLAIMER,
    LaneAnalyzer,
    VehicleDetector,
    VideoPipeline,
    VideoSignalBridge,
    VisionError,
    annotate_lane_analysis,
    annotate_virtual_signal_hud,
    load_lane_roi_config,
)


def _parse_source(raw: str) -> Union[Path, int]:
    return int(raw) if raw.isdigit() else Path(raw)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner End-to-End Offline Video-Driven Adaptive Signal Demo"
    )
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "samples" / "chiang_mai_intersection.ogv"),
        help="Path to sample video file or webcam index",
    )
    parser.add_argument(
        "--lanes-config",
        default=str(PROJECT_ROOT / "configs" / "lanes_intersection_chiangmai.json"),
        help="Path to lane ROI JSON configuration",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default_config.yaml"),
        help="Path to YAML configuration",
    )
    parser.add_argument(
        "--scheduler",
        choices=[a.value for a in SchedulingAlgorithm],
        default=SchedulingAlgorithm.HYBRID.value,
        help="Scheduling algorithm driving virtual signal recommendations",
    )
    parser.add_argument(
        "--decision-interval",
        type=float,
        default=2.0,
        help="Causal scheduler decision interval in seconds for adaptive algorithms",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on processed frames",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to export full JSON decision/transition timeline",
    )
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional directory to save representative annotated frames with virtual signal HUD",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(Path(args.config))
    vision_cfg = cfg.vision
    roi_cfg = load_lane_roi_config(
        Path(args.lanes_config),
        expected_width=vision_cfg.resize_width,
        expected_height=vision_cfg.resize_height,
        max_overlap_ratio=vision_cfg.lane_analysis.max_lane_overlap_ratio,
    )

    detector = VehicleDetector(vision_cfg, device=cfg.system.device)
    lane_analyzer = LaneAnalyzer(roi_cfg, vision_cfg.lane_analysis)
    try:
        bridge = VideoSignalBridge(
            cfg,
            intersection_id="OFFLINE_VIDEO_DEMO",
            algorithm=SchedulingAlgorithm(args.scheduler),
            adaptive_decision_interval_sec=args.decision_interval,
        )
    except ValueError as exc:
        detector.close()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    frames_dir = Path(args.save_frames_dir) if args.save_frames_dir else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
    saved_frames = 0

    print("=== Traffic Streamliner End-to-End Offline Video-Driven Signal Demo ===")
    print(f"Notice: {DEPLOYMENT_DISCLAIMER}")
    print(f"Scheduler: {args.scheduler} | Causal Decision Interval: {args.decision_interval:.1f}s")

    try:
        with VideoPipeline(_parse_source(args.source), vision_cfg, detector) as pipeline:
            def on_frame(packet) -> None:
                nonlocal saved_frames
                analysis = lane_analyzer.update(packet.detections, packet.timestamp_sec)
                step = bridge.process_observations(
                    analysis.observations.values(),
                    timestamp_sec=packet.timestamp_sec,
                )
                if step.decision_issued_now or step.new_signal_transitions:
                    elig_txt = ", ".join(
                        f"{lid}(d={info['density_score']:.2f},q={info['queued']},w={info['estimated_oldest_wait_sec']})"
                        for lid, info in step.eligible_lanes_summary.items()
                    )
                    print(
                        f"[t={step.timestamp_sec:5.2f}s] FSM={step.signal_state:7s}({step.active_phase_id or 'ALL_RED':7s} "
                        f"rem={step.remaining_state_sec:4.1f}s) | Rec={step.recommended_phase_id}({step.recommended_green_sec or 0:.0f}s) "
                        f"[{step.recommendation_basis}] | {elig_txt or 'NO_ELIGIBLE_SENSED_LANES'} | unavail={len(step.unavailable_or_ineligible_lanes)}"
                    )
                    for tr in step.new_signal_transitions:
                        print(
                            f"   -> FSM TRANSITION #{tr['sequence_id']} @ t={tr['timestamp_sec']:.2f}s: "
                            f"{tr['previous_state']}({tr['previous_phase_id']}) -> {tr['next_state']}({tr['next_phase_id']}) "
                            f"[{tr['transition_reason']}]"
                        )

                if frames_dir is not None and packet.processed_index in {0, 35, 70, 120} and saved_frames < 6:
                    with_lanes = annotate_lane_analysis(
                        packet.annotated_frame,
                        roi_cfg,
                        analysis,
                        bridge.latest_lane_states,
                    )
                    annotated = annotate_virtual_signal_hud(with_lanes, step)
                    out_p = frames_dir / f"e2e_proc_{packet.processed_index:03d}_t_{step.timestamp_sec:.2f}s.png"
                    cv2.imwrite(str(out_p), annotated)
                    saved_frames += 1

            summary = pipeline.run(max_processed_frames=args.max_frames, on_frame=on_frame)
    except VisionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        detector.close()

    report = bridge.build_summary(
        source_label=summary.source_label,
        unique_track_ids=summary.unique_track_ids_observed,
    )
    print("\n=== Offline Video-Driven Signal Summary ===")
    print(f"Source: {summary.source_label} | Provenance: {report['source_type']}/{report['metric_precision']}")
    print(f"Processed Frames: {summary.processed_frames} | Duration Observed: {report['duration_observed_sec']:.2f}s")
    print(
        f"Final Virtual Signal: {report['final_controller_state']['signal_state']} "
        f"(phase={report['final_controller_state']['active_phase_id']}, "
        f"transitions={report['final_controller_state']['total_transitions']})"
    )
    print(f"Scheduling Decisions Issued: {report['total_decisions_issued']} | Starvation Events: {report['total_starvation_events']}")

    if args.export_json is not None:
        exp_path = Path(args.export_json)
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        exp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Exported end-to-end offline demo report to {exp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
