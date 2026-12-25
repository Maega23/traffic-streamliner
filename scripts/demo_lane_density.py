"""Command-line demonstration for Phase 4 lane-wise ROI counting and PCU density analysis.

Example usage:
    python scripts/demo_lane_density.py --source data/samples/multi_lane_traffic.webm --lanes-config configs/lanes_roundabout.json --anchor center --save-frames-dir data/outputs/lane_frames
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.analysis import DensityAnalyzer
from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import AnchorPoint
from traffic_streamliner.vision import (
    LaneAnalyzer,
    VehicleDetector,
    VideoPipeline,
    VisionError,
    annotate_lane_analysis,
    load_lane_roi_config,
)


def _parse_source(raw: str) -> Union[Path, int]:
    if raw.isdigit():
        return int(raw)
    return Path(raw)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Traffic Streamliner Phase 4 CLI Lane-Wise Counting & Density Analysis Demo"
    )
    parser.add_argument(
        "--source",
        default="data/samples/multi_lane_traffic.webm",
        help="Path to video file or integer webcam index.",
    )
    parser.add_argument(
        "--lanes-config",
        default=str(PROJECT_ROOT / "configs" / "lanes_roundabout.json"),
        help="Path to lane ROI JSON file.",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default_config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--anchor",
        choices=["bottom_center", "center"],
        default=None,
        help="Override bounding-box anchor point ('bottom_center' or 'center').",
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
        help="Optional output path for annotated MP4 video.",
    )
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional directory to save representative annotated PNG frames.",
    )
    parser.add_argument(
        "--export-observations-json",
        default=None,
        help="Optional path to export frame-by-frame VIDEO/ESTIMATED observations JSON compatible with the dashboard importer.",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))
    vision_cfg = config.vision
    if args.anchor is not None:
        vision_cfg = replace(
            vision_cfg,
            lane_analysis=replace(vision_cfg.lane_analysis, anchor_point=AnchorPoint(args.anchor)),
        )

    roi_cfg = load_lane_roi_config(
        Path(args.lanes_config),
        expected_width=vision_cfg.resize_width,
        expected_height=vision_cfg.resize_height,
        max_overlap_ratio=vision_cfg.lane_analysis.max_lane_overlap_ratio,
    )
    detector = VehicleDetector(vision_cfg, device=config.system.device)
    lane_analyzer = LaneAnalyzer(roi_cfg, vision_cfg.lane_analysis)
    density_analyzer = DensityAnalyzer(config.density)

    frames_dir = Path(args.save_frames_dir) if args.save_frames_dir else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    writer: Optional[cv2.VideoWriter] = None
    last_snapshot = None
    last_analysis = None
    saved_frames = 0
    exported_observations: List[Dict[str, Any]] = []

    try:
        with VideoPipeline(_parse_source(args.source), vision_cfg, detector) as pipeline:
            if args.save_video is not None:
                out_vid = Path(args.save_video)
                out_vid.parent.mkdir(parents=True, exist_ok=True)
                out_fps = max(1.0, pipeline.source_fps / vision_cfg.frame_stride)
                writer = cv2.VideoWriter(
                    str(out_vid),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    out_fps,
                    (vision_cfg.resize_width, vision_cfg.resize_height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open VideoWriter for {out_vid}")

            def on_frame(packet) -> None:
                nonlocal last_snapshot, last_analysis, saved_frames
                analysis = lane_analyzer.update(packet.detections, packet.timestamp_sec)
                snap = density_analyzer.analyze_observations(
                    analysis.observations.values(),
                    elapsed_sec=max(packet.timestamp_sec, 1e-6),
                )
                last_analysis = analysis
                last_snapshot = snap

                if args.export_observations_json is not None:
                    for lid, st in sorted(snap.lane_states.items()):
                        lane_def = roi_cfg.lanes.get(lid)
                        exported_observations.append(
                            {
                                "lane_id": st.lane_id,
                                "approach": st.approach,
                                "timestamp_sec": round(st.timestamp_sec, 4),
                                "source_type": "video",
                                "metric_precision": "estimated",
                                "observation_available": bool(st.observation_available),
                                "lane_role": st.lane_role.value,
                                "scheduling_eligible": bool(st.scheduling_eligible),
                                "occupancy_count": int(st.current_occupancy_count),
                                "queued_count": int(st.queued_count),
                                "cumulative_count": int(st.cumulative_count),
                                "discharged_count": int(st.discharged_count),
                                "vehicle_counts_by_type": {vt.value: int(cnt) for vt, cnt in st.vehicle_counts_by_type.items()},
                                "pcu_load": round(st.pcu_load, 4),
                                "queued_pcu": round(st.queued_pcu, 4),
                                "capacity_pcu": float(lane_def.capacity_pcu) if lane_def else config.density.default_lane_capacity_pcu,
                                "density_score": round(st.density_score, 4),
                                "congestion_level": st.congestion_level.value,
                                "estimated_wait_sec": round(st.queued_wait_time_sec, 4),
                                "estimated_max_queued_wait_sec": (
                                    round(st.estimated_max_queued_wait_sec, 4)
                                    if st.estimated_max_queued_wait_sec is not None
                                    else None
                                ),
                                "aging_score": round(st.aging_score, 6),
                                "starvation_triggered": bool(st.starvation_triggered),
                                "throughput_vpm": round(st.throughput_vpm, 4),
                            }
                        )

                annotated = annotate_lane_analysis(
                    packet.annotated_frame,
                    roi_cfg,
                    analysis,
                    snap.lane_states,
                )
                if writer is not None:
                    writer.write(annotated)

                if frames_dir is not None and (
                    packet.processed_index in {0, 15, 35, 60, 85, 100} and saved_frames < 8
                ):
                    out_png = (
                        frames_dir
                        / f"lane_proc_{packet.processed_index:03d}_raw_{packet.raw_frame_index:03d}.png"
                    )
                    cv2.imwrite(str(out_png), annotated)
                    saved_frames += 1

                if packet.processed_index % 15 == 0 or any(
                    a.crossed_stop_line_now for a in analysis.assignments
                ):
                    lane_line = " | ".join(
                        f"{lid}: occ={st.current_occupancy_count} q={st.queued_count} "
                        f"pcu={st.pcu_load:.1f} d={st.density_score:.2f}({st.congestion_level.value}) "
                        f"out={st.discharged_count}"
                        for lid, st in sorted(snap.lane_states.items())
                    )
                    print(
                        f"[t={packet.timestamp_sec:5.2f}s proc={packet.processed_index:03d}] "
                        f"most_cong={snap.most_congested_lane} | {lane_line}"
                    )

            summary = pipeline.run(max_processed_frames=args.max_frames, on_frame=on_frame)
    except VisionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        detector.close()

    print("\n=== Phase 4 Lane-Wise Density Summary ===")
    print(f"Source:                     {summary.source_label}")
    print(f"Anchor Mode:                {vision_cfg.lane_analysis.anchor_point.value}")
    print(f"Source FPS:                 {summary.source_fps:.2f} (fallback={summary.used_fallback_fps})")
    print(f"Processed Frames:           {summary.processed_frames} / {summary.raw_frames_read} raw")
    print(f"Processing Speed:           {summary.processing_fps:.2f} FPS")
    print(f"Avg Inference Latency:      {summary.avg_inference_latency_ms:.2f} ms/frame")
    print(f"Unique Track IDs Observed:  {summary.unique_track_ids_observed}")

    if last_snapshot is not None and last_analysis is not None:
        print(f"Final Timestamp:            {last_snapshot.timestamp_sec:.2f} s")
        print(f"Most Congested Lane (all):  {last_snapshot.most_congested_lane}")
        print(f"Most Congested (eligible):  {last_snapshot.most_congested_eligible_lane}")
        print("\nPer-Lane Final & Full-Session Peak Metrics (source=video, precision=estimated):")
        for lid, st in sorted(last_snapshot.lane_states.items()):
            hist = density_analyzer.get_history(lid)
            roll_peak_d = max((h.density_score for h in hist), default=0.0)
            roll_peak_pcu = max((h.pcu_load for h in hist), default=0.0)
            sess_peak = density_analyzer.get_session_peak(lid)
            if not st.observation_available:
                print(
                    f"  {lid:12s} ({st.approach}/{st.lane_role.value}, eligible={st.scheduling_eligible}): "
                    f"OBSERVATION UNAVAILABLE"
                )
                continue
            print(
                f"  {lid:12s} ({st.approach}/{st.lane_role.value}, eligible={st.scheduling_eligible}): "
                f"occ={st.current_occupancy_count}, queued={st.queued_count}, cum={st.cumulative_count}, "
                f"discharged={st.discharged_count}, pcu={st.pcu_load:.1f} "
                f"(session_peak={sess_peak.peak_pcu_load:.1f}, rolling_peak={roll_peak_pcu:.1f}), "
                f"density={st.density_score:.3f} (session_peak={sess_peak.peak_density_score:.3f} "
                f"@t={sess_peak.peak_timestamp_sec or 0.0:.2f}s, rolling_peak={roll_peak_d:.3f}, "
                f"level={st.congestion_level.value}), est_wait={st.queued_wait_time_sec:.2f}s, "
                f"throughput={st.throughput_vpm:.1f} vpm"
            )

    if args.export_observations_json is not None:
        exp_path = Path(args.export_observations_json)
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        exp_payload = {
            "source_type": "video",
            "metric_precision": "estimated",
            "intersection_id": "CAM_VIDEO_CLI",
            "source_label": summary.source_label,
            "unique_track_ids_observed": summary.unique_track_ids_observed,
            "note": (
                "Per-lane cumulative_count reflects tracking-ID observations per ROI and must NOT be summed "
                "across lanes to obtain global unique physical vehicles."
            ),
            "observations": exported_observations,
        }
        exp_path.write_text(json.dumps(exp_payload, indent=2), encoding="utf-8")
        print(f"\nExported {len(exported_observations)} VIDEO/ESTIMATED observations to {exp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
