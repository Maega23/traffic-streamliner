# Traffic Streamliner – AI-Powered Adaptive Traffic Management System

> **Research Prototype Notice:** Traffic Streamliner is a research prototype and simulation/computer-vision testbed built for Python 3.10.11 on CPU. It is not intended for live public-road signal control.

## Overview
Traffic Streamliner combines **YOLOv8 + ByteTrack** real-time vehicle detection with **OS-inspired traffic signal scheduling** (`Fixed-Time`, `FCFS`, `Round Robin`, `Priority`, and `Hybrid Adaptive`), **safe starvation prevention**, and **multi-intersection coordination** (downstream spillback prevention + green-wave offsets).

## Implemented Phases
- **Phase 1:** Modular directory layout, Git setup, strict YAML/JSON configuration validation (`configs/default_config.yaml`, `lanes_sample.json`, `network_2x2.json`), and shared domain models (`core/models.py`, `core/metrics.py`).
- **Phase 2:** Python 3.10.11 `.venv`, CPU-only PyTorch (`2.5.1+cpu`) + torchvision (`0.20.1+cpu`), Ultralytics (`8.4.233`), OpenCV (`4.11.0.86`), ByteTrack (`lapx==0.13.1`), `PyYAML`, `Flask`, `pandas`, `pytest`, and `scripts/verify_environment.py`.
- **Phase 3:** CPU YOLOv8n vehicle detection, confidence-weighted temporal class stabilization, configurable ByteTrack tracking (`vision/detector.py`), OpenCV video/camera ingestion with stride-aware timestamps, fallback FPS reporting, explicit termination reasons, and resource cleanup (`vision/video_pipeline.py`), plus `scripts/demo_detection.py`.
- **Phase 4:** Polygon lane ROI validation & deterministic single-lane assignment, stationary queue estimation, directional stop-line discharge counting, track expiry (`vision/lane_roi.py`), PCU-weighted density calculation, congestion classification, and rolling history (`analysis/density.py`), plus `scripts/demo_lane_density.py`.

## Windows Setup & Execution (Python 3.10.11, CPU-Only)

### 1. Create and activate the virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install CPU-only PyTorch first, then project dependencies
Explicitly install CPU-only `torch` and `torchvision` from the official PyTorch CPU wheel index **before** installing the remaining packages so `ultralytics` does not pull CUDA wheels:
```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```

To reproduce the exact tested environment snapshot from `requirements-lock.txt`:
```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```
> **Compatibility Note:** `torch==2.5.1+cpu` and `torchvision==0.20.1+cpu` are pinned for reliable Windows x64 CPU initialization (tested with VC++ runtime `v14.29+`).

### 3. Verify Environment, Unit Tests & CLI Demonstrations
```powershell
# Verify PyTorch CPU execution, yolov8n.pt loading, inference, and ByteTrack initialization
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run complete unit test suite
.\.venv\Scripts\python.exe -m pytest -v

# Phase 3: Vehicle detection & tracking CLI demo
.\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4

# Phase 4: Lane-wise ROI counting & PCU density CLI demo (Chiang Mai intersection clip, CC BY-SA 4.0)
.\.venv\Scripts\python.exe scripts\demo_lane_density.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --anchor bottom_center --save-frames-dir data\outputs\lane_frames --save-video data\outputs\chiang-mai-lane-density.mp4
```

## Phase 3 & Phase 4 Module Guide
- **`src/traffic_streamliner/vision/detector.py` (`VehicleDetector`, `TemporalClassStabilizer`):** Loads `yolov8n.pt` on CPU, filters to COCO vehicle classes (`car: 2`, `motorcycle: 3`, `bus: 5`, `truck: 7`), materializes configurable ByteTrack parameters, stabilizes transient class flips while preserving `raw_vehicle_type`, keeps untracked boxes as `track_id=None`, and renders non-overlapping HUD/box annotations.
- **`src/traffic_streamliner/vision/video_pipeline.py` (`VideoPipeline`):** Context-managed OpenCV capture for local videos and webcams, validates `VideoWriter.isOpened()`, reports `used_fallback_fps` and `timestamp_source`, distinguishes `TerminationReason` (`normal_eof`, `max_frames_reached`, `user_stopped`, `premature_decode_failure`, `stream_error`), and separates `unique_track_ids_observed` from `estimated_unique_physical_vehicles`.
- **`src/traffic_streamliner/vision/lane_roi.py` (`LaneAnalyzer`, `load_lane_roi_config`):** Loads and validates polygon ROIs, stop lines, frame dimensions, approach IDs, and non-overlapping geometry; assigns each detection to at most one lane via configurable anchor (`bottom_center` or `center`); separates occupancy, queued count, cumulative unique tracks, directional stop-line discharges, and estimated queued wait times; expires stale tracks cleanly.
- **`src/traffic_streamliner/analysis/density.py` (`DensityAnalyzer`):** Computes PCU-weighted occupancy & queued PCU (`car=1.0`, `motorcycle=0.5`, `bus=2.5`, `truck=3.0`), raw density (`pcu_load / capacity_pcu`, preserving `> 1.0` for oversaturation), congestion levels (`low < 0.35`, `moderate < 0.70`, `high >= 0.70`), rolling history windows, and most congested lane identification.
