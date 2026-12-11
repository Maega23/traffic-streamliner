# Traffic Streamliner – AI-Powered Adaptive Traffic Management System

> **Research Prototype Notice:** Traffic Streamliner is a research prototype and simulation/computer-vision testbed built for Python 3.10.11 on CPU. It is not intended for live public-road signal control.

## Overview
Traffic Streamliner combines **YOLOv8 + ByteTrack** real-time vehicle detection with **OS-inspired traffic signal scheduling** (`Fixed-Time`, `FCFS`, `Round Robin`, `Priority`, and `Hybrid Adaptive`), **safe starvation prevention**, and **multi-intersection coordination** (downstream spillback prevention + green-wave offsets).

## Implemented Phases
- **Phase 1:** Modular directory layout, Git setup, strict YAML/JSON configuration validation (`configs/default_config.yaml`, `lanes_sample.json`, `network_2x2.json`), and shared domain models (`core/models.py`, `core/metrics.py`).
- **Phase 2:** Python 3.10.11 `.venv`, CPU-only PyTorch (`2.5.1+cpu`) + torchvision (`0.20.1+cpu`), Ultralytics (`8.4.233`), OpenCV (`4.11.0.86`), ByteTrack (`lapx==0.13.1`), `PyYAML`, `Flask`, `pandas`, `pytest`, and `scripts/verify_environment.py`.
- **Phase 3:** CPU YOLOv8n vehicle detection & ByteTrack tracking (`vision/detector.py`), OpenCV video/camera stream ingestion with stride-aware timestamps and resource cleanup (`vision/video_pipeline.py`), and CLI detection demo (`scripts/demo_detection.py`).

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

### 3. Verify Environment, Run Unit Tests & CLI Detection Demo
```powershell
# Verify PyTorch CPU execution, yolov8n.pt loading, inference, and ByteTrack initialization
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run complete unit test suite
.\.venv\Scripts\python.exe -m pytest -v

# Download CC-BY-4.0 sample video (if not already present; gitignored)
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4" -OutFile "data\samples\car-detection.mp4"

# Run Phase 3 vehicle detection & tracking CLI demo
.\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4
```

## Phase 3 Module Guide
- **`src/traffic_streamliner/vision/detector.py` (`VehicleDetector`):** Loads `yolov8n.pt` on CPU, restricts detections to configured COCO vehicle IDs (`car: 2`, `motorcycle: 3`, `bus: 5`, `truck: 7`), runs ByteTrack (`persist=True`), preserves `track_id=None` explicitly for untracked boxes without fabricating IDs, resets tracker state between sessions, and renders annotated frames.
- **`src/traffic_streamliner/vision/video_pipeline.py` (`VideoPipeline`):** Context-managed OpenCV reader supporting local video files and integer webcam indices, configurable resolution & `frame_stride`, monotonic stride-aware source timestamps, explicit error reporting (`VideoSourceError`) on missing/corrupt/disconnected streams, and automatic resource cleanup.
