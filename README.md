# Traffic Streamliner – AI-Powered Adaptive Traffic Management System

> **Research Prototype Notice:** Traffic Streamliner is a research prototype and simulation/computer-vision testbed built for Python 3.10.11 on CPU. It is not intended for live public-road signal control.

## Overview
Traffic Streamliner combines **YOLOv8 + ByteTrack** real-time vehicle detection with **OS-inspired traffic signal scheduling** (`Fixed-Time`, `FCFS`, `Round Robin`, `Priority`, and `Hybrid Adaptive`), **safe starvation prevention**, and **multi-intersection coordination** (downstream spillback prevention + green-wave offsets).

## Current Status
- **Phase 1 (Complete):** Modular directory structure, Git initialization, strict YAML/JSON configuration validation (`configs/default_config.yaml`, `lanes_sample.json`, `network_2x2.json`), core domain contracts (`core/models.py`, `core/metrics.py`), and baseline unit tests.
- **Phase 2 (Complete):** Python 3.10.11 `.venv`, CPU-only PyTorch (`2.5.1+cpu`) + torchvision (`0.20.1+cpu`), Ultralytics (`8.4.233`), OpenCV (`4.11.0.86`), ByteTrack (`lapx==0.13.1`), `PyYAML`, `Flask`, `pandas`, `pytest`, and `yolov8n.pt` CPU inference & ByteTrack verification.

## Windows Setup & Execution (Python 3.10.11, CPU-Only)

### 1. Create and activate the virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install CPU-only dependencies
Install with PyTorch's CPU wheel index so CUDA dependencies are not pulled:
```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```
> **Compatibility Note:** `torch==2.5.1+cpu` and `torchvision==0.20.1+cpu` are pinned for reliable Windows x64 CPU initialization (tested with VC++ runtime `v14.29+`). Exact tested environment versions are recorded in `requirements-lock.txt`.

### 3. Verify package imports, `yolov8n.pt` CPU inference, and ByteTrack
```powershell
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe -m pytest
```
The first YOLOv8 run automatically downloads the official pretrained `yolov8n.pt` weights (~6.2 MB) into the project root (ignored by `.gitignore`).
