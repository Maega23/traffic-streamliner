# Traffic Streamliner – AI-Powered Adaptive Traffic Management System

> **Research Prototype Notice:** Traffic Streamliner is an academic/engineering research prototype and simulation testbed designed for Python 3.10.11 on CPU. It is not intended for live public-road signal control.

## Overview
Traffic Streamliner combines **YOLOv8 + ByteTrack** real-time vehicle detection with **OS-inspired traffic signal scheduling** (`Fixed-Time`, `FCFS`, `Round Robin`, `Priority`, and `Hybrid Adaptive`), **safe starvation prevention**, and **multi-intersection coordination** (downstream spillback prevention + green-wave offsets).

## Current Status
- **Phase 1 (Complete):** Project architecture, folder structure, Git initialization, `.gitignore`, typed configuration schema (`configs/default_config.yaml`, `lanes_sample.json`, `network_2x2.json`), and shared domain contracts (`core/models.py`, `config.py`).

## Quick Check (Phase 1)
```powershell
python -m unittest discover -s tests -v
python app.py
```
