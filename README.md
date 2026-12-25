# Traffic Streamliner – AI-Powered Adaptive Traffic Management System

> **Research Prototype Notice:** Traffic Streamliner is a research prototype and simulation/computer-vision testbed built for Python 3.10.11 on CPU. It is not intended for live public-road signal control.

## Overview
Traffic Streamliner combines **YOLOv8 + ByteTrack** real-time vehicle detection with **OS-inspired traffic signal scheduling** (`Fixed-Time`, `FCFS`, `Round Robin`, `Priority`, and `Hybrid Adaptive`), **safe starvation prevention**, and **multi-intersection coordination** (downstream spillback prevention + green-wave offsets).

## Implemented Phases
- **Phase 1:** Modular directory layout, Git setup, strict YAML/JSON configuration validation (`configs/default_config.yaml`, `lanes_sample.json`, `network_2x2.json`), and shared domain models (`core/models.py`, `core/metrics.py`).
- **Phase 2:** Python 3.10.11 `.venv`, CPU-only PyTorch (`2.5.1+cpu`) + torchvision (`0.20.1+cpu`), Ultralytics (`8.4.233`), OpenCV (`4.11.0.86`), ByteTrack (`lapx==0.13.1`), `PyYAML`, `Flask`, `pandas`, `pytest`, and `scripts/verify_environment.py`.
- **Phase 3:** CPU YOLOv8n vehicle detection, confidence-weighted temporal class stabilization, configurable ByteTrack tracking (`vision/detector.py`), OpenCV video/camera ingestion with stride-aware timestamps, fallback FPS reporting, explicit termination reasons, and resource cleanup (`vision/video_pipeline.py`), plus `scripts/demo_detection.py`.
- **Phase 4:** Polygon lane ROI validation (`incoming`, `outgoing`, `monitoring_only` roles), extended queue & occlusion-gap-safe stationary estimation, directional stop-line discharge counting (`vision/lane_roi.py`), PCU-weighted density, congestion bands, rolling history, and full-session peak tracking (`analysis/density.py`), plus `scripts/demo_lane_density.py`.
- **Phase 5:** Five independent traffic signal scheduling strategies (`scheduling/base.py`, `fixed_time.py`, `fcfs.py`, `round_robin.py`, `priority.py`, `hybrid.py`) supporting `4_approach` and `2_phase` plans, strict count/PCU/timestamp validation, role/availability/blocked-phase filtering, normalized hybrid scoring, and `scripts/demo_scheduling.py`.
- **Phase 6:** Deterministic simulation-only signal FSM controller (`control/signal_controller.py`) with `GreenCommitmentPolicy` (`NON_PREEMPTIVE` preserving `30.0s` Fixed-Time / `20.0s` Round Robin durations vs `EARLY_SWITCH_AFTER_MIN_GREEN`), `SchedulingCadence`, up-to-date timestamp scheduling (`advance_with_scheduler`), exact-timestamp `blocked_phases` & `submit_recommendation` validation, symmetric conflict matrix, `max_transition_history` incremental cursor retrieval, and `scripts/demo_signal_controller.py`.
- **Phase 7:** Deterministic starvation monitor (`control/starvation.py`) evaluating oldest currently queued vehicle waiting time on eligible incoming lanes (`aging_score = min(1.0, (wait / max_wait_sec) ** aging_exponent)`), preserving `SourceType` / `MetricPrecision` and `wait_basis` (`verified_stationary_duration` vs `elapsed_since_estimated_arrival`), preserving missing/omitted monitored lanes as unknown/occluded, validating `intersection_id`/phases/blocked IDs, propagating effective `blocked_phases`, supporting cursor-gap truncation reporting, integrating with `HybridAdaptiveScheduler` + `SignalController`, and `scripts/demo_starvation.py`.
- **Phase 8:** Deterministic, vehicle-level, queue-based single-intersection simulator (`simulation/entities.py`, `arrivals.py`, `metrics.py`, `intersection_sim.py`) with decoupled `adaptive_decision_interval_sec` (`1.0s`) invariance across tick sizes (`0.25s`/`0.5s`/`2.5s`), exact piecewise waiting-queue area integration, explicit overflow demand/wait tracking, exact `system_time == queued_wait + service` conservation, separate completed vs. horizon-observed & demand-normalized Jain fairness metrics, and `scripts/demo_single_intersection.py`.
- **Phase 9:** Synchronized 2x2 multi-intersection coordination & network simulation (`simulation/network_topology.py`, `network_arrivals.py`, `network_sim.py`, `control/coordinator.py`) with cumulative history-independent event counters, strengthened exclusive-location & per-link conservation checks, distinct spillback/link-end/blocked-demand & realized green-wave metrics, iteration-order & tick-duration invariance, and `scripts/demo_multi_intersection.py`.
- **Phase 10:** Flask backend REST API (`/api/v1`) and thread-safe SQLite persistence (`storage/schema.sql`, `database.py`, `migrations.py`, `repositories.py`, `web/session_manager.py`, `validation.py`, `serialization.py`, `routes.py`, `app.py`) supporting asynchronous simulation runs, identical-trace comparisons, JSON/CSV exports, separated telemetry cadence, strict `VIDEO`/`SIMULATION` provenance, `scripts/demo_backend.py`, [docs/database_schema.md](docs/database_schema.md), and [docs/api_reference.md](docs/api_reference.md).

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

### 3. Verify Environment, Run Unit Tests & CLI Demonstrations
```powershell
# Verify PyTorch CPU execution, yolov8n.pt loading, inference, and ByteTrack initialization
.\.venv\Scripts\python.exe scripts\verify_environment.py

# Run complete unit test suite
.\.venv\Scripts\python.exe -m pytest -v

# Phase 3: Vehicle detection & tracking CLI demo
.\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4

# Phase 4: Lane-wise ROI counting & PCU density CLI demo (Chiang Mai intersection clip, CC BY-SA 4.0)
.\.venv\Scripts\python.exe scripts\demo_lane_density.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --anchor bottom_center --save-frames-dir data\outputs\lane_frames --save-video data\outputs\chiang-mai-lane-density.mp4

# Phase 5: Synthetic scheduling algorithm comparison CLI demo
.\.venv\Scripts\python.exe scripts\demo_scheduling.py

# Phase 6: Deterministic SignalController FSM + schedulers CLI demo
.\.venv\Scripts\python.exe scripts\demo_signal_controller.py

# Phase 7: Deterministic StarvationMonitor + Hybrid + SignalController CLI demo
.\.venv\Scripts\python.exe scripts\demo_starvation.py

# Phase 8: Single-intersection simulation (all 5 schedulers on identical trace, or single scheduler detail)
.\.venv\Scripts\python.exe scripts\demo_single_intersection.py --scheduler all --scenario congested_north --duration 180 --seed 42
.\.venv\Scripts\python.exe scripts\demo_single_intersection.py --scheduler hybrid --scenario congested_north --duration 180 --seed 42

# Phase 9: Multi-intersection 2x2 coordination & spillback/green-wave CLI demo
.\.venv\Scripts\python.exe scripts\demo_multi_intersection.py --scheduler all --scenario spillback --duration 180 --seed 42
.\.venv\Scripts\python.exe scripts\demo_multi_intersection.py --scheduler hybrid --scenario congested_downstream --duration 180 --seed 42

# Phase 10/11: Initialize config/SQLite (v2)/Flask, start local dashboard & API server, or run backend demonstration
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe app.py --serve --host 127.0.0.1 --port 5000
.\.venv\Scripts\python.exe scripts\demo_backend.py

# Phase 12: Multi-seed statistical benchmark & ablation runner (seeds 42, 101, 2026)
.\.venv\Scripts\python.exe scripts\run_benchmark.py
```

Open **`http://127.0.0.1:5000/`** in a modern browser after running `--serve` to access the interactive Phase 11/12 Traffic Control Center dashboard (Overview, Single/2×2 Simulation SVG Stage, Vehicle Detection sample/provenance viewer, Asynchronous Algorithm Comparison + Phase 12 Multi-Seed Benchmark & Ablation viewer, and Run History + JSON/CSV exports).

## Module Guide (Phases 3–12)
- **`vision/detector.py` & `vision/video_pipeline.py`:** CPU YOLOv8n + ByteTrack, temporal class stabilization, stride-aware timestamps, explicit `TerminationReason` and `used_fallback_fps`, and tracking-ID proxy documentation (`estimated_unique_physical_vehicles` is not summed across lanes).
- **`vision/lane_roi.py` & `analysis/density.py`:** Lane roles (`incoming`, `outgoing`, `monitoring_only`), optional `queue_polygon` / `queue_max_distance_px`, occlusion-gap-aware stationary duration, PCU weighting (`car=1.0`, `motorcycle=0.5`, `bus=2.5`, `truck=3.0`), raw density (`> 1.0` preserved), rolling chart history (`history_window_size=120`), and independent full-session peak tracking (`SessionLanePeak`).
- **`scheduling/` (`base.py`, `fixed_time.py`, `fcfs.py`, `round_robin.py`, `priority.py`, `hybrid.py`):** Common `BaseScheduler.select_phase()` interface operating exclusively on `scheduling_eligible` incoming lanes, distinguishing `available`, `confirmed_empty`, `partially_observed`, and `unavailable` phases, supporting `blocked_phases` and Round Robin `round_robin_unknown_policy`, and returning `SchedulingDecision` recommendations.
- **`control/signal_controller.py` (`SignalController`):** Deterministic simulation-only FSM (`ALL_RED`, `GREEN`, `YELLOW`) with `GreenCommitmentPolicy` (`AUTO`, `NON_PREEMPTIVE`, `EARLY_SWITCH_AFTER_MIN_GREEN`), `SchedulingCadence` (`ON_PHASE_BOUNDARY`, `ADAPTIVE_INTERVAL`), bounded `max_transition_history` with gap-detecting `get_transition_batch_since()`, distinct `recommended`/`initial_committed`/`revised_target`/`actual` green duration audit fields, and conflict matrix invariants. Not connected to physical traffic hardware.
- **`control/starvation.py` (`StarvationMonitor`):** Evaluates oldest queued vehicle wait on eligible incoming lanes, computes `aging_score = min(1.0, (wait / max_wait_sec) ** aging_exponent)`, distinguishes `MEASURED` vs `ESTIMATED` precision and `wait_basis`, tracks omitted/occluded/resolved states without fabricating missing telemetry, and acts solely as a safe priority intervention trigger (`max_wait_sec=90.0s` is not a mathematical hard guarantee).
- **`control/coordinator.py` (`NetworkCoordinator`):** Computes downstream occupancy ratios, clamped backpressure penalties (`threshold=0.80`), phase feasibility (`UNBLOCKED`, `PARTIALLY_BLOCKED`, `FULLY_BLOCKED`), and damped 12s green-wave lookahead bonuses prior to scheduling, with independent `spillback_aware` and `green_wave_enabled` toggles. Does not guarantee uninterrupted platoon progression.
- **`simulation/` (`entities.py`, `arrivals.py`, `metrics.py`, `intersection_sim.py`, `network_topology.py`, `network_arrivals.py`, `network_sim.py`):** Reproducible single- and multi-intersection FIFO queue + link transit simulation with fractional PCU/sec service (`0.60`), global event clock decoupling (`adaptive_decision_interval_sec=1.0`), physical outbound link reservation, deterministic contention resolution, cumulative history-independent event counters, and exact vehicle/time conservation. Uses simplified queueing (not microscopic car-following or turning trajectories).
- **`storage/` & `web/` (`database.py`, `schema.sql`, `migrations.py`, `repositories.py`, `session_manager.py`, `routes.py`, `validation.py`, `serialization.py`, `app.py`):** Normalized relational SQLite persistence (`PRAGMA foreign_keys = ON`, WAL mode, schema `v2` with transactional idempotent `v1 -> v2` migrations), idempotent batch ingestion, thread-safe simulation lifecycle & async `HTTP 202` comparison runner, sanitized REST error handling, JSON/CSV exports, and localhost server factory (no YOLO downloads required for API startup; add auth/TLS before any non-local deployment). See [docs/database_schema.md](docs/database_schema.md) and [docs/api_reference.md](docs/api_reference.md).
- **`web/templates/` & `web/static/` (`index.html`, `css/style.css`, `vendor/chart.umd.min.js`, `js/*.js`):** Phase 11 framework-free responsive Traffic Control Center dashboard featuring Overview KPIs, interactive schematic single- and 2×2 multi-intersection SVGs, offline Chart.js analytics, starvation & green-wave panels, verified `VIDEO / ESTIMATED` sample/observation inspection, async comparison & Phase 12 multi-seed benchmark views, and historical audit/export tools. See [docs/frontend_guide.md](docs/frontend_guide.md).
- **`evaluation/` (`statistics.py`, `runner.py`, `plots.py`) & `scripts/run_benchmark.py`:** Phase 12 reproducible statistical benchmarking suite comparing all 5 schedulers plus starvation and coordination ablations across multiple seeded identical-trace runs (`42`, `101`, `2026`), generating CSV/JSON datasets and Matplotlib charts. See [docs/benchmarking_and_methodology.md](docs/benchmarking_and_methodology.md).
