# Traffic Streamliner — AI-Powered Adaptive Traffic Management System

> **Research Prototype & Educational Testbed Notice:** Traffic Streamliner is a modular CPU-compatible computer-vision and discrete-event traffic signal research prototype. It is **not** certified hardware firmware and must **not** be connected to live public road signals.

---

## 1. Project Overview & Problem Statement

Traditional **fixed-time** traffic signals allocate static green durations in a blind cyclic order regardless of instantaneous lane queue lengths, vehicle sizes (buses/trucks vs. motorcycles/cars), starving side-street approaches, or blocked downstream corridors. Under asymmetric demand or congested downstream road links, fixed timers either waste green capacity on empty approaches or push extra vehicles into full downstream intersections (**gridlock spillback**).

**Traffic Streamliner** addresses these limitations from first principles by uniting:
1. **CPU Computer Vision (`YOLOv8n` + `ByteTrack` + Polygon Lane ROIs):** Vehicle-class-aware PCU density analysis, stop-line discharge counting, role/availability separation (`incoming`, `outgoing`, `monitoring_only`), and an offline causal video-to-virtual-signal demonstration.
2. **Operating System Scheduling Applied to Intersections:** Cleanly compares **Fixed-Time**, **FCFS**, **Round Robin**, **Priority**, and weighted **Hybrid Adaptive** scheduling with deterministic safety invariants.
3. **Starvation Prevention & 2×2 Network Coordination:** Exponential waiting-time aging (`(wait / 90s)^1.5`), downstream backpressure gating (`spillback_threshold = 0.80`), and damped `12s` green-wave lookahead inside a synchronized 2×2 network simulator.
4. **Full-Stack Analytics & Reproducible Benchmarking:** Thread-safe SQLite (`v2`) persistence, asynchronous `HTTP 202` Flask REST API, framework-free responsive SVG + Chart.js dashboard, and multi-seed statistical evaluation (`n = 234` verified benchmark runs).

---

## 2. Core Objectives & Engineering Highlights

- **Strict Provenance Discipline:** Every observation carries `SourceType` (`video` vs. `simulation`) and `MetricPrecision` (`estimated` vs. `measured`). Camera/model failures never silently fall back to synthetic counts, and global track IDs are never summed across lanes.
- **Safety-Constrained Finite State Machine (`SignalController`):** Enforces symmetric phase conflict matrices, `min_green = 10s`, `max_green = 60s`, mandatory `YELLOW (3s)` → `ALL_RED (2s)` clearances, non-preemptive baseline preservation (`30s` Fixed-Time / `20s` Round Robin), and explicit blocked-phase exclusions.
- **Tick-Size & Order Invariance:** Simulation outcomes (departures, waiting times, signal switches, exact continuous queue-area integrals) remain identical across `0.25s`, `0.5s`, and `2.5s` tick sizes and across intersection iteration orderings.
- **Honest Scientific Benchmarking:** Multi-seed runs (`42`, `101`, `2026`) reuse SHA-256-verified arrival traces and compare algorithms using horizon-observed waiting (`observed_all_avg_wait_sec`), completed-vehicle waiting, demand-normalized Jain Fairness, independent `vehicles_exceeding_max_wait` ($\ge 90\text{s}$), and stop-bar spillback—reporting scenarios where Fixed-Time outperforms Hybrid honestly alongside scenarios where Coordinated Hybrid excels.

---

## 3. Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Vision ["Offline Computer Vision (VIDEO / ESTIMATED)"]
        VID["Video / Camera (OpenCV)"] --> YOLO["YOLOv8n CPU + ByteTrack\n(Car, Moto, Bus, Truck)"]
        YOLO --> ROI["Polygon Lane ROI Analyzer\n(incoming / outgoing / monitoring_only)"]
        ROI --> DENS["PCU Density & Session Peaks"]
    end

    subgraph Sim ["Discrete-Event Simulators (SIMULATION / MEASURED)"]
        TR["Seeded Poisson / Replay Traces\n(SHA-256 Verified)"] --> ENG["Single (I1) & 2x2 Network (I1-I4)\nExact Queue Area & Conservation"]
    end

    DENS --> SNAP["Standardized IntersectionSnapshot"]
    ENG --> SNAP

    subgraph Control ["Causal Control Pipeline (No Future Leakage)"]
        SNAP --> STARV["StarvationMonitor\nmin(1, (oldest_wait / 90)^1.5)"]
        STARV --> COORD["NetworkCoordinator\nBackpressure + 12s Green-Wave"]
        COORD --> SCHED["Schedulers\nFixed | FCFS | RR | Priority | Hybrid"]
        SCHED --> FSM["SignalController FSM\nConflict Matrix, Min/Max Green, Y/AR"]
    end

    FSM --> API["Flask REST API (/api/v1) + SQLite v2 + Offline Chart.js UI"]
```

---

## 4. Technology Stack

| Layer | Technologies Used (100% Free & Open Source, CPU-Only) |
|---|---|
| **Language & Runtime** | Python `3.10.11` |
| **Computer Vision** | `ultralytics==8.4.233` (`yolov8n.pt`), `opencv-python==4.11.0.86`, `lapx==0.13.1` (ByteTrack), `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu` |
| **Scientific & Statistics** | `numpy==1.26.4`, `pandas==2.3.3`, `matplotlib==3.10.9`, `PyYAML==6.0.4` |
| **Backend & Database** | `Flask==3.1.3`, `Werkzeug==3.1.9`, Python built-in `sqlite3` (`PRAGMA foreign_keys=ON`, WAL mode, v2 migrations) |
| **Frontend Dashboard** | HTML5, CSS3, Vanilla JS, Inline SVG, locally bundled `Chart.js v4.4.7` (zero CDN / framework dependencies) |
| **Testing** | `pytest==9.2.0` (`unittest` + Flask test client regression tests) |

---

## 5. Fresh-Clone Installation (Windows PowerShell, Python 3.10.11, CPU-Only)

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install CPU-Only PyTorch First, Then Project Dependencies
Install CPU-only `torch` and `torchvision` explicitly **before** `requirements.txt` so `ultralytics` does not pull CUDA GPU packages:
```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```
To reproduce the exact tested lockfile environment:
```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
```

### 3. Verify Installation & Run Complete Test Suite
```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe app.py
```

---

## 6. Sample Video Acquisition & Attribution

Binary video files and `*.pt` model weights are excluded from Git. Download openly licensed sample clips per [data/samples/ATTRIBUTION.md](data/samples/ATTRIBUTION.md):

| Local Target Path | License | Source & Notes |
|---|---|---|
| `data/samples/car-detection.mp4` | CC-BY-4.0 | Intel IoT DevKit [`sample-videos`](https://github.com/intel-iot-devkit/sample-videos) (`768×432`, `12.50 FPS`, `377` frames) — overhead parking-aisle regression clip |
| `data/samples/chiang_mai_intersection.ogv` | CC BY-SA 4.0 | **Amada44** via Wikimedia Commons ([source](https://commons.wikimedia.org/wiki/File:A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv)) (`1920×1080`, `29.97 FPS`, `434` frames) — perspective signalized intersection paired with [configs/lanes_intersection_chiangmai.json](configs/lanes_intersection_chiangmai.json) |

`yolov8n.pt` downloads automatically on the first Ultralytics CLI run if absent locally (the web dashboard itself does **not** load YOLO at startup).

---

## 7. Quick-Start CLI & Dashboard Commands

```powershell
# Start interactive Flask + SQLite + Chart.js dashboard (open http://127.0.0.1:5000/)
.\.venv\Scripts\python.exe app.py --serve --host 127.0.0.1 --port 5000

# Phase 3: Vehicle detection & ByteTrack tracking demo
.\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4

# Phase 4: Lane-wise ROI PCU density & dashboard observation JSON export
.\.venv\Scripts\python.exe scripts\demo_lane_density.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --anchor bottom_center --save-frames-dir data\outputs\lane_frames --save-video data\outputs\chiang-mai-lane-density.mp4 --export-observations-json data\outputs\chiangmai_observations.json

# Phase 13: Offline end-to-end video -> ByteTrack -> ROI -> Density -> Starvation -> Hybrid -> Virtual FSM demo
.\.venv\Scripts\python.exe scripts\demo_end_to_end_video.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --scheduler hybrid --decision-interval 2.0 --export-json data\outputs\end_to_end_video_demo.json --save-frames-dir data\outputs\e2e_frames

# Phases 5-7: Synthetic unit subsystem CLI demos
.\.venv\Scripts\python.exe scripts\demo_scheduling.py
.\.venv\Scripts\python.exe scripts\demo_signal_controller.py
.\.venv\Scripts\python.exe scripts\demo_starvation.py

# Phases 8-9: Identical-trace single-intersection & 2x2 coordinated network simulations
.\.venv\Scripts\python.exe scripts\demo_single_intersection.py --scheduler all --scenario congested_north --duration 180 --seed 42
.\.venv\Scripts\python.exe scripts\demo_multi_intersection.py --scheduler all --scenario spillback --duration 180 --seed 42

# Phase 10: Backend API + SQLite persistence round-trip demo
.\.venv\Scripts\python.exe scripts\demo_backend.py

# Phases 12-13: Multi-seed statistical benchmark & ablation runner (seeds 42, 101, 2026 -> 234 runs)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --config configs\benchmark_config.yaml --output-dir data\benchmarks\phase13_extended
```

---

## 8. Dashboard & Offline Pipeline Previews

### Interactive Single-Intersection & 2×2 Network Control Center
| Single-Intersection SVG Stage | 2×2 Coordinated Network Stage |
|---|---|
| ![Single Intersection Dashboard](docs/images/dashboard_simulation_single.png) | ![2x2 Network Dashboard](docs/images/dashboard_simulation_network.png) |

### Multi-Seed Benchmark Analytics & Offline Video Detection Pipeline
| Phase 12 Benchmark & Ablation Viewer | Offline Video Detection + Virtual Signal HUD (**Amada44**, CC BY-SA 4.0) |
|---|---|
| ![Multi-Seed Benchmark View](docs/images/dashboard_benchmark_comparison.png) | ![Offline End-to-End Video HUD](docs/images/sample_chiangmai_e2e_hud.png) |

*Screenshot attribution note:* [docs/images/sample_chiangmai_e2e_hud.png](docs/images/sample_chiangmai_e2e_hud.png) is a derivative still frame from *A intersection with traffic in Chiang Mai, Thailand.ogv* by **Amada44** ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), modified by resizing to `640×360` and overlaying YOLOv8n detections, ByteTrack IDs, lane ROI polygons, PCU density stats, and the offline virtual signal HUD (shared under CC BY-SA 4.0).

---

## 9. Scheduling & Control Overview

- **Fixed-Time (`30.0s`):** Deterministic cyclic phase service (`ON_PHASE_BOUNDARY`, non-preemptive).
- **Round Robin (`20.0s`):** Cyclic phase rotation skipping confirmed-empty phases (`unknown_policy` configurable).
- **FCFS:** Selects earliest waiting queued vehicle (`oldest_queued_arrival_sec`, explicit `is not None` preserving `0.0s`).
- **Priority:** Selects highest `queued_pcu` / normalized density phase; fast on heavy arteries, but starves low-volume approaches.
- **Hybrid Adaptive:** Combines normalized density (`0.35`), queued PCU (`0.25`), starvation aging (`0.25`, `min(1, (W / 90)^1.5)`), minus downstream backpressure (`-0.25`), plus damped 12s green-wave lookahead (`+0.15`), constrained by `[10s, 60s]` green limits and `3s` yellow / `2s` all-red intervals.

---

## 10. Verified Benchmark Summary (`234` Runs, Seeds `[42, 101, 2026]`, `180s`)

Full tabular results and plots are documented in [docs/performance_report.md](docs/performance_report.md) and [docs/benchmarking_and_methodology.md](docs/benchmarking_and_methodology.md), backed by [data/benchmarks/phase12/](data/benchmarks/phase12/) (verified baseline) and [data/benchmarks/phase13_extended/](data/benchmarks/phase13_extended/).

| Domain & Scenario | Fixed-Time Obs. Wait | Hybrid Obs. Wait | Hybrid % vs Fix | Hybrid Fairness |Key Trade-Off / Observation |
|---|---:|---:|---:|---:|---|
| **Single `balanced`** | 52.77 ± 5.40s | 52.96 ± 3.51s | -0.3% | **0.969** | Round Robin leads wait (`51.50s`, `+2.4%`); Hybrid leads equity (`0.969` vs `0.953`). |
| **Single `low_density_starvation`** | **55.86 ± 4.34s** | 60.05 ± 6.21s | -7.5% | **0.910** | Priority achieves highest throughput (`21.67 vpm`) by starving `W` (`NormFair = 0.701`); disabling starvation on Hybrid drops equity to `0.695` (`31.3` vehicles $\ge 90\text{s}$ despite `starv_ev=0`). |
| **Single `oversaturated`** | **65.63 ± 5.25s** | 69.84 ± 4.37s | -6.4% | **0.984** | **Hybrid worse on wait/TP:** longer non-preemptive greens (`30s`) lose less clearance time (`3s+2s=5s`) under uniform saturation. |
| **2×2 `congested_downstream`** | 58.32 ± 1.91s | **57.47 ± 1.38s** | **+1.4%** | **0.958** | Hybrid lowers wait (`57.47s` vs `58.32s`) & vehicles $\ge 90\text{s}$ (`73.3` vs `89.7`) with `0.0 mv·s` spillback. |
| **2×2 `spillback`** | 63.89 ± 2.59s | **61.45 ± 2.12s** | **+3.8%** | **0.959** | Hybrid raises exit throughput from `23.89` to **`28.89 vpm`** (`+20.9%`) and eliminates stop-bar spillback (`0.0` vs `52.0 mv·s` Priority / `40.3 mv·s` uncoordinated Hybrid). |
| **2×2 `starvation`** | 59.17 ± 1.60s | 56.26 ± 2.51s | **+4.9%** | **0.926** | Round Robin achieves `54.61s` (`+7.7%`); Hybrid cuts wait `+4.9%`, lifts fairness, & keeps spillback at `0.0 mv·s`. |
| **2×2 `oversaturated`** | **70.53 ± 1.30s** | 76.57 ± 1.85s | -8.6% | **0.932** | Fixed-Time (`64.67 vpm`) and Round Robin (`61.67 vpm`) beat Hybrid (`46.33 vpm`) due to clearance overhead under uniform overload. |

---

## 11. Known Limitations & Future Enhancements

- **Microscopic Fidelity:** Simulators use FIFO PCU queues (`0.60 PCU/s`) and link-transit delays without microscopic car-following, lane changing, pedestrian phases, or protected left-turn sub-phases (`2_phase` is an idealized opposing-straight abstraction).
- **CV Depth & Night/Weather Calibration:** Pixel-speed stationarity depends on camera homography/ROI calibration (`configs/lanes_intersection_chiangmai.json`); obscured legs (`WEST_SIDE`) are flagged `observation_available = false` rather than inferred. CPU YOLOv8n runs near ~1 FPS on high-resolution footage without GPU acceleration.
- **Statistical Power (`n = 3` seeds):** Student-$t$ intervals ($df = 2$) are wide and exploratory.
- **Future Work:** Multi-camera homography calibration, GPU/ONNX inference acceleration, protected turning movements, `10+`-seed overnight campaign evaluations, and production auth/TLS hardening before any non-localhost deployment.

---

## 12. Repository Structure & Further Documentation

```text
traffic-streamliner/
├── app.py                              # Unified CLI init & Flask server entry point
├── configs/                            # YAML configs, ROI JSONs, 2x2 topology, benchmark config
├── data/
│   ├── benchmarks/phase12/             # Preserved 234-run baseline CSV/JSON & PNG plots
│   ├── benchmarks/phase13_extended/    # Extended Phase 13 runs (vehicles_exceeding_max_wait + provenance)
│   └── samples/ATTRIBUTION.md          # Sample clip download URLs & CC licenses
├── docs/
│   ├── architecture.md                 # System design & safety invariants
│   ├── api_reference.md                # REST /api/v1 specification
│   ├── benchmarking_and_methodology.md # Formulas, trace parity, & statistical tests
│   ├── database_schema.md              # SQLite v2 relational schema & migrations
│   ├── frontend_guide.md               # Zero-framework HTML/CSS/SVG/Chart.js architecture
│   ├── interview_guide.md              # Technical workflow & Q&A preparation guide
│   ├── performance_report.md           # Full 234-run quantitative & ablation tables
│   ├── user_guide.md                   # Installation, UI usage & CLI walkthrough
│   └── images/                         # Tracked lightweight dashboard & offline video previews
├── scripts/                            # CLI demos (detection, ROI, end-to-end, sim, benchmark)
├── src/traffic_streamliner/            # Core library packages
│   ├── core/                           # Domain models & fairness helpers
│   ├── vision/                         # YOLOv8/ByteTrack, Lane ROI, causal VideoSignalBridge
│   ├── analysis/                       # PCU density, congestion bands, full-session peaks
│   ├── control/                        # SignalController FSM, StarvationMonitor, NetworkCoordinator
│   ├── scheduling/                     # Fixed-Time, FCFS, Round Robin, Priority, Hybrid
│   ├── simulation/                     # Single-intersection & synchronized 2x2 network simulators
│   ├── storage/                        # SQLite WAL DB, v2 migrations, transactional repositories
│   ├── web/                            # Flask routes, SessionManager, static UI & templates
│   └── evaluation/                     # BenchmarkRunner, Student-t statistics, Matplotlib plots
└── tests/                              # Unit & integration regression suite
```

---

## 13. Licensing Notice (Pending Maintainer Approval)

No repository license file (`LICENSE`) has been committed yet; **maintainer approval is required before selecting a license and pushing to GitHub.** Note key upstream licensing obligations:
- **Core Backend, Simulation & Visualization Dependencies:** Flask, Werkzeug, Jinja2, NumPy, Pandas, Matplotlib, and PyTorch (`+cpu`) use BSD-3-Clause; PyYAML and Chart.js (bundled offline with `CHARTJS_LICENSE.md`) use MIT; OpenCV uses Apache-2.0.
- **Important Ultralytics (`YOLOv8`) Copyleft Obligation:** `ultralytics` is distributed under **AGPL-3.0** unless a commercial Ultralytics Enterprise License is obtained. Because this project imports and executes `ultralytics` inside its vision pipeline and web-sample tooling, distributing the software or providing network-accessible interaction involving AGPL-3.0-integrated functionality triggers AGPL-3.0 copyleft requirements. Making `ultralytics` an optional dependency does **not** by itself resolve AGPL-3.0 obligations if the combined application still links with or depends on AGPL-3.0 code for its vision workflow; public release of this combined repository therefore requires choosing an AGPL-3.0-compatible license (e.g., **AGPL-3.0**), obtaining a commercial Ultralytics license, or fully separating and replacing the vision inference backend under a compatible license.
- **Third-Party Sample Media & Derivative Screenshots:**
  - `car-detection.mp4` (`CC-BY-4.0`, Intel IoT DevKit [`sample-videos`](https://github.com/intel-iot-devkit/sample-videos)) requires attribution retention.
  - `chiang_mai_intersection.ogv` by **Amada44** ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) requires attribution and **ShareAlike (CC BY-SA 4.0)** distribution for modified derivative media such as annotated frames ([docs/images/sample_chiangmai_e2e_hud.png](docs/images/sample_chiangmai_e2e_hud.png); modifications: `640×360` resize + YOLOv8n/ByteTrack/ROI/density/virtual-signal HUD overlays). See [data/samples/ATTRIBUTION.md](data/samples/ATTRIBUTION.md).
