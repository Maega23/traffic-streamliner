# Traffic Streamliner — User & Operator Guide

> **Scope & Safety Notice:** Traffic Streamliner is an offline research prototype, computer-vision demonstrator, and discrete-event traffic simulator. It is **not** certified hardware firmware and must **not** be connected to live public road signal controllers.

---

## 1. Fresh-Clone Installation (Windows, Python 3.10.11, CPU-Only)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
2. **Install CPU-only PyTorch & torchvision first** (prevents CUDA wheel pulls):
   ```powershell
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   pip install -e . --no-deps
   ```
   *(Or use `requirements-lock.txt` for the exact tested dependency lockfile.)*
3. **Verify environment & test suite:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_environment.py
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. **Download sample traffic videos (excluded from Git):**
   Follow URLs and Creative Commons attribution instructions in [data/samples/ATTRIBUTION.md](../data/samples/ATTRIBUTION.md):
   - Place `car-detection.mp4` (CC-BY-4.0) at `data/samples/car-detection.mp4`.
   - Place `A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv` (CC BY-SA 4.0) at `data/samples/chiang_mai_intersection.ogv`.

---

## 2. Launching the Web Dashboard & Backend

Initialize configuration, SQLite schema (`v2`), and Flask routes cleanly, then launch locally:
```powershell
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe app.py --serve --host 127.0.0.1 --port 5000
```
Open **`http://127.0.0.1:5000/`** in Chrome, Edge, or Firefox.

### Navigation Sections
1. **Overview:** Live/selected run status, scheduler mode, arrivals vs. departures/exits, remaining counts, observed vs. completed waiting times, starvation metrics, fairness indices, conservation status, and telemetry completeness flags.
2. **Simulation:** Interactive Single (`I1`) or 2×2 Multi-Intersection (`I1`–`I4`) schematic SVG stage with `Start`, `Pause`, `Resume`, `Step`, `Stop`, and `Reset` lifecycle controls, plus starvation & green-wave coordination status cards.
3. **Vehicle Detection:** Inspects pre-rendered annotated YOLOv8 & Chiang Mai lane-ROI frames, verifies per-lane ROI roles (`incoming`, `outgoing`, `monitoring_only`), executes copyable CLI commands, or imports genuine `VIDEO / ESTIMATED` JSON observations cleanly (`POST /api/v1/video-runs` + `POST /api/v1/video-runs/<id>/observations`).
4. **Algorithm Comparison:** Runs asynchronous `HTTP 202` identical-trace multi-algorithm comparisons persisted in SQLite **and** renders the read-only **Phase 12 Multi-Seed Statistical Benchmark & Ablation Study** Viewer (`GET /api/v1/benchmarks/latest`).
5. **Run History:** Full historical browser supporting pagination/filtering across `simulation_runs`, full-horizon `/timeseries` Chart.js replay (automatically switching between simulation charts and video-only charts without mixing metrics), and complete JSON/CSV downloads across all 7 relational datasets.

---

## 3. Running CLI Demonstrations & Benchmarks

- **Phase 3 Detection & ByteTrack Tracking:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4
  ```
- **Phase 4 Lane ROI Counting, PCU Density & Dashboard JSON Export:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\demo_lane_density.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --anchor bottom_center --save-frames-dir data\outputs\lane_frames --save-video data\outputs\chiang-mai-lane-density.mp4 --export-observations-json data\outputs\chiangmai_observations.json
  ```
- **Phase 13 Offline End-to-End Video-Driven Adaptive Signal Demo:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\demo_end_to_end_video.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --scheduler hybrid --decision-interval 2.0 --export-json data\outputs\end_to_end_video_demo.json
  ```
- **Single- & Multi-Intersection Simulation CLI:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\demo_single_intersection.py --scheduler all --scenario congested_north --duration 180 --seed 42
  .\.venv\Scripts\python.exe scripts\demo_multi_intersection.py --scheduler all --scenario spillback --duration 180 --seed 42
  ```
- **Phase 12/13 Reproducible Benchmark Suite:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_benchmark.py --config configs\benchmark_config.yaml --output-dir data\benchmarks\phase13_extended
  ```
  *(Note: Original Phase 12 outputs remain preserved in `data/benchmarks/phase12/`.)*
