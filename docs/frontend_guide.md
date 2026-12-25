# Traffic Streamliner — Frontend Analytics Dashboard Guide (Phase 11)

## 1. Overview & Architecture
The Traffic Streamliner web dashboard (`http://127.0.0.1:5000/`) is a modular, localhost-only control and analytics interface built without external frontend frameworks or runtime CDN dependencies:
- **Template:** `src/traffic_streamliner/web/templates/index.html` (semantic HTML5, keyboard navigation, ARIA live regions, reduced-motion support).
- **Styles:** `src/traffic_streamliner/web/static/css/style.css` (dark-navy/slate palette, responsive breakpoints down to `390px`, explicit color + `G`/`Y`/`R` text signal labels, `:focus-visible` states).
- **Offline Visualization Vendor:** `src/traffic_streamliner/web/static/vendor/chart.umd.min.js` (Chart.js v4.4.7, MIT License in `CHARTJS_LICENSE.md`), with graceful textual fallback banners if `window.Chart` is unavailable.
- **Modular Vanilla JavaScript (`src/traffic_streamliner/web/static/js/`):**
  - `api.js`: Same-origin REST client (`TrafficAPI`), consistent error envelopes (`400`, `404`, `409`, `413`, `429`, `500`, disconnected backend), DOM construction via `textContent` / `el()` (zero raw API `innerHTML`), and non-overlapping `SafePoller` preventing duplicate requests on slow links or tab navigation.
  - `charts.js`: Reusable Chart.js manager (`TrafficCharts`) destroying/updating instances in place, capping points (`MAX_POINTS = 180`), and rendering simulation, comparison, historical, and video charts.
  - `simulation.js`: Interactive Single-Intersection 4-way SVG stage (`SingleIntersectionViz`) rendering stop lines, incoming/outgoing lane labels, signal colors + `G`/`Y`/`R` glyphs, queue counts, overflow counts, vehicle-category icons (`C`/`M`/`B`/`T`), density scores, oldest waiting times, and starvation alerts.
  - `network.js`: Dynamic 2×2 Road Network SVG (`NetworkViz`) driven strictly from `/api/v1/network/topology`, rendering intersections `I1`–`I4`, all 8 directed links with directional arrows, occupied+reserved PCU capacity ratios, transit counts, link-end wait PCU, and interactive click-to-inspect Node/Link Inspector.
  - `comparison.js`: Asynchronous comparison runner (`HTTP 202`), progress polling, cancellation (`/stop`), grouped bar charts, neutral per-metric best highlighting without auto-declaring Hybrid the winner, and preliminary single-seed disclosure.
  - `history.js`: Persisted run browser with filtering, pagination, audit tabs (Transitions, Starvation Events, Coordination Events, Vehicle Records), completeness gap warnings, JSON/CSV downloads, and confirmation-gated run deletion.
  - `detection.js`: Vehicle Detection view strictly badged `VIDEO / ESTIMATED`, browsing safe pre-rendered sample frames (`/api/v1/video-samples`), displaying CLI commands, viewing persisted `video_analysis` runs, and importing verified CLI observation JSON payloads without loading YOLO at startup.
  - `dashboard.js`: Main view coordinator (`TrafficDashboard`), backend discovery hydration, client-side validation + server enforcement, lifecycle buttons (`Create`, `Start`, `Pause`, `Resume`, `Step`, `Stop`, `Reset`), and single polling ownership.

## 2. Visualization & Simulation Semantics
- **Schematic Queue Model:** Single-intersection vehicle glyphs and 2×2 link indicators are schematic representations proportional to backend `queued_count`, `queued_vehicle_types`, `in_transit_count`, and `waiting_at_downstream_pcu`. They do not claim continuous microscopic car-following trajectories.
- **No Frontend Scheduling:** All phase transitions, signal countdowns, starvation aging, blockage checks, and green-wave bonuses come verbatim from the Python simulation/control backend.
- **Provenance Separation:** Simulator outputs always display `SIMULATION / MEASURED`; CV outputs always display `VIDEO / ESTIMATED`. Live dashboard startup does **not** download or initialize YOLOv8 weights.

## 3. Startup, CLI Sample Regeneration & Browser Support
```powershell
.\.venv\Scripts\python.exe app.py --serve --host 127.0.0.1 --port 5000
```
- **Regenerating Ignored Video Sample Outputs After Clone:** Because binary videos (`*.mp4`, `*.ogv`) and weights (`*.pt`) are excluded from Git, download the openly licensed samples listed in [data/samples/ATTRIBUTION.md](../data/samples/ATTRIBUTION.md) (and `yolov8n.pt` via Ultralytics on first CLI run) and execute:
  ```powershell
  .\.venv\Scripts\python.exe scripts\demo_detection.py --source data\samples\car-detection.mp4 --save-frames-dir data\outputs\frames --save-video data\outputs\car-detection-annotated.mp4
  .\.venv\Scripts\python.exe scripts\demo_lane_density.py --source data\samples\chiang_mai_intersection.ogv --lanes-config configs\lanes_intersection_chiangmai.json --anchor bottom_center --save-frames-dir data\outputs\lane_frames --save-video data\outputs\chiang-mai-lane-density.mp4 --export-observations-json data\outputs\chiang_mai_observations.json
  ```
- Open `http://127.0.0.1:5000/` in any modern Chromium (Edge/Chrome), Firefox, or Safari browser (ES6+, CSS Grid, SVG, Canvas).
- Tested on `1366×900` desktop and `390×844` mobile viewports with zero console errors or horizontal overflow.
- **Deployment Security Note:** Designed strictly for localhost research/demonstration; add reverse-proxy authentication, HTTPS/TLS, and CORS restrictions before exposing over a network.

## 4. Known Phase 11 Limitations
- Live in-browser webcam/video upload inference is intentionally omitted in favor of inspecting pre-rendered CLI outputs and importing verified `VIDEO / ESTIMATED` JSON payloads (full CLI pipeline remains available via `scripts/demo_detection.py` and `scripts/demo_lane_density.py`).
- Comparison charts currently reflect preliminary single-seed comparisons; systematic multi-seed statistical benchmarking is scheduled for Phase 12.
