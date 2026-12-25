# Traffic Streamliner — Backend REST API Reference (`/api/v1`)

> **Research Prototype & Security Notice:** The Flask backend binds to `127.0.0.1:5000` by default with `debug=false` and is intended strictly for local research and simulation testing (never live traffic hardware). Add authentication, authorization, and TLS termination before exposing over any non-local network.

## 1. Consistent Error Envelope
All validation (`400`), missing-resource (`404`), lifecycle-conflict (`409`), size-limit (`413`), and internal/database (`500`) errors return sanitized JSON without stack traces or personal filesystem paths:
```json
{
  "error": {
    "code": "validation_error",
    "message": "Unsupported scheduling algorithm 'unknown'",
    "details": { "field": "algorithm" }
  }
}
```

## 2. Endpoints Overview

| Method | Path | Description | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Health check, DB schema version, WAL/FK pragmas, active sessions | `200`, `500` |
| `GET` | `/api/v1/config` | Effective default simulation, signal, starvation, coordination, and limit config | `200` |
| `GET` | `/api/v1/schedulers` | Supported 5 schedulers & phase plans | `200` |
| `GET` | `/api/v1/scenarios` | Supported single-intersection and network scenarios | `200` |
| `GET` | `/api/v1/network/topology` | Default validated 2x2 grid intersections and 8 directed links | `200` |
| `POST` | `/api/v1/runs` | Create single- or multi-intersection simulation run (`auto_start` optional) | `201`, `400`, `413` |
| `GET` | `/api/v1/runs` | Filter (`run_type`, `algorithm`/`scheduler`, `scenario`, `status`) & paginate (`limit`, `offset`) | `200`, `400` |
| `GET` | `/api/v1/runs/{run_id}` | Full run metadata, config, topology, and persisted metrics (survives restart) | `200`, `404` |
| `POST` | `/api/v1/runs/{run_id}/start` | Start background worker (`CREATED` or `PAUSED` -> `RUNNING`) | `200`, `404`, `409` |
| `POST` | `/api/v1/runs/{run_id}/pause` | Pause running simulation safely (`RUNNING` -> `PAUSED`) | `200`, `404`, `409` |
| `POST` | `/api/v1/runs/{run_id}/resume` | Resume paused simulation (`PAUSED` -> `RUNNING`) | `200`, `404`, `409` |
| `POST` | `/api/v1/runs/{run_id}/step` | Deterministically advance `steps` x `dt_sec` while `CREATED`/`PAUSED` | `200`, `400`, `404`, `409` |
| `POST` | `/api/v1/runs/{run_id}/stop` | Stop run safely and flush vehicles/metrics (`-> STOPPED`) | `200`, `404`, `409` |
| `POST` | `/api/v1/runs/{run_id}/reset` | Preserve existing run in DB and launch fresh `CREATED` run from same trace/config | `200`, `404`, `409` |
| `GET` | `/api/v1/runs/{run_id}/snapshot` | Current or archived intersection & link snapshot | `200`, `404` |
| `GET` | `/api/v1/runs/{run_id}/metrics` | Current or final metrics (`summary`, `per_intersection`, `per_link`) | `200`, `404`, `409` |
| `GET` | `/api/v1/runs/{run_id}/observations` | Paginated `lane_observations` (`intersection_id`, `lane_id`, `start_sec`, `end_sec`) | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/signals` | Paginated `signal_transitions` & `scheduling_decisions` | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/starvation-events` | Paginated `starvation_events` | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/coordination-events` | Paginated `coordination_events` | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/links` | Network link definitions and paginated `link_observations` | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/vehicles` | Paginated `vehicle_records` + optional `?include_transfers=true` | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/timeseries` | Full-horizon complete-timestamp time series (`max_points` `10..500`, coverage bounds, downsampling & video provenance guard) | `200`, `400`, `404` |
| `GET` | `/api/v1/runs/{run_id}/export` | Full paginated JSON/CSV export (`format=json\|csv`, all 7 datasets, `total_records`, `truncated`, `arrival_trace_hash`, `X-Export-*` headers) | `200`, `400`, `404` |
| `DELETE` | `/api/v1/runs/{run_id}` | Cascade-delete non-running historical run from SQLite | `200`, `404`, `409` |
| `POST` | `/api/v1/comparisons` | Enqueue asynchronous identical-trace comparison + ablation job | `202`, `400`, `409`, `413` |
| `GET` | `/api/v1/comparisons` | Paginated historical/active comparison jobs | `200`, `400` |
| `GET` | `/api/v1/comparisons/{comparison_id}` | Retrieve comparison progress (`completed_members`/`total_members`/`progress_pct`) & member metrics | `200`, `404` |
| `POST` | `/api/v1/comparisons/{comparison_id}/stop` | Stop an active comparison safely (`RUNNING -> STOPPED`) | `200`, `404`, `409` |
| `GET` | `/api/v1/benchmarks/latest` | Retrieve pre-generated Phase 12 multi-seed statistical benchmark & ablation summary (`benchmark_summary.json`) | `200` |
| `POST` | `/api/v1/video-runs` | Create `video_analysis` provenance session (`source_type=video`, `metric_precision=estimated`) | `201`, `400` |
| `POST` | `/api/v1/video-runs/{run_id}/observations` | Persist verified CV lane observations (computing PCU/density when `vehicle_counts_by_type` provided) and mark run `COMPLETED` | `201`, `400`, `404`, `409` |
| `GET` | `/api/v1/video-samples` | List pre-rendered Phase 3/4 sample PNG frames, ROI config summary, attribution, and CLI commands (no YOLO load) | `200` |
| `GET` | `/api/v1/video-samples/image/{folder}/{filename}` | Safely serve PNG frames strictly from `frames` or `lane_frames` (`400` on invalid/traversal patterns) | `200`, `400`, `404` |
| `GET` | `/` | Serve the Phase 11 HTML5 Traffic Control Center dashboard (`templates/index.html`) | `200` |

## 3. Lifecycle Transitions & Restart Behavior
- **Valid States:** `CREATED`, `RUNNING`, `PAUSED`, `COMPLETED`, `STOPPED`, `FAILED`.
- **Resets:** `POST /runs/{run_id}/reset` refuses active `RUNNING` runs (`409 Conflict`), preserves completed/stopped runs intact in SQLite, and creates a new `run_id` sharing the same parameters and trace.
- **Process Restarts:** Completed historical runs and comparisons remain readable from SQLite after restart; interrupted background simulation and comparison workers do not auto-resume across restarts and are marked `FAILED` (`interrupted_by_process_restart`) on backend startup.
- **Session Cleanup:** Terminal runs (`COMPLETED`, `STOPPED`, `FAILED`) release simulator memory while keeping final `last_snapshot`, metrics, and event histories accessible via `/snapshot`, `/metrics`, and `/export`.
- **Telemetry Cadence & Completeness:** `observation_interval_sec` controls SQLite observation sampling frequency without altering simulation ticks or adaptive scheduling checkpoints. Critical events flush atomically with commit-only cursor advancement, surfacing `telemetry_complete` and `cursor_gaps_detected` explicitly if any history truncation occurs.
