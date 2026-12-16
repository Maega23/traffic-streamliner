"""Phase 10 reproducible Flask REST API + SQLite backend demonstration.

Demonstrates end-to-end against an isolated temporary SQLite database:
1. Flask app & SQLite schema initialization (`/api/v1/health`)
2. Single-intersection run creation, stepping, start/pause/resume, snapshot, and completion
3. Exact verification of persisted final metrics against the simulation engine
4. Multi-intersection 2x2 run, link observations, coordination events, and vehicle transfers
5. Identical-trace 5-scheduler comparison + coordination ablation (`/api/v1/comparisons`)
6. JSON & CSV exports (`/api/v1/runs/<id>/export`)
7. Application restart & historical run recovery + SQLite table record counts
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app import create_app
from traffic_streamliner.config import load_config
from traffic_streamliner.core.models import SchedulingAlgorithm
from traffic_streamliner.simulation.arrivals import ArrivalScenario
from traffic_streamliner.simulation.intersection_sim import SingleIntersectionSimulator


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "backend_demo.db"

        # 1 & 2. Application + SQLite initialization
        app = create_app(db_path=db_path, testing=True)
        client = app.test_client()
        health = client.get("/api/v1/health").get_json()
        print("=== 1. /api/v1/health ===")
        print(json.dumps(health, indent=2))

        # 3 & 4. Create single-intersection run, step, start, pause, resume, complete
        create_req = {
            "run_type": "single_intersection",
            "algorithm": "hybrid",
            "scenario": "congested_north",
            "duration_sec": 60.0,
            "tick_dt_sec": 0.5,
            "adaptive_decision_interval_sec": 1.0,
            "observation_interval_sec": 2.0,
            "seed": 42,
        }
        created = client.post("/api/v1/runs", json=create_req).get_json()
        rid1 = created["run_id"]
        print(f"\n=== 2. Created Single Run ({rid1}) ===")
        print(json.dumps({"run_id": rid1, "status": created["status"], "arrival_trace_hash": created["arrival_trace_hash"]}, indent=2))

        snap_step = client.post(f"/api/v1/runs/{rid1}/step", json={"steps": 4, "dt_sec": 0.5}).get_json()
        print(f"After 4 manual steps: sim_time={snap_step['current_sim_time_sec']}s, signal={snap_step['intersections']['I1']['signal_state']}")

        client.post(f"/api/v1/runs/{rid1}/resume")
        app.extensions["session_manager"].wait_for_run(rid1)
        run1_done = client.get(f"/api/v1/runs/{rid1}").get_json()
        metrics1 = client.get(f"/api/v1/runs/{rid1}/metrics").get_json()

        # Verify persisted metrics match direct simulation engine output
        cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        direct_res = SingleIntersectionSimulator(
            cfg,
            algorithm=SchedulingAlgorithm.HYBRID,
            scenario=ArrivalScenario.CONGESTED_NORTH,
            duration_sec=60.0,
            tick_dt_sec=0.5,
            seed=42,
        ).run().metrics
        assert metrics1["summary"]["total_departures"] == direct_res.total_departures
        assert round(metrics1["summary"]["observed_all_avg_queued_wait_sec"], 4) == round(
            direct_res.all_vehicles_avg_queued_wait_sec, 4
        )
        print(
            f"\n=== 3. Verified Single-Intersection Persistence ({run1_done['status']}) ===\n"
            f"Persisted departures={metrics1['summary']['total_departures']} == "
            f"Engine departures={direct_res.total_departures} | "
            f"ObsAvgWait={metrics1['summary']['observed_all_avg_queued_wait_sec']}s"
        )

        # 4b. Starvation trigger & resolution deterministic backend verification
        starv_created = client.post(
            "/api/v1/runs",
            json={
                "run_type": "single_intersection",
                "algorithm": "hybrid",
                "scenario": "low_density_starvation",
                "duration_sec": 180.0,
                "tick_dt_sec": 0.5,
                "observation_interval_sec": 5.0,
                "seed": 42,
                "starvation_enabled": True,
                "auto_start": True,
            },
        ).get_json()
        rid_starv = starv_created["run_id"]
        app.extensions["session_manager"].wait_for_run(rid_starv, timeout_sec=60.0)
        starv_metrics = client.get(f"/api/v1/runs/{rid_starv}/metrics").get_json()["summary"]
        starv_events = client.get(f"/api/v1/runs/{rid_starv}/starvation-events?limit=200").get_json()
        print(
            f"\n=== 3b. Starvation Trigger & Resolution Persistence ({rid_starv}) ===\n"
            f"EngineEvents={starv_metrics['starvation_event_count']} == DBCount={starv_events['total']} | "
            f"UnresolvedEpisodes={starv_metrics['unresolved_starvation_episodes']}"
        )
        for ev in starv_events["items"][:6]:
            print(
                f"  seq={ev['sequence_id']} t={ev['timestamp_sec']:.2f}s "
                f"{ev['intersection_id']}:{ev['lane_id']} type={ev['event_type']} "
                f"status={ev['resolution_status']} wait={ev['oldest_queued_wait_sec']}"
            )

        # 9 & 10. Multi-intersection run
        net_created = client.post(
            "/api/v1/runs",
            json={
                "run_type": "multi_intersection",
                "algorithm": "hybrid",
                "scenario": "spillback",
                "duration_sec": 60.0,
                "tick_dt_sec": 0.5,
                "seed": 42,
                "coordination_enabled": True,
                "auto_start": True,
            },
        ).get_json()
        rid2 = net_created["run_id"]
        app.extensions["session_manager"].wait_for_run(rid2)
        metrics2 = client.get(f"/api/v1/runs/{rid2}/metrics").get_json()
        links2 = client.get(f"/api/v1/runs/{rid2}/links?limit=20").get_json()
        veh2 = client.get(f"/api/v1/runs/{rid2}/vehicles?include_transfers=true&limit=10").get_json()
        print(
            f"\n=== 4. Multi-Intersection Run ({rid2}) ===\n"
            f"ExtArrivals={metrics2['summary']['total_external_arrivals']}, "
            f"IntTransfers={metrics2['summary']['total_internal_transfers']}, "
            f"NetExits={metrics2['summary']['final_network_exits']}, "
            f"LinkObsCount={links2['observations']['total']}, "
            f"VehicleTransferEvents={veh2['transfers']['total']}"
        )

        # 11. Asynchronous Identical-trace comparison API (HTTP 202 + progress polling + 5 schedulers + ablation)
        comp_resp = client.post(
            "/api/v1/comparisons",
            json={
                "run_type": "multi_intersection",
                "scenario": "spillback",
                "duration_sec": 60.0,
                "tick_dt_sec": 0.5,
                "observation_interval_sec": 2.0,
                "seed": 42,
                "algorithms": ["fixed_time", "fcfs", "round_robin", "priority", "hybrid"],
                "include_coordination_ablation": True,
            },
        )
        assert comp_resp.status_code == 202
        comp_init = comp_resp.get_json()
        cid = comp_init["comparison_id"]
        print(
            f"\n=== 5. Async Comparison API ({cid}, http={comp_resp.status_code}, "
            f"initial_status={comp_init['status']}, total_members={comp_init['total_members']}) ==="
        )
        comp = app.extensions["session_manager"].wait_for_comparison(cid)
        print(
            f"Completed status={comp['status']} | progress={comp['progress_pct']}% "
            f"({comp['completed_members']}/{comp['total_members']}), trace_hash={comp['arrival_trace_hash'][:12]}..."
        )
        for m in comp["members"]:
            ms = m["metrics"]
            obs_tot = client.get(f"/api/v1/runs/{m['run_id']}/observations").get_json()["total"]
            tr_tot = client.get(f"/api/v1/runs/{m['run_id']}/signals").get_json()["transitions"]["total"]
            print(
                f"  {m['label']:30s} | exits={ms['final_network_exits']:3d} | "
                f"xfers={ms['total_internal_transfers']:3d} | obs={obs_tot:3d} | trans={tr_tot:2d} | "
                f"gw={ms['green_wave_recommendation_count']}/{ms['realized_green_wave_admissions']}/{ms['ordinary_green_link_admissions']} | "
                f"obs_wait={ms['observed_all_avg_network_wait_sec']:5.2f}s | cons={ms['conservation_verified']}"
            )

        # 12. JSON & CSV exports
        exp_json = client.get(f"/api/v1/runs/{rid2}/export?format=json&dataset=summary")
        exp_csv = client.get(f"/api/v1/runs/{rid2}/export?format=csv&dataset=observations")
        print(
            f"\n=== 6. Exports ===\n"
            f"JSON export status={exp_json.status_code}, size={len(exp_json.data)} bytes\n"
            f"CSV export status={exp_csv.status_code}, lines={len(exp_csv.get_data(as_text=True).splitlines())}, "
            f"header={exp_csv.get_data(as_text=True).splitlines()[0][:90]}..."
        )

        counts = app.extensions["repository"].get_table_counts()
        print("\n=== 7. SQLite Table Record Counts ===")
        for tname, cnt in counts.items():
            print(f"  {tname:26s}: {cnt}")

        # 13. Restart app cleanly and retrieve persisted historical run
        app.extensions["session_manager"].shutdown()
        restarted = create_app(db_path=db_path, testing=True)
        try:
            rclient = restarted.test_client()
            hist = rclient.get(f"/api/v1/runs/{rid2}").get_json()
            hist_list = rclient.get("/api/v1/runs?limit=20").get_json()
            hist_starv = rclient.get(f"/api/v1/runs/{rid_starv}/starvation-events?limit=200").get_json()
            print(
                f"\n=== 8. Post-Restart Historical Retrieval ===\n"
                f"Total persisted runs={hist_list['total']} | Retrieved {rid2}: "
                f"status={hist['status']}, sim_time={hist['current_sim_time_sec']}s | "
                f"Retrieved starvation run {rid_starv}: persisted_events={hist_starv['total']}"
            )
        finally:
            restarted.extensions["session_manager"].shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
