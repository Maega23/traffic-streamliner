"""Phase 10 Flask REST API integration tests using isolated temporary SQLite databases."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import create_app
from traffic_streamliner.web.validation import BackendLimits


class TestBackendApiV1(unittest.TestCase):
    """End-to-end REST API contract, persistence, comparison, export, and error tests."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "api_test.db"
        self.app = create_app(
            db_path=self.db_path,
            testing=True,
            limits=BackendLimits(max_duration_sec=600.0, max_request_bytes=65536),
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.app.extensions["session_manager"].shutdown()
        self._tmp.cleanup()

    def test_discovery_endpoints_and_validation_errors(self) -> None:
        r_health = self.client.get("/api/v1/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["database"]["schema_version"], 2)

        self.assertEqual(self.client.get("/api/v1/config").status_code, 200)
        self.assertEqual(len(self.client.get("/api/v1/schedulers").get_json()["schedulers"]), 5)
        self.assertIn("congested_north", self.client.get("/api/v1/scenarios").get_json()["single_intersection"])
        self.assertEqual(len(self.client.get("/api/v1/network/topology").get_json()["links"]), 8)

        # Reject invalid payloads cleanly with 400 / 404 / 413
        bad_cases = [
            {"algorithm": "unknown_algo"},
            {"scenario": "bad_scenario"},
            {"phase_plan": "3_phase"},
            {"duration_sec": -10.0},
            {"tick_dt_sec": 0.001},
            {"seed": -5},
            {"run_type": "multi_intersection", "network_topology": "C:/secret/path.json"},
        ]
        for body in bad_cases:
            res = self.client.post("/api/v1/runs", json=body)
            self.assertEqual(res.status_code, 400, f"Expected 400 for {body}, got {res.status_code}")
            self.assertIn("error", res.get_json())

        # Malformed JSON -> 400 invalid_json
        res_bad_json = self.client.post("/api/v1/runs", data="{bad", content_type="application/json")
        self.assertEqual(res_bad_json.status_code, 400)

        # Unknown run_id -> 404
        self.assertEqual(self.client.get("/api/v1/runs/does_not_exist").status_code, 404)

        # Invalid pagination -> 400
        self.assertEqual(self.client.get("/api/v1/runs?limit=999999").status_code, 400)

        # Oversized request payload -> 413 payload_too_large
        big_body = json.dumps({"padding": "x" * 70000})
        res_big = self.client.post("/api/v1/runs", data=big_body, content_type="application/json")
        self.assertEqual(res_big.status_code, 413)
        self.assertEqual(res_big.get_json()["error"]["code"], "payload_too_large")

        # Database failure returns sanitized 500 without tracebacks or filesystem paths
        from traffic_streamliner.storage.database import DatabaseError

        orig_list = self.app.extensions["repository"].list_runs

        def _db_fail(*args, **kwargs):
            raise DatabaseError(r"sqlite failure at C:\Users\secret\file.db")

        self.app.extensions["repository"].list_runs = _db_fail
        try:
            err500 = self.client.get("/api/v1/runs")
            self.assertEqual(err500.status_code, 500)
            body_text = err500.get_data(as_text=True)
            self.assertEqual(err500.get_json()["error"]["code"], "database_error")
            self.assertNotIn("secret", body_text)
        finally:
            self.app.extensions["repository"].list_runs = orig_list

    def test_single_and_multi_run_step_complete_export_and_restart_persistence(self) -> None:
        # 1. Create single-intersection run, step, run to completion, query & export
        c1 = self.client.post(
            "/api/v1/runs",
            json={
                "run_type": "single_intersection",
                "algorithm": "hybrid",
                "scenario": "balanced",
                "duration_sec": 20.0,
                "tick_dt_sec": 0.5,
                "seed": 11,
            },
        )
        self.assertEqual(c1.status_code, 201)
        rid1 = c1.get_json()["run_id"]

        step_res = self.client.post(f"/api/v1/runs/{rid1}/step", json={"steps": 4, "dt_sec": 0.5})
        self.assertEqual(step_res.status_code, 200)
        self.assertAlmostEqual(step_res.get_json()["current_sim_time_sec"], 2.0, places=5)

        self.client.post(f"/api/v1/runs/{rid1}/resume")
        self.app.extensions["session_manager"].wait_for_run(rid1)
        self.assertEqual(self.client.get(f"/api/v1/runs/{rid1}").get_json()["status"], "COMPLETED")
        self.assertEqual(self.client.get(f"/api/v1/runs/{rid1}/snapshot").status_code, 200)
        self.assertTrue(self.client.get(f"/api/v1/runs/{rid1}/metrics").get_json()["conservation_verified"])
        self.assertGreater(self.client.get(f"/api/v1/runs/{rid1}/observations").get_json()["total"], 0)
        self.assertGreater(self.client.get(f"/api/v1/runs/{rid1}/signals").get_json()["transitions"]["total"], 0)
        self.assertIn("items", self.client.get(f"/api/v1/runs/{rid1}/starvation-events").get_json())

        # Export JSON and CSV
        exp_json = self.client.get(f"/api/v1/runs/{rid1}/export?format=json&dataset=summary")
        self.assertEqual(exp_json.status_code, 200)
        self.assertEqual(exp_json.get_json()["source_type"], "simulation")
        self.assertEqual(exp_json.get_json()["metric_precision"], "measured")

        exp_csv = self.client.get(f"/api/v1/runs/{rid1}/export?format=csv&dataset=observations")
        self.assertEqual(exp_csv.status_code, 200)
        self.assertIn("timestamp_sec", exp_csv.get_data(as_text=True))

        # 2. Multi-intersection run with vehicle transfers & links
        c2 = self.client.post(
            "/api/v1/runs",
            json={
                "run_type": "multi_intersection",
                "algorithm": "hybrid",
                "scenario": "spillback",
                "duration_sec": 30.0,
                "tick_dt_sec": 0.5,
                "seed": 42,
                "auto_start": True,
            },
        )
        self.assertEqual(c2.status_code, 201)
        rid2 = c2.get_json()["run_id"]
        self.app.extensions["session_manager"].wait_for_run(rid2)
        self.assertEqual(len(self.client.get(f"/api/v1/runs/{rid2}/links").get_json()["topology_links"]), 8)
        veh_res = self.client.get(f"/api/v1/runs/{rid2}/vehicles?include_transfers=true").get_json()
        self.assertGreater(veh_res["vehicles"]["total"], 0)
        self.assertGreater(veh_res["transfers"]["total"], 0)
        self.assertEqual(self.client.get(f"/api/v1/runs/{rid2}/coordination-events").status_code, 200)
        # Snapshot stays in unified intersections+links structure even after terminal simulator cleanup
        snap2 = self.client.get(f"/api/v1/runs/{rid2}/snapshot").get_json()
        self.assertIn("I1", snap2["intersections"])
        self.assertIn("I1:W->I2:W", snap2["links"])

        # 3. Video boundary preserves VIDEO/ESTIMATED provenance strictly
        vr = self.client.post("/api/v1/video-runs", json={"intersection_id": "CAM_1", "source_label": "sample"})
        self.assertEqual(vr.status_code, 201)
        vrid = vr.get_json()["run_id"]
        ing = self.client.post(
            f"/api/v1/video-runs/{vrid}/observations",
            json={
                "intersection_id": "CAM_1",
                "observations": [
                    {
                        "lane_id": "EAST_IN",
                        "approach": "E",
                        "timestamp_sec": 1.0,
                        "source_type": "video",
                        "metric_precision": "estimated",
                        "occupancy_count": 3,
                        "queued_count": 2,
                    }
                ],
            },
        )
        self.assertEqual(ing.status_code, 201)

        # 4. Simulate application restart against same SQLite DB file & retrieve completed history!
        self.app.extensions["session_manager"].shutdown()
        restarted_app = create_app(db_path=self.db_path, testing=True)
        try:
            rclient = restarted_app.test_client()
            hist = rclient.get(f"/api/v1/runs/{rid2}")
            self.assertEqual(hist.status_code, 200)
            self.assertEqual(hist.get_json()["status"], "COMPLETED")
            self.assertEqual(rclient.get(f"/api/v1/runs/{rid2}/metrics").status_code, 200)
            self.assertIn("I1", rclient.get(f"/api/v1/runs/{rid2}/snapshot").get_json()["intersections"])
            self.assertEqual(rclient.get("/api/v1/runs?run_type=multi_intersection").get_json()["total"], 1)
            self.assertEqual(rclient.delete(f"/api/v1/runs/{rid1}").status_code, 200)
            self.assertEqual(rclient.get(f"/api/v1/runs/{rid1}").status_code, 404)
        finally:
            restarted_app.extensions["session_manager"].shutdown()

    def test_comparison_api_async_202_progress_and_full_telemetry(self) -> None:
        comp_body = {
            "run_type": "multi_intersection",
            "scenario": "congested_downstream",
            "duration_sec": 40.0,
            "tick_dt_sec": 0.5,
            "observation_interval_sec": 2.0,
            "seed": 7,
            "algorithms": ["fixed_time", "hybrid"],
            "include_coordination_ablation": True,
        }
        res = self.client.post("/api/v1/comparisons", json=comp_body)
        self.assertEqual(res.status_code, 202)
        created_comp = res.get_json()
        cid = created_comp["comparison_id"]
        self.assertEqual(created_comp["total_members"], 6)
        self.assertIn(created_comp["status"], {"CREATED", "RUNNING", "COMPLETED"})

        data = self.app.extensions["session_manager"].wait_for_comparison(cid)
        self.assertEqual(data["status"], "COMPLETED")
        self.assertEqual(data["completed_members"], 6)
        self.assertEqual(data["failed_members"], 0)
        self.assertAlmostEqual(data["progress_pct"], 100.0, places=2)
        self.assertEqual(len(data["members"]), 6)

        # Verify every member persisted full observations, transitions, links, and vehicles (not just final summary)
        for member in data["members"]:
            m_rid = member["run_id"]
            self.assertTrue(member["conservation_verified"])
            self.assertIsNotNone(member["metrics"])
            self.assertGreater(self.client.get(f"/api/v1/runs/{m_rid}/observations").get_json()["total"], 0)
            self.assertGreater(self.client.get(f"/api/v1/runs/{m_rid}/links").get_json()["observations"]["total"], 0)
            self.assertGreater(self.client.get(f"/api/v1/runs/{m_rid}/signals").get_json()["transitions"]["total"], 0)
            self.assertGreater(self.client.get(f"/api/v1/runs/{m_rid}/vehicles").get_json()["vehicles"]["total"], 0)

        got = self.client.get(f"/api/v1/comparisons/{cid}")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(len(got.get_json()["members"]), 6)

    def test_starvation_trigger_and_resolution_persistence_across_restart(self) -> None:
        res = self.client.post(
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
        )
        self.assertEqual(res.status_code, 201)
        rid = res.get_json()["run_id"]
        done = self.app.extensions["session_manager"].wait_for_run(rid, timeout_sec=60.0)
        self.assertEqual(done["status"], "COMPLETED")
        self.assertTrue(done["telemetry_complete"])

        starv_data = self.client.get(f"/api/v1/runs/{rid}/starvation-events?limit=200").get_json()
        events = starv_data["items"]
        event_types = [ev["event_type"] for ev in events]
        self.assertIn("starvation_triggered", event_types)
        self.assertIn("starvation_resolved", event_types)
        # Verify sequence uniqueness and exact count match with engine summary
        seqs = [(ev["intersection_id"], ev["sequence_id"]) for ev in events]
        self.assertEqual(len(seqs), len(set(seqs)))
        self.assertEqual(starv_data["total"], done["metrics"]["summary"]["starvation_event_count"])

        # Survives restart cleanly
        self.app.extensions["session_manager"].shutdown()
        restarted = create_app(db_path=self.db_path, testing=True)
        try:
            rc = restarted.test_client()
            after_starv = rc.get(f"/api/v1/runs/{rid}/starvation-events?limit=200").get_json()
            self.assertEqual(after_starv["total"], starv_data["total"])
        finally:
            restarted.extensions["session_manager"].shutdown()


if __name__ == "__main__":
    unittest.main()
