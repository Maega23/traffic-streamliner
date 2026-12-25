"""Phase 11 unit and integration tests for the Frontend Dashboard, static assets, video-sample endpoints, and API compatibility."""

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


class TestFrontendDashboard(unittest.TestCase):
    """Verify root HTML serving, static assets, video sample routes, lifecycle snapshots, and packaging config."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ui_test.db"
        self.app = create_app(
            db_path=self.db_path,
            testing=True,
            limits=BackendLimits(max_duration_sec=600.0, max_request_bytes=131072),
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.app.extensions["session_manager"].shutdown()
        self._tmp.cleanup()

    def test_dashboard_root_template_and_static_assets_served(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        html = r_root.get_data(as_text=True)

        for required_marker in (
            "Traffic Streamliner",
            'id="view-overview"',
            'id="view-simulation"',
            'id="view-detection"',
            'id="view-comparison"',
            'id="view-history"',
            'id="single-intersection-svg"',
            'id="network-map-svg"',
            'id="hist-completeness-warning"',
            "SIMULATION / MEASURED",
            "/static/css/style.css",
            "/static/vendor/chart.umd.min.js",
            "/static/js/api.js",
            "/static/js/charts.js",
            "/static/js/simulation.js",
            "/static/js/network.js",
            "/static/js/comparison.js",
            "/static/js/history.js",
            "/static/js/detection.js",
            "/static/js/dashboard.js",
        ):
            self.assertIn(required_marker, html)

        for static_url in (
            "/static/css/style.css",
            "/static/vendor/chart.umd.min.js",
            "/static/js/api.js",
            "/static/js/charts.js",
            "/static/js/simulation.js",
            "/static/js/network.js",
            "/static/js/comparison.js",
            "/static/js/history.js",
            "/static/js/detection.js",
            "/static/js/dashboard.js",
        ):
            resp = self.client.get(static_url)
            self.assertEqual(resp.status_code, 200, f"Static asset failed: {static_url}")
            self.assertGreater(len(resp.get_data()), 100)

        # Verify default security & startup isolation
        self.assertFalse(self.app.config["DEBUG"])
        self.assertNotIn("ultralytics", sys.modules)

    def test_snapshot_exposes_read_only_vehicle_categories_and_live_summary(self) -> None:
        r_create = self.client.post(
            "/api/v1/runs",
            json={
                "run_type": "single_intersection",
                "algorithm": "hybrid",
                "scenario": "congested_north",
                "duration_sec": 30.0,
                "tick_dt_sec": 0.5,
                "seed": 42,
                "auto_start": False,
            },
        )
        self.assertEqual(r_create.status_code, 201)
        rid = r_create.get_json()["run_id"]

        # Step manually like dashboard Step button
        r_step = self.client.post(f"/api/v1/runs/{rid}/step", json={"steps": 10})
        self.assertEqual(r_step.status_code, 200)
        snap = r_step.get_json()
        self.assertEqual(snap["status"], "PAUSED")
        self.assertIn("live_summary", snap)
        self.assertIn("I1", snap["intersections"])
        lanes = snap["intersections"]["I1"]["lanes"]
        self.assertIn("N", lanes)
        self.assertIn("queued_vehicle_types", lanes["N"])
        self.assertIsInstance(lanes["N"]["queued_vehicle_types"], dict)

        # Invalid conflict step while RUNNING is rejected cleanly with 409
        r_start = self.client.post(f"/api/v1/runs/{rid}/start")
        self.assertEqual(r_start.status_code, 200)
        r_bad_step = self.client.post(f"/api/v1/runs/{rid}/step", json={"steps": 1})
        self.assertEqual(r_bad_step.status_code, 409)

        # Stop cleanly & reset creates a new run preserving historical record
        self.assertEqual(self.client.post(f"/api/v1/runs/{rid}/stop").status_code, 200)
        r_reset = self.client.post(f"/api/v1/runs/{rid}/reset")
        self.assertEqual(r_reset.status_code, 200)
        new_rid = r_reset.get_json()["run_id"]
        self.assertNotEqual(new_rid, rid)
        self.assertEqual(self.client.get(f"/api/v1/runs/{rid}").status_code, 200)

    def test_video_samples_listing_safe_image_validation_and_provenance_ingestion(self) -> None:
        r_samples = self.client.get("/api/v1/video-samples")
        self.assertEqual(r_samples.status_code, 200)
        payload = r_samples.get_json()
        self.assertEqual(payload["source_type"], "video")
        self.assertEqual(payload["metric_precision"], "estimated")
        self.assertFalse(payload["live_browser_inference_enabled"])

        # Path traversal & invalid folder checks
        self.assertEqual(self.client.get("/api/v1/video-samples/image/invalid/test.png").status_code, 400)
        self.assertEqual(self.client.get("/api/v1/video-samples/image/frames/..secret.png").status_code, 400)
        self.assertEqual(self.client.get("/api/v1/video-samples/image/frames/not_an_image.txt").status_code, 400)

        if payload["lane_frames"]:
            first_url = payload["lane_frames"][0]["url"]
            r_img = self.client.get(first_url)
            self.assertEqual(r_img.status_code, 200)
            self.assertEqual(r_img.mimetype, "image/png")

        # Create video_analysis run & ingest verified observations with PCU calculation
        r_vrun = self.client.post(
            "/api/v1/video-runs",
            json={"source_label": "chiang_mai_sample", "intersection_id": "CAM_1"},
        )
        self.assertEqual(r_vrun.status_code, 201)
        vrid = r_vrun.get_json()["run_id"]

        # Must reject simulation provenance inside video endpoint
        r_bad_prov = self.client.post(
            f"/api/v1/video-runs/{vrid}/observations",
            json={
                "intersection_id": "CAM_1",
                "observations": [
                    {
                        "lane_id": "EAST_IN",
                        "approach": "E",
                        "timestamp_sec": 1.0,
                        "source_type": "simulation",
                        "metric_precision": "measured",
                        "occupancy_count": 3,
                    }
                ],
            },
        )
        self.assertEqual(r_bad_prov.status_code, 400)

        r_ing = self.client.post(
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
                        "occupancy_count": 4,
                        "queued_count": 2,
                        "vehicle_counts_by_type": {"car": 2, "motorcycle": 1, "bus": 1},
                        "capacity_pcu": 12.0,
                        "estimated_wait_sec": 3.5,
                        "lane_role": "incoming",
                    }
                ],
            },
        )
        self.assertEqual(r_ing.status_code, 201)
        obs = self.client.get(f"/api/v1/runs/{vrid}/observations").get_json()["items"]
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0]["source_type"], "video")
        self.assertEqual(obs[0]["metric_precision"], "estimated")
        self.assertAlmostEqual(obs[0]["pcu_load"], 5.0, places=3)  # 2*1.0 + 1*0.5 + 1*2.5
        self.assertAlmostEqual(obs[0]["density_score"], 5.0 / 12.0, places=3)
        self.assertEqual(obs[0]["congestion_level"], "moderate")

    def test_pyproject_declares_templates_and_static_package_data(self) -> None:
        pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("web/templates/*.html", pyproject_text)
        self.assertIn("web/static/css/*.css", pyproject_text)
        self.assertIn("web/static/js/*.js", pyproject_text)
        self.assertIn("web/static/vendor/*", pyproject_text)

    def test_video_samples_parses_real_chiang_mai_dict_rois_and_cli_commands(self) -> None:
        r_samples = self.client.get("/api/v1/video-samples")
        self.assertEqual(r_samples.status_code, 200)
        data = r_samples.get_json()
        roi = data["roi_summary"]
        self.assertEqual(roi.get("config_file"), "configs/lanes_intersection_chiangmai.json")
        lanes_by_id = {ln["lane_id"]: ln for ln in roi.get("lanes", [])}
        self.assertEqual(set(lanes_by_id.keys()), {"NORTH_IN", "EAST_IN", "SOUTH_OUT", "WEST_SIDE"})
        self.assertTrue(lanes_by_id["NORTH_IN"]["scheduling_eligible"])
        self.assertFalse(lanes_by_id["SOUTH_OUT"]["scheduling_eligible"])
        self.assertEqual(lanes_by_id["SOUTH_OUT"]["role"], "outgoing")
        self.assertFalse(lanes_by_id["WEST_SIDE"]["scheduling_eligible"])
        self.assertFalse(lanes_by_id["WEST_SIDE"]["observation_available"])
        self.assertEqual(lanes_by_id["EAST_IN"]["capacity_pcu"], 8.0)
        self.assertIn("lanes_intersection_chiangmai.json", data["cli_commands"]["lane_density"])
        self.assertIn("--export-observations-json", data["cli_commands"]["lane_density"])

    def test_strict_video_validation_unavailable_preservation_and_status(self) -> None:
        vrid = self.client.post(
            "/api/v1/video-runs",
            json={"source_label": "strict_val_test", "intersection_id": "CAM_1"},
        ).get_json()["run_id"]
        self.assertEqual(self.client.get(f"/api/v1/runs/{vrid}").get_json()["status"], "CREATED")

        invalid_items = [
            {"lane_id": "NORTH_IN", "approach": "N", "timestamp_sec": 1.0, "occupancy_count": True},
            {"lane_id": "NORTH_IN", "approach": "N", "timestamp_sec": 1.0, "occupancy_count": 2.5},
            {"lane_id": "NORTH_IN", "approach": "N", "timestamp_sec": -1.0, "occupancy_count": 1},
            {"lane_id": "NORTH_IN", "approach": "X", "timestamp_sec": 1.0, "occupancy_count": 1},
            {"lane_id": "NORTH_IN", "approach": "N", "timestamp_sec": 1.0, "occupancy_count": 2, "queued_count": 3},
            {
                "lane_id": "NORTH_IN",
                "approach": "N",
                "timestamp_sec": 1.0,
                "occupancy_count": 2,
                "vehicle_counts_by_type": {"car": 2},
                "pcu_load": 99.0,
            },
            {
                "lane_id": "NORTH_IN",
                "approach": "N",
                "timestamp_sec": 1.0,
                "occupancy_count": 1,
                "capacity_pcu": 10.0,
                "congestion_level": "high",
            },
        ]
        for bad in invalid_items:
            res = self.client.post(
                f"/api/v1/video-runs/{vrid}/observations",
                json={"intersection_id": "CAM_1", "observations": [bad]},
            )
            self.assertEqual(res.status_code, 400, f"Expected 400 for invalid video item: {bad}")
        # Failed ingestion must never mark the video run COMPLETED
        self.assertEqual(self.client.get(f"/api/v1/runs/{vrid}").get_json()["status"], "CREATED")

        # Valid batch containing an unavailable WEST_SIDE observation
        ok_res = self.client.post(
            f"/api/v1/video-runs/{vrid}/observations",
            json={
                "intersection_id": "CAM_1",
                "observations": [
                    {
                        "lane_id": "WEST_SIDE",
                        "approach": "W",
                        "timestamp_sec": 2.0,
                        "source_type": "video",
                        "metric_precision": "estimated",
                        "lane_role": "monitoring_only",
                        "observation_available": False,
                        "occupancy_count": 0,
                        "queued_count": 0,
                    },
                    {
                        "lane_id": "EAST_IN",
                        "approach": "E",
                        "timestamp_sec": 2.0,
                        "source_type": "video",
                        "metric_precision": "estimated",
                        "lane_role": "incoming",
                        "observation_available": True,
                        "occupancy_count": 2,
                        "queued_count": 1,
                        "capacity_pcu": 8.0,
                    },
                ],
            },
        )
        self.assertEqual(ok_res.status_code, 201)
        self.assertEqual(self.client.get(f"/api/v1/runs/{vrid}").get_json()["status"], "COMPLETED")
        ts_data = self.client.get(f"/api/v1/runs/{vrid}/timeseries").get_json()
        self.assertIsNone(ts_data["cumulative_arrivals_sum"])
        self.assertFalse(ts_data["lane_series"]["WEST_SIDE"]["available"][0])
        self.assertIsNone(ts_data["lane_series"]["WEST_SIDE"]["queued"][0])

    def test_timeseries_full_horizon_and_json_export_starvation_coordination(self) -> None:
        # Multi-intersection run exceeding 500 observation rows (16 lanes * 41 timestamps = 656 rows)
        r_multi = self.client.post(
            "/api/v1/runs",
            json={
                "run_type": "multi_intersection",
                "algorithm": "hybrid",
                "scenario": "spillback",
                "duration_sec": 20.0,
                "tick_dt_sec": 0.5,
                "observation_interval_sec": 0.5,
                "seed": 42,
                "auto_start": True,
            },
        )
        self.assertEqual(r_multi.status_code, 201)
        rid = r_multi.get_json()["run_id"]
        self.app.extensions["session_manager"].wait_for_run(rid, timeout_sec=60.0)

        ts_full = self.client.get(f"/api/v1/runs/{rid}/timeseries?max_points=12").get_json()
        self.assertGreater(ts_full["total_observation_rows"], 500)
        self.assertEqual(ts_full["returned_timestamps"], 12)
        self.assertTrue(ts_full["downsampled"])
        self.assertAlmostEqual(ts_full["coverage_end_sec"], 20.0, places=2)
        self.assertEqual(len(ts_full["cumulative_arrivals_sum"]), 12)

        exp_coord = self.client.get(f"/api/v1/runs/{rid}/export?format=json&dataset=coordination")
        self.assertEqual(exp_coord.status_code, 200)
        j_coord = exp_coord.get_json()
        self.assertEqual(j_coord["dataset"], "coordination")
        self.assertIn("coordination", j_coord)
        self.assertIn("records", j_coord)
        self.assertIn("arrival_trace_hash", j_coord)
        self.assertEqual(exp_coord.headers["X-Export-Truncated"], "false")

        exp_starv = self.client.get(f"/api/v1/runs/{rid}/export?format=json&dataset=starvation")
        self.assertEqual(exp_starv.status_code, 200)
        j_starv = exp_starv.get_json()
        self.assertEqual(j_starv["dataset"], "starvation")
        self.assertIn("starvation", j_starv)
        self.assertIsInstance(j_starv["records"], list)


if __name__ == "__main__":
    unittest.main()
