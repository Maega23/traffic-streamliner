"""Phase 10 unit tests for SimulationSessionManager concurrency, lifecycle, and cadence isolation."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config
from traffic_streamliner.simulation.network_topology import load_network_topology
from traffic_streamliner.storage.database import DatabaseManager
from traffic_streamliner.storage.repositories import TrafficRepository
from traffic_streamliner.web.session_manager import (
    RunLifecycleStatus,
    SimulationSessionManager,
)
from traffic_streamliner.web.validation import (
    ApiConflictError,
    ApiPayloadTooLargeError,
    BackendLimits,
    validate_create_run_payload,
)


class TestSimulationSessionManager(unittest.TestCase):
    """Verify worker lifecycle, locks, telemetry cadence isolation, reset, and restart safety."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "sessions.db"
        self.cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        self.topo = load_network_topology(PROJECT_ROOT / "configs" / "network_2x2.json")
        self.db = DatabaseManager(self.db_path)
        self.repo = TrafficRepository(self.db)
        self.mgr = SimulationSessionManager(self.cfg, self.repo, default_topology=self.topo)

    def tearDown(self) -> None:
        self.mgr.shutdown()
        self._tmp.cleanup()

    def _params(self, **overrides) -> dict:
        raw = {
            "run_type": "single_intersection",
            "algorithm": "hybrid",
            "scenario": "congested_north",
            "duration_sec": 40.0,
            "tick_dt_sec": 0.5,
            "adaptive_decision_interval_sec": 1.0,
            "observation_interval_sec": 1.0,
            "seed": 42,
        }
        raw.update(overrides)
        return validate_create_run_payload(raw, self.cfg, self.topo, self.mgr.limits)

    def test_lifecycle_start_pause_resume_complete_and_reset_preserves_history(self) -> None:
        mgr_slow = SimulationSessionManager(
            self.cfg, self.repo, default_topology=self.topo, step_sleep_sec=0.005
        )
        try:
            created = mgr_slow.create_run(self._params(duration_sec=30.0))
            rid = created["run_id"]
            self.assertEqual(created["status"], "CREATED")

            # Cannot resume from CREATED or delete RUNNING
            with self.assertRaises(ApiConflictError):
                mgr_slow.resume_run(rid)

            started = mgr_slow.start_run(rid)
            self.assertEqual(started["status"], "RUNNING")

            # Concurrent manual step rejected while RUNNING
            with self.assertRaises(ApiConflictError):
                mgr_slow.step_run(rid, steps=1)

            paused = mgr_slow.pause_run(rid)
            self.assertIn(paused["status"], {"PAUSED", "COMPLETED"})
            orig_started = paused["started_at_utc"]
            if paused["status"] == "PAUSED":
                mgr_slow.resume_run(rid)
            final = mgr_slow.wait_for_run(rid)
            self.assertEqual(final["status"], "COMPLETED")
            self.assertEqual(final["current_sim_time_sec"], 30.0)
            self.assertEqual(final["started_at_utc"], orig_started)

            # Terminal session cleaned up from active memory while snapshot & metrics stay accessible
            self.assertEqual(mgr_slow.active_session_count(), 0)
            self.assertNotIn(rid, mgr_slow._sessions)
            snap_after = mgr_slow.get_snapshot(rid)
            self.assertIn("I1", snap_after["intersections"])
            self.assertTrue(mgr_slow.get_metrics(rid)["conservation_verified"])

            # Reset creates a fresh run while keeping the completed run intact in SQLite
            reset_res = mgr_slow.reset_run(rid)
            new_rid = reset_res["run_id"]
            self.assertNotEqual(new_rid, rid)
            self.assertEqual(reset_res["previous_run_id"], rid)
            self.assertEqual(self.repo.get_run(rid)["status"], "COMPLETED")
            self.assertEqual(self.repo.get_run(new_rid)["status"], "CREATED")
        finally:
            mgr_slow.shutdown()

    def test_concurrent_step_protection_and_session_limit(self) -> None:
        limited = SimulationSessionManager(
            self.cfg,
            self.repo,
            default_topology=self.topo,
            limits=BackendLimits(max_active_sessions=1),
        )
        try:
            r1 = limited.create_run(self._params(duration_sec=30.0))["run_id"]
            with self.assertRaises(ApiPayloadTooLargeError):
                limited.create_run(self._params(duration_sec=30.0))

            # Parallel threads stepping the same paused/created run serialize safely via step_lock
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(limited.step_run, r1, steps=2, dt_sec=0.5) for _ in range(4)]
                for f in futs:
                    f.result(timeout=5.0)
            st = limited.get_run_status(r1)
            self.assertAlmostEqual(st["current_sim_time_sec"], 4.0, places=5)
        finally:
            limited.shutdown()

    def test_observation_cadence_does_not_alter_simulation_or_drop_events(self) -> None:
        r_dense = self.mgr.create_run(
            self._params(run_type="multi_intersection", scenario="spillback", duration_sec=60.0, observation_interval_sec=0.5)
        )["run_id"]
        r_sparse = self.mgr.create_run(
            self._params(run_type="multi_intersection", scenario="spillback", duration_sec=60.0, observation_interval_sec=5.0)
        )["run_id"]
        self.mgr.start_run(r_dense)
        self.mgr.start_run(r_sparse)
        self.mgr.wait_for_run(r_dense, timeout_sec=90.0)
        self.mgr.wait_for_run(r_sparse, timeout_sec=90.0)

        m_dense = self.mgr.get_metrics(r_dense)["summary"]
        m_sparse = self.mgr.get_metrics(r_sparse)["summary"]
        self.assertEqual(m_dense["final_network_exits"], m_sparse["final_network_exits"])
        self.assertEqual(m_dense["total_internal_transfers"], m_sparse["total_internal_transfers"])
        self.assertEqual(m_dense["signal_transition_count"], m_sparse["signal_transition_count"])
        self.assertAlmostEqual(
            m_dense["observed_all_avg_network_wait_sec"],
            m_sparse["observed_all_avg_network_wait_sec"],
            places=5,
        )

        # Telemetry rows differ cleanly according to observation_interval_sec, while ALL transitions persisted!
        obs_dense = self.repo.query_lane_observations(r_dense)["total"]
        obs_sparse = self.repo.query_lane_observations(r_sparse)["total"]
        self.assertGreater(obs_dense, obs_sparse)
        self.assertEqual(
            self.repo.query_signal_transitions(r_dense)["total"],
            self.repo.query_signal_transitions(r_sparse)["total"],
        )

    def test_worker_failure_and_process_restart_stale_run_cleanup(self) -> None:
        # Inject stale RUNNING run directly into SQLite, then boot a fresh SessionManager
        self.repo.create_run(
            run_id="run_stale_crash",
            run_type="single_intersection",
            status="RUNNING",
            algorithm="hybrid",
            scenario="empty",
            seed=1,
            duration_sec=30.0,
            tick_dt_sec=0.5,
            adaptive_decision_interval_sec=1.0,
            phase_plan="4_approach",
            starvation_enabled=True,
            coordination_enabled=False,
            spillback_aware=False,
            green_wave_enabled=False,
            saturation_flow_pcu_per_sec=0.6,
            source_type="simulation",
            metric_precision="measured",
            arrival_trace_id=None,
            arrival_trace_hash="x",
            app_version="0.1.0",
            effective_config={},
            starvation_config={},
            coordination_config={},
            lane_capacities={},
            pcu_weights={},
        )
        restarted_mgr = SimulationSessionManager(self.cfg, self.repo, default_topology=self.topo)
        try:
            stale = self.repo.get_run("run_stale_crash")
            self.assertEqual(stale["status"], RunLifecycleStatus.FAILED.value)
            self.assertIn("interrupted_by_process_restart", stale["error_message"])
        finally:
            restarted_mgr.shutdown()

        # Worker runtime exception marks run FAILED cleanly without crashing backend
        created = self.mgr.create_run(self._params(duration_sec=20.0))
        rid = created["run_id"]
        sess = self.mgr._sessions[rid]

        def _boom(*args, **kwargs):
            raise RuntimeError("injected simulator fault")

        sess.simulator.step = _boom
        self.mgr.start_run(rid)
        ended = self.mgr.wait_for_run(rid)
        self.assertEqual(ended["status"], "FAILED")
        self.assertIn("RuntimeError: injected simulator fault", ended["error_message"])

    def test_incremental_cursor_gap_detection_reported_explicitly(self) -> None:
        from traffic_streamliner.control.signal_controller import SignalController

        created = self.mgr.create_run(self._params(duration_sec=80.0))
        rid = created["run_id"]
        sess = self.mgr._sessions[rid]
        # Replace controller with tiny maxlen=1 so running 50s in one direct advance causes dropped transitions
        phases = self.cfg.signal_control.build_phases()
        sess.simulator._controller = SignalController(
            "I1",
            phases,
            self.cfg.signal_control.timings,
            start_timestamp_sec=0.0,
            max_transition_history=1,
        )
        sess.simulator._current_ts = 0.0
        sess.simulator.run(duration_sec=50.0)
        with sess.step_lock:
            self.mgr._flush_session_telemetry(
                sess,
                force_obs=True,
                include_vehicles=True,
                target_status=RunLifecycleStatus.COMPLETED,
            )
        self.assertGreater(sess.cursor_gaps_detected, 0)
        persisted = self.repo.get_run(rid)
        self.assertFalse(persisted["telemetry_complete"])
        self.assertFalse(persisted["metrics"]["telemetry_complete"])
        self.assertGreater(persisted["cursor_gaps_detected"], 0)

    def test_atomic_event_persistence_rollback_and_retry_without_cursor_loss(self) -> None:
        from traffic_streamliner.storage.database import DatabaseError

        created = self.mgr.create_run(self._params(duration_sec=60.0))
        rid = created["run_id"]
        sess = self.mgr._sessions[rid]
        # Advance 10s so pending transitions and observations exist cleanly
        self.mgr.step_run(rid, steps=4, dt_sec=0.5)
        pre_cursor = sess.transition_cursors["I1"]
        pre_obs_ts = sess.next_obs_persist_ts
        pre_trans_cnt = self.repo.query_signal_transitions(rid)["total"]

        # Step manually on simulator so new events wait in memory, then inject DB failure
        with sess.step_lock:
            sess.simulator.step(5.0)
            orig_persist = self.repo.persist_telemetry_atomically

            def _fail_write(*args, **kwargs):
                raise DatabaseError("simulated disk I/O error")

            self.repo.persist_telemetry_atomically = _fail_write
            try:
                with self.assertRaises(DatabaseError):
                    self.mgr._flush_session_telemetry(sess, force_obs=True, include_vehicles=False)
                # Cursors MUST NOT have advanced on rollback!
                self.assertEqual(sess.transition_cursors["I1"], pre_cursor)
                self.assertEqual(sess.next_obs_persist_ts, pre_obs_ts)
                self.assertEqual(self.repo.query_signal_transitions(rid)["total"], pre_trans_cnt)
            finally:
                self.repo.persist_telemetry_atomically = orig_persist

            # Retry cleanly after recovery -> zero events lost or duplicated!
            self.mgr._flush_session_telemetry(sess, force_obs=True, include_vehicles=False)
            self.assertGreaterEqual(sess.transition_cursors["I1"], pre_cursor)
            self.assertEqual(
                self.repo.query_signal_transitions(rid)["total"],
                sess.simulator._controller.total_transition_count,
            )

    def test_long_run_lossless_drain_exceeding_buffer_limit(self) -> None:
        tiny_buf_mgr = SimulationSessionManager(
            self.cfg,
            self.repo,
            default_topology=self.topo,
            max_event_buffer_size=5,
        )
        try:
            rid = tiny_buf_mgr.create_run(
                self._params(duration_sec=140.0, observation_interval_sec=10.0)
            )["run_id"]
            tiny_buf_mgr.start_run(rid)
            done = tiny_buf_mgr.wait_for_run(rid)
            self.assertEqual(done["status"], "COMPLETED")
            # Despite max_event_buffer_size=5 & sparse 10s observation_interval, proactive draining kept ALL events!
            total_trans_db = self.repo.query_signal_transitions(rid, limit=500)["total"]
            expected_trans = done["metrics"]["summary"]["signal_transition_count"]
            self.assertGreater(expected_trans, 5)
            self.assertEqual(total_trans_db, expected_trans)
            self.assertTrue(done["telemetry_complete"])
            self.assertEqual(done["cursor_gaps_detected"], 0)
        finally:
            tiny_buf_mgr.shutdown()

    def test_async_comparison_failure_and_restart_stale_cleanup(self) -> None:
        from traffic_streamliner.core.models import SchedulingAlgorithm
        from traffic_streamliner.simulation.intersection_sim import SingleIntersectionSimulator

        # Stale RUNNING comparison marked FAILED on restart
        self.repo.create_comparison(
            comparison_id="comp_stale_crash",
            comparison_type="identical_trace_schedulers",
            run_type="single_intersection",
            scenario="empty",
            seed=1,
            duration_sec=20.0,
            phase_plan="4_approach",
            arrival_trace_hash="abc",
            config={},
            total_members=2,
            status="RUNNING",
        )
        restarted = SimulationSessionManager(self.cfg, self.repo, default_topology=self.topo)
        try:
            st = self.repo.get_comparison("comp_stale_crash")
            self.assertEqual(st["status"], "FAILED")
            self.assertIn("interrupted_by_process_restart", st["error_message"])
        finally:
            restarted.shutdown()

        # Worker error inside a comparison marks comparison FAILED explicitly
        comp_req = {
            "base": self._params(duration_sec=20.0),
            "algorithms": [SchedulingAlgorithm.FIXED_TIME, SchedulingAlgorithm.HYBRID],
            "include_coordination_ablation": False,
        }
        orig_step = SingleIntersectionSimulator.step

        def _fail_step(sim_self, *args, **kwargs):
            raise RuntimeError("fault in comparison member")

        SingleIntersectionSimulator.step = _fail_step
        try:
            comp = self.mgr.create_comparison_async(comp_req)
            final = self.mgr.wait_for_comparison(comp["comparison_id"])
            self.assertEqual(final["status"], "FAILED")
            self.assertEqual(final["failed_members"], 1)
            self.assertIn("RuntimeError: fault in comparison member", final["error_message"])
        finally:
            SingleIntersectionSimulator.step = orig_step


if __name__ == "__main__":
    unittest.main()
