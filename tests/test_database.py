"""Phase 10/11 unit tests for SQLite DatabaseManager, schema constraints, transactions, and v1->v2 migrations."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.storage.database import DatabaseError, DatabaseManager
from traffic_streamliner.storage.migrations import CURRENT_SCHEMA_VERSION, DEFAULT_MIGRATIONS


def _create_original_v1_schema_db(db_path: Path, *, with_data: bool = True) -> None:
    """Create a synthetic SQLite database matching the original Phase 10 v1 schema before corrections."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(
        """
        CREATE TABLE schema_version (
            version INTEGER PRIMARY KEY,
            applied_at_utc TEXT NOT NULL,
            description TEXT NOT NULL
        );
        INSERT INTO schema_version VALUES (1, '2026-12-16T10:00:00Z', 'Original Phase 10 v1');

        CREATE TABLE arrival_traces (
            trace_id TEXT PRIMARY KEY,
            trace_hash TEXT NOT NULL UNIQUE,
            trace_type TEXT NOT NULL CHECK (trace_type IN ('single_intersection', 'multi_intersection')),
            scenario TEXT NOT NULL,
            seed INTEGER NOT NULL,
            duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
            vehicle_count INTEGER NOT NULL CHECK (vehicle_count >= 0),
            trace_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );

        CREATE TABLE simulation_runs (
            run_id TEXT PRIMARY KEY,
            run_type TEXT NOT NULL CHECK (run_type IN ('single_intersection', 'multi_intersection', 'video_analysis')),
            status TEXT NOT NULL CHECK (status IN ('CREATED', 'RUNNING', 'PAUSED', 'COMPLETED', 'STOPPED', 'FAILED')),
            algorithm TEXT NOT NULL,
            scenario TEXT NOT NULL,
            seed INTEGER NOT NULL,
            duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
            tick_dt_sec REAL NOT NULL CHECK (tick_dt_sec > 0.0),
            adaptive_decision_interval_sec REAL NOT NULL CHECK (adaptive_decision_interval_sec > 0.0),
            phase_plan TEXT NOT NULL,
            starvation_enabled INTEGER NOT NULL CHECK (starvation_enabled IN (0, 1)),
            coordination_enabled INTEGER NOT NULL CHECK (coordination_enabled IN (0, 1)),
            spillback_aware INTEGER NOT NULL CHECK (spillback_aware IN (0, 1)),
            green_wave_enabled INTEGER NOT NULL CHECK (green_wave_enabled IN (0, 1)),
            saturation_flow_pcu_per_sec REAL NOT NULL CHECK (saturation_flow_pcu_per_sec > 0.0),
            source_type TEXT NOT NULL CHECK (source_type IN ('simulation', 'video')),
            metric_precision TEXT NOT NULL CHECK (metric_precision IN ('measured', 'estimated')),
            arrival_trace_id TEXT REFERENCES arrival_traces(trace_id) ON DELETE SET NULL,
            arrival_trace_hash TEXT,
            app_version TEXT NOT NULL,
            schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
            current_sim_time_sec REAL NOT NULL DEFAULT 0.0 CHECK (current_sim_time_sec >= 0.0),
            created_at_utc TEXT NOT NULL,
            started_at_utc TEXT,
            completed_at_utc TEXT,
            updated_at_utc TEXT NOT NULL,
            error_message TEXT
        );

        CREATE TABLE run_configurations (
            run_id TEXT PRIMARY KEY REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
            effective_config_json TEXT NOT NULL,
            starvation_config_json TEXT NOT NULL,
            coordination_config_json TEXT NOT NULL,
            network_topology_json TEXT,
            lane_capacities_json TEXT NOT NULL,
            pcu_weights_json TEXT NOT NULL,
            config_hash TEXT NOT NULL
        );

        CREATE TABLE lane_observations (
            observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
            timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
            intersection_id TEXT NOT NULL,
            lane_id TEXT NOT NULL,
            approach TEXT NOT NULL,
            lane_role TEXT NOT NULL,
            scheduling_eligible INTEGER NOT NULL CHECK (scheduling_eligible IN (0, 1)),
            observation_available INTEGER NOT NULL CHECK (observation_available IN (0, 1)),
            source_type TEXT NOT NULL CHECK (source_type IN ('simulation', 'video')),
            metric_precision TEXT NOT NULL CHECK (metric_precision IN ('measured', 'estimated')),
            current_occupancy_count INTEGER NOT NULL CHECK (current_occupancy_count >= 0),
            queued_vehicle_count INTEGER NOT NULL CHECK (queued_vehicle_count >= 0),
            overflow_vehicle_count INTEGER NOT NULL DEFAULT 0 CHECK (overflow_vehicle_count >= 0),
            cumulative_arrivals INTEGER NOT NULL DEFAULT 0 CHECK (cumulative_arrivals >= 0),
            cumulative_departures INTEGER NOT NULL DEFAULT 0 CHECK (cumulative_departures >= 0),
            current_pcu REAL NOT NULL CHECK (current_pcu >= 0.0),
            queued_pcu REAL NOT NULL CHECK (queued_pcu >= 0.0),
            density REAL NOT NULL CHECK (density >= 0.0),
            congestion_level TEXT NOT NULL,
            oldest_queued_wait_sec REAL,
            aging_score REAL NOT NULL DEFAULT 0.0 CHECK (aging_score >= 0.0 AND aging_score <= 1.0),
            starvation_triggered INTEGER NOT NULL DEFAULT 0 CHECK (starvation_triggered IN (0, 1)),
            downstream_occupancy REAL,
            green_wave_bonus REAL NOT NULL DEFAULT 0.0 CHECK (green_wave_bonus >= 0.0),
            signal_light TEXT NOT NULL,
            UNIQUE (run_id, timestamp_sec, intersection_id, lane_id)
        );

        CREATE TABLE signal_transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
            intersection_id TEXT NOT NULL,
            sequence_id INTEGER NOT NULL CHECK (sequence_id >= 1),
            timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0.0),
            previous_state TEXT NOT NULL,
            next_state TEXT NOT NULL,
            previous_phase_id TEXT,
            next_phase_id TEXT,
            transition_reason TEXT NOT NULL,
            scheduler_name TEXT,
            decision_reason TEXT,
            recommended_green_sec REAL,
            initial_committed_green_sec REAL,
            revised_green_target_sec REAL,
            actual_green_sec REAL,
            controller_override INTEGER NOT NULL DEFAULT 0 CHECK (controller_override IN (0, 1)),
            override_reason TEXT NOT NULL DEFAULT '',
            UNIQUE (run_id, intersection_id, sequence_id)
        );

        CREATE TABLE run_metrics (
            run_id TEXT PRIMARY KEY REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
            summary_json TEXT NOT NULL,
            per_intersection_json TEXT NOT NULL,
            per_link_json TEXT NOT NULL,
            conservation_verified INTEGER NOT NULL CHECK (conservation_verified IN (0, 1)),
            total_arrivals INTEGER NOT NULL DEFAULT 0 CHECK (total_arrivals >= 0),
            total_departures INTEGER NOT NULL DEFAULT 0 CHECK (total_departures >= 0),
            total_internal_transfers INTEGER NOT NULL DEFAULT 0 CHECK (total_internal_transfers >= 0),
            final_network_exits INTEGER NOT NULL DEFAULT 0 CHECK (final_network_exits >= 0),
            completed_avg_wait_sec REAL,
            observed_all_avg_wait_sec REAL NOT NULL DEFAULT 0.0 CHECK (observed_all_avg_wait_sec >= 0.0),
            throughput_vpm REAL NOT NULL DEFAULT 0.0 CHECK (throughput_vpm >= 0.0),
            peak_density REAL NOT NULL DEFAULT 0.0 CHECK (peak_density >= 0.0),
            peak_link_occupancy_ratio REAL,
            stop_bar_spillback_movement_seconds REAL NOT NULL DEFAULT 0.0 CHECK (stop_bar_spillback_movement_seconds >= 0.0),
            green_wave_recommendation_count INTEGER NOT NULL DEFAULT 0 CHECK (green_wave_recommendation_count >= 0),
            realized_green_wave_admissions INTEGER NOT NULL DEFAULT 0 CHECK (realized_green_wave_admissions >= 0),
            starvation_event_count INTEGER NOT NULL DEFAULT 0 CHECK (starvation_event_count >= 0),
            controller_override_count INTEGER NOT NULL DEFAULT 0 CHECK (controller_override_count >= 0),
            signal_transition_count INTEGER NOT NULL DEFAULT 0 CHECK (signal_transition_count >= 0),
            updated_at_utc TEXT NOT NULL
        );

        CREATE TABLE comparison_runs (
            comparison_id TEXT PRIMARY KEY,
            comparison_type TEXT NOT NULL,
            run_type TEXT NOT NULL CHECK (run_type IN ('single_intersection', 'multi_intersection')),
            scenario TEXT NOT NULL,
            seed INTEGER NOT NULL,
            duration_sec REAL NOT NULL CHECK (duration_sec > 0.0),
            phase_plan TEXT NOT NULL,
            arrival_trace_hash TEXT NOT NULL,
            config_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('CREATED', 'RUNNING', 'COMPLETED', 'FAILED', 'PARTIAL')),
            created_at_utc TEXT NOT NULL
        );

        CREATE TABLE comparison_members (
            comparison_id TEXT NOT NULL REFERENCES comparison_runs(comparison_id) ON DELETE CASCADE,
            run_id TEXT NOT NULL REFERENCES simulation_runs(run_id) ON DELETE CASCADE,
            label TEXT NOT NULL,
            member_order INTEGER NOT NULL CHECK (member_order >= 0),
            PRIMARY KEY (comparison_id, run_id),
            UNIQUE (comparison_id, label)
        );
        """
    )
    if with_data:
        conn.executescript(
            """
            INSERT INTO arrival_traces VALUES (
                'trace_v1', 'hash_v1', 'single_intersection', 'congested_north', 42, 60.0, 10, '[]', '2026-12-16T10:00:00Z'
            );
            INSERT INTO simulation_runs (
                run_id, run_type, status, algorithm, scenario, seed, duration_sec,
                tick_dt_sec, adaptive_decision_interval_sec, phase_plan,
                starvation_enabled, coordination_enabled, spillback_aware, green_wave_enabled,
                saturation_flow_pcu_per_sec, source_type, metric_precision,
                arrival_trace_id, arrival_trace_hash, app_version, schema_version,
                current_sim_time_sec, created_at_utc, started_at_utc, completed_at_utc, updated_at_utc
            ) VALUES (
                'run_v1_a', 'single_intersection', 'COMPLETED', 'hybrid', 'congested_north', 42, 60.0,
                0.5, 1.0, '4_approach', 1, 0, 0, 0, 0.6, 'simulation', 'measured',
                'trace_v1', 'hash_v1', '0.1.0', 1, 60.0,
                '2026-12-16T10:00:00Z', '2026-12-16T10:00:01Z', '2026-12-16T10:00:05Z', '2026-12-16T10:00:05Z'
            );
            INSERT INTO run_configurations VALUES (
                'run_v1_a', '{}', '{}', '{}', NULL, '{}', '{}', 'cfghash'
            );
            INSERT INTO lane_observations (
                run_id, timestamp_sec, intersection_id, lane_id, approach, lane_role,
                scheduling_eligible, observation_available, source_type, metric_precision,
                current_occupancy_count, queued_vehicle_count, overflow_vehicle_count,
                cumulative_arrivals, cumulative_departures, current_pcu, queued_pcu,
                density, congestion_level, oldest_queued_wait_sec, aging_score,
                starvation_triggered, downstream_occupancy, green_wave_bonus, signal_light
            ) VALUES (
                'run_v1_a', 5.0, 'I1', 'N', 'N', 'incoming', 1, 1, 'simulation', 'measured',
                3, 2, 0, 4, 1, 3.0, 2.0, 0.3, 'low', 4.0, 0.01, 0, NULL, 0.0, 'GREEN'
            );
            INSERT INTO signal_transitions (
                run_id, intersection_id, sequence_id, timestamp_sec,
                previous_state, next_state, previous_phase_id, next_phase_id, transition_reason
            ) VALUES (
                'run_v1_a', 'I1', 1, 2.0, 'ALL_RED', 'GREEN', NULL, 'PHASE_N', 'initial_green'
            );
            INSERT INTO run_metrics (
                run_id, summary_json, per_intersection_json, per_link_json, conservation_verified,
                total_arrivals, total_departures, total_internal_transfers, final_network_exits,
                completed_avg_wait_sec, observed_all_avg_wait_sec, throughput_vpm, peak_density,
                stop_bar_spillback_movement_seconds, green_wave_recommendation_count,
                realized_green_wave_admissions, starvation_event_count, controller_override_count,
                signal_transition_count, updated_at_utc
            ) VALUES (
                'run_v1_a', '{"total_departures": 9}', '{}', '{}', 1,
                10, 9, 0, 0, 8.5, 9.2, 9.0, 0.45, 0.0, 0, 0, 0, 0, 1, '2026-12-16T10:00:05Z'
            );
            INSERT INTO comparison_runs VALUES (
                'cmp_v1_done', 'benchmark', 'single_intersection', 'congested_north', 42, 60.0,
                '4_approach', 'hash_v1', '{}', 'COMPLETED', '2026-12-16T10:01:00Z'
            );
            INSERT INTO comparison_runs VALUES (
                'cmp_v1_partial', 'benchmark', 'single_intersection', 'congested_north', 42, 60.0,
                '4_approach', 'hash_v1', '{}', 'PARTIAL', '2026-12-16T10:02:00Z'
            );
            INSERT INTO comparison_members VALUES ('cmp_v1_done', 'run_v1_a', 'hybrid', 0);
            """
        )
    conn.commit()
    conn.close()


class TestDatabaseManager(unittest.TestCase):
    """Verify schema initialization, pragma enforcement, constraints, rollback, and migrations."""

    def test_init_health_foreign_keys_and_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "sub" / "test.db"
            db = DatabaseManager(db_path)
            health = db.health_check()
            self.assertTrue(health["connected"])
            self.assertTrue(health["foreign_keys_enabled"])
            self.assertEqual(health["journal_mode"].lower(), "wal")
            self.assertEqual(health["schema_version"], CURRENT_SCHEMA_VERSION)
            self.assertEqual(CURRENT_SCHEMA_VERSION, 2)

    def test_reject_memory_and_empty_paths(self) -> None:
        with self.assertRaises(DatabaseError):
            DatabaseManager(":memory:")
        with self.assertRaises(DatabaseError):
            DatabaseManager("   ")

    def test_foreign_key_and_check_constraints_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "constraints.db")
            with self.assertRaises(DatabaseError):
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO signal_transitions (
                            run_id, intersection_id, sequence_id, timestamp_sec,
                            previous_state, next_state, transition_reason,
                            controller_override, override_reason
                        ) VALUES ('missing_run', 'I1', 1, 2.0, 'ALL_RED', 'GREEN', 'test', 0, '')
                        """
                    )

            with self.assertRaises(DatabaseError):
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO simulation_runs (
                            run_id, run_type, status, algorithm, scenario, seed,
                            duration_sec, tick_dt_sec, adaptive_decision_interval_sec,
                            phase_plan, starvation_enabled, coordination_enabled,
                            spillback_aware, green_wave_enabled, saturation_flow_pcu_per_sec,
                            source_type, metric_precision, app_version, schema_version,
                            created_at_utc, updated_at_utc
                        ) VALUES (
                            'bad_run', 'single_intersection', 'CREATED', 'hybrid', 'congested_north', 42,
                            -5.0, 0.5, 1.0, '4_approach', 1, 0, 0, 0, 0.6,
                            'simulation', 'measured', '0.1.0', 2, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                        )
                        """
                    )

    def test_transaction_rollback_and_future_schema_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rollback.db"
            db = DatabaseManager(db_path)

            with self.assertRaises(DatabaseError):
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO arrival_traces (
                            trace_id, trace_hash, trace_type, scenario, seed,
                            duration_sec, vehicle_count, trace_json, created_at_utc
                        ) VALUES ('t1', 'h1', 'single_intersection', 'empty', 1, 10.0, 0, '{}', '2026-01-01T00:00:00Z')
                        """
                    )
                    raise RuntimeError("simulated mid-transaction failure")

            with db.transaction(write=False) as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM arrival_traces").fetchone()[0]
                self.assertEqual(cnt, 0)

            raw_conn = sqlite3.connect(str(db_path))
            raw_conn.execute(
                "INSERT INTO schema_version (version, applied_at_utc, description) VALUES (999, '2026-01-01T00:00:00Z', 'future')"
            )
            raw_conn.commit()
            raw_conn.close()

            with self.assertRaises(DatabaseError):
                DatabaseManager(db_path)
            self.assertTrue(db_path.exists())

    def test_migrate_original_v1_schema_preserves_data_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v1.db"
            _create_original_v1_schema_db(db_path, with_data=True)

            db = DatabaseManager(db_path)
            health = db.health_check()
            self.assertEqual(health["schema_version"], 2)
            self.assertTrue(health["foreign_keys_enabled"])

            # Repeated initialization must remain idempotent
            self.assertEqual(db.initialize(), 2)

            with db.transaction(write=False) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                run_row = conn.execute("SELECT * FROM simulation_runs WHERE run_id='run_v1_a'").fetchone()
                self.assertIsNotNone(run_row)
                self.assertEqual(run_row["cursor_gaps_detected"], 0)
                self.assertEqual(run_row["telemetry_complete"], 1)

                self.assertEqual(conn.execute("SELECT COUNT(*) FROM lane_observations WHERE run_id='run_v1_a'").fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM signal_transitions WHERE run_id='run_v1_a'").fetchone()[0], 1)

                metrics_row = conn.execute("SELECT * FROM run_metrics WHERE run_id='run_v1_a'").fetchone()
                self.assertIsNotNone(metrics_row)
                self.assertEqual(metrics_row["total_departures"], 9)
                self.assertEqual(metrics_row["ordinary_green_link_admissions"], 0)
                self.assertIsNone(metrics_row["last_snapshot_json"])

                cmp_done = conn.execute("SELECT * FROM comparison_runs WHERE comparison_id='cmp_v1_done'").fetchone()
                self.assertEqual(cmp_done["status"], "COMPLETED")
                self.assertEqual(cmp_done["total_members"], 1)
                self.assertEqual(cmp_done["completed_members"], 1)
                self.assertEqual(cmp_done["progress_pct"], 100.0)

                cmp_partial = conn.execute("SELECT * FROM comparison_runs WHERE comparison_id='cmp_v1_partial'").fetchone()
                self.assertEqual(cmp_partial["status"], "FAILED")

                mem_cnt = conn.execute("SELECT COUNT(*) FROM comparison_members WHERE comparison_id='cmp_v1_done'").fetchone()[0]
                self.assertEqual(mem_cnt, 1)

                # New 'STOPPED' status constraint must now be valid after v1->v2 migration
                conn.execute(
                    """
                    INSERT INTO comparison_runs (
                        comparison_id, comparison_type, run_type, scenario, seed, duration_sec,
                        phase_plan, arrival_trace_hash, config_json, status,
                        total_members, completed_members, failed_members, progress_pct,
                        created_at_utc, updated_at_utc
                    ) VALUES (
                        'cmp_stopped_ok', 'benchmark', 'single_intersection', 'congested_north', 42, 60.0,
                        '4_approach', 'hash_v1', '{}', 'STOPPED',
                        0, 0, 0, 0.0, '2026-12-16T12:00:00Z', '2026-12-16T12:00:00Z'
                    )
                    """
                )

    def test_migrate_intermediate_v1_with_corrected_columns_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "corrected_v1.db"
            # Create a full v2 schema first, then set schema_version back to 1 (simulating post-correction v1 DB)
            DatabaseManager(db_path)
            raw = sqlite3.connect(str(db_path))
            raw.execute("DELETE FROM schema_version;")
            raw.execute("INSERT INTO schema_version VALUES (1, '2026-12-16T11:30:00Z', 'Corrected columns while v1');")
            raw.execute(
                """
                INSERT INTO simulation_runs (
                    run_id, run_type, status, algorithm, scenario, seed, duration_sec,
                    tick_dt_sec, adaptive_decision_interval_sec, phase_plan,
                    starvation_enabled, coordination_enabled, spillback_aware, green_wave_enabled,
                    saturation_flow_pcu_per_sec, source_type, metric_precision,
                    app_version, schema_version, current_sim_time_sec, cursor_gaps_detected, telemetry_complete,
                    created_at_utc, updated_at_utc
                ) VALUES (
                    'run_corr_v1', 'single_intersection', 'COMPLETED', 'hybrid', 'empty', 1, 10.0,
                    0.5, 1.0, '4_approach', 1, 0, 0, 0, 0.6, 'simulation', 'measured',
                    '0.1.0', 1, 10.0, 0, 1, '2026-12-16T11:30:00Z', '2026-12-16T11:30:05Z'
                )
                """
            )
            raw.commit()
            raw.close()

            migrated = DatabaseManager(db_path)
            self.assertEqual(migrated.health_check()["schema_version"], 2)
            with migrated.transaction(write=False) as conn:
                row = conn.execute("SELECT run_id, status FROM simulation_runs WHERE run_id='run_corr_v1'").fetchone()
                self.assertEqual(row["status"], "COMPLETED")

    def test_migration_failure_rolls_back_cleanly_without_deleting_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rollback_mig.db"
            _create_original_v1_schema_db(db_path, with_data=True)

            orig_mig = DEFAULT_MIGRATIONS[2]

            def _failing_mig(conn: sqlite3.Connection) -> None:
                orig_mig(conn)
                raise sqlite3.OperationalError("simulated migration failure before commit")

            with mock.patch.dict(DEFAULT_MIGRATIONS, {2: _failing_mig}):
                with self.assertRaises(DatabaseError):
                    DatabaseManager(db_path)

            # Database file was NOT deleted and remains untouched at v1 with all original rows intact
            self.assertTrue(db_path.exists())
            check_conn = sqlite3.connect(str(db_path))
            ver = check_conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
            cmp_cols = {r[1] for r in check_conn.execute("PRAGMA table_info(comparison_runs)").fetchall()}
            runs_cnt = check_conn.execute("SELECT COUNT(*) FROM simulation_runs").fetchone()[0]
            check_conn.close()
            self.assertEqual(ver, 1)
            self.assertNotIn("progress_pct", cmp_cols)
            self.assertEqual(runs_cnt, 1)

            # Subsequent clean initialization recovers and migrates to v2 cleanly
            recovered = DatabaseManager(db_path)
            self.assertEqual(recovered.health_check()["schema_version"], 2)


if __name__ == "__main__":
    unittest.main()
