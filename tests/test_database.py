"""Phase 10 unit tests for SQLite DatabaseManager, schema constraints, and transactions."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.storage.database import DatabaseError, DatabaseManager


class TestDatabaseManager(unittest.TestCase):
    """Verify schema initialization, pragma enforcement, constraints, and rollback safety."""

    def test_init_health_foreign_keys_and_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "sub" / "test.db"
            db = DatabaseManager(db_path)
            health = db.health_check()
            self.assertTrue(health["connected"])
            self.assertTrue(health["foreign_keys_enabled"])
            self.assertEqual(health["journal_mode"].lower(), "wal")
            self.assertEqual(health["schema_version"], 1)

    def test_reject_memory_and_empty_paths(self) -> None:
        with self.assertRaises(DatabaseError):
            DatabaseManager(":memory:")
        with self.assertRaises(DatabaseError):
            DatabaseManager("   ")

    def test_foreign_key_and_check_constraints_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "constraints.db")
            # FK failure: signal_transitions referencing non-existent run_id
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

            # CHECK constraint failure: negative duration_sec on simulation_runs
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
                            'simulation', 'measured', '0.1.0', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                        )
                        """
                    )

    def test_transaction_rollback_and_future_schema_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rollback.db"
            db = DatabaseManager(db_path)

            # Insert valid arrival trace, then fail mid-transaction -> entire trace insert rolls back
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

            # Simulate incompatible newer schema version
            raw_conn = sqlite3.connect(str(db_path))
            raw_conn.execute(
                "INSERT INTO schema_version (version, applied_at_utc, description) VALUES (999, '2026-01-01T00:00:00Z', 'future')"
            )
            raw_conn.commit()
            raw_conn.close()

            with self.assertRaises(DatabaseError):
                DatabaseManager(db_path)


if __name__ == "__main__":
    unittest.main()
