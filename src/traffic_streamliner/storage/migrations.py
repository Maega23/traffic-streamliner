"""SQLite schema versioning and forward migration helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from typing import Callable, Dict, List, Optional, Set

CURRENT_SCHEMA_VERSION = 2


class SchemaMigrationError(RuntimeError):
    """Raised when SQLite schema initialization, migration, or integrity verification fails."""


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp cleanly separated from simulation clocks."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def get_schema_version(conn: sqlite3.Connection) -> Optional[int]:
    """Return current integer schema version from `schema_version`, or None if uninitialized."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
    ).fetchone()
    if row is None:
        return None
    ver_row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    if ver_row is None or ver_row[0] is None:
        return None
    return int(ver_row[0])


def record_schema_version(conn: sqlite3.Connection, version: int, description: str) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO schema_version (version, applied_at_utc, description)
        VALUES (?, ?, ?)
        """,
        (version, utc_now_iso(), description),
    )


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> Set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(r[1]) for r in rows}


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_ddl: str,
) -> None:
    if not _table_exists(conn, table_name):
        return
    cols = _table_columns(conn, table_name)
    if column_name not in cols:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_ddl};")


def _verify_foreign_keys(conn: sqlite3.Connection) -> None:
    violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
    if violations:
        raise SchemaMigrationError(
            f"SQLite foreign key integrity check failed after migration ({len(violations)} violation(s))"
        )


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Upgrade Phase 10 v1 databases (both original and intermediate-corrected) to v2 idempotently."""
    # 1. simulation_runs completeness columns
    _add_column_if_missing(
        conn,
        "simulation_runs",
        "cursor_gaps_detected",
        "cursor_gaps_detected INTEGER NOT NULL DEFAULT 0 CHECK (cursor_gaps_detected >= 0)",
    )
    _add_column_if_missing(
        conn,
        "simulation_runs",
        "telemetry_complete",
        "telemetry_complete INTEGER NOT NULL DEFAULT 1 CHECK (telemetry_complete IN (0, 1))",
    )

    # 2. run_metrics snapshot, completeness, and ordinary-green attribution columns
    _add_column_if_missing(
        conn,
        "run_metrics",
        "last_snapshot_json",
        "last_snapshot_json TEXT",
    )
    _add_column_if_missing(
        conn,
        "run_metrics",
        "cursor_gaps_detected",
        "cursor_gaps_detected INTEGER NOT NULL DEFAULT 0 CHECK (cursor_gaps_detected >= 0)",
    )
    _add_column_if_missing(
        conn,
        "run_metrics",
        "telemetry_complete",
        "telemetry_complete INTEGER NOT NULL DEFAULT 1 CHECK (telemetry_complete IN (0, 1))",
    )
    _add_column_if_missing(
        conn,
        "run_metrics",
        "ordinary_green_link_admissions",
        "ordinary_green_link_admissions INTEGER NOT NULL DEFAULT 0 CHECK (ordinary_green_link_admissions >= 0)",
    )

    # 3. comparison_runs async progress columns & updated CHECK constraint ('STOPPED' instead of 'PARTIAL')
    if _table_exists(conn, "comparison_runs"):
        comp_cols = _table_columns(conn, "comparison_runs")
        ddl_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='comparison_runs'"
        ).fetchone()
        ddl_sql = str(ddl_row[0]) if ddl_row and ddl_row[0] else ""
        required_comp_cols = {
            "total_members",
            "completed_members",
            "failed_members",
            "progress_pct",
            "started_at_utc",
            "completed_at_utc",
            "updated_at_utc",
            "error_message",
        }
        needs_rebuild = (not required_comp_cols.issubset(comp_cols)) or ("'STOPPED'" not in ddl_sql)
        if needs_rebuild:
            old_runs = [dict(r) for r in conn.execute("SELECT * FROM comparison_runs").fetchall()]
            old_members: List[Dict[str, object]] = []
            if _table_exists(conn, "comparison_members"):
                old_members = [dict(r) for r in conn.execute("SELECT * FROM comparison_members").fetchall()]
                conn.execute("DROP TABLE comparison_members;")
            conn.execute("DROP TABLE comparison_runs;")

            conn.execute(
                """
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
                    status TEXT NOT NULL CHECK (status IN ('CREATED', 'RUNNING', 'COMPLETED', 'STOPPED', 'FAILED')),
                    total_members INTEGER NOT NULL DEFAULT 0 CHECK (total_members >= 0),
                    completed_members INTEGER NOT NULL DEFAULT 0 CHECK (completed_members >= 0),
                    failed_members INTEGER NOT NULL DEFAULT 0 CHECK (failed_members >= 0),
                    progress_pct REAL NOT NULL DEFAULT 0.0 CHECK (progress_pct >= 0.0 AND progress_pct <= 100.0),
                    created_at_utc TEXT NOT NULL,
                    started_at_utc TEXT,
                    completed_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL,
                    error_message TEXT
                );
                """
            )
            conn.execute(
                """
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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_comp_members ON comparison_members(comparison_id, member_order);"
            )

            member_counts: Dict[str, int] = {}
            for m in old_members:
                cid = str(m["comparison_id"])
                member_counts[cid] = member_counts.get(cid, 0) + 1

            for r in old_runs:
                cid = str(r["comparison_id"])
                raw_status = str(r["status"])
                mapped_status = "FAILED" if raw_status == "PARTIAL" else raw_status
                total_m = int(r.get("total_members") if r.get("total_members") is not None else member_counts.get(cid, 0))
                if r.get("completed_members") is not None:
                    comp_m = int(r["completed_members"])
                else:
                    comp_m = total_m if mapped_status == "COMPLETED" else 0
                if r.get("failed_members") is not None:
                    fail_m = int(r["failed_members"])
                else:
                    fail_m = (1 if raw_status == "PARTIAL" and total_m > 0 else 0)
                if r.get("progress_pct") is not None:
                    prog = float(r["progress_pct"])
                else:
                    prog = 100.0 if (mapped_status == "COMPLETED" or (total_m > 0 and comp_m >= total_m)) else 0.0
                created_at = str(r["created_at_utc"])
                updated_at = str(r.get("updated_at_utc") or created_at)
                conn.execute(
                    """
                    INSERT INTO comparison_runs (
                        comparison_id, comparison_type, run_type, scenario, seed, duration_sec,
                        phase_plan, arrival_trace_hash, config_json, status,
                        total_members, completed_members, failed_members, progress_pct,
                        created_at_utc, started_at_utc, completed_at_utc, updated_at_utc, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        str(r["comparison_type"]),
                        str(r["run_type"]),
                        str(r["scenario"]),
                        int(r["seed"]),
                        float(r["duration_sec"]),
                        str(r["phase_plan"]),
                        str(r["arrival_trace_hash"]),
                        str(r["config_json"]),
                        mapped_status,
                        max(0, total_m),
                        max(0, comp_m),
                        max(0, fail_m),
                        min(100.0, max(0.0, prog)),
                        created_at,
                        r.get("started_at_utc"),
                        r.get("completed_at_utc"),
                        updated_at,
                        r.get("error_message"),
                    ),
                )

            for m in old_members:
                conn.execute(
                    """
                    INSERT INTO comparison_members (comparison_id, run_id, label, member_order)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        str(m["comparison_id"]),
                        str(m["run_id"]),
                        str(m["label"]),
                        int(m["member_order"]),
                    ),
                )

    _verify_foreign_keys(conn)


DEFAULT_MIGRATIONS: Dict[int, Callable[[sqlite3.Connection], None]] = {
    2: _migrate_v1_to_v2,
}


def apply_migrations(
    conn: sqlite3.Connection,
    *,
    migrations: Optional[Dict[int, Callable[[sqlite3.Connection], None]]] = None,
) -> int:
    """Verify or apply versioned schema migrations up to `CURRENT_SCHEMA_VERSION`."""
    current = get_schema_version(conn)
    if current is None:
        record_schema_version(
            conn,
            CURRENT_SCHEMA_VERSION,
            "Phase 10+ normalized relational schema (v2)",
        )
        _verify_foreign_keys(conn)
        return CURRENT_SCHEMA_VERSION
    if current < 1:
        raise SchemaMigrationError(f"Invalid existing database schema version: {current}")
    if current > CURRENT_SCHEMA_VERSION:
        raise SchemaMigrationError(
            f"Database schema version {current} is newer than supported version {CURRENT_SCHEMA_VERSION}"
        )

    active_migrations = DEFAULT_MIGRATIONS if migrations is None else migrations
    target_versions: List[int] = sorted(
        v for v in active_migrations if current < v <= CURRENT_SCHEMA_VERSION
    )
    for ver in target_versions:
        active_migrations[ver](conn)
        _verify_foreign_keys(conn)
        record_schema_version(conn, ver, f"Migrated schema cleanly to v{ver}")
    return get_schema_version(conn) or CURRENT_SCHEMA_VERSION
