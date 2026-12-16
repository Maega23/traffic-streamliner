"""SQLite schema versioning and forward migration helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from typing import Callable, Dict, List, Optional

CURRENT_SCHEMA_VERSION = 1


class SchemaMigrationError(RuntimeError):
    """Raised when SQLite schema initialization or version verification fails."""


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


def apply_migrations(
    conn: sqlite3.Connection,
    *,
    migrations: Optional[Dict[int, Callable[[sqlite3.Connection], None]]] = None,
) -> int:
    """Verify or apply versioned schema migrations up to `CURRENT_SCHEMA_VERSION`."""
    current = get_schema_version(conn)
    if current is None:
        record_schema_version(conn, CURRENT_SCHEMA_VERSION, "Initial Phase 10 normalized relational schema")
        return CURRENT_SCHEMA_VERSION
    if current > CURRENT_SCHEMA_VERSION:
        raise SchemaMigrationError(
            f"Database schema version {current} is newer than supported version {CURRENT_SCHEMA_VERSION}"
        )
    if migrations:
        target_versions: List[int] = sorted(v for v in migrations if current < v <= CURRENT_SCHEMA_VERSION)
        for ver in target_versions:
            migrations[ver](conn)
            record_schema_version(conn, ver, f"Migration v{ver}")
    return get_schema_version(conn) or CURRENT_SCHEMA_VERSION
