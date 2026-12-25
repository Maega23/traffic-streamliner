"""Thread-safe SQLite connection & transaction lifecycle manager.

Design guarantees:
- Never shares a single mutable `sqlite3.Connection` across threads: each repository operation
  opens and closes a short-lived connection configured with `foreign_keys=ON`, `busy_timeout`,
  and WAL journal mode (for local disk files).
- Parameterized SQL only; automatic transaction `ROLLBACK` on errors and explicit `close()`.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, Union

from traffic_streamliner.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    SchemaMigrationError,
    apply_migrations,
    get_schema_version,
)

SCHEMA_SQL_PATH = Path(__file__).resolve().with_name("schema.sql")


class DatabaseError(RuntimeError):
    """Raised for SQLite connection, schema, or transactional persistence failures."""


def compute_content_hash(payload: Any) -> str:
    """Compute stable SHA-256 hex digest of a JSON-serializable dict/list payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DatabaseManager:
    """Thread-safe factory for isolated per-operation SQLite connections and transactions."""

    def __init__(
        self,
        db_path: Union[str, Path] = "data/traffic_streamliner.db",
        *,
        busy_timeout_ms: int = 5000,
        enable_wal: bool = True,
        auto_init: bool = True,
    ) -> None:
        raw_str = str(db_path).strip()
        if not raw_str:
            raise DatabaseError("Database path must be non-empty")
        if raw_str == ":memory:":
            raise DatabaseError(
                "Shared ':memory:' databases are unsupported across worker threads; use a temporary file path"
            )
        self._db_path = Path(raw_str)
        self._busy_timeout_ms = max(100, int(busy_timeout_ms))
        self._enable_wal = bool(enable_wal)
        self._init_lock = threading.Lock()
        self._initialized = False
        if auto_init:
            self.initialize()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def schema_version(self) -> int:
        return CURRENT_SCHEMA_VERSION

    def _open_connection(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=self._busy_timeout_ms / 1000.0,
                isolation_level=None,  # explicit BEGIN / COMMIT / ROLLBACK control
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
            if self._enable_wal:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to open SQLite database connection: {exc}") from exc

    def initialize(self) -> int:
        """Create schema tables/indexes idempotently and verify schema version."""
        with self._init_lock:
            if not SCHEMA_SQL_PATH.exists():
                raise DatabaseError(f"Schema SQL file not found: {SCHEMA_SQL_PATH.name}")
            schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
            conn = self._open_connection()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                existing_ver = get_schema_version(conn)
                if existing_ver is not None and (
                    existing_ver < 1 or existing_ver > CURRENT_SCHEMA_VERSION
                ):
                    raise SchemaMigrationError(
                        f"Database schema version {existing_ver} is unsupported (expected 1..{CURRENT_SCHEMA_VERSION})"
                    )
                for stmt in schema_sql.split(";"):
                    lines = [ln for ln in stmt.splitlines() if not ln.strip().startswith("--")]
                    clean = "\n".join(lines).strip()
                    if clean:
                        conn.execute(clean)
                ver = apply_migrations(conn)
                conn.execute("COMMIT;")
                self._initialized = True
                return ver
            except (sqlite3.Error, SchemaMigrationError) as exc:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise DatabaseError(f"SQLite schema initialization failed: {exc}") from exc
            finally:
                conn.close()

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        """Context manager providing a short-lived transactional connection with rollback safety."""
        if not self._initialized:
            self.initialize()
        conn = self._open_connection()
        try:
            conn.execute("BEGIN IMMEDIATE;" if write else "BEGIN;")
            yield conn
            conn.execute("COMMIT;")
        except DatabaseError:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        except Exception as exc:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise DatabaseError(f"Database transaction failed and rolled back: {exc}") from exc
        finally:
            conn.close()

    def health_check(self) -> Dict[str, Any]:
        """Verify database connectivity, foreign_keys=ON, journal_mode, and schema version."""
        with self.transaction(write=False) as conn:
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
            ver = get_schema_version(conn)
            return {
                "connected": True,
                "foreign_keys_enabled": bool(fk_row[0]) if fk_row else False,
                "journal_mode": str(jm_row[0]) if jm_row else "unknown",
                "schema_version": ver,
            }
