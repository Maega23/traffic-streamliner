"""Flask application factory and local CPU entrypoint for Traffic Streamliner."""

from __future__ import annotations

import argparse
import atexit
from pathlib import Path
import sys
from typing import Optional, Union

from flask import Flask

# Ensure `src/` is importable when running `python app.py` directly without editable install
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import AppConfig, load_config
from traffic_streamliner.storage.database import DatabaseManager
from traffic_streamliner.storage.repositories import TrafficRepository
from traffic_streamliner.web import routes as web_routes
from traffic_streamliner.web.routes import api_v1, register_error_handlers, ui_bp
from traffic_streamliner.web.session_manager import SimulationSessionManager
from traffic_streamliner.web.validation import BackendLimits


def create_app(
    *,
    config_path: Optional[Union[str, Path]] = None,
    db_path: Optional[Union[str, Path]] = None,
    testing: bool = False,
    dev_mode: bool = False,
    limits: Optional[BackendLimits] = None,
    step_sleep_sec: float = 0.0,
) -> Flask:
    """Create and configure the Traffic Streamliner Flask backend application.

    Note:
    - Does NOT load YOLO weights on startup, keeping the simulation & analytics REST API
      lightweight and independent of computer vision model downloads.
    - Intended for localhost research and simulation use; add authentication & TLS before
      exposing outside localhost.
    """
    cfg_path = Path(config_path) if config_path is not None else (PROJECT_ROOT / "configs" / "default_config.yaml")
    app_config: AppConfig = load_config(cfg_path)
    resolved_db = Path(db_path) if db_path is not None else (PROJECT_ROOT / app_config.storage.db_path)

    eff_limits = limits or BackendLimits()
    db_manager = DatabaseManager(resolved_db, auto_init=True)
    repository = TrafficRepository(db_manager)
    session_manager = SimulationSessionManager(
        app_config,
        repository,
        limits=eff_limits,
        step_sleep_sec=step_sleep_sec,
    )

    web_pkg_dir = Path(web_routes.__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(web_pkg_dir / "templates"),
        static_folder=str(web_pkg_dir / "static"),
        static_url_path="/static",
    )
    app.config["TESTING"] = bool(testing)
    app.config["DEBUG"] = bool(dev_mode)
    app.config["MAX_CONTENT_LENGTH"] = eff_limits.max_request_bytes
    app.config["JSON_SORT_KEYS"] = False

    app.extensions["project_root"] = PROJECT_ROOT
    app.extensions["app_config"] = app_config
    app.extensions["db_manager"] = db_manager
    app.extensions["repository"] = repository
    app.extensions["session_manager"] = session_manager

    app.register_blueprint(ui_bp)
    app.register_blueprint(api_v1)
    register_error_handlers(app)
    atexit.register(session_manager.shutdown)
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Traffic Streamliner Flask Backend")
    parser.add_argument("--serve", action="store_true", help="Start local Flask HTTP server")
    parser.add_argument("--host", default=None, help="Bind host (defaults to config web.host = 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (defaults to config web.port = 5000)")
    parser.add_argument("--db-path", type=Path, default=None, help="Override SQLite database path")
    parser.add_argument("--dev", action="store_true", help="Enable Flask development mode explicitly")
    return parser.parse_args()


def main() -> None:
    """Initialize config/SQLite/Flask wiring cleanly; optionally run local HTTP server with `--serve`."""
    args = parse_args()
    app = create_app(db_path=args.db_path, dev_mode=args.dev)
    cfg: AppConfig = app.extensions["app_config"]
    db: DatabaseManager = app.extensions["db_manager"]
    phases = cfg.signal_control.build_phases()
    print(
        f"{cfg.system.project_name} initialized | device={cfg.system.device} | "
        f"phase_plan={cfg.signal_control.phase_plan.value} ({len(phases)} phases) | "
        f"default_scheduler={cfg.scheduling.default_algorithm.value} | "
        f"sqlite_schema=v{db.schema_version}"
    )
    if args.serve:
        host = args.host or cfg.web.host
        port = args.port if args.port is not None else cfg.web.port
        app.run(host=host, port=port, debug=bool(args.dev), threaded=True)
    else:
        app.extensions["session_manager"].shutdown()


if __name__ == "__main__":
    main()
