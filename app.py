"""Application entrypoint for Traffic Streamliner."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure `src/` is importable when running `python app.py` directly without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_streamliner.config import load_config


def main() -> None:
    """Bootstrap configuration and verify core package wiring (web server added in Phase 10)."""
    config = load_config()
    phases = config.signal_control.build_phases()
    print(
        f"{config.system.project_name} initialized | device={config.system.device} | "
        f"phase_plan={config.signal_control.phase_plan.value} ({len(phases)} phases) | "
        f"default_scheduler={config.scheduling.default_algorithm.value}"
    )


if __name__ == "__main__":
    main()
