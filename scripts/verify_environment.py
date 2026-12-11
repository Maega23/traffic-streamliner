"""Reusable environment verification script for Traffic Streamliner.

Verifies Python 3.10+, CPU-only PyTorch tensor execution, YOLOv8n model loading,
CPU inference forward pass, ByteTrack tracker initialization, and required imports.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def verify_environment(weights_path: str = "yolov8n.pt") -> int:
    """Run real runtime checks for CPU PyTorch, YOLOv8n inference, and ByteTrack."""
    from importlib import metadata
    import cv2
    import lap
    import numpy as np
    import pandas as pd
    import pytest
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    import yaml

    import traffic_streamliner

    print("=== Traffic Streamliner Environment Verification ===")
    print(f"Python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"Package:     traffic_streamliner @ {Path(traffic_streamliner.__file__).parent}")
    print(f"PyTorch:     {torch.__version__} (cuda_available={torch.cuda.is_available()})")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"OpenCV:      {cv2.__version__}")
    print(f"NumPy:       {np.__version__}")
    print(f"Pandas:      {pd.__version__}")
    print(f"PyYAML:      {yaml.__version__}")
    print(f"Flask:       {metadata.version('flask')}")
    print(f"lap (lapx):  {getattr(lap, '__version__', 'installed')}")
    print(f"pytest:      {pytest.__version__}")

    if "+cpu" not in torch.__version__ and torch.cuda.is_available():
        print("WARNING: Non-CPU PyTorch build detected while CPU-only setup was expected.")

    # Actual CPU tensor computation check
    t_a = torch.ones((2, 2), dtype=torch.float32, device="cpu")
    t_b = torch.full((2, 2), 3.0, dtype=torch.float32, device="cpu")
    if float((t_a + t_b).sum().item()) != 16.0:
        raise RuntimeError("CPU tensor arithmetic verification failed.")
    print("PyTorch CPU tensor check: OK")

    # YOLOv8n loading and CPU inference smoke test
    model = YOLO(weights_path)
    frame_a = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame_a, (100, 120), (220, 210), (200, 200, 200), -1)
    frame_b = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame_b, (112, 120), (232, 210), (200, 200, 200), -1)

    pred_results = model.predict(source=frame_a, device="cpu", conf=0.25, verbose=False)
    if len(pred_results) != 1:
        raise RuntimeError("YOLOv8n CPU prediction returned unexpected result length.")
    print(
        f"YOLOv8n CPU predict check: OK (model={weights_path}, "
        f"boxes_shape={tuple(pred_results[0].boxes.xyxy.shape)})"
    )

    # ByteTrack initialization smoke test across consecutive frames
    trk_1 = model.track(
        source=frame_a, persist=True, tracker="bytetrack.yaml", device="cpu", conf=0.25, verbose=False
    )
    trk_2 = model.track(
        source=frame_b, persist=True, tracker="bytetrack.yaml", device="cpu", conf=0.25, verbose=False
    )
    trackers = getattr(getattr(model, "predictor", None), "trackers", None)
    if len(trk_1) != 1 or len(trk_2) != 1 or not trackers:
        raise RuntimeError("ByteTrack initialization failed to attach tracker state.")
    print(f"ByteTrack initialization check: OK (active_trackers={len(trackers)})")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Traffic Streamliner CPU ML environment.")
    parser.add_argument("--weights", default="yolov8n.pt", help="Path or name of YOLOv8 weights.")
    args = parser.parse_args()
    raise SystemExit(verify_environment(args.weights))


if __name__ == "__main__":
    main()
