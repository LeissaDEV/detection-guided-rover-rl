"""The phase-1 contract (Detection, CameraModel) and the camera config.

This repo is standalone: detection.py is a copy of litter-detector's
src/gpd/detection.py, and configs/camera.yaml is a copy of its camera config.
Keep them in sync with the detector project, otherwise the sim and the real
detector silently drift apart.
"""
from pathlib import Path

from .detection import CameraModel, Detection

DETECTOR_CAMERA_YAML = Path(__file__).resolve().parents[2] / "configs" / "camera.yaml"
__all__ = ["CameraModel", "Detection", "DETECTOR_CAMERA_YAML"]
