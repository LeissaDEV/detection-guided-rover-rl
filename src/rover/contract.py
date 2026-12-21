"""Import the phase-1 contract (Detection, CameraModel) from the litter-detector repo.

We do NOT copy detection.py. The sim must use the exact same class the real
detector uses, otherwise the two silently drift apart.
Expected layout:  <parent>/litter-detector/  and  <parent>/rover-rl/
"""
import sys
from pathlib import Path

_DETECTOR_SRC = Path(__file__).resolve().parents[3] / "litter-detector" / "src"
if str(_DETECTOR_SRC) not in sys.path:
    sys.path.insert(0, str(_DETECTOR_SRC))

try:
    from gpd.detection import CameraModel, Detection  # noqa: E402
except ImportError as e:  # pragma: no cover
    raise ImportError(
        f"Could not import gpd.detection from {_DETECTOR_SRC}. "
        "Put litter-detector/ and rover-rl/ in the same parent folder."
    ) from e

DETECTOR_CAMERA_YAML = _DETECTOR_SRC.parent / "configs" / "camera.yaml"
__all__ = ["CameraModel", "Detection", "DETECTOR_CAMERA_YAML"]
