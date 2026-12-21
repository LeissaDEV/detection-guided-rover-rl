"""The contract between the detector (phase 1) and the RL agent (phase 2).

Copied from litter-detector (src/gpd/detection.py) so this repo runs on its own.
If you change one copy, change the other, or the sim and the real detector drift apart.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Detection:
    cls: str
    conf: float
    # pixel box, xyxy
    x1: float
    y1: float
    x2: float
    y2: float
    bearing_rad: float          # angle from camera center, + = right
    distance_m: float | None    # None if piece width unknown

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CameraModel:
    hfov_deg: float
    image_width: int
    image_height: int

    @property
    def focal_px(self) -> float:
        return (self.image_width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    def bearing(self, cx: float) -> float:
        return math.atan((cx - self.image_width / 2) / self.focal_px)

    def distance(self, box_width_px: float, real_width_m: float) -> float | None:
        """Pinhole estimate. Rough (±20% is normal), good enough for an RL observation."""
        if box_width_px <= 0:
            return None
        return real_width_m * self.focal_px / box_width_px

    def make(self, cls: str, conf: float, xyxy, real_width_m: float | None) -> Detection:
        x1, y1, x2, y2 = map(float, xyxy)
        dist = self.distance(x2 - x1, real_width_m) if real_width_m else None
        return Detection(cls, float(conf), x1, y1, x2, y2,
                         self.bearing((x1 + x2) / 2), dist)
