"""list[Detection] -> fixed-size observation vector.

This is the ONE place where detections become the policy's input. The sim and
the real camera both go through it, so a trained policy runs on either.
"""
from __future__ import annotations

import math

import numpy as np

from .contract import Detection

OBS_DIM = 7
# index: meaning (all roughly in [-1, 1])
# 0 seen_now           1 if the target is detected this frame, else 0
# 1 bearing            bearing / half-FOV (0 if not seen)   + = target is to the right
# 2 distance           distance / max_range (1 if not seen or unknown)
# 3 last_bearing       bearing when last seen (memory, so it knows which way to turn back)
# 4 time_since_seen    frames since last seen / 50, capped at 1
# 5 prev_v             previous forward command
# 6 prev_w             previous turn command


class DetectionTracker:
    def __init__(self, target_cls: str, hfov_deg: float, max_range_m: float, min_conf: float = 0.4):
        self.target_cls = target_cls
        self.half_fov = math.radians(hfov_deg) / 2
        self.max_range = max_range_m
        self.min_conf = min_conf
        self.reset()

    def reset(self):
        self.last_bearing = 0.0
        self.since_seen = 50

    def __call__(self, dets: list[Detection], prev_action) -> np.ndarray:
        cands = [d for d in dets if d.cls == self.target_cls and d.conf >= self.min_conf]
        # Closest first; unknown distance counts as far.
        cands.sort(key=lambda d: d.distance_m if d.distance_m is not None else 1e9)
        if cands:
            d = cands[0]
            b = float(np.clip(d.bearing_rad / self.half_fov, -1, 1))
            dist = 1.0 if d.distance_m is None else min(d.distance_m / self.max_range, 1.0)
            self.last_bearing, self.since_seen = b, 0
            seen = 1.0
        else:
            b, dist, seen = 0.0, 1.0, 0.0
            self.since_seen = min(self.since_seen + 1, 50)
        return np.array([seen, b, dist, self.last_bearing, self.since_seen / 50,
                         float(prev_action[0]), float(prev_action[1])], dtype=np.float32)
