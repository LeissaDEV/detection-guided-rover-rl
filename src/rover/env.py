"""A tiny 2D world: a differential-drive rover must drive up to one piece of litter.

The rover has no map and no GPS. Like the real robot, it only sees what the
camera detector reports: a list[Detection] (bearing + estimated distance).
The sim renders "fake YOLO boxes" in pixel space and runs them through the
same CameraModel.make() as the real detector, so the distance estimate has the
same pinhole errors the real one will have.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from .contract import DETECTOR_CAMERA_YAML, CameraModel, Detection
from .obs import OBS_DIM, DetectionTracker

DEFAULTS = dict(
    arena_m=6.0,          # square arena side
    dt=0.1,               # seconds per step (10 Hz control)
    max_steps=400,        # 40 s per episode, then truncated
    v_max=0.5,            # m/s
    w_max=1.5,            # rad/s
    reach_m=0.25,         # "picked up" if closer than this
    max_range_m=5.0,      # detector can't see further (box gets ~6 px wide)
    min_start_dist=1.5,
    # detector imperfections
    px_noise=4.0,         # std of box center noise, pixels
    width_noise=0.10,     # relative std of box width -> distance error
    miss_prob=0.10,       # chance the detector misses a visible target this frame
    target_cls="bottle",
    reward="shaped",      # "shaped" (good) or "hackable" (deliberately bad, for the lesson)
)


class RoverEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, **overrides):
        self.cfg = {**DEFAULTS, **overrides}
        cam = yaml.safe_load(open(DETECTOR_CAMERA_YAML))
        c = cam["camera"]
        self.camera = CameraModel(c["hfov_deg"], c["image_width"], c["image_height"])
        self.piece_widths = cam["pieces"]
        self.tracker = DetectionTracker(self.cfg["target_cls"], c["hfov_deg"], self.cfg["max_range_m"])
        self.render_mode = render_mode
        # action: [forward, turn], both in [-1, 1]. forward<0 is mapped to "stop" (no reversing).
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)

    # ---------- world ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        A, r = self.cfg["arena_m"], self.np_random
        m = 0.5
        self.pos = r.uniform(m, A - m, size=2)
        self.heading = r.uniform(-math.pi, math.pi)
        while True:
            self.target = r.uniform(m, A - m, size=2)
            if np.linalg.norm(self.target - self.pos) >= self.cfg["min_start_dist"]:
                break
        self.steps = 0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.prev_dist = self._true_dist()
        self.tracker.reset()
        self.trail = [self.pos.copy()]
        self.last_dets: list[Detection] = []
        return self._observe(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        v = max(float(a[0]), 0.0) * self.cfg["v_max"]
        w = float(a[1]) * self.cfg["w_max"]
        dt = self.cfg["dt"]
        self.heading = (self.heading + w * dt + math.pi) % (2 * math.pi) - math.pi
        self.pos = self.pos + v * dt * np.array([math.cos(self.heading), math.sin(self.heading)])
        self.prev_action = a
        self.steps += 1
        self.trail.append(self.pos.copy())

        A = self.cfg["arena_m"]
        crashed = bool(np.any(self.pos < 0) or np.any(self.pos > A))
        self.pos = np.clip(self.pos, 0, A)
        dist = self._true_dist()
        reached = dist < self.cfg["reach_m"]
        obs = self._observe()

        reward = self._reward(dist, reached, crashed, seen=obs[0] > 0.5, bearing=obs[1])
        self.prev_dist = dist
        terminated = reached or crashed
        truncated = self.steps >= self.cfg["max_steps"]
        info = {"is_success": reached, "crashed": crashed, "true_dist": dist}
        return obs, reward, terminated, truncated, info

    def _reward(self, dist, reached, crashed, seen, bearing):
        if self.cfg["reward"] == "hackable":
            # BAD on purpose: "keep the bottle in view" sounds reasonable...
            # but driving up to it ENDS the episode and the free points stop.
            return 0.1 * float(seen) + (1.0 if reached else 0.0)
        # GOOD: pay for progress (meters closed), big bonus for success,
        # small time cost so dawdling is not free, penalty for hitting the wall.
        r = 2.0 * (self.prev_dist - dist) - 0.005
        if reached:
            r += 10.0
        if crashed:
            r -= 5.0
        return r

    def _true_dist(self):
        return float(np.linalg.norm(self.target - self.pos))

    # ---------- the fake detector ----------
    def detect(self) -> list[Detection]:
        """What YOLO + CameraModel would report from the current pose."""
        cfg, cam, r = self.cfg, self.camera, self.np_random
        rel = self.target - self.pos
        dist = float(np.linalg.norm(rel))
        # bearing in camera frame, + = right (world heading is CCW, so negate)
        ang = math.atan2(rel[1], rel[0]) - self.heading
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        bearing = -ang
        if abs(bearing) > math.radians(cam.hfov_deg) / 2 or dist > cfg["max_range_m"] or dist < 0.05:
            return []
        if r.random() < cfg["miss_prob"]:
            return []
        W = self.piece_widths[cfg["target_cls"]]
        f = cam.focal_px
        cx = cam.image_width / 2 + f * math.tan(bearing) + r.normal(0, cfg["px_noise"])
        bw = max(W * f / dist * (1 + r.normal(0, cfg["width_noise"])), 1.0)
        bh = bw * 3.0
        cy = cam.image_height / 2
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        conf = float(r.uniform(0.5, 0.95))
        return [cam.make(cfg["target_cls"], conf, box, W)]

    def _observe(self):
        self.last_dets = self.detect()
        return self.tracker(self.last_dets, self.prev_action)

    # ---------- drawing ----------
    def render(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        A = self.cfg["arena_m"]
        fig, ax = plt.subplots(figsize=(4, 4), dpi=80)
        ax.set_xlim(0, A); ax.set_ylim(0, A); ax.set_aspect("equal")
        t = np.array(self.trail)
        ax.plot(t[:, 0], t[:, 1], "-", color="0.6", lw=1)
        hf = math.radians(self.camera.hfov_deg) / 2
        for s in (-1, 1):
            ax.plot([self.pos[0], self.pos[0] + 1.0 * math.cos(self.heading + s * hf)],
                    [self.pos[1], self.pos[1] + 1.0 * math.sin(self.heading + s * hf)], ":", color="tab:blue", lw=1)
        ax.plot(*self.pos, "o", color="tab:blue", ms=9)
        ax.plot(*self.target, "s", color="tab:green" if self.last_dets else "tab:red", ms=8)
        ax.set_title(f"step {self.steps}  dist {self._true_dist():.2f} m  seen={bool(self.last_dets)}", fontsize=9)
        fig.tight_layout()
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img
