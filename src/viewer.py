"""Watch the rover in your browser.  Usage: python src/viewer.py [--port 8000] [--no-open]

Open http://localhost:8000 . Pick a run and a checkpoint, press play.
Leave it open while `python src/train.py ...` runs in another terminal: the curves update live
and new checkpoints appear in the list.
No extra dependencies: Python's built-in http.server + one HTML file.
"""
import argparse
import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from rover import RoverEnv  # noqa: E402
from rover.obs import OBS_DIM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAGE = Path(__file__).parent / "viewer" / "index.html"
_models = {}


def list_runs():
    out = []
    for run in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        ckpts = []
        for f in (run / "checkpoints").glob("ppo_*_steps.zip"):
            m = re.match(r"ppo_(\d+)_steps", f.stem)
            if m:
                ckpts.append({"id": f"checkpoints/{f.stem}", "steps": int(m.group(1))})
        ckpts.sort(key=lambda c: c["steps"])
        if (run / "model.zip").exists():
            ckpts.append({"id": "model", "steps": None})
        cfg = yaml.safe_load(open(run / "config.yaml")) if (run / "config.yaml").exists() else {}
        out.append({"name": run.name, "checkpoints": ckpts, "reward": cfg.get("env", {}).get("reward", "?")})
    return out


def load_model(run, ckpt):
    from stable_baselines3 import PPO
    path = (RUNS / run / ckpt).resolve()
    if RUNS.resolve() not in path.parents:
        raise ValueError("bad path")
    key = (str(path), path.with_suffix(".zip").stat().st_mtime)
    if key not in _models:
        _models[key] = PPO.load(path, device="cpu")
    return _models[key]


def safe_run(run):
    if not re.fullmatch(r"[\w.-]+", run) or run.startswith("."):
        raise ValueError(f"bad run name {run!r}")
    return run


def episode(run, ckpt, policy, seed):
    run = safe_run(run)
    cfg = yaml.safe_load(open(RUNS / run / "config.yaml"))
    env = RoverEnv(**cfg["env"])
    model = load_model(run, ckpt) if policy == "trained" else None
    obs, _ = env.reset(seed=seed)
    cam = env.camera
    frames, total, done, info = [], 0.0, False, {}

    def snap(action, reward):
        frames.append({
            "pos": env.pos.round(3).tolist(), "heading": round(env.heading, 3),
            "obs": [round(float(x), 3) for x in obs], "action": [round(float(x), 3) for x in action],
            "reward": round(reward, 4), "total": round(total, 3), "dist": round(env._true_dist(), 3),
            "dets": [{"box": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)], "conf": round(d.conf, 2),
                      "bearing_deg": round(np.degrees(d.bearing_rad), 1),
                      "dist_m": None if d.distance_m is None else round(d.distance_m, 2)} for d in env.last_dets],
        })

    snap([0.0, 0.0], 0.0)
    while not done:
        a = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        snap(a, float(r))
    outcome = "reached" if info["is_success"] else "crashed" if info["crashed"] else "timeout"
    return {"arena": env.cfg["arena_m"], "target": env.target.round(3).tolist(), "reach": env.cfg["reach_m"],
            "hfov_deg": cam.hfov_deg, "img": [cam.image_width, cam.image_height], "max_range": env.cfg["max_range_m"],
            "reward_kind": cfg["env"].get("reward", "shaped"), "outcome": outcome, "frames": frames, "obs_dim": OBS_DIM}


def curves(run, window=100):
    import pandas as pd
    run = safe_run(run)
    files = sorted((RUNS / run / "monitor").glob("*.monitor.csv"))
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_csv(f, skiprows=1))
        except Exception:  # file still being written
            pass
    if not dfs or not sum(len(d) for d in dfs):
        return {"steps": [], "reward": [], "success": [], "length": []}
    df = pd.concat(dfs).sort_values("t").reset_index(drop=True)
    steps = df["l"].cumsum()
    sm = lambda s: s.rolling(window, min_periods=1).mean()  # noqa: E731
    idx = np.unique(np.linspace(0, len(df) - 1, min(len(df), 400)).astype(int))
    return {"steps": steps.iloc[idx].tolist(), "reward": sm(df["r"]).iloc[idx].round(3).tolist(),
            "success": (sm(df["is_success"].astype(float)) * 100).iloc[idx].round(2).tolist(),
            "length": sm(df["l"]).iloc[idx].round(1).tolist(), "episodes": len(df)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                return self.send(200, list_runs())
            if u.path == "/api/episode":
                return self.send(200, episode(q["run"], q.get("ckpt", "model"), q.get("policy", "trained"),
                                              int(q.get("seed", 0))))
            if u.path == "/api/curves":
                return self.send(200, curves(q["run"]))
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"Rover viewer on {url}  (Ctrl+C to stop)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
