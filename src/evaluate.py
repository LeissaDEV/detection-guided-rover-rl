"""Evaluate a trained policy on fresh seeds.  Usage: python src/evaluate.py runs/baseline [--episodes 200] [--gif]

Also runs a random policy on the same seeds, so you can see the policy beats chance.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent))
from rover import RoverEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--gif", action="store_true", help="save 3 episodes as runs/<name>/episodes.gif")
ap.add_argument("--seed0", type=int, default=10_000, help="eval seeds start here (training never used them)")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.run / "config.yaml"))
model = PPO.load(a.run / "model", device="cpu")


def run(policy, seed, frames=None):
    env = RoverEnv(render_mode="rgb_array", **cfg["env"])
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        if frames is not None:
            frames.append(env.render())
        obs, r, term, trunc, info = env.step(policy(obs, env))
        total += r
        done = term or trunc
    if frames is not None:
        frames.extend([env.render()] * 10)
    return total, info["is_success"], info["crashed"], env.steps


trained = lambda o, e: model.predict(o, deterministic=True)[0]  # noqa: E731
rand = lambda o, e: e.action_space.sample()  # noqa: E731
for name, pol in [("trained", trained), ("random", rand)]:
    res = np.array([run(pol, a.seed0 + i) for i in range(a.episodes)], dtype=float)
    succ = res[:, 1].astype(bool)
    steps_ok = res[succ, 3].mean() if succ.any() else float("nan")
    print(f"{name:8s} success {100 * succ.mean():5.1f}%  crash {100 * res[:, 2].mean():5.1f}%  "
          f"mean reward {res[:, 0].mean():7.2f}  steps-to-reach {steps_ok:5.0f}")

if a.gif:
    from matplotlib import animation
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = []
    for i in range(3):
        run(trained, a.seed0 + i, frames)
    fig = plt.figure(figsize=(4, 4), dpi=80)
    plt.axis("off")
    im = plt.imshow(frames[0])
    ani = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k]), frames=len(frames), interval=60)
    out = a.run / "episodes.gif"
    ani.save(out, writer=animation.PillowWriter(fps=15))
    print(f"saved {out}  (green square = detector sees it, red = not seen)")
