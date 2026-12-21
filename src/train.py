"""Train PPO on the rover env.  Usage: python src/train.py --name baseline [--config configs/ppo.yaml] [--reward hackable] [--steps N]"""
import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).parent))
from rover import RoverEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="baseline")
ap.add_argument("--config", default="configs/ppo.yaml")
ap.add_argument("--reward", choices=["shaped", "hackable"], help="override env.reward")
ap.add_argument("--steps", type=int, help="override total_timesteps")
ap.add_argument("--seed", type=int, help="override seed")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
env_cfg = dict(cfg.get("env", {}))
if a.reward:
    env_cfg["reward"] = a.reward
steps = a.steps or cfg["total_timesteps"]
seed = cfg["seed"] if a.seed is None else a.seed
out = Path("runs") / a.name
(out / "monitor").mkdir(parents=True, exist_ok=True)
yaml.safe_dump({**cfg, "env": env_cfg, "total_timesteps": steps, "seed": seed}, open(out / "config.yaml", "w"))

# Small MLP: the CPU is faster than the GPU/MPS here (kernel-launch overhead > the math).
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

env = make_vec_env(
    lambda: RoverEnv(**env_cfg), n_envs=cfg["n_envs"], seed=seed,
    monitor_dir=str(out / "monitor"), monitor_kwargs={"info_keywords": ("is_success", "crashed")},
)
model = PPO(
    "MlpPolicy", env, device="cpu", seed=seed, verbose=1, tensorboard_log=str(out / "tb"),
    n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
    learning_rate=cfg["learning_rate"], gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
    clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"],
    policy_kwargs={"net_arch": cfg["net_arch"]},
)
t0 = time.time()
# Snapshot every ~16k steps so the viewer can replay how the policy changed while learning.
ckpt = CheckpointCallback(save_freq=max(1, 16384 // cfg["n_envs"]), save_path=str(out / "checkpoints"), name_prefix="ppo")
model.learn(total_timesteps=steps, tb_log_name="ppo", progress_bar=False, callback=ckpt)
model.save(out / "model")
print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {out / 'model.zip'}")
print(f"Next: python src/viewer.py   (watch it in the browser)   or   python src/evaluate.py runs/{a.name}")
