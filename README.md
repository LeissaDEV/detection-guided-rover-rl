# Detection-guided rover: RL that drives to litter

I have been building robots for years in FRC and VEX (two trips to the USA, two awards at VEX Worlds), but there the
robot always did exactly what we programmed it to do. This rover is the first time I let a robot learn what to do by
itself. It came before my plane project, and it is where I first learned about reward hacking: an agent can find a way
to collect more reward without ever doing the task.

This is part 2 of a two-part litter project. Part 1 is a YOLO object detector for litter (based on the TACO
dataset), which is still in progress and not in this repo. Part 2, this repo, is the decision-maker:
a rover in a small 2D world learns, with PPO, to drive up to a bottle.

It never sees the map. It only sees what the detector would report: a list of `Detection` objects
(bearing + estimated distance). In this repo the detections are simulated, so it runs on its own.
When the real detector is trained, its output plugs into the same policy input.

![Three evaluation episodes of the trained rover](docs/baseline_episodes.gif)

## Result

| Policy | Success | Crash | Steps to reach |
|---|---|---|---|
| Trained PPO (`baseline`, 300k steps) | **96.5%** | 0% | ~69 (6.9 s) |
| Trained PPO, training seeds 1 / 2 / 3 | **96.5% / 96.5% / 96.0%** | 0% | ~68 |
| Random | 2 to 6% | 71 to 76% | - |

200 evaluation episodes on seeds that training never saw. The random policy's actions are not seeded, so its number
changes a little every time you run `evaluate.py` (I saw 3.0%, 4.5% and 5.5%). This is a **toy 2D simulator** with a simulated,
optimistic detector (see "Honest limits" below), so it shows the pipeline works, not that a real robot will.

> The terminal commands are at the bottom of this page.

---

## Runs

### 1. `baseline`: drive to the bottle
- **Settings:** `configs/ppo.yaml` (shaped reward), 300k steps, from scratch.
- **Reward:** +2 per metre closer, +10 for reaching the bottle, -5 for hitting the wall, -0.005 per step.
- **Result:** 96.5% success, 0% crashes, ~69 steps to reach. Random policy: 5.5% success, 73% crashes.
- **Curves:** Success passed 95% at about 50k steps and stayed flat after that, so 300k steps was more than needed.
  Episode length first went up (~220 steps: it stopped crashing into walls but could not find the bottle yet),
  then down (~80 steps: it learned to drive straight to it).
- **What we learned:** Evaluation on unseen seeds (96.5%) matched the training success (~97%), so the agent
  generalised instead of memorising maps.

### 2. `seed1`, `seed2`, `seed3`: is the result real?
- **Settings:** same as `baseline`, with `--seed 1`, `--seed 2`, `--seed 3`. Trained on a cloud CPU with the same code, not on my Mac.
- **Result:** 96.5%, 96.5% and 96.0% success, 0% crashes, ~68 steps to reach. All three pass 95% success at about 50k steps.
- **What we learned:** One seed is an anecdote. Three seeds agree within half a point, so 96% is the real number, not luck.

### 3. `hackable`: reward hacking on purpose
- **Settings:** `--reward hackable`: +0.1 for every step the bottle is in view, +1 for reaching it. 300k steps, 0.3 min.
- **Result:** Mean reward **33.99**, more than double the baseline's (~15), and **0% success**, 0% crashes:
  it never reaches the bottle. Random policy on the same seeds: 3.0% success, 71.5% crashes.
- **Curves** (from a re-run with the same code, next to the 3 seeds): around 50k steps it was reaching the bottle 65% of the time, then it unlearned it. Episode length goes to
  the 400-step limit: it just keeps the bottle in view until time runs out.

![Seeds 1-3 vs hackable: reward goes up, success goes to zero](docs/reward_hacking_curves.png)

- **What we learned:** Reaching the bottle ends the episode and stops the free +0.1 per step. Staring at the
  bottle for 400 steps pays 40; reaching it pays about 1. The agent optimizes the reward, not the intention.
  Always plot the task metric (success) next to the reward.

### Next experiments (not run yet)
- Worse detector: `miss_prob=0.4` in `src/rover/env.py` DEFAULTS. How much does success drop?
- Short-sighted agent: `gamma: 0.9` in `configs/ppo.yaml`.

---

## Honest limits

- A **toy**: 2D, kinematic (no inertia, no wheel slip), one target, no obstacles, no other litter, no false positives.
- The reward uses the true distance from the simulator (fine, rewards are only used in training); the policy only sees detections.
- The simulated detector is optimistic: upright bottle (fixed width), no false positives, no latency. Real YOLO on TACO
  will be worse. The real sim-to-real step: measure the trained detector's miss rate and distance error on real images,
  put them into `env.py` DEFAULTS, and retrain.

---

## Terminal commands

### One-time setup
```bash
git clone https://github.com/LeissaDEV/detection-guided-rover-rl.git
cd detection-guided-rover-rl
python3 --version            # needs 3.10+. If it says 3.9: brew install python@3.12, then use python3.12 below
python3 -m venv .venv        # create the Python environment
source .venv/bin/activate
pip install -r requirements.txt
pytest -q                    # 5 passed = the sim and the Detection contract agree
```

### First thing in every new terminal tab
```bash
cd detection-guided-rover-rl  # go to the project folder (wherever you cloned it)
source .venv/bin/activate     # you should see (.venv) at the start of the line
```
If you skip this you get "python not found".

### Rule: one tab = one program
Commands typed into the tab where the viewer is running do not run. Open a new tab with **Cmd+T**.

### Training (`train.py`)
```bash
python src/train.py --name baseline                      # 300k steps, 1 to 3 min on CPU
python src/train.py --name hackable --reward hackable     # the reward-hacking experiment
python src/train.py --name s1 --seed 1 --steps 100000     # --seed / --steps override configs/ppo.yaml
#   --name    run name, saved to runs/<name>/
#   --config  settings file, default configs/ppo.yaml
```
It runs on CPU on purpose: the network is tiny (64x64), and on the Mac GPU sending small batches costs more than the math.

### Viewer (live watching)
```bash
python src/viewer.py                # opens http://localhost:8000, Ctrl+C to stop
python src/viewer.py --port 8002    # another port if 8000 is taken
kill $(lsof -ti :8000)              # on "Address already in use": stops the old viewer
```
![The viewer](docs/viewer.png)

It shows the true world, the camera and the fake YOLO box, the 7 observation numbers, the 2 actions, the reward and the
training curves (refreshed live while `train.py` runs in another tab). Use **policy snapshot** to compare an early
snapshot with the final one on the same seed. Keys: space = play/pause, arrows = step, n = next episode.

### Learning curves
```bash
python src/plot_curves.py runs/baseline                                   # writes runs/baseline/curves.png
python src/plot_curves.py runs/baseline runs/hackable --out runs/compare.png
tensorboard --logdir runs                                                 # optional, http://localhost:6006
```
Read them in this order: **success** (the only one that measures the task), **episode reward**, **episode length**.

### Evaluation (`evaluate.py`)
```bash
python src/evaluate.py runs/baseline                  # 200 unseen seeds, trained vs random
python src/evaluate.py runs/baseline --gif            # also saves 3 episodes as runs/baseline/episodes.gif
python src/evaluate.py runs/baseline --episodes 500   # more episodes, less noise
```

## Layout
```
src/rover/detection.py  Detection + CameraModel (copy of the detector project's)
src/rover/contract.py   exposes Detection, CameraModel and the camera config path
configs/camera.yaml     camera FOV + real object widths
src/rover/obs.py        list[Detection] -> 7-number observation (shared by sim and real camera)
src/rover/env.py        the Gymnasium world, fake detector, reward
src/train.py            PPO training (Stable-Baselines3)
src/plot_curves.py      learning curves from Monitor logs
src/evaluate.py         success rate vs random, GIF
src/viewer.py           localhost viewer + src/viewer/index.html
configs/ppo.yaml        hyperparameters
```
