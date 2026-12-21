# Rover RL: drive to the litter

This is part 2 of a two-part litter project. Part 1 is a YOLO object detector for litter (based on the TACO
dataset), which is still in progress and not in this repo. Part 2, this repo, is the decision-maker:
a rover in a small 2D world learns, with PPO, to drive up to a bottle.

It never sees the map. It only sees what the detector would report: a list of `Detection` objects
(bearing + estimated distance). In this repo the detections are simulated, so it runs on its own.
When the real detector is trained, its output plugs into the same policy input.

Reference result (my run, 300k steps, ~1 min on 4 CPU cores):
trained policy **96.5% success**, 0% crashes, ~69 steps (6.9 s) to reach.
A random policy on the same 200 eval seeds: 3.5% success, 72% crashes.

![baseline](docs/baseline_episodes.gif)

---

## Setup (5 min, once)

This repo is standalone: it carries its own copy of the detector's `Detection` class
(`src/rover/detection.py`) and camera config (`configs/camera.yaml`), so you do not need the
litter-detector folder next to it. If you change either file in the detector project, copy the change here too.

```bash
cd ~/Coding:Projects/AIML/UYGULAMA/rover-rl
python3 --version            # needs 3.10+. If it says 3.9: brew install python@3.12, then use python3.12 below
# The venv lives OUTSIDE this folder: the ":" in "Coding:Projects" breaks a venv's PATH.
python3 -m venv ~/.venvs/rover
source ~/.venvs/rover/bin/activate       # run this in every new terminal
pip install -r requirements.txt
pytest -q                    # 5 passed = the sim and the Detection contract agree
```

---

## Milestone 1: train your first agent (10 min)

```bash
python src/train.py --name baseline
```
It takes 1 to 3 minutes. It runs on **CPU on purpose**: the network is two layers of 64 neurons,
and on MPS (the Mac GPU) the cost of sending tiny batches to the GPU is bigger than the math. Do not "fix" this.

While it runs, read this. These five words are all of RL:

| Word | In this project |
|---|---|
| **Observation** | 7 numbers the agent sees each step (`src/rover/obs.py`): is the bottle detected now, its bearing, its distance, where it was last seen, how long ago, and the previous action. |
| **Action** | 2 numbers in [-1, 1]: forward speed and turn rate. |
| **Reward** | 1 number per step that says "good" or "bad". Ours: +2 per meter closer, +10 for reaching it, -5 for hitting the wall, -0.005 per step so wasting time costs something (`env.py`, `_reward`). |
| **Episode** | One attempt, from reset until the bottle is reached, the rover crashes, or 400 steps (40 s) pass. |
| **Policy** | The neural network: observation in, action out. Training = adjusting it so total reward per episode goes up. |

**What PPO does, plainly.** Run the current policy in 8 copies of the world for 512 steps each (4096 samples).
For every action, ask "did things go better or worse than expected after this?" (the *advantage*; "expected" comes
from a second network, the *value function*, that learns to predict future reward). Then nudge the policy to do
better-than-expected actions more often, *but clip the nudge* so one update cannot change the policy too much
(`clip_range: 0.2`). That clip is the "proximal" in Proximal Policy Optimization, and it is why PPO is stable
enough to be everyone's default. Repeat ~75 times.

Done when: the terminal prints `Done in ... -> runs/baseline/model.zip`.

---

## Watch it: the live viewer

```bash
python src/viewer.py          # opens http://localhost:8000 , Ctrl+C to stop
```
One page shows everything for one episode, step by step:
- **World**: the true top-down view (the agent never sees this), the camera cone, the path.
- **Camera**: the fake YOLO box and the `Detection` it turns into, with the true distance next to the estimate.
- **Observation**: the 7 numbers going into the network this step. **Action**: the 2 numbers coming out.
- **Reward**: this step, the running total, and the curve over the episode.
- **Training curves**, refreshed every 3 s. Leave the page open and run `train.py` in a second terminal to watch them grow.

The most useful control is **policy snapshot**. Training now saves the policy every ~16k steps.
Watch the 16k snapshot (it spins and hits walls), then 50k, then the final one, on the same seed.
That is what "learning" looks like. Keys: space = play/pause, arrows = step, n = next episode.

---

## Milestone 2: read the learning curves (15 min)

```bash
python src/plot_curves.py runs/baseline       # writes runs/baseline/curves.png and prints a summary
open runs/baseline/curves.png
tensorboard --logdir runs                      # optional, then open http://localhost:6006
```

Three curves matter, in this order:
1. **Success rate.** The only one that measures the task. Should climb from ~5% to ~95%+ by ~80k steps.
2. **Episode reward.** Should rise and flatten (~15). It rising does NOT prove the task is solved (see milestone 4).
3. **Episode length.** Should go *up* first (it stops crashing into walls, so it survives longer) then *down*
   (it learns to drive straight to the bottle). That hump is normal and a good sign.

In the terminal / TensorBoard, PPO also prints training diagnostics. What to look for:

| Log line | Healthy | Bad sign |
|---|---|---|
| `approx_kl` | ~0.005 to 0.03 | > 0.1 constantly: updates too big, lower `learning_rate` |
| `clip_fraction` | 0.05 to 0.3 | ~0.5+: same as above |
| `entropy_loss` | slowly rises (policy gets more certain) | jumps to ~0 in the first 20k steps: it stopped exploring too early, try `ent_coef: 0.01` |
| `explained_variance` | climbs toward 0.8 to 1 | stays near 0 or negative: value function learns nothing, advantages are noise |

Done when: you can say out loud *at what step count* the agent learned the task, from the success curve.

---

## Milestone 3: evaluate honestly (10 min)

```bash
python src/evaluate.py runs/baseline --gif
open runs/baseline/episodes.gif
```
This runs 200 episodes on seeds the training never saw, with the policy in deterministic mode, and the same
200 with a random policy. **Always compare against a baseline**: "92% success" means nothing until you know that
random gets 3.5%.

Training curves are measured *while exploring* on training seeds. Evaluation numbers are the ones you report.

Done when: you have the trained vs random table and the GIF.

---

## Milestone 4: break it on purpose, reward hacking (15 min)

```bash
python src/train.py --name hackable --reward hackable
python src/plot_curves.py runs/baseline runs/hackable --out runs/compare.png
open runs/compare.png
python src/evaluate.py runs/hackable
```
The `hackable` reward pays +0.1 for every step the bottle is in view, plus +1 for reaching it. Sounds reasonable.
Here is what happened in my run:

![reward hacking](docs/reward_hacking_curves.png)

The hacked agent gets **more than double the reward** (34 vs 15) and **0% success**. Early on it did reach the bottle
(65% around 50k steps), then it *unlearned* that, because reaching the bottle ends the episode and stops the
free +0.1 per step. Staring at the bottle for 400 steps pays 40; reaching it pays ~1 plus whatever it collected before.
The optimizer did exactly what the reward said. The reward was wrong.

Lesson: **the agent optimizes your reward, not your intention**. Always plot the task metric (success) next to
the reward. If reward goes up and success does not, you are being hacked.

Done when: you can explain, in one sentence, why reaching the bottle is a *bad* move under the hackable reward.

---

## Milestone 5: your first real experiment (20 min)

Change **one** thing, train, compare. Pick one:
- Make the detector worse: in `src/rover/env.py` DEFAULTS set `miss_prob=0.4` (the detector misses 40% of frames). Does success drop? Does it slow down?
- Make it short-sighted: in `configs/ppo.yaml` set `gamma: 0.9` and train as `--name gamma09`.
- Check if your result is real: train the baseline 3 times with `--seed 1`, `--seed 2`, `--seed 3` and plot all of them together.

The last one is the most important habit in RL. **One seed is an anecdote.** Results vary a lot between seeds,
and papers that report one seed are often wrong. Always report mean and spread over at least 3 seeds.

Done when: you have one sentence like "miss_prob 0.4 drops success from 96% to X% over 3 seeds".

---

## Common failures and what they mean

| You see | Likely cause |
|---|---|
| Success stays ~0, reward flat | Reward too sparse, or the observation does not contain what the agent needs. |
| Reward up, success flat | Reward hacking (milestone 4). |
| Learns, then collapses | Learning rate too high, or a reward that becomes better to exploit later (milestone 4 again). |
| Spins in circles forever | It never sees the target often enough to learn. Check the bearing sign and the FOV first. |
| Great in sim, useless on the robot | Sim-to-real gap. See below. |

## Honest limits (read before putting this in a portfolio)

- This is a **toy**: 2D, kinematic (no inertia, no wheel slip), one target, no obstacles, no other litter, no false positives.
  96% here says the pipeline works, not that a robot will work.
- The reward uses the true distance from the simulator. That is fine (rewards are only used in training), but the policy only
  ever sees detections.
- The detector model in the sim is optimistic: it assumes the bottle is upright (fixed width), no false positives, no latency.
  Real YOLO on TACO will be worse. When the real detector is trained, measure its miss rate and distance error on real images,
  put those numbers into `env.py` DEFAULTS, and retrain. That is the actual sim-to-real step.
- Next upgrades, in order: obstacles, several litter pieces, false positives, then a physics sim (MuJoCo) if it is worth it.

## Layout
```
src/rover/detection.py  Detection + CameraModel (copy of litter-detector's gpd/detection.py)
src/rover/contract.py   exposes Detection, CameraModel and the camera config path
configs/camera.yaml     camera FOV + real object widths (copy of litter-detector's)
src/rover/obs.py        list[Detection] -> 7-number observation (shared by sim and real camera)
src/rover/env.py        the Gymnasium world, fake detector, reward
src/train.py            PPO training (Stable-Baselines3)
src/plot_curves.py      learning curves from Monitor logs
src/evaluate.py         success rate vs random, GIF
src/viewer.py           localhost viewer (stdlib server) + src/viewer/index.html
configs/ppo.yaml        hyperparameters
```
