import sys
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from rover import RoverEnv  # noqa: E402
from rover.contract import Detection  # noqa: E402


def test_gymnasium_api():
    check_env(RoverEnv(), skip_render_check=True)


def test_sim_emits_real_detection_type():
    env = RoverEnv(miss_prob=0.0, px_noise=0.0, width_noise=0.0)
    env.reset(seed=0)
    env.pos, env.heading, env.target = np.array([1.0, 1.0]), 0.0, np.array([3.0, 1.0])
    (d,) = env.detect()
    assert isinstance(d, Detection) and d.cls == "bottle"
    assert abs(d.bearing_rad) < 1e-6
    assert abs(d.distance_m - 2.0) < 1e-3


def test_bearing_sign_plus_is_right():
    env = RoverEnv(miss_prob=0.0, px_noise=0.0, width_noise=0.0)
    env.reset(seed=0)
    env.pos, env.heading = np.array([1.0, 3.0]), 0.0   # facing +x
    env.target = np.array([3.0, 2.0])                  # ahead and to the right (lower y)
    (d,) = env.detect()
    assert d.bearing_rad > 0


def test_behind_is_invisible():
    env = RoverEnv(miss_prob=0.0)
    env.reset(seed=0)
    env.pos, env.heading, env.target = np.array([3.0, 3.0]), 0.0, np.array([1.0, 3.0])
    assert env.detect() == []


def test_reaching_target_terminates_with_success():
    env = RoverEnv()
    env.reset(seed=0)
    env.pos, env.heading = env.target - np.array([0.28, 0.0]), 0.0
    env.prev_dist = 0.28
    _, r, term, _, info = env.step(np.array([1.0, 0.0]))
    assert term and info["is_success"] and r > 9
