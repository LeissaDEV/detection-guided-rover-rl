"""Plot learning curves from the Monitor CSVs.  Usage: python src/plot_curves.py runs/baseline [runs/other ...]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def load(run: Path) -> pd.DataFrame:
    dfs = [pd.read_csv(f, skiprows=1) for f in sorted((run / "monitor").glob("*.monitor.csv"))]
    df = pd.concat(dfs).sort_values("t").reset_index(drop=True)
    df["timesteps"] = df["l"].cumsum()
    return df


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", type=Path)
ap.add_argument("--window", type=int, default=200, help="moving-average window, in episodes")
ap.add_argument("--out", type=Path, help="default: <first run>/curves.png")
a = ap.parse_args()

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for run in a.runs:
    df = load(run)
    sm = lambda s: s.rolling(a.window, min_periods=1).mean()  # noqa: E731
    x = df["timesteps"]
    axes[0].plot(x, sm(df["r"]), label=run.name)
    axes[1].plot(x, sm(df["is_success"].astype(float)) * 100, label=run.name)
    axes[2].plot(x, sm(df["l"]), label=run.name)
    last = df.tail(a.window)
    print(f"{run.name}: last {len(last)} episodes -> reward {last['r'].mean():.2f}, "
          f"success {100 * last['is_success'].astype(float).mean():.0f}%, "
          f"crash {100 * last['crashed'].astype(float).mean():.0f}%, length {last['l'].mean():.0f} steps")
for ax, t in zip(axes, ["episode reward", "success rate (%)", "episode length (steps)"]):
    ax.set_title(t); ax.set_xlabel("environment steps"); ax.grid(alpha=.3); ax.legend()
fig.tight_layout()
out = a.out or a.runs[0] / "curves.png"
fig.savefig(out, dpi=110)
print(f"saved {out}")
