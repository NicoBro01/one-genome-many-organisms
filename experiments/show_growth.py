"""Watch a trained NCA grow, and keep watching after the training horizon.

Training only ever ran the automaton for 64-96 steps. Here we run it for much
longer (400 steps by default) to see what happens once it is past that horizon.

Outputs:
    figures/<run name>_<steps>.gif  the growth, one frame every 2 steps
    figures/<run name>_loss.png     the training loss curve (log scale)
and a table of the error against the target at a few steps.

Run from the repository root:
    uv run python experiments/show_growth.py --run runs/growing --steps 400
"""

import argparse
from pathlib import Path

import torch

from nca.data import load_target
from nca.model import make_seed, rollout
from nca.train import load_losses, load_run
from nca.viz import plot_curves, rollout_frames, save_gif


def moving_average(values: list[float], window: int) -> list[float]:
    """Average of the last `window` values at each point: smooths out the noise."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


parser = argparse.ArgumentParser()
parser.add_argument("--run", default="runs/growing")
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

name = Path(args.run).name
model, cfg = load_run(args.run)
target = load_target(cfg.targets[0])
torch.manual_seed(args.seed)  # the fire-rate coins are random: fix them for a repeatable GIF

# 1. The GIF: one frame every 2 steps (half the file size, and still smooth).
frames = rollout_frames(model, make_seed(1), args.steps, every=2)
gif_path = Path(f"figures/{name}_{args.steps}.gif")
save_gif(frames, gif_path, fps=20, scale=4)
print(f"Saved {gif_path} ({len(frames)} frames)")

# 2. How far from the target is the pattern at different times?
torch.manual_seed(args.seed)
states = rollout(model, make_seed(1), args.steps, every=1)
print("\n step   error (MSE on RGBA)")
for t in [0, 32, 64, 96, 150, 200, 300, args.steps]:
    if t <= args.steps:
        mse = ((states[t][0, :4] - target) ** 2).mean().item()
        marker = "  <- inside the training horizon (64-96)" if cfg.rollout[0] <= t <= cfg.rollout[1] else ""
        print(f"{t:5d}   {mse:.5f}{marker}")

# 3. The training loss: the raw values are noisy (rollout length and coin flips
#    change every iteration), so we also draw their moving average.
losses = load_losses(args.run)
loss_path = Path(f"figures/{name}_loss.png")
plot_curves({"loss": losses, "moving average (100)": moving_average(losses, 100)},
            loss_path, ylabel="MSE loss")
print(f"\nSaved {loss_path}")
