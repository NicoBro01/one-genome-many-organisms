"""The control experiment (G0): one rule, four targets, no genome.

Every seed is identical, so the rule has no way to know which organism a seed
should become. Under the MSE loss, the best it can do is to grow the same thing
from every seed: something close to the *pixel-wise average* of the targets.

Outputs figures/control_outcomes.png:
    first row:  the 4 targets and their pixel-wise average
    other rows: 4 seeds (different random coin flips), one row per value of --steps
and prints the error of each outcome against every target and against the average.

The default steps are 96 (the longest rollout in training) and 300 (well beyond it):
the first shows what the loss asked for, the second what the rule does on its own.

Run from the repository root:
    uv run python experiments/show_control.py --run runs/multi_nogenome
"""

import argparse
from pathlib import Path

import torch

from nca.data import load_targets
from nca.metrics import nearest_target, rgba_mse
from nca.model import make_seed, rollout
from nca.train import load_run
from nca.viz import save_grid, to_rgb

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="runs/multi_nogenome")
parser.add_argument("--steps", type=int, nargs="+", default=[96, 300])
parser.add_argument("--n", type=int, default=4)
args = parser.parse_args()

model, cfg = load_run(args.run)
names = list(cfg.targets)
targets = load_targets(names)        # [K, 4, H, W]
average = targets.mean(dim=0)        # [4, H, W]: what MSE pushes a "blind" rule towards

torch.manual_seed(0)
states = rollout(model, make_seed(args.n), max(args.steps))  # states[t]: [n, C, H, W] after t steps

blind_best = rgba_mse(average[None].expand_as(targets), targets).mean().item()
print(f"Average image: mean error over the targets {blind_best:.5f} (best possible for one single image)")
print(f"{'step':>5} {'seed':>5}  " + "  ".join(f"{n:>9}" for n in names) + "       mean    average   nearest")

ncol = max(len(names) + 1, args.n)


def row(images: torch.Tensor) -> torch.Tensor:
    """Pad a row of RGB images with white ones up to ncol."""
    return torch.cat([images, torch.ones(ncol - images.shape[0], *images.shape[1:])])


rows = [row(torch.cat([to_rgb(targets), to_rgb(average[None])]))]
for step in args.steps:
    grown = states[step]
    for i in range(args.n):
        x = grown[i:i + 1]
        errs = [rgba_mse(x, t).item() for t in targets]
        print(f"{step:>5} {i:>5}  " + "  ".join(f"{e:9.5f}" for e in errs)
              + f"  {sum(errs) / len(errs):9.5f}  {rgba_mse(x, average).item():9.5f}"
              + f"   {names[nearest_target(x, targets).item()]}")
    rows.append(row(to_rgb(grown)))

out = Path("figures/control_outcomes.png")
save_grid(torch.cat(rows), out, nrow=ncol, scale=3)
print(f"Saved {out}")
