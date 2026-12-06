"""What does an NCA do before training? Compare a fresh (zero) rule with a random rule.

Top row: a freshly created NCA (last layer = 0) -> nothing ever happens.
Bottom row: the same NCA with random weights in the last layer -> life spreads
from the seed, at most one cell per step, but without any plan.

Run from the repository root:
    uv run python experiments/show_random_rule.py
"""

from pathlib import Path

import torch

from nca.model import NCA, make_seed
from nca.viz import save_grid, to_rgb

SNAPSHOTS = [0, 5, 10, 20, 40, 60]

torch.manual_seed(0)
fresh = NCA()
random = NCA()
torch.nn.init.normal_(random.rule[-1].weight, std=0.1)

rows = []
for name, model in [("fresh", fresh), ("random", random)]:
    x = make_seed(1)
    print(f"{name} rule:")
    with torch.no_grad():  # we are only looking, not training: no gradients needed
        for t in range(SNAPSHOTS[-1] + 1):
            if t in SNAPSHOTS:
                rows.append(to_rgb(x[0]))
                alive = (x[0, 3] > 0.1).sum().item()
                print(f"  step {t:3d}: {alive:5d} mature cells (max possible {(2 * t + 1) ** 2})")
            x = model.step(x)

out = Path("figures/random_rule.png")
save_grid(torch.stack(rows), out, nrow=len(SNAPSHOTS), scale=3)
print(f"Saved {out}")
