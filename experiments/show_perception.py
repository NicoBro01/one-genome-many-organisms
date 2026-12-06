"""Visualise what the cells perceive, using the lizard target as if it were a state.

Panels: the image, its alpha channel, the Sobel-x and Sobel-y gradients of
alpha, and the alive mask. Run from the repository root:
    uv run python experiments/show_perception.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from nca.data import load_target
from nca.model import CHANNELS, alive_mask, perceive
from nca.viz import to_rgb

target = load_target("lizard")                       # [4, 72, 72]
state = torch.zeros(1, CHANNELS, 72, 72)             # a full 16-channel state...
state[0, :4] = target                                # ...whose RGBA is the lizard

p = perceive(state)[0]                               # [48, 72, 72]
alpha = p[3]                                         # identity block, channel 3
grad_x = p[CHANNELS + 3]                             # Sobel-x block, channel 3
grad_y = p[2 * CHANNELS + 3]                         # Sobel-y block, channel 3
mask = alive_mask(state)[0, 0]

lim = max(grad_x.abs().max(), grad_y.abs().max()).item()
panels = [
    ("image", to_rgb(target).permute(1, 2, 0), {}),
    ("alpha (identity)", alpha, {"cmap": "gray_r", "vmin": 0, "vmax": 1}),
    ("Sobel-x of alpha", grad_x, {"cmap": "RdBu_r", "vmin": -lim, "vmax": lim}),
    ("Sobel-y of alpha", grad_y, {"cmap": "RdBu_r", "vmin": -lim, "vmax": lim}),
    ("alive mask", mask, {"cmap": "gray_r"}),
]

fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
for ax, (title, img, kw) in zip(axes, panels):
    ax.imshow(img.numpy(), interpolation="nearest", **kw)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()

out = Path("figures/perception.png")
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"Saved {out}")
print(f"alive mask covers {mask.float().mean():.1%} of the grid "
      f"(alpha > 0.1 alone: {(alpha > 0.1).float().mean():.1%})")
