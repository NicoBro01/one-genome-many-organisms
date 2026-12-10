"""Turning NCA states into pictures."""

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Convert a (premultiplied) RGBA state into an RGB image on a white background.

    Works on a single state [C, H, W] or a batch [N, C, H, W]; only the first four
    channels (RGBA) are used, so it also accepts full 16-channel NCA states.

    Compositing over white with premultiplied colours is simply
        rgb_out = rgb + (1 - alpha) * white = rgb + 1 - alpha
    """
    rgb = x[..., :3, :, :]
    alpha = x[..., 3:4, :, :].clamp(0.0, 1.0)
    return (rgb + 1.0 - alpha).clamp(0.0, 1.0)


def save_grid(images: torch.Tensor, path: Path, nrow: int = 4, scale: int = 4) -> None:
    """Save a batch of RGB images [N, 3, H, W] (values in [0, 1]) as one PNG grid.

    Images are placed in rows of `nrow`, separated by a 2-pixel white gap, and
    enlarged `scale` times with nearest-neighbour upsampling so each cell of the
    automaton stays a crisp square.
    """
    images = images.detach().cpu().clamp(0.0, 1.0)
    n, _, h, w = images.shape
    ncol = min(nrow, n)
    nrows = (n + ncol - 1) // ncol  # ceiling division
    gap = 2

    # Start from a white canvas and paste each image into its slot.
    canvas = torch.ones(3, nrows * (h + gap) + gap, ncol * (w + gap) + gap)
    for i in range(n):
        r, c = divmod(i, ncol)
        top, left = gap + r * (h + gap), gap + c * (w + gap)
        canvas[:, top:top + h, left:left + w] = images[i]

    img = Image.fromarray(to_uint8(canvas))  # [3, H, W] floats -> [H, W, 3] bytes, the layout PIL expects
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


# ------------------------------------------------------------------ animations (Day 6)


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """An RGB image [3, H, W] with values in [0, 1] -> an array [H, W, 3] of bytes 0-255,
    the format used by image files."""
    return (image.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def rollout_frames(model, x: torch.Tensor, steps: int, every: int = 1, **kw) -> list[np.ndarray]:
    """Run the automaton from x [1, C, H, W] and return one picture every `every` steps."""
    from nca.model import rollout  # imported here: model.py does not need viz.py, and vice versa

    return [to_uint8(to_rgb(state[0])) for state in rollout(model, x, steps, every, **kw)]


def save_gif(frames: list[np.ndarray], path: Path, fps: int = 20, scale: int = 4) -> None:
    """Save a list of RGB frames [H, W, 3] (uint8) as an animated GIF that loops forever.

    Every frame is enlarged `scale` times with nearest-neighbour upsampling, so the
    cells stay crisp squares instead of being blurred.
    """
    big = [np.repeat(np.repeat(f, scale, axis=0), scale, axis=1) for f in frames]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # duration = how long each frame is shown, in milliseconds; loop=0 = repeat forever.
    iio.imwrite(path, np.stack(big), duration=1000 / fps, loop=0)


# ------------------------------------------------------------------ curves (Day 6)


def plot_curves(curves: dict[str, list[float]], path: Path, ylabel: str, log: bool = True,
                xlabel: str = "iteration", hlines: dict[str, float] | None = None) -> None:
    """Plot one or more curves (e.g. losses) and save as PNG.

    hlines: optional horizontal reference lines, {label: y value}, drawn dashed.

    With log=True the y axis is logarithmic: a loss going from 0.03 to 0.0001 spans
    more than two orders of magnitude, and on a linear axis everything after the first
    few hundred iterations would be squashed onto the x axis.
    """
    fig = Figure(figsize=(6, 3.5), dpi=150)  # a Figure object directly: no window is ever opened
    ax = fig.subplots()
    for name, values in curves.items():
        ax.plot(values, label=name, linewidth=1)
    for name, y in (hlines or {}).items():
        ax.axhline(y, color="gray", linestyle="--", linewidth=1, label=name)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", alpha=0.3)
    if len(curves) + len(hlines or {}) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
