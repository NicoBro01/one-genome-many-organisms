"""Tests for the GIFs and curves of src/nca/viz.py (added on Day 6)."""

import numpy as np
from PIL import Image

from nca.viz import plot_curves, save_gif


def test_save_gif_creates_file(tmp_path):
    # Three random 8x8 RGB frames -> an animated GIF with 3 frames, enlarged 4 times.
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8) for _ in range(3)]
    path = tmp_path / "out" / "test.gif"
    save_gif(frames, path, fps=10, scale=4)

    assert path.exists()
    with Image.open(path) as gif:
        assert gif.n_frames == 3
        assert gif.size == (32, 32)


def test_plot_curves_creates_file(tmp_path):
    path = tmp_path / "curves.png"
    plot_curves({"a": [1.0, 0.5, 0.1], "b": [0.8, 0.4, 0.2]}, path, ylabel="loss")
    assert path.exists()
