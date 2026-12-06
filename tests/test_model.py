"""Tests for the building blocks of the NCA model (src/nca/model.py)."""

import torch

from nca.model import ALIVE_THRESHOLD, CHANNELS, alive_mask, make_seed, perceive


# ---------------------------------------------------------------- seed

def test_seed_shape():
    seed = make_seed(3)
    assert seed.shape == (3, CHANNELS, 72, 72)


def test_seed_single_alive_cell():
    # Exactly one cell has alpha = 1, and it is the centre one (72 // 2 = 36).
    seed = make_seed(1)
    alpha = seed[0, 3]
    assert (alpha == 1).sum() == 1
    assert alpha[36, 36] == 1


def test_seed_centre_cell_values():
    # The centre cell has no colour (RGB = 0) and alpha + hidden channels = 1.
    seed = make_seed(1)
    centre = seed[0, :, 36, 36]
    assert torch.all(centre[:3] == 0)
    assert torch.all(centre[3:] == 1)
    # Everything else is empty.
    assert seed.abs().sum() == CHANNELS - 3


# ---------------------------------------------------------------- perception

def test_perceive_shape():
    # 16 channels x 3 filters (identity, Sobel-x, Sobel-y) = 48 numbers per cell.
    x = torch.rand(2, CHANNELS, 72, 72)
    assert perceive(x).shape == (2, 3 * CHANNELS, 72, 72)


def test_perceive_identity_block_is_the_state():
    # Layout: [identity (C), Sobel-x (C), Sobel-y (C)]. The first block is the state itself.
    x = torch.rand(2, CHANNELS, 10, 10)
    p = perceive(x)
    # Tolerance 1e-6: the convolution sums 9 products in 32-bit floats, which
    # can introduce rounding errors of ~1e-8 even when the weights are 0 and 1.
    assert torch.allclose(p[:, :CHANNELS], x, atol=1e-6)


def test_perceive_constant_field_has_zero_gradient():
    # If every cell has the same value, nothing changes in any direction:
    # both gradients must be zero (away from the border, where zero padding
    # makes the field look like it drops to 0).
    x = torch.full((1, CHANNELS, 10, 10), 0.7)
    p = perceive(x)
    interior = p[:, CHANNELS:, 1:-1, 1:-1]
    assert torch.allclose(interior, torch.zeros_like(interior), atol=1e-6)


def test_perceive_ramp():
    # A horizontal ramp: value = 0.1 * column index. Going right the value grows
    # by 0.1 per cell, so Sobel-x (divided by 8) must be exactly 0.1 in the
    # interior, and Sobel-y must be 0 (nothing changes going down).
    cols = torch.arange(10, dtype=torch.float32) * 0.1
    x = cols.expand(1, CHANNELS, 10, 10).clone()
    p = perceive(x)
    sobel_x = p[:, CHANNELS:2 * CHANNELS, 1:-1, 1:-1]
    sobel_y = p[:, 2 * CHANNELS:, 1:-1, 1:-1]
    assert torch.allclose(sobel_x, torch.full_like(sobel_x, 0.1), atol=1e-6)
    assert torch.allclose(sobel_y, torch.zeros_like(sobel_y), atol=1e-6)


def test_perceive_channels_are_independent():
    # Depthwise: the gradients of channel 0 depend only on channel 0.
    x = torch.zeros(1, CHANNELS, 10, 10)
    x[0, 5, 4, 4] = 1.0  # a single bright spot in channel 5 only
    p = perceive(x)
    sobel_x = p[0, CHANNELS:2 * CHANNELS]
    assert sobel_x[5].abs().sum() > 0               # channel 5 sees the spot
    assert sobel_x[torch.arange(CHANNELS) != 5].abs().sum() == 0  # the others do not


# ---------------------------------------------------------------- alive mask

def test_alive_mask_seed():
    # The seed's only living cell makes its 3x3 neighbourhood "alive".
    mask = alive_mask(make_seed(1))
    assert mask.shape == (1, 1, 72, 72)
    assert mask.dtype == torch.bool
    assert mask.sum() == 9
    assert mask[0, 0, 35:38, 35:38].all()


def test_alive_mask_threshold():
    # A cell with alpha just below the threshold does not count as alive.
    x = torch.zeros(1, CHANNELS, 5, 5)
    x[0, 3, 2, 2] = ALIVE_THRESHOLD - 0.01
    assert alive_mask(x).sum() == 0
    x[0, 3, 2, 2] = ALIVE_THRESHOLD + 0.01
    assert alive_mask(x).sum() == 9
