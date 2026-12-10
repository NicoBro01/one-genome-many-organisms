"""Tests for the evaluation metrics (src/nca/metrics.py)."""

import torch

from nca.data import load_targets
from nca.metrics import alpha_mass, is_viable, nearest_target, rgba_mse, step_change
from nca.model import make_seed

NAMES = ["lizard", "butterfly", "mushroom", "octopus"]


def as_states(rgba: torch.Tensor) -> torch.Tensor:
    """Turn RGBA images [n, 4, H, W] into full 16-channel NCA states (hidden channels 0)."""
    x = torch.zeros(rgba.shape[0], 16, *rgba.shape[-2:])
    x[:, :4] = rgba
    return x


def test_mse_zero_on_target():
    targets = load_targets(NAMES)
    assert torch.all(rgba_mse(as_states(targets), targets) == 0)


def test_mse_one_target_for_all():
    # A single target [4, H, W] is compared with every state of the batch.
    # For an empty grid the error is just the mean of target^2.
    target = load_targets(["lizard"])[0]
    err = rgba_mse(torch.zeros(3, 16, 72, 72), target)
    assert err.shape == (3,)
    assert torch.allclose(err, (target ** 2).mean().expand(3), atol=1e-6)


def test_alpha_mass_of_seed():
    # The seed has exactly one cell with alpha = 1.
    assert torch.all(alpha_mass(make_seed(2)) == 1)


def test_step_change_zero_when_nothing_moves():
    x = as_states(load_targets(NAMES))
    assert torch.all(step_change(x, x) == 0)


def test_nearest_target_identity():
    # Each target is closest to itself.
    targets = load_targets(NAMES)
    assert nearest_target(as_states(targets), targets).tolist() == [0, 1, 2, 3]


def test_is_viable_dead_pattern_false():
    dead = torch.zeros(2, 16, 72, 72)
    assert not is_viable(dead, dead, ref_mass=427.0).any()


def test_is_viable_target_true():
    # Each target, perfectly still, compared with its own mass: viable.
    x = as_states(load_targets(NAMES))
    assert is_viable(x, x, ref_mass=alpha_mass(x)).all()


def test_is_viable_mass_is_relative():
    # The octopus (mass 728) is far too big for a lizard (427 -> 1.7x),
    # but fine when compared with its own mass.
    x = as_states(load_targets(["octopus"]))
    assert not is_viable(x, x, ref_mass=427.0).any()
    assert is_viable(x, x, ref_mass=728.0).all()


def test_is_viable_changing_pattern_false():
    # Right mass, but the pattern changes a lot from one step to the next: not stable.
    x = as_states(load_targets(NAMES))
    noisy = x + 0.5 * torch.rand_like(x)
    assert not is_viable(noisy, x, ref_mass=alpha_mass(noisy)).any()
