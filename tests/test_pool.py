"""Tests for the sample pool (src/nca/pool.py)."""

import math

import torch

from nca.pool import SamplePool, damage


def numbered_pool(n: int = 10) -> SamplePool:
    """A pool whose entry i is filled with the value i and has label i % 4,
    so we can tell entries apart."""
    x = torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, 16, 8, 8).clone()
    return SamplePool(x, labels=torch.arange(n) % 4)


def test_sample_shapes():
    pool = numbered_pool()
    idx, x, labels = pool.sample(4)
    assert idx.shape == (4,)
    assert x.shape == (4, 16, 8, 8)
    # Each sampled state (and its label) is the pool entry with that index.
    for i, state, k in zip(idx, x, labels):
        assert torch.all(state == i.item())
        assert k == i % 4


def test_sample_without_replacement_in_batch():
    # The same entry must never appear twice in one batch: it would be trained on
    # twice and then written back twice, the second copy overwriting the first.
    pool = numbered_pool()
    for _ in range(50):
        idx, _, _ = pool.sample(8)
        assert len(set(idx.tolist())) == 8


def test_sample_returns_a_copy():
    # Changing a sampled batch must not change the pool until we commit.
    pool = numbered_pool()
    idx, x, _ = pool.sample(3)
    x.zero_()
    for i in idx:
        assert torch.all(pool.x[i] == i.item())


def test_commit_writes_back():
    pool = numbered_pool()
    idx, x, _ = pool.sample(3)
    pool.commit(idx, torch.full_like(x, -1.0), labels=torch.full((3,), 9))
    for i in range(len(pool)):
        sampled = i in idx.tolist()
        assert torch.all(pool.x[i] == (-1.0 if sampled else float(i)))
        assert pool.labels[i] == (9 if sampled else i % 4)


def test_pool_without_labels_is_single_target():
    # A pool created without labels has every entry labelled 0 (one target).
    pool = SamplePool(torch.zeros(5, 16, 8, 8))
    assert pool.labels.tolist() == [0, 0, 0, 0, 0]


# ---------------------------------------------------------------- damage (Day 8)

def test_damage_zeroes_inside_circle_only():
    # Every cell is either untouched or completely erased (all 16 channels at 0),
    # and some cells of each sample are erased while others are not.
    x = torch.rand(4, 16, 72, 72) + 0.5  # all values > 0, so a 0 can only come from damage
    y = damage(x, generator=torch.Generator().manual_seed(0))
    erased = (y == 0).all(dim=1)  # [4, 72, 72]: cells with every channel at 0
    unchanged = (y == x).all(dim=1)
    assert torch.all(erased | unchanged)
    for i in range(4):
        assert erased[i].any() and unchanged[i].any()


def test_damage_area_matches_radius():
    # A fixed radius of 0.2 of the half-size (36 cells) is a circle of radius 7.2 cells:
    # about pi * 7.2^2 = 163 erased cells. The circle always fits inside the grid
    # (centre at most 18 cells from the middle, + 7.2 < 36).
    x = torch.ones(8, 16, 72, 72)
    y = damage(x, radius_range=(0.2, 0.2), generator=torch.Generator().manual_seed(0))
    erased = (y == 0).all(dim=1).sum(dim=(1, 2)).float()
    expected = math.pi * 7.2 ** 2
    assert torch.all((erased - expected).abs() < 0.1 * expected)


def test_damage_does_not_modify_its_input():
    x = torch.ones(2, 16, 72, 72)
    damage(x)
    assert torch.all(x == 1)
