"""Tests for the sample pool (src/nca/pool.py)."""

import torch

from nca.pool import SamplePool


def numbered_pool(n: int = 10) -> SamplePool:
    """A pool whose entry i is filled with the value i, so we can tell entries apart."""
    x = torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, 16, 8, 8).clone()
    return SamplePool(x)


def test_sample_shapes():
    pool = numbered_pool()
    idx, x = pool.sample(4)
    assert idx.shape == (4,)
    assert x.shape == (4, 16, 8, 8)
    # Each sampled state is the pool entry with that index.
    for i, state in zip(idx, x):
        assert torch.all(state == i.item())


def test_sample_without_replacement_in_batch():
    # The same entry must never appear twice in one batch: it would be trained on
    # twice and then written back twice, the second copy overwriting the first.
    pool = numbered_pool()
    for _ in range(50):
        idx, _ = pool.sample(8)
        assert len(set(idx.tolist())) == 8


def test_sample_returns_a_copy():
    # Changing a sampled batch must not change the pool until we commit.
    pool = numbered_pool()
    idx, x = pool.sample(3)
    x.zero_()
    for i in idx:
        assert torch.all(pool.x[i] == i.item())


def test_commit_writes_back():
    pool = numbered_pool()
    idx, x = pool.sample(3)
    pool.commit(idx, torch.full_like(x, -1.0))
    for i in range(len(pool)):
        expected = -1.0 if i in idx.tolist() else float(i)
        assert torch.all(pool.x[i] == expected)
