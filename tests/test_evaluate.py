"""Tests for the tools shared by the experiments (src/nca/evaluate.py)."""

import torch

from nca.evaluate import interpolate, measure, recovery_step
from nca.model import NCA, broadcast_genome, make_seed


def test_interpolate_endpoints_and_middle():
    a, b = torch.randn(8), torch.randn(8)
    g = interpolate(a, b, torch.tensor([0.0, 0.5, 1.0]))
    assert g.shape == (3, 8)
    assert torch.equal(g[0], a) and torch.equal(g[2], b)
    assert torch.allclose(g[1], (a + b) / 2)


def test_recovery_step():
    # Error 0 before, 1.0 just after the damage: "recovered" means at most 0.1.
    mse = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.5, 0.9], [0.05, 0.8]])
    assert recovery_step(mse) == [2, None]


def test_measure_uses_one_target_per_state():
    # An untrained NCA leaves the seed as it is. Sample 0 is compared with the seed
    # itself (error 0), sample 1 with an empty image (error > 0).
    x = make_seed(2, size=16)
    targets = torch.stack([x[0, :4], torch.zeros(4, 16, 16)])
    end, m = measure(NCA(), x, 7, targets, chunk=3)  # chunks of 3, 3 and 1 steps
    assert torch.equal(end, x)
    assert all(v.shape == (8, 2) for v in m.values())  # steps 0..7
    assert torch.all(m["mse"][:, 0] == 0) and torch.all(m["mse"][:, 1] > 0)
    assert torch.all(m["viable"][1:, 0])  # right mass, no movement


def test_measure_passes_the_genome():
    model = NCA(variant="global", num_genomes=2)
    g = broadcast_genome(model.genome(torch.tensor([0, 1])), 16)
    _, m = measure(model, make_seed(2, size=16), 3, torch.zeros(4, 16, 16), g=g)
    assert m["mse"].shape == (4, 2)
