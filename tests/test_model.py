"""Tests for the building blocks of the NCA model (src/nca/model.py)."""

import pytest
import torch

from nca.model import (ALIVE_THRESHOLD, CHANNELS, NCA, alive_mask, broadcast_genome, make_seed,
                       perceive, rollout)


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


# ---------------------------------------------------------------- update rule

def random_rule(model: NCA, seed: int = 0) -> NCA:
    """Give the last layer random (non-zero) weights, so the rule actually does something.

    A freshly created NCA does nothing (its last layer is zero), which is good for
    training but useless for testing how updates and masks behave.
    """
    torch.manual_seed(seed)
    torch.nn.init.normal_(model.rule[-1].weight, std=0.1)
    return model


def test_param_count():
    # Layer 1: 48 inputs x 128 outputs + 128 biases = 6272
    # Layer 2: 128 inputs x 16 outputs, no bias      = 2048
    model = NCA()
    assert sum(p.numel() for p in model.parameters()) == 6272 + 2048 == 8320


def test_zero_init_step_is_identity_on_seed():
    # Untrained, the rule outputs exactly 0: one step leaves the seed unchanged.
    model = NCA()
    seed = make_seed(2)
    assert torch.equal(model.step(seed), seed)


def test_forward_shape():
    model = random_rule(NCA())
    out = model(make_seed(2), steps=5)
    assert out.shape == (2, CHANNELS, 72, 72)


def test_dead_region_stays_dead():
    # Life spreads at most one cell per step: after k steps, every cell farther
    # than k from the centre (in any direction, diagonals included) must still be
    # exactly 0, whatever the weights are.
    model = random_rule(NCA())
    k = 6
    out = model(make_seed(1), steps=k)
    rows = torch.arange(72).view(-1, 1)
    cols = torch.arange(72).view(1, -1)
    distance = torch.maximum((rows - 36).abs(), (cols - 36).abs())  # [72, 72]
    far = distance > k
    assert out[0][:, far].abs().sum() == 0


def test_isolated_cell_dies():
    # A cell whose alpha (and its neighbours') is below the threshold is not
    # "alive": after a step all its channels are zeroed.
    model = random_rule(NCA())
    x = torch.zeros(1, CHANNELS, 9, 9)
    x[0, :, 4, 4] = 0.05  # every channel, alpha included, below ALIVE_THRESHOLD
    assert model.step(x).abs().sum() == 0


def test_fire_rate_updates_about_half():
    # With fire_rate = 0.5 roughly half of the living cells change at each step.
    model = random_rule(NCA(fire_rate=0.5))
    x = torch.zeros(1, CHANNELS, 40, 40)
    x[0, 3:] = 1.0  # a grid full of living cells
    changed = (model.step(x) != x).any(dim=1).float().mean().item()
    assert 0.4 < changed < 0.6


def test_fire_rate_one_updates_all():
    # With fire_rate = 1.0 every living cell changes at every step.
    model = random_rule(NCA(fire_rate=1.0))
    x = torch.zeros(1, CHANNELS, 40, 40)
    x[0, 3:] = 1.0
    changed = (model.step(x) != x).any(dim=1).float().mean().item()
    assert changed > 0.99


# ---------------------------------------------------------------- rollout (Day 6)

def test_long_rollout_no_grad():
    # A long evaluation run must not build the autograd graph: with gradients,
    # 1000 steps would keep every intermediate state in memory.
    model = random_rule(NCA())
    states = rollout(model, make_seed(1, size=32), steps=1000, every=100)
    assert len(states) == 11  # steps 0, 100, 200, ..., 1000
    assert not any(s.requires_grad for s in states)
    assert all(s.device.type == "cpu" for s in states)


def test_rollout_first_state_is_the_input():
    model = random_rule(NCA())
    x = make_seed(1, size=32)
    states = rollout(model, x, steps=10, every=5)
    assert len(states) == 3  # steps 0, 5, 10
    assert torch.equal(states[0], x)


# ---------------------------------------------------------------- G3: global genome (Day 11)

def global_nca(**kw) -> NCA:
    return NCA(variant="global", num_genomes=4, genome_dim=8, **kw)


def test_global_variant_first_layer_inputs():
    # Each cell now reads 48 perception values + 8 genome values.
    model = global_nca()
    assert model.rule[0].in_channels == 48 + 8 == 56
    # Extra parameters: 8 inputs x 128 outputs in the first layer + a 4 x 8 genome table.
    assert sum(p.numel() for p in model.parameters()) == 8320 + 8 * 128 + 4 * 8 == 9376


def test_no_genome_variant_is_unchanged():
    # The default model has no genome table, so the Day 5-10 checkpoints still load.
    assert set(NCA().state_dict()) == {"rule.0.weight", "rule.0.bias", "rule.2.weight"}


def test_broadcast_genome_repeats_it_in_every_cell():
    g = torch.arange(6.0).view(2, 3)
    m = broadcast_genome(g, 5)
    assert m.shape == (2, 3, 5, 5)
    assert torch.equal(m[:, :, 0, 0], g) and torch.equal(m[:, :, 4, 2], g)


def test_genome_looks_up_labels():
    model = global_nca()
    g = model.genome(torch.tensor([2, 0, 2]))
    assert g.shape == (3, 8)
    assert torch.equal(g[0], model.genomes.weight[2]) and torch.equal(g[0], g[2])


def test_global_requires_genome_map():
    with pytest.raises(ValueError, match="genome"):
        global_nca().step(make_seed(1, size=16))


def test_no_genome_variant_rejects_genome_map():
    # Silently ignoring the genome would make an experiment look fine and mean nothing.
    with pytest.raises(ValueError, match="genome"):
        NCA().step(make_seed(1, size=16), torch.zeros(1, 8, 16, 16))


def test_unknown_variant_raises():
    with pytest.raises(ValueError, match="variant"):
        NCA(variant="banana", num_genomes=4)


def test_global_different_genomes_differ():
    # Same seeds, same weights, no coin flips: only the genome can make a difference.
    model = random_rule(global_nca(fire_rate=1.0))
    seeds = make_seed(3, size=24)
    g = broadcast_genome(model.genome(torch.tensor([0, 1, 0])), 24)
    out = model(seeds, 5, g)
    assert not torch.allclose(out[0], out[1])
    assert torch.allclose(out[0], out[2])


def test_rollout_passes_the_genome():
    model = random_rule(global_nca(fire_rate=1.0))
    g = broadcast_genome(model.genome(torch.tensor([1])), 24)
    states = rollout(model, make_seed(1, size=24), 5, g=g)
    with torch.no_grad():  # like rollout: with gradients on, rounding differs by ~1e-7
        expected = model(make_seed(1, size=24), 5, g)
    assert torch.equal(states[-1], expected)


# ---------------------------------------------------------------- G1: genome in the seed (Day 13)

def seed_nca(**kw) -> NCA:
    return NCA(variant="seed", num_genomes=4, genome_dim=8, **kw)


def test_seed_variant_writes_genome():
    # The genome sits in channels 4-11 of the centre cell only; alpha and the
    # remaining hidden channels stay 1, as in the standard seed.
    model = seed_nca()
    g = model.genome(torch.tensor([2, 0]))
    x = model.make_seed(g, size=16)
    assert x.shape == (2, CHANNELS, 16, 16)
    assert torch.equal(x[:, 4:12, 8, 8], g)
    assert torch.all(x[:, 3, 8, 8] == 1) and torch.all(x[:, 12:, 8, 8] == 1)
    x[:, :, 8, 8] = 0
    assert torch.all(x == 0)  # every other cell is empty


def test_seed_variant_has_no_extra_rule_inputs():
    # The rule is the same size as without a genome: only the 4 x 8 table is added.
    model = seed_nca()
    assert model.rule[0].in_channels == 48
    assert sum(p.numel() for p in model.parameters()) == 8320 + 32


def test_seed_variant_no_g_map_needed():
    model = seed_nca()
    g = model.genome(torch.tensor([0]))
    assert model.genome_map(g, 16) is None
    model.step(model.make_seed(g, size=16))  # works without a map...
    with pytest.raises(ValueError, match="genome"):  # ...and refuses one
        model.step(model.make_seed(g, size=16), broadcast_genome(g, 16))


def test_seed_accepts_arbitrary_genome():
    # Hybrids and mutants use genomes that are not in the table.
    model = random_rule(seed_nca(fire_rate=1.0))
    a, b = model.genomes.weight[0], model.genomes.weight[1]
    for g in (torch.randn(3, 8), ((a + b) / 2)[None]):
        assert torch.isfinite(model(model.make_seed(g, size=24), 5)).all()


def test_seed_different_genomes_differ():
    model = random_rule(seed_nca(fire_rate=1.0))
    out = model(model.make_seed(model.genome(torch.tensor([0, 1, 0])), size=24), 5)
    assert not torch.allclose(out[0], out[1])
    assert torch.allclose(out[0], out[2])


def test_global_variant_keeps_the_standard_seed():
    model = global_nca()
    g = model.genome(torch.tensor([0, 1]))
    assert torch.equal(model.make_seed(g, size=16), make_seed(2, size=16))
    assert torch.equal(model.genome_map(g, 16), broadcast_genome(g, 16))


def test_genome_must_fit_in_the_hidden_channels():
    with pytest.raises(ValueError, match="genome_dim"):
        NCA(variant="seed", num_genomes=4, genome_dim=13)
