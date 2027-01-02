"""Tests for the training loop (src/nca/train.py).

All runs here are tiny and on the CPU, so the whole file takes a few seconds.
"""

import json
from dataclasses import replace

import pytest
import torch

import nca.train
from nca.data import load_target, load_targets
from nca.model import NCA, make_seed
from nca.pool import SamplePool
from nca.train import TrainConfig, batch_loss, get_device, load_run, lr_at, pool_batch, train


def tiny_config(out_dir, **overrides) -> TrainConfig:
    """A training configuration small enough to run in a test: short rollouts, few steps."""
    settings = dict(steps=20, batch=2, rollout=(8, 12), device="cpu", out_dir=str(out_dir), log_every=0)
    settings.update(overrides)
    return TrainConfig(**settings)


def test_get_device_returns_valid():
    assert get_device().type in {"mps", "cuda", "cpu"}


def test_loss_decreases_short_run(tmp_path):
    # Even 30 steps of training must reduce the error a little.
    losses = train(tiny_config(tmp_path, steps=30))
    assert len(losses) == 30
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


def test_train_is_deterministic_on_cpu(tmp_path):
    # Same configuration and seed -> exactly the same losses (reproducibility).
    a = train(tiny_config(tmp_path / "a", steps=3))
    b = train(tiny_config(tmp_path / "b", steps=3))
    assert a == b


def test_train_stops_on_nan(tmp_path, monkeypatch):
    # If the loss becomes NaN ("not a number"), training must stop with a clear
    # error instead of silently saving a broken model. We force it by replacing
    # the target with NaNs.
    def nan_targets(names):
        return torch.full((len(names), 4, 72, 72), float("nan"))

    monkeypatch.setattr(nca.train, "load_targets", nan_targets)
    with pytest.raises(RuntimeError, match="loss is NaN at step 0"):
        train(tiny_config(tmp_path, steps=3))


def test_run_roundtrip(tmp_path):
    # After training, load_run must give back the same configuration and weights.
    cfg = tiny_config(tmp_path, steps=2)
    train(cfg)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "losses.csv").exists()
    model, loaded_cfg = load_run(str(tmp_path))
    assert loaded_cfg == cfg
    saved = torch.load(tmp_path / "model.pt")
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved[name])


# ---------------------------------------------------------------- resuming

def test_resume_matches_uninterrupted_run(tmp_path):
    # Stopping after 3 iterations and resuming up to 6 must give exactly the same
    # losses as 6 iterations in a row. lr_drop_step=4 makes the learning-rate
    # drop happen after the restart, so that is checked too.
    full = train(tiny_config(tmp_path / "full", steps=6, lr_drop_step=4, save_every=3))

    part = tiny_config(tmp_path / "part", steps=3, lr_drop_step=4, save_every=3)
    train(part)                                             # "interrupted" after 3 iterations
    resumed = train(replace(part, steps=6), resume=True)    # continue up to 6

    assert resumed == full


def test_resume_without_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        train(tiny_config(tmp_path, steps=3), resume=True)


def test_resume_old_checkpoint_without_train_state(tmp_path):
    # Checkpoints saved before train_state.pt existed only have weights and losses:
    # training must still continue from where they stopped.
    cfg = tiny_config(tmp_path, steps=3)
    first = train(cfg)
    (tmp_path / "train_state.pt").unlink()
    resumed = train(replace(cfg, steps=5), resume=True)
    assert len(resumed) == 5
    assert resumed[:3] == first


def test_lr_schedule():
    cfg = TrainConfig(lr=2e-3, lr_drop_step=2000)
    assert lr_at(0, cfg) == 2e-3
    assert lr_at(1999, cfg) == 2e-3
    assert lr_at(2000, cfg) == pytest.approx(2e-4)


# ---------------------------------------------------------------- sample pool (Day 7)

def test_pool_batch_puts_a_seed_first_and_sorts_by_loss():
    # A pool with a mix of seeds and targets: after pool_batch the first sample
    # is a fresh seed (it replaced the worst one) and the rest go from worst to best.
    target = load_target("lizard")
    grown = torch.zeros(1, 16, 72, 72)
    grown[0, :4] = target
    states = torch.cat([make_seed(5), grown.expand(5, -1, -1, -1)])
    states[5:, :4] += torch.linspace(0.0, 0.4, 5).view(5, 1, 1, 1)  # increasingly wrong
    pool = SamplePool(states)

    idx, x, labels = pool_batch(pool, 6, target[None])  # one target: [1, 4, H, W]
    assert torch.equal(x[0], make_seed(1)[0])
    errors = ((x[1:, :4] - target) ** 2).mean(dim=(1, 2, 3))
    assert torch.all(errors[:-1] >= errors[1:])  # descending: worst first


def test_pool_training_saves_the_pool(tmp_path):
    losses = train(tiny_config(tmp_path, steps=4, use_pool=True, pool_size=16))
    assert len(losses) == 4
    pool = torch.load(tmp_path / "pool.pt")["x"]
    assert pool.shape == (16, 16, 72, 72)
    # Some entries have been trained on and written back, so they are no longer seeds.
    assert not torch.equal(pool, make_seed(16))


def test_resume_with_pool_matches_uninterrupted_run(tmp_path):
    # With a pool, resuming must also restore the pool, or the losses would differ.
    settings = dict(lr_drop_step=4, save_every=3, use_pool=True, pool_size=16)
    full = train(tiny_config(tmp_path / "full", steps=6, **settings))
    part = tiny_config(tmp_path / "part", steps=3, **settings)
    train(part)
    resumed = train(replace(part, steps=6), resume=True)
    assert resumed == full


def test_pool_batch_damages_only_the_best(tmp_path):
    # With damage_n=3, the 3 best samples (the last after sorting) are damaged and
    # the others are exactly what they would be without damage.
    target = load_target("lizard")
    states = torch.zeros(8, 16, 72, 72)
    states[:, :4] = target
    states[:, :4] += torch.linspace(0.0, 0.4, 8).view(8, 1, 1, 1)  # different errors

    torch.manual_seed(0)
    _, plain, _ = pool_batch(SamplePool(states.clone()), 8, target[None])
    torch.manual_seed(0)
    _, damaged, _ = pool_batch(SamplePool(states.clone()), 8, target[None], damage_n=3)

    assert torch.equal(plain[:5], damaged[:5])
    for i in range(5, 8):
        assert not torch.equal(plain[i], damaged[i])


# ---------------------------------------------------------------- many targets (Day 10)

NAMES = ("lizard", "butterfly", "mushroom", "octopus")


def test_multi_target_batch_uses_own_targets():
    # Each state is compared with the target of its own label.
    targets = load_targets(list(NAMES))
    x = torch.zeros(4, 16, 72, 72)
    x[:, :4] = targets[[2, 0, 3, 1]]          # mushroom, lizard, octopus, butterfly
    right = torch.tensor([2, 0, 3, 1])
    wrong = torch.tensor([0, 1, 2, 3])
    assert batch_loss(x, targets, right) == 0
    assert batch_loss(x, targets, wrong) > 0


def test_pool_batch_keeps_labels_with_their_states():
    # Sorting must move each label together with its state, and the new seed
    # inherits the label of the state it replaces.
    targets = load_targets(list(NAMES))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    states = torch.zeros(8, 16, 72, 72)
    states[:, :4] = targets[labels] + torch.linspace(0.0, 0.3, 8).view(8, 1, 1, 1)
    pool = SamplePool(states, labels=labels.clone())

    idx, x, lab = pool_batch(pool, 8, targets)
    assert torch.equal(lab, labels[idx])                   # every slot kept its own label
    errors = ((x[1:, :4] - targets[lab[1:]]) ** 2).mean(dim=(1, 2, 3))
    assert torch.all(errors[:-1] >= errors[1:])            # still worst first


def test_pool_stays_balanced_when_one_target_is_harder():
    # A blind rule grows the same blob whatever the label, so the targets far from
    # that blob are always the worst of the batch. They must not leave the pool.
    targets = load_targets(list(NAMES))
    pool = SamplePool(make_seed(32), labels=torch.arange(32) % 4)
    blob = torch.zeros(8, 16, 72, 72)
    blob[:, :4] = targets.mean(dim=0)
    torch.manual_seed(0)
    for _ in range(200):
        idx, _, labels = pool_batch(pool, 8, targets)
        pool.commit(idx, blob, labels)
    assert torch.bincount(pool.labels, minlength=4).tolist() == [8, 8, 8, 8]


def test_multi_target_pool_starts_balanced(tmp_path):
    # The pool starts with the same number of seeds for every target, and
    # labels are saved with the pool.
    train(tiny_config(tmp_path, steps=1, targets=NAMES, use_pool=True, pool_size=16))
    saved = torch.load(tmp_path / "pool.pt")
    assert saved["x"].shape == (16, 16, 72, 72)
    counts = torch.bincount(saved["labels"], minlength=4)
    assert counts.tolist() == [4, 4, 4, 4]


def test_multi_target_training_runs_without_pool(tmp_path):
    losses = train(tiny_config(tmp_path, steps=3, targets=NAMES))
    assert len(losses) == 3


# ---------------------------------------------------------------- G3: global genome (Day 11)

def test_global_training_learns_the_genomes(tmp_path):
    # The genome table is trained together with the rule, and load_run rebuilds it.
    cfg = tiny_config(tmp_path, steps=0, targets=NAMES, variant="global")
    train(cfg)
    before = load_run(str(tmp_path))[0].genomes.weight.detach().clone()
    train(replace(cfg, steps=5))
    model, loaded = load_run(str(tmp_path))
    assert loaded.variant == "global"
    assert model.genomes.weight.shape == (4, 8)
    assert not torch.equal(model.genomes.weight, before)


def test_resume_global_matches_uninterrupted_run(tmp_path):
    settings = dict(targets=NAMES, variant="global", use_pool=True, pool_size=16, damage_n=1)
    full = train(tiny_config(tmp_path / "full", steps=6, **settings))
    train(tiny_config(tmp_path / "split", steps=3, **settings))
    resumed = train(tiny_config(tmp_path / "split", steps=6, **settings), resume=True)
    assert resumed == full


def test_config_saved_before_genomes_still_loads(tmp_path):
    # Older config.json files have no "variant": they must load as the no-genome model.
    train(tiny_config(tmp_path, steps=1))
    path = tmp_path / "config.json"
    settings = json.loads(path.read_text())
    del settings["variant"], settings["genome_dim"]
    path.write_text(json.dumps(settings))
    model, cfg = load_run(str(tmp_path))
    assert cfg.variant == "none" and model.variant == "none"


# ---------------------------------------------------------------- G1: genome in the seed (Day 13)

def test_pool_batch_uses_the_given_seed():
    # The replacement seed is built for the label it inherits, and gradients can
    # flow through it back to the genome table.
    targets = load_targets(list(NAMES))
    model = NCA(variant="seed", num_genomes=4)
    pool = SamplePool(torch.zeros(8, 16, 72, 72), labels=torch.arange(8) % 4)
    _, x, labels = pool_batch(pool, 4, targets, damage_n=1,
                              seed_fn=lambda k: model.make_seed(model.genome(k)))
    assert torch.equal(x[0, 4:12, 36, 36], model.genomes.weight[labels[0]])
    x[0].sum().backward()
    assert model.genomes.weight.grad[labels[0]].abs().sum() > 0


@pytest.mark.parametrize("use_pool", [False, True])
def test_seed_training_learns_the_genomes(tmp_path, use_pool):
    cfg = tiny_config(tmp_path, steps=0, targets=NAMES, variant="seed", use_pool=use_pool, pool_size=16)
    train(cfg)
    before = load_run(str(tmp_path))[0].genomes.weight.detach().clone()
    train(replace(cfg, steps=5))
    assert not torch.equal(load_run(str(tmp_path))[0].genomes.weight, before)


def test_resume_seed_matches_uninterrupted_run(tmp_path):
    settings = dict(targets=NAMES, variant="seed", use_pool=True, pool_size=16, damage_n=1)
    full = train(tiny_config(tmp_path / "full", steps=6, **settings))
    train(tiny_config(tmp_path / "split", steps=3, **settings))
    resumed = train(tiny_config(tmp_path / "split", steps=6, **settings), resume=True)
    assert resumed == full
