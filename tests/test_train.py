"""Tests for the training loop (src/nca/train.py).

All runs here are tiny and on the CPU, so the whole file takes a few seconds.
"""

from dataclasses import replace

import pytest
import torch

import nca.train
from nca.train import TrainConfig, get_device, load_run, lr_at, train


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
