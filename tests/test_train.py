"""Tests for the training loop (src/nca/train.py).

All runs here are tiny and on the CPU, so the whole file takes a few seconds.
"""

import pytest
import torch

import nca.train
from nca.train import TrainConfig, get_device, load_run, train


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
