"""Training an NCA to grow a target image from a single seed.

One training iteration:
  1. start from a batch of seeds;
  2. let the NCA run for a random number of steps (64-96);
  3. compare the RGBA channels with the target (mean squared error);
  4. backpropagate the error through every step of the rollout;
  5. normalise each gradient and let Adam update the weights.

Run from the repository root, e.g.:
    uv run python -m nca.train --targets lizard --steps 8000 --out runs/growing
"""

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from nca.data import load_targets
from nca.model import NCA, make_seed


@dataclass
class TrainConfig:
    """Every setting of a training run, saved next to the weights so runs are reproducible."""

    targets: tuple[str, ...] = ("lizard",)  # emoji to learn (one for now; several from Day 10)
    steps: int = 8000                       # number of training iterations
    batch: int = 8                          # rollouts per iteration
    rollout: tuple[int, int] = (64, 96)     # min / max NCA steps per rollout
    lr: float = 2e-3                        # initial learning rate
    lr_drop_step: int = 2000                # iteration at which the learning rate becomes lr / 10
    seed: int = 0                           # random seed, for reproducibility
    out_dir: str = "runs/debug"             # where config, losses and weights are saved
    device: str | None = None               # "mps", "cpu", ... (None = pick automatically)
    log_every: int = 100                    # print progress every N iterations (0 = never)
    save_every: int = 500                   # save a checkpoint every N iterations


def get_device() -> torch.device:
    """The Apple-silicon GPU (MPS) if available, otherwise the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def normalize_grads(model: nn.Module) -> None:
    """Rescale the gradient of every parameter tensor to length 1.

    Backpropagating through ~80 steps can produce gradients that are huge or tiny.
    After normalisation each update keeps only the *direction* of the gradient,
    while its size is decided by the learning rate alone, so training stays stable.
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= p.grad.norm() + 1e-8  # + 1e-8 avoids dividing by zero


def save_run(model: NCA, cfg: TrainConfig, losses: list[float]) -> None:
    """Write config.json, losses.csv and model.pt into cfg.out_dir."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    with open(out / "losses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows(enumerate(losses))
    torch.save(model.state_dict(), out / "model.pt")


def load_run(out_dir: str) -> tuple[NCA, TrainConfig]:
    """Load a trained model (on the CPU) and its configuration from a run folder."""
    out = Path(out_dir)
    settings = json.loads((out / "config.json").read_text())
    # JSON has no tuples: lists come back as lists, so we convert them.
    settings["targets"] = tuple(settings["targets"])
    settings["rollout"] = tuple(settings["rollout"])
    cfg = TrainConfig(**settings)
    model = NCA()
    model.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
    return model, cfg


def train(cfg: TrainConfig) -> list[float]:
    """Train an NCA according to cfg. Returns the loss of every iteration."""
    # Reproducibility: fix every source of randomness (weights, coin flips, rollout lengths).
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    device = torch.device(cfg.device) if cfg.device else get_device()
    target = load_targets(list(cfg.targets))[0].to(device)  # [4, 72, 72]

    model = NCA().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # After lr_drop_step iterations multiply the learning rate by 0.1:
    # big steps early to learn fast, small steps later to fine-tune.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[cfg.lr_drop_step], gamma=0.1)

    losses: list[float] = []
    start = time.time()
    for i in range(cfg.steps):
        # 1-2. Grow a batch of seeds for a random number of steps. A random length
        #      teaches the NCA to reach the target and *stay* there for a while,
        #      instead of hitting it only at one exact step.
        x = make_seed(cfg.batch).to(device)
        n_steps = rng.randint(*cfg.rollout)
        x = model(x, n_steps)

        # 3. Error: mean squared difference between the RGBA channels and the target.
        #    The hidden channels are free: no target for them.
        loss = ((x[:, :4] - target) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is NaN at step {i}")

        # 4-5. Backpropagation through time, gradient normalisation, update.
        optimizer.zero_grad()
        loss.backward()
        normalize_grads(model)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        if cfg.log_every and (i + 1) % cfg.log_every == 0:
            per_step = (time.time() - start) / (i + 1)
            print(f"step {i + 1:5d}/{cfg.steps}  loss {loss.item():.5f}  "
                  f"lr {scheduler.get_last_lr()[0]:.0e}  {per_step:.3f} s/step", flush=True)
        if cfg.save_every and (i + 1) % cfg.save_every == 0:
            save_run(model, cfg, losses)  # so an interrupted run is not lost

    save_run(model, cfg, losses)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Neural Cellular Automaton.")
    parser.add_argument("--targets", nargs="+", default=["lizard"])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="runs/debug")
    args = parser.parse_args()

    cfg = TrainConfig(targets=tuple(args.targets), steps=args.steps, batch=args.batch,
                      lr=args.lr, seed=args.seed, device=args.device, out_dir=args.out)
    train(cfg)


if __name__ == "__main__":
    main()
