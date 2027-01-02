"""Training an NCA to grow a target image from a single seed.

One training iteration:
  1. start from a batch of seeds;
  2. let the NCA run for a random number of steps (64-96);
  3. compare the RGBA channels with the target (mean squared error);
  4. backpropagate the error through every step of the rollout;
  5. normalise each gradient and let Adam update the weights.

With use_pool=True (Day 7) step 1 changes: the batch is taken from a pool of
states grown in earlier iterations, and the results are put back in the pool.
With damage_n > 0 (Day 8) the best samples of each batch also get a disc erased,
so the NCA learns to regenerate.
With several targets (Day 10) every sample has a label k and is compared with
targets[k]; batches mix the organisms.
With variant="global" (Day 11) the label also selects a genome, D learned numbers given
to every cell: the only thing that tells the rule which organism to build.
With variant="seed" (Day 13) the genome is written only in the seed cell.

Run from the repository root, e.g.:
    uv run python -m nca.train --targets lizard --steps 8000 --out runs/growing
and, after stopping it, continue with:
    uv run python -m nca.train --out runs/growing --resume
A run with the sample pool:
    uv run python -m nca.train --targets lizard --use-pool --out runs/persistent
and with damage:
    uv run python -m nca.train --targets lizard --use-pool --damage-n 3 --out runs/regenerating
Four organisms with a global genome:
    uv run python -m nca.train --targets lizard butterfly mushroom octopus \\
        --variant global --use-pool --damage-n 3 --out runs/g3_global
"""

import argparse
import csv
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from nca.data import load_targets
from nca.model import NCA, VARIANTS, make_seed
from nca.pool import SamplePool, damage


@dataclass
class TrainConfig:
    """Every setting of a training run, saved next to the weights so runs are reproducible."""

    targets: tuple[str, ...] = ("lizard",)  # emoji to learn; label k means targets[k]
    steps: int = 8000                       # number of training iterations
    batch: int = 8                          # rollouts per iteration
    rollout: tuple[int, int] = (64, 96)     # min / max NCA steps per rollout
    lr: float = 2e-3                        # initial learning rate
    lr_drop_step: int = 2000                # iteration at which the learning rate becomes lr / 10
    seed: int = 0                           # random seed, for reproducibility
    out_dir: str = "runs/debug"             # where config, losses and weights are saved
    device: str | None = None               # "mps", "cpu", ... (None = pick automatically)
    log_every: int = 100                    # print progress every N iterations (0 = never)
    save_every: int = 100                   # save a checkpoint every N iterations
    use_pool: bool = False                  # train from a pool of earlier states (Day 7)
    pool_size: int = 1024                   # number of states in the pool
    damage_n: int = 0                       # samples per batch to damage (needs use_pool; Day 8)
    variant: str = "none"                   # how the genome reaches the cells, see NCA (Day 11)
    genome_dim: int = 8                     # numbers per genome (unused when variant is "none")


def get_device() -> torch.device:
    """The Apple-silicon GPU (MPS) if available, otherwise the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def lr_at(i: int, cfg: TrainConfig) -> float:
    """Learning rate at iteration i: big steps early to learn fast, small steps later to fine-tune.

    It only depends on i, so a resumed run gets the right value with nothing to restore.
    """
    return cfg.lr if i < cfg.lr_drop_step else cfg.lr * 0.1


def normalize_grads(model: nn.Module) -> None:
    """Rescale the gradient of every parameter tensor to length 1.

    Backpropagating through ~80 steps can produce gradients that are huge or tiny.
    After normalisation each update keeps only the *direction* of the gradient,
    while its size is decided by the learning rate alone, so training stays stable.
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= p.grad.norm() + 1e-8  # + 1e-8 avoids dividing by zero


def batch_loss(x: torch.Tensor, targets: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean squared error of the RGBA channels, each state against its own target.

    x: [n, C, H, W], targets: [K, 4, H, W], labels: [n] with values in 0..K-1.
    targets[labels] picks one target per state: [n, 4, H, W].
    The hidden channels are free: no target for them.
    """
    return ((x[:, :4] - targets[labels]) ** 2).mean()


def pool_batch(pool: SamplePool, batch: int, targets: torch.Tensor,
               damage_n: int = 0, seed_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Take a training batch from the pool: (pool indices, states, labels).

    The states are sorted from the worst (furthest from their own target) to the best,
    and the worst one is replaced by a fresh seed. So every batch still contains one
    growth from scratch (the NCA must not forget how to grow), and a broken state never
    stays in the pool for long.

    The seed keeps the label of the state it replaces, so the number of states per
    organism never changes. With a random label the hardest organism, which is replaced
    most often, would slowly disappear from the pool.

    seed_fn(labels) builds the seeds for the given labels [n]; None = the standard seed.
    With genomes in the seed this matters twice: the seed must carry the genome of its
    own label, and it is the only sample through which the genomes receive gradients
    (the other states come from the pool, where the history that produced them is gone).

    With damage_n > 0, the damage_n best states (the last ones) get a random disc
    erased: the NCA has to regrow the missing part within the rollout. We damage the
    best ones because they are complete organisms; damaging a half-grown or broken
    state would teach little.
    """
    idx, x, labels = pool.sample(batch)
    with torch.no_grad():  # only for sorting: no gradients needed
        errors = ((x[:, :4] - targets[labels]) ** 2).mean(dim=(1, 2, 3))  # one error per sample
    order = errors.argsort(descending=True)
    idx, x, labels = idx[order], x[order], labels[order]  # the same order for all three
    seed = seed_fn(labels[:1]) if seed_fn else make_seed(1, size=x.shape[-1], channels=x.shape[1])
    x[0] = seed[0].to(x.device)
    if damage_n > 0:
        x[-damage_n:] = damage(x[-damage_n:])
    return idx, x, labels


# ------------------------------------------------------------------ saving and loading


def save_run(model: NCA, cfg: TrainConfig, losses: list[float],
             optimizer: torch.optim.Optimizer | None = None, rng: random.Random | None = None,
             pool: SamplePool | None = None) -> None:
    """Write everything needed to use the model, or to resume training, into cfg.out_dir.

    config.json, losses.csv, model.pt: the results (enough to use the trained model).
    train_state.pt: what resuming needs on top of that (iteration, Adam, random generators).
    pool.pt: the sample pool (states and labels), if the run uses one (~340 MB for
             1024 states, so it is kept in a separate file and never committed).
    """
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    with open(out / "losses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows(enumerate(losses))
    torch.save(model.state_dict(), out / "model.pt")

    if optimizer is not None and rng is not None:
        state = {
            "step": len(losses),                    # iterations completed so far
            "optimizer": optimizer.state_dict(),    # Adam's memory of past gradients
            "python_rng": rng.getstate(),           # rollout lengths
            "torch_rng": torch.get_rng_state(),     # random numbers on the CPU
        }
        if torch.backends.mps.is_available():
            state["mps_rng"] = torch.mps.get_rng_state()  # random numbers on the GPU (fire-rate coins)
        torch.save(state, out / "train_state.pt")
    if pool is not None:
        torch.save({"x": pool.x.cpu(), "labels": pool.labels.cpu()}, out / "pool.pt")


def load_config(out_dir: str) -> TrainConfig:
    """Read the configuration saved in a run folder."""
    settings = json.loads((Path(out_dir) / "config.json").read_text())
    # JSON has no tuples: lists come back as lists, so we convert them.
    settings["targets"] = tuple(settings["targets"])
    settings["rollout"] = tuple(settings["rollout"])
    return TrainConfig(**settings)


def load_losses(out_dir: str) -> list[float]:
    """Read the losses saved in a run folder."""
    with open(Path(out_dir) / "losses.csv") as f:
        return [float(row["loss"]) for row in csv.DictReader(f)]


def build_model(cfg: TrainConfig) -> NCA:
    """A new, untrained model of the kind described by cfg, with one genome per target."""
    return NCA(variant=cfg.variant, num_genomes=len(cfg.targets), genome_dim=cfg.genome_dim)


def load_run(out_dir: str) -> tuple[NCA, TrainConfig]:
    """Load a trained model (on the CPU) and its configuration from a run folder."""
    cfg = load_config(out_dir)
    model = build_model(cfg)
    model.load_state_dict(torch.load(Path(out_dir) / "model.pt", map_location="cpu"))
    return model, cfg


# ------------------------------------------------------------------ training


def train(cfg: TrainConfig, resume: bool = False) -> list[float]:
    """Train an NCA according to cfg. Returns the loss of every iteration.

    With resume=True, continue the run saved in cfg.out_dir from its last checkpoint
    up to cfg.steps iterations.
    """
    # Reproducibility: fix every source of randomness (weights, coin flips, rollout lengths).
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    device = torch.device(cfg.device) if cfg.device else get_device()
    targets = load_targets(list(cfg.targets)).to(device)  # [K, 4, 72, 72]
    k = len(targets)

    model = build_model(cfg).to(device)
    has_genome = cfg.variant != "none"

    def seeds(labels: torch.Tensor) -> torch.Tensor:
        """Fresh seeds for these organisms, each with its own current genome (if any)."""
        return model.make_seed(model.genome(labels)) if has_genome else make_seed(len(labels)).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    losses: list[float] = []
    # The pool starts full of seeds, labelled 0, 1, ..., K-1, 0, 1, ... (the same number
    # for every target); it fills up with grown states as training goes on.
    pool = None
    if cfg.use_pool:
        labels = (torch.arange(cfg.pool_size) % k).to(device)
        pool = SamplePool(seeds(labels).detach(), labels=labels)

    if resume:
        out = Path(cfg.out_dir)
        if not (out / "model.pt").exists():
            raise FileNotFoundError(f"no checkpoint to resume in {out}")
        model.load_state_dict(torch.load(out / "model.pt", map_location=device))
        losses = load_losses(cfg.out_dir)
        if (out / "train_state.pt").exists():
            state = torch.load(out / "train_state.pt", map_location=device, weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            rng.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            if "mps_rng" in state and torch.backends.mps.is_available():
                torch.mps.set_rng_state(state["mps_rng"].cpu())
        else:
            # Older checkpoint with weights and losses only: Adam restarts with an empty
            # memory, and the random generators get a new seed derived from the step.
            torch.manual_seed(cfg.seed + len(losses))
            rng = random.Random(cfg.seed + len(losses))
        if pool is not None and (out / "pool.pt").exists():
            saved = torch.load(out / "pool.pt", map_location=device)
            if isinstance(saved, dict):
                pool.x, pool.labels = saved["x"], saved["labels"]
            else:
                pool.x = saved  # pool saved before Day 10: states only, single target
        print(f"Resuming {cfg.out_dir} from iteration {len(losses)}", flush=True)

    start = len(losses)
    start_time = time.time()
    for i in range(start, cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(i, cfg)

        # 1-2. Grow a batch for a random number of steps. A random length
        #      teaches the NCA to reach the target and *stay* there for a while,
        #      instead of hitting it only at one exact step.
        if pool is not None:
            idx, x, labels = pool_batch(pool, cfg.batch, targets, cfg.damage_n, seeds)  # earlier states + one seed
        else:
            labels = torch.randint(k, (cfg.batch,)).to(device)       # a random organism each
            x = seeds(labels)                                        # always from scratch
        n_steps = rng.randint(*cfg.rollout)
        g = model.genome_map(model.genome(labels)) if has_genome else None  # a map only for "global"
        x = model(x, n_steps, g)

        # 3. Error: mean squared difference between the RGBA channels and each
        #    sample's own target.
        loss = batch_loss(x, targets, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is NaN at step {i}")

        # 4-5. Backpropagation through time, gradient normalisation, update.
        optimizer.zero_grad()
        loss.backward()
        normalize_grads(model)
        optimizer.step()

        if pool is not None:
            pool.commit(idx, x, labels)  # the grown states go back into the pool for later iterations

        losses.append(loss.item())
        if cfg.log_every and (i + 1) % cfg.log_every == 0:
            per_step = (time.time() - start_time) / (i + 1 - start)
            print(f"step {i + 1:5d}/{cfg.steps}  loss {loss.item():.5f}  "
                  f"lr {lr_at(i, cfg):.0e}  {per_step:.3f} s/step", flush=True)
        if cfg.save_every and (i + 1) % cfg.save_every == 0:
            save_run(model, cfg, losses, optimizer, rng, pool)  # so an interrupted run is not lost

    save_run(model, cfg, losses, optimizer, rng, pool)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Neural Cellular Automaton.")
    parser.add_argument("--targets", nargs="+", default=["lizard"])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--lr-drop-step", type=int, default=2000,
                        help="iteration at which the learning rate is divided by 10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="runs/debug")
    parser.add_argument("--use-pool", action="store_true", help="train from a sample pool")
    parser.add_argument("--damage-n", type=int, default=0,
                        help="damage this many samples per batch (needs --use-pool)")
    parser.add_argument("--variant", choices=VARIANTS, default="none",
                        help="how the genome reaches the cells")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run in --out with its saved configuration")
    args = parser.parse_args()

    if args.damage_n and not args.use_pool:
        parser.error("--damage-n needs --use-pool (damage is applied to states from the pool)")
    if args.resume:
        train(load_config(args.out), resume=True)
    else:
        cfg = TrainConfig(targets=tuple(args.targets), steps=args.steps, batch=args.batch,
                          lr=args.lr, lr_drop_step=args.lr_drop_step, seed=args.seed,
                          device=args.device, out_dir=args.out, use_pool=args.use_pool,
                          damage_n=args.damage_n, variant=args.variant)
        train(cfg)


if __name__ == "__main__":
    main()
