"""Tools shared by the experiments: measured rollouts, recovery times, genome interpolation."""

import torch

from nca.metrics import alpha_mass, is_viable, rgba_mse, step_change
from nca.model import NCA, rollout

RECOVERED = 0.1  # "recovered" = less than 10% of the extra error caused by the damage is left


def measure(model: NCA, x: torch.Tensor, steps: int, target: torch.Tensor,
            ref_mass: torch.Tensor | None = None, chunk: int = 50,
            **kw) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the NCA for `steps` steps from x, measuring every step.

    target: one image [4, H, W] for the whole batch, or one per state [n, 4, H, W].
    ref_mass: the mass a healthy organism should have, for viability (default: the target's).
    Extra keyword arguments go to model.step (g=... for genomes).

    Returns (final state, {"mse", "mass", "change", "viable"}), each a tensor
    [steps + 1, n] (at step 0 change is 0 and viable is False). The rollout is done
    in chunks of `chunk` steps so that only a few states are in memory at a time.
    """
    if ref_mass is None:
        ref_mass = alpha_mass(target if target.dim() == 4 else target[None])
    mse, mass, change = [rgba_mse(x, target)], [alpha_mass(x)], [torch.zeros(x.shape[0])]
    viable = [torch.zeros(x.shape[0], dtype=torch.bool)]
    done = 0
    while done < steps:
        states = rollout(model, x, min(chunk, steps - done), **kw)
        for prev, cur in zip(states[:-1], states[1:]):
            mse.append(rgba_mse(cur, target))
            mass.append(alpha_mass(cur))
            change.append(step_change(cur, prev))
            viable.append(is_viable(cur, prev, ref_mass))
        x = states[-1]
        done += len(states) - 1
    return x, {"mse": torch.stack(mse), "mass": torch.stack(mass), "change": torch.stack(change),
               "viable": torch.stack(viable)}


def recovery_step(mse: torch.Tensor) -> list[int | None]:
    """Steps after the damage until each sample is back near its pre-damage error.

    mse: [T, n], where row 0 is the error just *before* the damage and row 1 just
    after it. Returns one value per sample, None if it never recovers.
    """
    before, after = mse[0], mse[1]
    threshold = before + RECOVERED * (after - before)
    result = []
    for i in range(mse.shape[1]):
        ok = (mse[1:, i] <= threshold[i]).nonzero()
        result.append(int(ok[0]) if len(ok) else None)
    return result


def interpolate(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Points on the straight line from a to b: t = 0 gives a, t = 1 gives b.

    a, b: [D], t: [m]  ->  [m, D], one mixed genome per value of t.
    """
    t = t.view(-1, 1)
    return (1 - t) * a + t * b
