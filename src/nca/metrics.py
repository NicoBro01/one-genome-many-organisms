"""Numbers that describe an NCA state: how close to a target, how much is alive, is it stable.

Every function works on a batch of states x [n, C, H, W] and returns one value per
state (a tensor [n]), so a whole batch of rollouts is measured at once.
"""

import torch


def rgba_mse(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the visible channels (RGBA) and a target.

    target is either one image [4, H, W], compared with every state, or one image
    per state [n, 4, H, W]. Returns [n].
    """
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def alpha_mass(x: torch.Tensor) -> torch.Tensor:
    """How much "organism" there is: the sum of alpha over the grid. Returns [n].

    A fully opaque cell counts 1, a half-transparent one 0.5. Alpha is clamped to
    [0, 1] so a few cells with alpha slightly above 1 do not inflate the count.
    """
    return x[:, 3].clamp(0.0, 1.0).sum(dim=(1, 2))


def step_change(x: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
    """How much the visible pattern changed in one step: mean |RGBA difference|. Returns [n].

    A stable organism still changes a little (half of the cells update at random
    every step), but much less than one that is growing, dying or exploding.
    """
    return (x[:, :4] - x_prev[:, :4]).abs().mean(dim=(1, 2, 3))


# Viability thresholds, chosen from the baseline runs (experiments/eval_baseline.py,
# figures/baseline_mass.png and figures/baseline_change.png, 8 lizards x 1000 steps):
#
# MASS_RANGE is relative to the mass of the reference target, because the four emoji
# have very different masses (lizard 427, butterfly 659, octopus 728, mushroom 917):
# an absolute range could not tell a swollen lizard (640) from a healthy butterfly.
# Stable models end at 0.99-1.00x the target mass, a dead grid at 0, and the
# growing-only model swells to 1.2-1.7x by step 1000. 0.5-1.5x keeps every healthy
# organism with a wide margin, rejects death and the most extreme overgrowth, and
# does not call "dead" a stable organism that is simply smaller or larger (mutants).
#
# MAX_CHANGE separates "settled" from "still moving". After step 300 the stable
# models change by at most ~1.5e-5 per step (persistent even freezes at ~3e-8),
# while the growing-only model never drops below ~1.7e-4. 1e-4 sits in this gap:
# ~7x above the stable models, ~2x below the unstable one.
#
# Viability answers "is it alive and stable?", not "is it correct?": correctness
# is measured separately by rgba_mse and nearest_target.
MASS_RANGE = (0.5, 1.5)
MAX_CHANGE = 1e-4


def is_viable(x: torch.Tensor, x_prev: torch.Tensor, ref_mass: torch.Tensor | float,
              mass_range: tuple[float, float] = MASS_RANGE,
              max_change: float = MAX_CHANGE) -> torch.Tensor:
    """Is the pattern still a living, stable organism? Returns a boolean tensor [n].

    Viable = its alpha mass is between mass_range[0] and mass_range[1] times ref_mass
    (the mass of the reference target: one number, or one per state), AND it changes
    by at most max_change per step. x_prev is the state one step before x.
    """
    ratio = alpha_mass(x) / ref_mass
    lo, hi = mass_range
    return (ratio >= lo) & (ratio <= hi) & (step_change(x, x_prev) <= max_change)


def nearest_target(x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """For each state, the index of the closest target (smallest RGBA MSE).

    x: [n, C, H, W], targets: [K, 4, H, W]  ->  LongTensor [n] with values in 0..K-1.
    """
    # errors[i, k] = MSE between state i and target k, computed by broadcasting:
    # [n, 1, 4, H, W] - [1, K, 4, H, W] -> [n, K, 4, H, W] -> mean over the last 3 dims.
    errors = ((x[:, None, :4] - targets[None]) ** 2).mean(dim=(2, 3, 4))
    return errors.argmin(dim=1)
