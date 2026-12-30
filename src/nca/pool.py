"""The sample pool: a memory of states the NCA itself has produced during training.

Without a pool, every training rollout starts from a fresh seed, so the NCA only
learns what to do during steps 0-96. With a pool, a rollout often starts from a
state that has already been grown (and re-grown) many times: the NCA must then
learn to *keep* the pattern, not only to reach it.

damage() (Day 8) erases a random disc from a state: training on damaged states
teaches the NCA to regrow missing parts.
"""

import torch


class SamplePool:
    """A fixed-size collection of NCA states [N, C, H, W] to train from.

    Each entry also has a label: the index k of the target it must become
    (with a single target every label is 0).

    Training repeatedly does:
        idx, x, labels = pool.sample(batch)   # take some states out (a copy)
        x = ...run the NCA on x...
        pool.commit(idx, x, labels)           # put the results back in the same slots
    """

    def __init__(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        self.x = x
        if labels is None:
            labels = torch.zeros(x.shape[0], dtype=torch.long)
        self.labels = labels.to(x.device)

    def __len__(self) -> int:
        return self.x.shape[0]

    def sample(self, batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pick `batch` different entries at random.

        Returns (their indices, a copy of the states, their labels).
        """
        # randperm shuffles 0..N-1; taking the first `batch` gives distinct indices.
        idx = torch.randperm(len(self))[:batch].to(self.x.device)
        return idx, self.x[idx], self.labels[idx]  # indexing with a tensor of indices makes a copy

    def commit(self, idx: torch.Tensor, x: torch.Tensor, labels: torch.Tensor | None = None) -> None:
        """Write states (and, if given, their labels) back into the slots they came from.

        Labels can change: the slot whose state was replaced by a new seed may now
        hold a different organism.
        """
        self.x[idx] = x.detach()  # detach: the pool stores plain numbers, never gradients
        if labels is not None:
            self.labels[idx] = labels


def damage(x: torch.Tensor, radius_range: tuple[float, float] = (0.1, 0.4),
           generator: torch.Generator | None = None) -> torch.Tensor:
    """Erase one random disc from each state of x [n, C, H, W]. Returns a new tensor.

    Positions are measured on a grid running from -1 to 1 in both directions
    (so 1 = half the grid = 36 cells on a 72x72 grid):
      - the centre of the disc is uniform in [-0.5, 0.5], i.e. in the middle half
        of the grid, where the organism is;
      - the radius is uniform in radius_range: (0.1, 0.4) = from 3.6 to 14.4 cells.
    Inside the disc every channel (colour, alpha and hidden) is set to 0: the cells
    there are dead, exactly as if they had never grown.
    """
    n, _, h, w = x.shape
    # Random numbers are drawn on the CPU (with `generator` if given, so tests are repeatable).
    centre = torch.rand(n, 2, generator=generator) - 0.5   # [n, 2] in [-0.5, 0.5]
    lo, hi = radius_range
    radius = lo + (hi - lo) * torch.rand(n, generator=generator)   # [n]

    # Coordinates of every cell on the [-1, 1] grid: ys is [h, 1], xs is [1, w].
    ys = torch.linspace(-1.0, 1.0, h).view(h, 1)
    xs = torch.linspace(-1.0, 1.0, w).view(1, w)
    # Squared distance of every cell from each disc centre (broadcasting): [n, h, w].
    dist2 = (xs - centre[:, 0].view(n, 1, 1)) ** 2 + (ys - centre[:, 1].view(n, 1, 1)) ** 2
    inside = dist2 < radius.view(n, 1, 1) ** 2

    keep = (~inside).unsqueeze(1).to(x.device, x.dtype)  # [n, 1, h, w]: 1 = keep, 0 = erase
    return x * keep
