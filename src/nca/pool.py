"""The sample pool: a memory of states the NCA itself has produced during training.

Without a pool, every training rollout starts from a fresh seed, so the NCA only
learns what to do during steps 0-96. With a pool, a rollout often starts from a
state that has already been grown (and re-grown) many times: the NCA must then
learn to *keep* the pattern, not only to reach it.
"""

import torch


class SamplePool:
    """A fixed-size collection of NCA states [N, C, H, W] to train from.

    Training repeatedly does:
        idx, x = pool.sample(batch)   # take some states out (a copy)
        x = ...run the NCA on x...
        pool.commit(idx, x)           # put the results back in the same slots
    """

    def __init__(self, x: torch.Tensor):
        self.x = x

    def __len__(self) -> int:
        return self.x.shape[0]

    def sample(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick `batch` different entries at random. Returns (their indices, a copy of them)."""
        # randperm shuffles 0..N-1; taking the first `batch` gives distinct indices.
        idx = torch.randperm(len(self))[:batch].to(self.x.device)
        return idx, self.x[idx]  # indexing with a tensor of indices makes a copy

    def commit(self, idx: torch.Tensor, x: torch.Tensor) -> None:
        """Write states back into the pool, in the slots they were sampled from."""
        self.x[idx] = x.detach()  # detach: the pool stores plain numbers, never gradients
