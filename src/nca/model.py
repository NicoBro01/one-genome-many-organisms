"""The Neural Cellular Automaton: cell state, seed, perception and alive mask.

Every pixel of the grid is a cell described by CHANNELS numbers:
    channels 0-2 : RGB colour (premultiplied by alpha, like the targets)
    channel  3   : alpha, i.e. "how alive" the cell is
    channels 4-15: hidden channels, free for the network to use as the cell's
                   internal "chemistry" (signals passed between cells)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 16
ALIVE_THRESHOLD = 0.1  # a cell with alpha above this value is "mature"

# ------------------------------------------------------------------ the seed


def make_seed(n: int, size: int = 72, channels: int = CHANNELS) -> torch.Tensor:
    """Create n starting states: an empty grid with a single living cell in the centre.

    The centre cell has alpha and all hidden channels set to 1, and no colour
    (RGB = 0). Its non-zero hidden channels give the rule something to react to:
    an all-zero grid would look the same everywhere and nothing could start.
    """
    x = torch.zeros(n, channels, size, size)
    x[:, 3:, size // 2, size // 2] = 1.0
    return x


# ------------------------------------------------------------------ perception

# Sobel filter: estimates how a value changes from left to right.
# Cross-correlation with it computes (right column - left column), weighting
# the middle row twice. Dividing by 8 makes the result equal to the slope:
# on a ramp that grows by s per cell, the output is exactly s.
SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0]]) / 8.0
SOBEL_Y = SOBEL_X.T  # the same filter rotated: change from top to bottom
IDENTITY = torch.tensor([[0.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0],
                         [0.0, 0.0, 0.0]])  # "look at yourself": copies the centre value


def perceive(x: torch.Tensor) -> torch.Tensor:
    """What each cell perceives of its 3x3 neighbourhood.

    For every channel separately (depthwise), three fixed filters are applied:
    identity (the cell's own value), Sobel-x and Sobel-y (the local gradients).

    Input:  [n, C, H, W]
    Output: [n, 3C, H, W], laid out as [identity (C) | Sobel-x (C) | Sobel-y (C)]
    """
    n, c, h, w = x.shape
    # The 3 filters, repeated once per channel: [3C, 1, 3, 3].
    filters = torch.stack([IDENTITY, SOBEL_X, SOBEL_Y]).repeat(c, 1, 1).unsqueeze(1)
    filters = filters.to(x.device, x.dtype)

    # Depthwise convolution: groups=c splits the input into c groups of one
    # channel each, and gives every group its own 3 filters. So channel k is
    # convolved only with filters 3k, 3k+1, 3k+2 and channels never mix.
    # (Doing it in one grouped call is ~4x faster on the GPU than looping or
    # reshaping every channel into a separate image.)
    y = F.conv2d(x, filters, padding=1, groups=c)  # [n, 3C, H, W], order: c0_id, c0_sx, c0_sy, c1_id, ...

    # Reorder from "grouped by channel" to "grouped by filter":
    # [identity (C) | Sobel-x (C) | Sobel-y (C)].
    return y.view(n, c, 3, h, w).transpose(1, 2).reshape(n, 3 * c, h, w)


# ------------------------------------------------------------------ alive mask


def alive_mask(x: torch.Tensor) -> torch.Tensor:
    """Which cells are allowed to live: those with a mature cell (alpha > threshold)
    within their 3x3 neighbourhood (themselves included).

    max_pool2d with a 3x3 window replaces each alpha with the largest alpha among
    the cell and its 8 neighbours, so a cell next to a mature one counts as alive:
    this is how the organism can grow into empty space, one cell per step.

    Input: [n, C, H, W]  ->  Output: boolean [n, 1, H, W]
    """
    alpha = x[:, 3:4]
    return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > ALIVE_THRESHOLD


# ------------------------------------------------------------------ the genome

VARIANTS = ("none", "global", "seed")  # how the genome reaches the cells ("none": no genome)
GENOME_START = 4  # "seed": the genome takes hidden channels 4 : 4 + D


def broadcast_genome(g: torch.Tensor, size: int) -> torch.Tensor:
    """Give every cell of the grid a copy of its organism's genome.

    g: [n, D] -> [n, D, size, size]. expand() does not copy the numbers in memory:
    every cell points at the same D values.

    The model takes a map (one genome per cell) rather than one genome per organism,
    so that later a grid can also hold cells with different genomes (chimeras).
    """
    n, d = g.shape
    return g.view(n, d, 1, 1).expand(n, d, size, size)


# ------------------------------------------------------------------ the update rule


class NCA(nn.Module):
    """A Neural Cellular Automaton: one small network shared by every cell.

    At each step every cell perceives its neighbourhood (48 numbers), the rule
    turns that into a change of its own state (16 numbers), a random half of the
    cells apply the change, and cells left without mature neighbours die.

    Variants:
        "none"  : no genome; the rule only sees the perception (48 inputs).
        "global": every cell also reads its organism's genome, D learned numbers that
                  come from outside and never change during growth (48 + D inputs).
        "seed"  : the genome is written only in the hidden channels of the seed cell. The
                  rule sees no extra input: to build the right organism, the cells must
                  learn to pass the information on as they multiply (inheritance).
    """

    def __init__(self, channels: int = CHANNELS, hidden: int = 128, fire_rate: float = 0.5,
                 variant: str = "none", num_genomes: int = 0, genome_dim: int = 8):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
        if variant != "none" and num_genomes < 1:
            raise ValueError(f"variant {variant!r} needs num_genomes >= 1")
        if variant == "seed" and genome_dim > channels - GENOME_START:
            raise ValueError(f"genome_dim {genome_dim} does not fit in the "
                             f"{channels - GENOME_START} hidden channels")
        self.channels = channels
        self.fire_rate = fire_rate
        self.variant = variant
        inputs = 3 * channels + (genome_dim if variant == "global" else 0)

        # The rule is a tiny 2-layer network applied to every cell independently.
        # A 1x1 convolution is exactly that: it looks at one cell at a time (no
        # neighbours) and applies the same weights everywhere on the grid.
        self.rule = nn.Sequential(
            nn.Conv2d(inputs, hidden, kernel_size=1),                     # 48 (+ D) -> 128
            nn.ReLU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),       # 128 -> 16
        )

        # Zero-initialise the last layer: before training the rule outputs 0, so
        # the automaton starts by "doing nothing" and training only has to add
        # useful changes, instead of first undoing random chaos.
        nn.init.zeros_(self.rule[-1].weight)

        # The genomes: a table with one row of D numbers per organism. nn.Embedding is
        # just that table, stored as a parameter: it starts random (normal, std 1) and
        # is trained by the same gradients as the rule.
        if variant != "none":
            self.genomes = nn.Embedding(num_genomes, genome_dim)

    def genome(self, k: torch.Tensor) -> torch.Tensor:
        """The genomes of organisms k: [n] integers -> [n, D]."""
        return self.genomes(k)

    def make_seed(self, g: torch.Tensor, size: int = 72) -> torch.Tensor:
        """One seed for each genome in g: [n, D] -> [n, C, size, size], on the device of g.

        "seed": the centre cell carries the genome in channels 4 : 4 + D; the remaining
        hidden channels stay 1. Gradients flow from the seed back to g, which is how the
        genomes are learned. "global": the standard seed, the same for every genome.
        """
        x = make_seed(len(g), size, self.channels).to(g.device)
        if self.variant == "seed":
            x[:, GENOME_START:GENOME_START + g.shape[1], size // 2, size // 2] = g
        return x

    def genome_map(self, g: torch.Tensor, size: int = 72) -> torch.Tensor | None:
        """What step() needs besides the state: the genome of every cell for "global",
        None for "seed", where the state already contains everything."""
        return broadcast_genome(g, size) if self.variant == "global" else None

    def step(self, x: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        """One update of the whole grid. x: [n, C, H, W] -> [n, C, H, W].

        g: [n, D, H, W], the genome read by each cell (see broadcast_genome); required
        by the "global" variant and refused by the others.
        """
        if self.variant == "global" and g is None:
            raise ValueError('the "global" variant needs a genome map g')
        if self.variant != "global" and g is not None:
            raise ValueError(f"the {self.variant!r} variant takes no genome map: g must be None")
        pre_alive = alive_mask(x)

        # 1. Perceive and decide: dx is how much each cell wants to change.
        y = perceive(x)
        if g is not None:
            y = torch.cat([y, g], dim=1)  # [n, 3C + D, H, W]: the genome as extra inputs
        dx = self.rule(y)

        # 2. Stochastic update: each cell flips a coin and applies dx only with
        #    probability fire_rate. One coin per cell (shape [n, 1, H, W]), shared
        #    by all its channels, so a cell updates either completely or not at all.
        fire = torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) < self.fire_rate
        x = x + dx * fire

        # 3. Alive masking: a cell survives only if it had a mature neighbour
        #    before AND after the update. Everything else is reset to empty (0).
        post_alive = alive_mask(x)
        return x * (pre_alive & post_alive)

    def forward(self, x: torch.Tensor, steps: int, g: torch.Tensor | None = None) -> torch.Tensor:
        """Run the automaton for a number of steps (the genome g stays the same throughout)."""
        for _ in range(steps):
            x = self.step(x, g)
        return x


# ------------------------------------------------------------------ evaluation


@torch.no_grad()
def rollout(model: NCA, x: torch.Tensor, steps: int, every: int = 1, **kw) -> list[torch.Tensor]:
    """Run the automaton only to *look* at it, keeping a snapshot every `every` steps.

    Returns the states at steps 0, every, 2*every, ..., steps (copied to the CPU).
    Extra keyword arguments are passed on to model.step (e.g. g=... for genomes).

    @torch.no_grad() switches off gradient tracking for the whole function. During
    training PyTorch must remember every intermediate state to backpropagate through
    them; here we never backpropagate, so remembering them would only fill the memory:
    1000 steps would mean 1000 copies of the grid plus the network activations.
    """
    states = [x.cpu()]
    for t in range(1, steps + 1):
        x = model.step(x, **kw)
        if t % every == 0:
            states.append(x.cpu())
    return states
