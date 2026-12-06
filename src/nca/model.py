"""The Neural Cellular Automaton: cell state, seed, perception and alive mask.

Every pixel of the grid is a cell described by CHANNELS numbers:
    channels 0-2 : RGB colour (premultiplied by alpha, like the targets)
    channel  3   : alpha, i.e. "how alive" the cell is
    channels 4-15: hidden channels, free for the network to use as the cell's
                   internal "chemistry" (signals passed between cells)
"""

import torch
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
    filters = torch.stack([IDENTITY, SOBEL_X, SOBEL_Y])        # [3, 3, 3]
    filters = filters.to(x.device, x.dtype).unsqueeze(1)       # [3, 1, 3, 3]: 3 filters, 1 input channel

    # Depthwise trick: treat every channel of every sample as its own 1-channel
    # image, so the same 3 filters are applied to each channel independently.
    y = F.conv2d(x.reshape(n * c, 1, h, w), filters, padding=1)  # [n*C, 3, H, W]

    # Back to one row per sample, then group by filter instead of by channel.
    y = y.reshape(n, c, 3, h, w).transpose(1, 2)                 # [n, 3, C, H, W]
    return y.reshape(n, 3 * c, h, w)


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
