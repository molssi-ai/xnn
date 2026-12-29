"""Building blocks shared by the Equiformer models (Equiformer and EquiformerV2).

* :class:`GraphDropPath`, stochastic depth per structure;
* :class:`SmoothLeakyReLU`, the activation of the attention logits.
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies
# the annotations that TorchScript needs to resolve.
from typing import List

import torch
from torch import Tensor, nn


class GraphDropPath(nn.Module):
    """Stochastic depth per structure: drop a residual branch for whole structures.

    Parameters
    ----------
    drop_prob : float
        Probability of dropping the branch of a structure during training.
    """

    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
        """Scale ``x`` (atoms on dim 0) by a kept-and-rescaled mask of its structure."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = torch.floor(keep + torch.rand(num_graphs, dtype=x.dtype, device=x.device)) / keep
        shape: List[int] = [x.shape[0]] + [1] * (x.dim() - 1)
        return x * mask[batch].reshape(shape)


class SmoothLeakyReLU(nn.Module):
    """``(1 + a) / 2 x + (1 - a) / 2 x (2 sigmoid(x) - 1)``, a smooth leaky ReLU of slope ``a``.

    Parameters
    ----------
    negative_slope : float, optional
        The slope ``a`` for large negative inputs, by default 0.2.
    """

    def __init__(self, negative_slope: float = 0.2):
        super().__init__()
        self.alpha = float(negative_slope)

    def forward(self, x: Tensor) -> Tensor:
        return (0.5 * (1.0 + self.alpha)) * x + (0.5 * (1.0 - self.alpha)) * x * (
            2.0 * torch.sigmoid(x) - 1.0)
