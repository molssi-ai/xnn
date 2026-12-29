"""Mixture of linear experts: linear maps whose weights are combined per structure.

A mixture of linear experts computes ``y = sum_k a_k (W_k x)``. The coefficients
``a_k`` depend on the structure only, so the sum moves onto the weights,
``y = (sum_k a_k W_k) x``: one linear map per structure (Wood et al.,
arXiv:2506.23971, eqs. 1 and 2). For a fixed structure the combined weights can be
stored as a plain linear layer (:meth:`MoLELinear.merged`).
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies
# the annotations that TorchScript needs to resolve.
import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MoLELinear(nn.Module):
    """A linear layer with ``num_experts`` weight matrices and one shared bias.

    Parameters
    ----------
    in_features, out_features : int
        Channels.
    bias : bool
        Add a bias, shared by the experts.
    num_experts : int
        Number of weight matrices ``K``.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool, num_experts: int):
        super().__init__()
        self.in_features, self.out_features, self.num_experts = in_features, out_features, num_experts
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound)) if bias else None

    def combine(self, coefficients: Tensor) -> Tensor:
        """The summed weights ``(B, C_out, C_in)`` of every structure for coefficients ``(B, K)``."""
        weight = coefficients @ self.weight.reshape(self.num_experts, -1)
        return weight.view(-1, self.out_features, self.in_features)

    def combined(self, coefficients: Tensor) -> Tensor:
        """The matrices that act on the inputs, one per structure: the summed weights."""
        return self.combine(coefficients)

    def forward(self, x: Tensor, routing: Optional[Tuple[Tensor, List[int]]]) -> Tensor:
        """Map ``(E, ..., C_in)`` to ``(E, ..., C_out)``.

        Parameters
        ----------
        x : Tensor
            The inputs, the rows of one structure after those of another.
        routing : tuple of Tensor and list of int
            The coefficients ``(B, K)`` and the number of rows of every structure.
        """
        assert routing is not None
        coefficients, sizes = routing
        weight = self.combined(coefficients)
        if len(sizes) == 1:
            return F.linear(x, weight[0], self.bias)
        return torch.cat([F.linear(part, weight[k], self.bias)
                          for k, part in enumerate(torch.split(x, sizes))])

    @torch.no_grad()
    def merged(self, coefficients: Tensor) -> nn.Linear:
        """The plain linear layer of one structure with coefficients ``(1, K)``."""
        out = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None,
                        device=self.weight.device, dtype=self.weight.dtype)
        out.weight.copy_(self.combined(coefficients)[0])
        if self.bias is not None:
            out.bias.copy_(self.bias)
        return out


def make_linear(in_features: int, out_features: int, bias: bool, num_experts: int = 0) -> nn.Module:
    """A :class:`torch.nn.Linear`, or a :class:`MoLELinear` when ``num_experts`` is positive."""
    if num_experts > 0:
        return MoLELinear(in_features, out_features, bias, num_experts)
    return nn.Linear(in_features, out_features, bias=bias)
