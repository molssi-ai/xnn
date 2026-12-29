"""eSCN building blocks: equivariant layers on spherical-harmonic features and SO(2) convolutions in edge frames.

Shared by the models built on the convolutions of Passaro & Zitnick, "Reducing
SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs", ICML 2023
(arXiv:2302.03655): EquiformerV2 and UMA. Features are ``(N, (L + 1)^2, C)``
tensors in the e3nn order. A rotation takes every edge direction onto the y axis,
where the convolution with the edge harmonics is a linear map per order ``m``.

* :class:`EdgeFrames`, :class:`EdgeRotations`: the Wigner matrices of the edges
  and the rotations into and out of their frames;
* :class:`SO2Convolution`, :class:`SO3Linear`, :class:`RadialMLP`: the linear maps;
* :class:`S2Grid`, :class:`GateActivation`, :class:`SeparableS2Activation`: activations;
* :func:`make_norm`: the equivariant normalizations.
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies
# the annotations that TorchScript needs to resolve.
import math
from functools import lru_cache
from typing import Final, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .constants import register_constant
from .mole import MoLELinear, make_linear
from .multilinear import add_optional as _add
from .multilinear import multilinear
from .ops import gather_rows, scatter_sum

NORMS = ("layer_norm_sh", "layer_norm", "rms_norm_sh")


class RadialMLP(nn.Module):
    """The radial function: linear layers, each but the last followed by layer norm and SiLU.

    Parameters
    ----------
    channels : list of int
        Widths ``[n_in, hidden..., n_out]``.

    Attributes
    ----------
    net : torch.nn.Sequential
        ``Linear, LayerNorm, SiLU, ..., Linear``.
    """

    def __init__(self, channels: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        for k in range(1, len(channels)):
            layers.append(nn.Linear(channels[k - 1], channels[k]))
            if k < len(channels) - 1:
                layers.append(nn.LayerNorm(channels[k]))
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(E, n_in)`` edge scalars to ``(E, n_out)``."""
        return self.net(x)


def edge_orders(lmax: int, mmax: int) -> List[int]:
    """``min(l, mmax)`` for every degree: the orders kept in the edge frame."""
    return [min(l, mmax) for l in range(lmax + 1)]


def reduced_index(lmax: int, mmax: int) -> List[int]:
    """Positions of the coefficients with ``|m| <= mmax`` in the full ``(lmax + 1)^2`` layout."""
    return [l * l + l + m for l, mm in enumerate(edge_orders(lmax, mmax)) for m in range(-mm, mm + 1)]


def m_primary_order(lmax: int, mmax: int) -> List[int]:
    """The reduced coefficients reordered by order: ``m = 0`` for every degree, then ``+m`` and ``-m``."""
    offsets, start = [], 0
    for mm in edge_orders(lmax, mmax):
        offsets.append(start + mm)          # position of m = 0 in each degree block
        start += 2 * mm + 1
    order = [offsets[l] for l in range(lmax + 1)]
    for m in range(1, mmax + 1):
        order += [offsets[l] + m for l in range(m, lmax + 1)]
        order += [offsets[l] - m for l in range(m, lmax + 1)]
    return order


@lru_cache(maxsize=None)
def _s2_grid_float64(lmax: int, mmax: int, res_beta: int, res_alpha: int,
                     normalization: str) -> Tuple[Tensor, Tensor]:
    """The matrices from the reduced coefficients to sphere samples and back, float64 ``(P, n)``."""
    from e3nn.o3 import FromS2Grid, ToS2Grid
    # e3nn builds parts of the grid in the default dtype: float64 here, whatever the
    # caller's default, since the result is cached for every later build
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        to_grid = ToS2Grid(lmax, (res_beta, res_alpha), normalization=normalization, dtype=torch.float64)
        from_grid = FromS2Grid((res_beta, res_alpha), lmax, normalization=normalization,
                               dtype=torch.float64)
    finally:
        torch.set_default_dtype(previous)
    to_mat = torch.einsum("mbi,am->bai", to_grid.shb, to_grid.sha)
    from_mat = torch.einsum("am,mbi->bai", from_grid.sha, from_grid.shb)
    for l in range(mmax + 1, lmax + 1):
        # the degrees cut to |m| <= mmax keep the variance of the full degree
        scale = math.sqrt((2 * l + 1) / (2 * mmax + 1))
        to_mat[:, :, l * l:(l + 1) * (l + 1)] *= scale
        from_mat[:, :, l * l:(l + 1) * (l + 1)] *= scale
    idx = torch.tensor(reduced_index(lmax, mmax))
    to_mat = to_mat[:, :, idx].reshape(res_beta * res_alpha, -1)
    from_mat = from_mat[:, :, idx].reshape(res_beta * res_alpha, -1)
    return to_mat, from_mat


def grid_resolution(lmax: int, mmax: int, resolution: Optional[int]) -> Tuple[int, int]:
    """Samples in latitude and longitude: ``resolution`` for both, or the reference's minimum."""
    if resolution is not None:
        return int(resolution), int(resolution)
    return 2 * (lmax + 1), (2 * (mmax + 1) + 1 if lmax == mmax else 2 * mmax + 1)


class S2Grid(nn.Module):
    """Projection of ``(B, n, C)`` coefficients onto sphere samples ``(P, B, C)`` and back.

    The samples are laid out sample-major, so that each projection is one
    matrix product over all ``B * C`` columns (instead of ``B`` small ones)
    and the channel-wise maps applied on the grid see a contiguous tensor.

    Parameters
    ----------
    lmax, mmax : int
        The degrees and the orders kept (``mmax < lmax`` for edge-frame features).
    resolution : int, optional
        Samples in each angle; by default the smallest exact resolution.
    normalization : str, optional
        The e3nn normalization of the samples, ``"component"`` (default) or ``"integral"``.
    """

    def __init__(self, lmax: int, mmax: int, resolution: Optional[int] = None,
                 normalization: str = "component"):
        super().__init__()
        to_mat, from_mat = _s2_grid_float64(lmax, mmax, *grid_resolution(lmax, mmax, resolution),
                                            normalization)
        register_constant(self, "to_grid_mat", to_mat, persistent=False)
        register_constant(self, "from_grid_mat", from_mat, persistent=False)

    def to_grid(self, x: Tensor) -> Tensor:
        """``(B, n, C)`` coefficients to ``(P, B, C)`` samples."""
        b, n, c = x.shape
        y = torch.mm(self.to_grid_mat, x.transpose(0, 1).reshape(n, b * c))
        return y.view(self.to_grid_mat.shape[0], b, c)

    def from_grid(self, x: Tensor) -> Tensor:
        """``(P, B, C)`` samples to ``(B, n, C)`` coefficients (a transposed view)."""
        p, b, c = x.shape
        y = torch.mm(self.from_grid_mat.transpose(0, 1), x.reshape(p, b * c))
        return y.view(self.from_grid_mat.shape[1], b, c).transpose(0, 1)

    def forward(self, x: Tensor) -> Tensor:
        """SiLU applied pointwise on the sphere."""
        return self.from_grid(F.silu(self.to_grid(x)))


def edge_rotation(vec: Tensor) -> Tensor:
    """The minimal rotation taking each edge direction onto the y axis, ``(E, 3, 3)``.

    ``R = c I + [v]_x + v v^T / (1 + c)`` with ``c = n_y`` and ``v = n x e_y``, singular at
    ``n = -e_y``. Directions within 0.01 of that pole are first turned by pi about x, which is
    smooth there. The model does not depend on the roll about the edge that this changes (up to
    the sphere sampling), so its derivatives stay exact for edges along the pole as well.

    Parameters
    ----------
    vec : Tensor
        Edge vectors ``(E, 3)``.

    Returns
    -------
    Tensor
        Rotation matrices with ``R n = e_y``.
    """
    n = vec / torch.linalg.norm(vec, dim=-1, keepdim=True)
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    s2 = x * x + z * z
    near_axis = s2 < 1e-4
    pole = (y < 0) & near_axis
    # at the pole: the rotation of (x, -y, -z), times diag(1, -1, -1)
    sign = torch.where(pole, -torch.ones_like(y), torch.ones_like(y))
    # 1 / (1 + c), evaluated without cancellation on both hemispheres
    k = torch.where((y >= 0) | pole, 1.0 / (1.0 + sign * y),
                    (1.0 - y) / torch.where(near_axis, torch.ones_like(s2), s2))
    return torch.stack([sign * y + z * z * k, -sign * x, -x * z * k,
                        x, y, z,
                        -sign * x * z * k, -z, y + sign * x * x * k], dim=-1).reshape(-1, 3, 3)


class EdgeFrames(nn.Module):
    """Wigner-D blocks of the edge rotations, degree by degree, from Clebsch-Gordan recursion.

    ``D^1`` is the rotation in the e3nn basis of degree 1 and
    ``D^l = C_l (D^(l-1) (x) D^1) C_l^T`` with the coupling coefficients of
    ``(l - 1) x 1 -> l``: polynomial in the rotation, so it is differentiable
    everywhere the rotation is.

    Parameters
    ----------
    lmax : int
        Highest degree.
    """

    lmax: Final[int]
    cg_starts: Final[List[int]]

    def __init__(self, lmax: int):
        super().__init__()
        from e3nn import o3
        self.lmax = lmax
        axes = torch.eye(3, dtype=torch.float64)
        basis = o3.spherical_harmonics(1, axes, normalize=True, normalization="norm").T
        register_constant(self, "basis", basis)
        # D^1 and D^2 as one product with a table: batches of 3 x 3 products are slow on a GPU
        register_constant(self, "first", torch.einsum("ai,bj->ijab", basis, basis).reshape(9, 9), persistent=False)
        second = torch.zeros(0, dtype=torch.float64)
        blocks, starts = [], [0, 0, 0]
        for l in range(2, lmax + 1):
            c = o3.wigner_3j(l - 1, 1, l, dtype=torch.float64).permute(2, 0, 1) * math.sqrt(2 * l + 1)
            if l == 2:
                second = torch.einsum("aij,bkm->ikjmab", c, c).reshape(81, 25)
            blocks.append(c.reshape(-1))
            starts.append(starts[-1] + c.numel())
        self.cg_starts = starts
        flat = torch.cat(blocks) if blocks else torch.zeros(0, dtype=torch.float64)
        register_constant(self, "cg", flat)
        register_constant(self, "second", second, persistent=False)

    def forward(self, vec: Tensor) -> List[Tensor]:
        """The blocks ``D^l(R)`` of shape ``(E, 2l + 1, 2l + 1)``, ``l = 0 .. lmax``, with ``R n = e_y``."""
        rot = edge_rotation(vec)
        d1 = (rot.reshape(-1, 9) @ self.first).view(-1, 3, 3)
        out: List[Tensor] = [torch.ones_like(rot[:, :1, :1])]
        if self.lmax >= 1:
            out.append(d1)
        prev = d1
        for l in range(2, self.lmax + 1):
            if l == 2:
                pairs = d1.reshape(-1, 9, 1) * d1.reshape(-1, 1, 9)
                prev = (pairs.view(-1, 81) @ self.second).view(-1, 5, 5)
                out.append(prev)
                continue
            c = self.cg.narrow(0, self.cg_starts[l], self.cg_starts[l + 1] - self.cg_starts[l])
            c = c.view(2 * l + 1, 2 * l - 1, 3)
            t = torch.einsum("aij,eik->eajk", c, prev)
            t = torch.einsum("eajk,ejm->eakm", t, d1)
            prev = torch.einsum("eakm,bkm->eab", t, c)
            out.append(prev)
        return out


def select_coefficients(x: Tensor, index: Tensor) -> Tensor:
    """``x.index_select(1, index)``; in compiled code an indexing with the same values, since the
    compiler cannot trace the second derivative of ``index_select``."""
    if not torch.jit.is_scripting() and _compiling():
        return x[:, index]
    return x.index_select(1, index)


@torch.jit.unused
def _compiling() -> bool:
    return torch.compiler.is_compiling()


class SO3Linear(nn.Module):
    """Linear map per degree of ``(N, (L + 1)^2, C_in)`` features, with a bias on degree 0.

    Parameters
    ----------
    in_features, out_features : int
        Channels.
    lmax : int
        Highest degree.
    """

    def __init__(self, in_features: int, out_features: int, lmax: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(lmax + 1, out_features, in_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(out_features))
        degree = [l for l in range(lmax + 1) for _ in range(2 * l + 1)]
        self.register_buffer("expand_index", torch.tensor(degree), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        out = torch.einsum("bmi,moi->bmo", x, self.weight.index_select(0, self.expand_index))
        return torch.cat([out.narrow(1, 0, 1) + self.bias, out.narrow(1, 1, out.shape[1] - 1)], dim=1)


def so2_weight(weight: Tensor) -> Tensor:
    """The matrix ``[[W_r, -W_i], [W_i, W_r]]`` acting on ``(x_+m | x_-m)``, from ``[W_r | W_i]`` stacked in rows."""
    parts = torch.split(weight, weight.shape[-2] // 2, dim=-2)
    return torch.cat([torch.cat([parts[0], -parts[1]], dim=-1), torch.cat([parts[1], parts[0]], dim=-1)], dim=-2)


class _SO2Linear(nn.Linear):
    """The SO(2) linear map ``(E, 2 C_in)`` to ``(E, 2 C_out)`` of one order, with the weight ``[W_r | W_i]``."""

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, so2_weight(self.weight))


class _SO2MoLELinear(MoLELinear):
    """:class:`_SO2Linear` with linear experts."""

    def combined(self, coefficients: Tensor) -> Tensor:
        return so2_weight(self.combine(coefficients))

    @torch.no_grad()
    def merged(self, coefficients: Tensor) -> nn.Linear:
        out = _SO2Linear(self.in_features, self.out_features, bias=False, device=self.weight.device,
                         dtype=self.weight.dtype)
        out.weight.copy_(self.combine(coefficients)[0])
        return out


class _SO2mConvolution(nn.Module):
    """The SO(2) linear map of the ``+m`` and ``-m`` coefficients of one order ``m > 0``."""

    def __init__(self, in_features: int, out_features: int, num_experts: int = 0):
        super().__init__()
        if num_experts > 0:
            self.fc = _SO2MoLELinear(in_features, 2 * out_features, False, num_experts)
        else:
            self.fc = _SO2Linear(in_features, 2 * out_features, bias=False)
        with torch.no_grad():
            self.fc.weight.mul_(1.0 / math.sqrt(2.0))


class SO2Convolution(nn.Module):
    """eSCN convolution in the edge frame: one linear map per order ``m``, mixing ``+m`` and ``-m``.

    ``m = 0`` is a plain linear map (with bias); for ``m > 0`` the real and
    imaginary parts ``x_+m``, ``x_-m`` map as ``(W_r x_+m - W_i x_-m, W_r x_-m +
    W_i x_+m)``, which commutes with rotations about the edge. With a radial
    function the inputs are first multiplied by per-edge weights.

    Parameters
    ----------
    in_channels, out_channels : int
        Channels per coefficient.
    lmax, mmax : int
        Degrees and orders of the edge-frame features.
    radial : list of int, optional
        Widths of the radial function ``[n_in, hidden...]``; ``None`` for no radial weights.
    extra_m0 : int, optional
        Extra outputs of the ``m = 0`` map returned on their own (attention scalars, gates).
    m_order_in, m_order_out : bool, optional
        The input (output) is already in the order of :func:`m_primary_order`
        (the rotations into and out of the edge frames produce and take it),
        instead of the degree-major order; by default False.
    num_experts : int, optional
        Linear experts per map (:class:`~xnn.common.models.mole.MoLELinear`), 0 (default) for plain
        linear maps.
    """

    lmax: Final[int]
    mixed: Final[bool]
    out_channels: Final[int]
    extra_m0: Final[int]
    x_sizes: Final[List[int]]
    w_sizes: Final[List[int]]
    m_order_in: Final[bool]
    m_order_out: Final[bool]

    def __init__(self, in_channels: int, out_channels: int, lmax: int, mmax: int,
                 radial: Optional[List[int]] = None, extra_m0: int = 0, m_order_in: bool = False,
                 m_order_out: bool = False, num_experts: int = 0):
        super().__init__()
        self.mixed = num_experts > 0
        self.lmax, self.out_channels, self.extra_m0 = lmax, out_channels, extra_m0
        self.m_order_in, self.m_order_out = m_order_in, m_order_out
        n0 = (lmax + 1) * in_channels
        self.fc_m0 = make_linear(n0, out_channels * (lmax + 1) + extra_m0, True, num_experts)
        self.so2_m_conv = nn.ModuleList([
            _SO2mConvolution((lmax - m + 1) * in_channels, (lmax - m + 1) * out_channels, num_experts)
            for m in range(1, mmax + 1)])
        n_rad = n0 + sum((lmax - m + 1) * in_channels for m in range(1, mmax + 1))
        self.rad_func: Optional[RadialMLP] = None
        if radial is not None:
            self.rad_func = RadialMLP(list(radial) + [n_rad])
        order = m_primary_order(lmax, mmax)
        self.register_buffer("to_m", torch.tensor(order), persistent=False)
        self.register_buffer("from_m", torch.argsort(torch.tensor(order)), persistent=False)
        # the blocks of one order (coefficients, radial weights), cut once per call
        self.x_sizes = [lmax + 1] + [2 * (lmax - m + 1) for m in range(1, mmax + 1)]
        self.w_sizes = [n0] + [(lmax - m + 1) * in_channels for m in range(1, mmax + 1)]
        # the radial weights spread over the m-ordered coefficients (one weight for +m and -m)
        spread = list(range(n0))
        start = n0
        for size in self.w_sizes[1:]:
            spread += list(range(start, start + size)) * 2
            start += size
        self.register_buffer("rad_expand", torch.tensor(spread if radial is not None else [], dtype=torch.long),
                             persistent=False)

    def forward(self, x: Tensor, x_edge: Tensor, radial_applied: bool = False,
                routing: Optional[Tuple[Tensor, List[int]]] = None) -> Tuple[Tensor, Tensor]:
        """Map edge-frame features ``(E, n, C_in)`` to ``(E, n, C_out)`` and the extra ``m = 0`` outputs.

        ``radial_applied``: the input already carries the radial weights (see ``rad_expand``).
        ``routing``: with experts, their coefficients ``(B, K)`` and the edges of every structure.
        """
        e = x.shape[0]
        if not self.m_order_in:
            x = select_coefficients(x, self.to_m)
        xs = torch.split(x, self.x_sizes, dim=1)
        ws: List[Tensor] = []
        if self.rad_func is not None and not radial_applied:
            ws = torch.split(self.rad_func(x_edge), self.w_sizes, dim=1)
        parts: List[Tensor] = []
        for k, xm in enumerate(xs):
            if len(ws) > 0:
                xm = xm.reshape(e, 1 if k == 0 else 2, self.w_sizes[k]) * ws[k].unsqueeze(1)
            parts.append(xm.reshape(e, (1 if k == 0 else 2) * self.w_sizes[k]))
        extra, ys = self.maps(parts, routing)
        out = torch.cat(ys, dim=1).reshape(e, x.shape[1], self.out_channels)
        if not self.m_order_out:
            out = select_coefficients(out, self.from_m)
        return out, extra

    def maps(self, xs: List[Tensor], routing: Optional[Tuple[Tensor, List[int]]] = None) -> Tuple[Tensor, List[Tensor]]:
        """The linear maps on the flattened coefficients of every order: the extra ``m = 0`` outputs and,
        for every order, the coefficients ``(E, n_m C_out)``."""
        if self.mixed:
            y0 = self.fc_m0(xs[0], routing)
        else:
            y0 = self.fc_m0(xs[0])
        extra, y0 = torch.split(y0, [self.extra_m0, self.out_channels * (self.lmax + 1)], dim=1)
        ys: List[Tensor] = [y0]
        for k, conv in enumerate(self.so2_m_conv):
            if self.mixed:
                ys.append(conv.fc(xs[k + 1], routing))
            else:
                ys.append(conv.fc(xs[k + 1]))
        return extra, ys


def _block_products(a: Tensor, b: Tensor, orders: List[int], from_m: Tensor, to_m: Tensor) -> Tensor:
    """``a @ b^T`` on the degree blocks of the edge rotations, ``(E, n_reduced, (L + 1)^2)``.

    ``a`` has edge-frame rows (``m``-primary), ``b`` the ``(L + 1)^2`` coefficient
    rows. Only the entries a rotation can hold (its degree blocks) are formed, one
    product per degree; the others are zero. These are the gradients with respect
    to the rotations, whose other entries are constant zeros.
    """
    n_full = b.shape[1]
    if n_full <= 9:
        # up to degree 2 one product over all entries is faster; the entries outside the blocks lead nowhere
        return torch.bmm(a, b.transpose(1, 2))
    a = a.index_select(1, from_m)
    rows: List[Tensor] = []
    start = 0
    for l, mm in enumerate(orders):
        r = 2 * mm + 1
        block = torch.bmm(a.narrow(1, start, r), b.narrow(1, l * l, 2 * l + 1).transpose(1, 2))
        rows.append(F.pad(block, (l * l, n_full - (l + 1) * (l + 1))))
        start += r
    return torch.cat(rows, dim=1).index_select(1, to_m)


class _GatherRotate:
    """``(rot @ [x[src] | x[dst]]) * w``, multilinear in node features, rotations and radial weights.

    ``w`` (optional) holds the radial weights of the first SO(2) convolution in
    their compact layout, one weight per degree and channel for ``m = 0`` and
    one shared by ``+m`` and ``-m``; ``expand`` spreads them over the
    edge-frame coefficients and ``sizes`` are the rows of every order.
    """

    def __init__(self, src: Tensor, dst: Tensor, expand: Tensor, sizes: List[int], frames: Tuple):
        self.src, self.dst, self.expand, self.sizes = src, dst, expand, sizes
        self.frames = frames

    def _outer(self, a: Tensor, b: Tensor) -> Tensor:
        return _block_products(a, b, *self.frames)

    def _gather(self, x: Tensor) -> Tensor:
        return torch.cat([gather_rows(x, self.src), gather_rows(x, self.dst)], dim=2)

    def _scatter(self, t: Tensor, n: int) -> Tensor:
        c = t.shape[2] // 2
        return scatter_sum(t.narrow(2, 0, c), self.src, n) + scatter_sum(t.narrow(2, c, c), self.dst, n)

    def _spread(self, w: Tensor, like: Tensor) -> Tensor:
        return w.index_select(1, self.expand).view(like.shape)

    def _compact(self, t: Tensor) -> Tensor:
        e, c = t.shape[0], t.shape[2]
        parts = torch.split(t, self.sizes, dim=1)
        return torch.cat([parts[0].reshape(e, self.sizes[0] * c)]
                         + [p.reshape(e, 2, size // 2 * c).sum(1) for p, size in zip(parts[1:], self.sizes[1:])],
                         dim=1)

    def value(self, ops: List[Tensor]) -> Tensor:
        m = torch.bmm(ops[1], self._gather(ops[0]))
        return m * self._spread(ops[2], m) if len(ops) > 2 else m

    def adjoints(self, g: Tensor, ops: List[Tensor], needs: List[bool]) -> List[Optional[Tensor]]:
        x, rot = ops[0], ops[1]
        weighted = len(ops) > 2
        gw = g * self._spread(ops[2], g) if weighted else g
        out: List[Optional[Tensor]] = [None] * len(ops)
        if needs[0]:
            out[0] = self._scatter(torch.bmm(rot.transpose(1, 2), gw), x.shape[0])
        if needs[1] or (weighted and needs[2]):
            gx = self._gather(x)
            if needs[1]:
                out[1] = self._outer(gw, gx)
            if weighted and needs[2]:
                out[2] = self._compact(g * torch.bmm(rot, gx))
        return out

    def second(self, g: Tensor, ops: List[Tensor], cots: List[Optional[Tensor]], want_g: bool,
               wants: List[bool]) -> Tuple[Optional[Tensor], List[Optional[Tensor]]]:
        x, rot = ops[0], ops[1]
        cx, crot = cots[0], cots[1]
        weighted = len(ops) > 2
        cw = cots[2] if weighted else None
        g_ops: List[Optional[Tensor]] = [None] * len(ops)
        gcx = self._gather(cx) if cx is not None else None
        gx = self._gather(x) if crot is not None or cw is not None else None
        # the rotated features along the cotangents of features and rotations
        d: Optional[Tensor] = None
        if gcx is not None:
            d = torch.bmm(rot, gcx)
        if crot is not None:
            d = torch.bmm(crot, gx) if d is None else torch.baddbmm(d, crot, gx)
        gw = g * self._spread(ops[2], g) if weighted else g
        gc = g * self._spread(cw, g) if cw is not None else None
        g_out: Optional[Tensor] = None
        if want_g:
            if d is not None:
                g_out = d * self._spread(ops[2], d) if weighted else d
            if cw is not None:
                g_out = _add(g_out, torch.bmm(rot, gx) * self._spread(cw, g))
        if wants[0] and (crot is not None or gc is not None):
            t: Optional[Tensor] = None
            if crot is not None:
                t = torch.bmm(crot.transpose(1, 2), gw)
            if gc is not None:
                t = torch.bmm(rot.transpose(1, 2), gc) if t is None else torch.baddbmm(t, rot.transpose(1, 2), gc)
            g_ops[0] = self._scatter(t, x.shape[0])
        if wants[1]:
            if gcx is not None:
                g_ops[1] = self._outer(gw, gcx)
            if gc is not None:
                g_ops[1] = _add(g_ops[1], self._outer(gc, gx))
        if weighted and wants[2] and d is not None:
            g_ops[2] = self._compact(g * d)
        return g_out, g_ops


class _AttendRotateBack:
    """Per atom, the sum over incoming edges of ``rot_inv @ (msg * attn)`` per head (trilinear)."""

    def __init__(self, dst: Tensor, n: int, frames: Tuple):
        self.dst, self.n, self.frames = dst, n, frames

    def _outer(self, g: Tensor, w: Tensor) -> Tensor:
        return _block_products(w, g, *self.frames).transpose(1, 2)

    @staticmethod
    def heads(t: Tensor, attn: Tensor) -> Tensor:
        e, r, hv = t.shape
        return t.reshape(e, r, attn.shape[1], hv // attn.shape[1])

    @staticmethod
    def weigh(msg: Tensor, attn: Tensor) -> Tensor:
        return (_AttendRotateBack.heads(msg, attn) * attn[:, None, :, None]).reshape(msg.shape)

    def value(self, ops: List[Tensor]) -> Tensor:
        msg, attn, rot_inv = ops
        return scatter_sum(torch.bmm(rot_inv, self.weigh(msg, attn)), self.dst, self.n)

    def adjoints(self, g: Tensor, ops: List[Tensor], needs: List[bool]) -> List[Optional[Tensor]]:
        msg, attn, rot_inv = ops
        g = gather_rows(g, self.dst)
        out: List[Optional[Tensor]] = [None, None, None]
        if needs[0] or needs[1]:
            t = torch.bmm(rot_inv.transpose(1, 2), g)
            if needs[0]:
                out[0] = self.weigh(t, attn)
            if needs[1]:
                out[1] = (self.heads(t, attn) * self.heads(msg, attn)).sum((1, 3))
        if needs[2]:
            out[2] = self._outer(g, self.weigh(msg, attn))
        return out

    def second(self, g: Tensor, ops: List[Tensor], cots: List[Optional[Tensor]], want_g: bool,
               wants: List[bool]) -> Tuple[Optional[Tensor], List[Optional[Tensor]]]:
        msg, attn, rot_inv = ops
        cm, ca, cr = cots
        g = gather_rows(g, self.dst)
        g_out: Optional[Tensor] = None
        g_ops: List[Optional[Tensor]] = [None, None, None]
        # the weighed values along the cotangents of values and weights
        w: Optional[Tensor] = None
        if cm is not None:
            w = self.weigh(cm, attn)
        if ca is not None:
            w = _add(w, self.weigh(msg, ca))
        if w is not None:
            if want_g:
                g_out = torch.bmm(rot_inv, w)
            if wants[2]:
                g_ops[2] = self._outer(g, w)
        if (wants[0] and ca is not None) or (wants[1] and cm is not None):
            t = torch.bmm(rot_inv.transpose(1, 2), g)
            if wants[0] and ca is not None:
                g_ops[0] = self.weigh(t, ca)
            if wants[1] and cm is not None:
                g_ops[1] = (self.heads(t, attn) * self.heads(cm, attn)).sum((1, 3))
        if cr is not None:
            if want_g:
                wm = self.weigh(msg, attn)
                g_out = torch.bmm(cr, wm) if g_out is None else torch.baddbmm(g_out, cr, wm)
            if wants[0] or wants[1]:
                t = torch.bmm(cr.transpose(1, 2), g)
                if wants[0]:
                    g_ops[0] = _add(g_ops[0], self.weigh(t, attn))
                if wants[1]:
                    g_ops[1] = _add(g_ops[1], (self.heads(t, attn) * self.heads(msg, attn)).sum((1, 3)))
        if g_out is not None:
            g_out = scatter_sum(g_out, self.dst, self.n)
        return g_out, g_ops


@torch.jit.unused
def _eager_with_frame_gradient(rot: Tensor) -> bool:
    return torch.is_grad_enabled() and rot.requires_grad and not torch.compiler.is_compiling()


@torch.jit.unused
def _gather_rotate_saving_inputs(x: Tensor, src: Tensor, dst: Tensor, rot: Tensor, rad: Optional[Tensor],
                                 expand: Tensor, sizes: List[int], orders: List[int], from_m: Tensor,
                                 to_m: Tensor) -> Tensor:
    block = _GatherRotate(src, dst, expand, sizes, (orders, from_m, to_m))
    if rad is None:
        return multilinear(block, x, rot)
    return multilinear(block, x, rot, rad)


@torch.jit.unused
def _attend_rotate_back_saving_inputs(msg: Tensor, attn: Tensor, rot_inv: Tensor, dst: Tensor, n: int,
                                      orders: List[int], from_m: Tensor, to_m: Tensor) -> Tensor:
    return multilinear(_AttendRotateBack(dst, n, (orders, from_m, to_m)), msg, attn, rot_inv)


class EdgeRotations(nn.Module):
    """Rotation of features into the edge frames (keeping ``|m| <= mmax``) and back.

    The Wigner blocks of all degrees are assembled once per forward into one
    block-diagonal matrix per edge, so that every rotation (and its derivative
    with respect to the frames) is a single batched product; the zero entries
    add exact zeros. The edge-frame coefficients are in the order of
    :func:`m_primary_order`, the order of the SO(2) convolutions.

    The derivative with respect to the frames needs the rotated features. When
    the rotations carry a gradient, the two rotations of a message
    therefore run as multilinear blocks that keep only their operands (node
    features, values, attention weights and rotations) and gather or weigh
    again in the backward, so no per-edge feature tensor is kept for the frame
    gradient in either backward of force training. Otherwise, and under
    TorchScript, they are the plain products.

    Parameters
    ----------
    lmax, mmax : int
        Degrees, and orders kept in the edge frames.
    rescale : bool, optional
        Scale the degrees cut to ``|m| <= mmax`` by ``sqrt((2l + 1) / (2 mmax + 1))`` on the
        way back, by default True.
    """

    lmax: Final[int]
    orders: Final[List[int]]
    rescaled: Final[bool]

    def __init__(self, lmax: int, mmax: int, rescale: bool = True):
        super().__init__()
        self.lmax = lmax
        self.orders = edge_orders(lmax, mmax)
        self.rescaled = rescale and mmax < lmax
        # degrees cut to |m| <= mmax keep the variance of the full degree on the way back
        scales = [math.sqrt((2 * l + 1) / (2 * mmax + 1)) if l > mmax else 1.0
                  for l in range(lmax + 1) for _ in range(2 * min(l, mmax) + 1)]
        order = m_primary_order(lmax, mmax)
        self.register_buffer("to_m", torch.tensor(order), persistent=False)
        self.register_buffer("from_m", torch.argsort(torch.tensor(order)), persistent=False)
        register_constant(self, "row_scales", torch.tensor([scales[i] for i in order], dtype=torch.float64),
                          persistent=False)

    def matrices(self, wigner: List[Tensor]) -> Tuple[Tensor, Tensor]:
        """The rotations ``(E, n_reduced, (L + 1)^2)`` into the edge frames and ``(E, (L + 1)^2, n_reduced)`` back."""
        n_full = (self.lmax + 1) * (self.lmax + 1)
        rows: List[Tensor] = []
        for l, d in enumerate(wigner):
            mm = self.orders[l]
            if mm < l:
                d = d.narrow(1, l - mm, 2 * mm + 1)
            rows.append(F.pad(d, (l * l, n_full - (l + 1) * (l + 1))))
        rot = torch.cat(rows, dim=1).index_select(1, self.to_m)
        back = rot
        if self.rescaled:
            back = rot * self.row_scales.unsqueeze(-1)
        return rot, back.transpose(1, 2)

    def rotate(self, x: Tensor, rot: Tensor) -> Tensor:
        """``(E, (L + 1)^2, C)`` to the edge frames, ``(E, n_reduced, C)``."""
        return torch.bmm(rot, x)

    def rotate_inv(self, x: Tensor, rot_inv: Tensor) -> Tensor:
        """``(E, n_reduced, C)`` from the edge frames back to ``(E, (L + 1)^2, C)``."""
        return torch.bmm(rot_inv, x)

    def saves_operands(self, rot: Tensor) -> bool:
        """Whether the rotations of the attention run as the multilinear blocks (not in compiled code,
        which differentiates the plain products itself)."""
        return not torch.jit.is_scripting() and _eager_with_frame_gradient(rot)

    def gather_rotate(self, x: Tensor, src: Tensor, dst: Tensor, rot: Tensor, rad: Optional[Tensor],
                      rad_expand: Tensor, rad_sizes: List[int]) -> Tensor:
        """The features of both atoms, ``[x[src] | x[dst]]`` (``(E, (L + 1)^2, 2C)``), in the edge frames.

        With ``saves_operands``, the radial weights ``rad`` of the first SO(2)
        convolution (compact, expanded by ``rad_expand`` over orders of
        ``rad_sizes`` rows) are applied here, inside the block.
        """
        if self.saves_operands(rot):
            return _gather_rotate_saving_inputs(x, src, dst, rot, rad, rad_expand, rad_sizes, self.orders,
                                                self.from_m, self.to_m)
        return self.rotate(torch.cat([gather_rows(x, src), gather_rows(x, dst)], dim=2), rot)

    def attend_rotate_back(self, msg: Tensor, attn: Tensor, rot_inv: Tensor, dst: Tensor, n: int) -> Tensor:
        """Values ``(E, n_reduced, H * V)`` weighed by the attention ``(E, H)``, rotated back and summed per atom."""
        if self.saves_operands(rot_inv):
            return _attend_rotate_back_saving_inputs(msg, attn, rot_inv, dst, n, self.orders, self.from_m, self.to_m)
        e, r, hv = msg.shape
        h = attn.shape[1]
        out = self.rotate_inv((msg.reshape(e, r, h, hv // h) * attn[:, None, :, None]).reshape(e, r, hv), rot_inv)
        return scatter_sum(out, dst, n)


class GateActivation(nn.Module):
    """SiLU on degree 0, the sigmoid of extra scalars (one per channel and degree) on the others.

    Parameters
    ----------
    lmax, mmax : int
        Degrees and orders of the features.
    channels : int
        Channels.
    m_order : bool, optional
        The features are in the order of :func:`m_primary_order`, by default False (degree-major).
    """

    lmax: Final[int]
    channels: Final[int]

    def __init__(self, lmax: int, mmax: int, channels: int, m_order: bool = False):
        super().__init__()
        self.lmax, self.channels = lmax, channels
        index = [l - 1 for l in range(1, lmax + 1) for _ in range(min(2 * l + 1, 2 * mmax + 1))]
        if m_order:
            index = [index[i - 1] for i in m_primary_order(lmax, mmax)[1:]]
        self.register_buffer("expand_index", torch.tensor(index, dtype=torch.long), persistent=False)

    def forward(self, gates: Tensor, x: Tensor) -> Tensor:
        g = torch.sigmoid(gates).reshape(gates.shape[0], self.lmax, self.channels)
        g = select_coefficients(g, self.expand_index)
        parts = torch.split(x, [1, x.shape[1] - 1], dim=1)
        return torch.cat([F.silu(parts[0]), parts[1] * g], dim=1)


class SeparableS2Activation(nn.Module):
    """SiLU on separate degree-0 scalars, S2 activation (SiLU on the sphere) for the higher degrees."""

    def __init__(self, grid: S2Grid):
        super().__init__()
        self.grid = grid

    def forward(self, scalars: Tensor, x: Tensor) -> Tensor:
        out = self.grid(x)
        return torch.cat([F.silu(scalars).unsqueeze(1), out.narrow(1, 1, out.shape[1] - 1)], dim=1)


class SeparableLayerNorm(nn.Module):
    """Separable layer norm (section 3.4): a layer norm on degree 0, one RMS over all degrees above 0.

    The mean square of the higher degrees weights each degree equally
    (``1 / (2l + 1)`` per component, averaged over the degrees).

    Parameters
    ----------
    lmax : int
        Highest degree.
    channels : int
        Channels.
    eps : float, optional
        By default 1e-5.
    """

    lmax: Final[int]

    def __init__(self, lmax: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.lmax, self.eps = lmax, float(eps)
        self.norm_l0 = nn.LayerNorm(channels, eps=eps)
        self.affine_weight = nn.Parameter(torch.ones(lmax, channels))
        weights = [1.0 / ((2 * l + 1) * lmax) for l in range(1, lmax + 1) for _ in range(2 * l + 1)]
        register_constant(self, "balance_degree_weight", torch.tensor(weights).reshape(-1, 1),
                          persistent=False)
        degree = [l - 1 for l in range(1, lmax + 1) for _ in range(2 * l + 1)]
        self.register_buffer("expand_index", torch.tensor(degree, dtype=torch.long), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        out0 = self.norm_l0(x.narrow(1, 0, 1))
        if self.lmax == 0:
            return out0
        rest = x.narrow(1, 1, x.shape[1] - 1)
        norm = torch.einsum("nic,ia->nac", rest.pow(2), self.balance_degree_weight)
        norm = (torch.mean(norm, dim=2, keepdim=True) + self.eps).pow(-0.5)
        weight = self.affine_weight.index_select(0, self.expand_index)
        return torch.cat([out0, rest * (norm * weight)], dim=1)


class DegreeLayerNorm(nn.Module):
    """Equivariant layer norm of Equiformer on ``(N, (L + 1)^2, C)``: each degree normalized on its own."""

    lmax: Final[int]

    def __init__(self, lmax: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.lmax, self.eps = lmax, float(eps)
        self.affine_weight = nn.Parameter(torch.ones(lmax + 1, channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        parts: List[Tensor] = []
        for l in range(self.lmax + 1):
            field = x.narrow(1, l * l, 2 * l + 1)
            if l == 0:
                field = field - torch.mean(field, dim=2, keepdim=True)
            norm = torch.mean(field.pow(2).mean(dim=1, keepdim=True), dim=2, keepdim=True)
            norm = (norm + self.eps).pow(-0.5) * self.affine_weight.narrow(0, l, 1).view(1, 1, -1)
            field = field * norm
            if l == 0:
                field = field + self.affine_bias.view(1, 1, -1)
            parts.append(field)
        return torch.cat(parts, dim=1)


class RMSLayerNorm(nn.Module):
    """RMS norm over all degrees (degree-balanced), with degree 0 centered and given a bias."""

    lmax: Final[int]

    def __init__(self, lmax: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.lmax, self.eps = lmax, float(eps)
        self.affine_weight = nn.Parameter(torch.ones(lmax + 1, channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))
        weights = [1.0 / ((2 * l + 1) * (lmax + 1)) for l in range(lmax + 1) for _ in range(2 * l + 1)]
        register_constant(self, "balance_degree_weight", torch.tensor(weights).reshape(-1, 1),
                          persistent=False)
        degree = [l for l in range(lmax + 1) for _ in range(2 * l + 1)]
        self.register_buffer("expand_index", torch.tensor(degree, dtype=torch.long), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        x0 = x.narrow(1, 0, 1)
        x = torch.cat([x0 - x0.mean(dim=2, keepdim=True), x.narrow(1, 1, x.shape[1] - 1)], dim=1)
        norm = torch.einsum("nic,ia->nac", x.pow(2), self.balance_degree_weight)
        norm = (torch.mean(norm, dim=2, keepdim=True) + self.eps).pow(-0.5)
        out = x * (norm * self.affine_weight.index_select(0, self.expand_index).unsqueeze(0))
        return torch.cat([out.narrow(1, 0, 1) + self.affine_bias, out.narrow(1, 1, out.shape[1] - 1)],
                         dim=1)


def make_norm(kind: str, lmax: int, channels: int) -> nn.Module:
    """``"layer_norm_sh"`` (separable, the paper's), ``"layer_norm"`` (per degree) or ``"rms_norm_sh"``."""
    if kind == "layer_norm_sh":
        return SeparableLayerNorm(lmax, channels)
    if kind == "layer_norm":
        return DegreeLayerNorm(lmax, channels)
    if kind == "rms_norm_sh":
        return RMSLayerNorm(lmax, channels)
    raise ValueError(f"norm_type must be one of {NORMS}, got {kind!r}")
