"""Triton kernel and autograd function of the Cormorant fast path (see :mod:`xnn.gnn.fast.cormorant`).

Imported only when the fast path runs, so that ``triton`` is needed only there.

One kernel applies a sparse linear map, given as compressed rows, to every atom and channel of complex tensors:
output ``j`` of atom ``n`` and channel ``c`` is ``sum_k w_k x_{s_k}[n, i_k + c u_k]``, written at
``o_j + c t_j`` of output ``y_{r_j}``. Up to three sources and three destinations are addressed in place, each with
its own row stride and an extra channel stride given at launch, so the aggregated products are read in the
channel-major layout the slot product writes. The real and imaginary parts are mapped alike (the weights are
real). The derivative of the map is its transpose, a map of the same form, so the two autograd functions call
each other and every derivative order runs on the kernel. Each output is summed in registers in a fixed order:
no atomic additions, the same numbers on every run.
"""
# no postponed annotations: Triton's interpreter (TRITON_INTERPRET=1) recognizes the
# tl.constexpr parameters of a kernel only from evaluated annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

#: Atoms per program: rows of channels, each program sums one output of the map.
BLOCK_N = 32


@triton.jit
def _map_kernel(x0, x1, x2, y0, y1, y2, start_ptr, oseg_ptr, ooff_ptr, ostr_ptr, iseg_ptr, ioff_ptr, istr_ptr,
                w_ptr, n_rows, n_cols, xr0, xr1, xr2, xc0, xc1, xc2, yr0, yr1, yr2, yc0, yc1, yc2,
                C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr):
    """The rows ``n`` of this program, output ``j``: ``y_r[n, o + c t] = sum_k w_k x_s[n, i_k + c u_k]``."""
    pid = tl.program_id(0)
    j = pid % n_cols
    rows = ((pid // n_cols) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    c = tl.arange(0, CP).to(tl.int64)
    mask = (rows < n_rows)[:, None] & (c < C)[None, :]
    k = tl.load(start_ptr + j)
    end = tl.load(start_ptr + j + 1)
    acc_re = tl.zeros((BLOCK, CP), dtype=y0.dtype.element_ty)
    acc_im = tl.zeros((BLOCK, CP), dtype=y0.dtype.element_ty)
    while k < end:
        w = tl.load(w_ptr + k)
        seg = tl.load(iseg_ptr + k)
        off = tl.load(ioff_ptr + k)
        stride = tl.load(istr_ptr + k)
        if seg == 0:
            at = x0 + (rows[:, None] * xr0 + off + c[None, :] * (stride + xc0)) * 2
        elif seg == 1:
            at = x1 + (rows[:, None] * xr1 + off + c[None, :] * (stride + xc1)) * 2
        else:
            at = x2 + (rows[:, None] * xr2 + off + c[None, :] * (stride + xc2)) * 2
        acc_re += w * tl.load(at, mask=mask, other=0.0)
        acc_im += w * tl.load(at + 1, mask=mask, other=0.0)
        k += 1
    seg = tl.load(oseg_ptr + j)
    off = tl.load(ooff_ptr + j)
    stride = tl.load(ostr_ptr + j)
    if seg == 0:
        out = y0 + (rows[:, None] * yr0 + off + c[None, :] * (stride + yc0)) * 2
    elif seg == 1:
        out = y1 + (rows[:, None] * yr1 + off + c[None, :] * (stride + yc1)) * 2
    else:
        out = y2 + (rows[:, None] * yr2 + off + c[None, :] * (stride + yc2)) * 2
    tl.store(out, acc_re, mask=mask)
    tl.store(out + 1, acc_im, mask=mask)


def _launch(tables: Tuple[Tensor, ...], n_rows: int, n_channels: int, xs, ys) -> None:
    """Run the kernel; ``xs`` and ``ys`` are three ``(complex tensor, row stride, extra channel stride)`` each,
    strides in complex numbers."""
    if n_rows == 0:
        return
    cp = triton.next_power_of_2(max(n_channels, 2))
    n_cols = tables[0].shape[0] - 1
    xr = [torch.view_as_real(x) for x, _, _ in xs]
    yr = [torch.view_as_real(y) for y, _, _ in ys]
    _map_kernel[(triton.cdiv(n_rows, BLOCK_N) * n_cols,)](
        *xr, *yr, *tables, n_rows, n_cols, *(r for _, r, _ in xs), *(s for _, _, s in xs),
        *(r for _, r, _ in ys), *(s for _, _, s in ys), C=n_channels, CP=cp, BLOCK=BLOCK_N)


def _forward(K: Tensor, P: Tensor, F: Tensor, coupling) -> Tensor:
    """The vertex inputs ``(N, n_out)`` of ``K`` ``(C, N, k)`` (channel-major), ``P`` and ``F`` ``(N, C, .)``."""
    C, n = K.shape[0], K.shape[1]
    k1, k2, k3 = coupling.segment_sizes
    y = torch.empty(n, coupling.n_out, dtype=K.dtype, device=K.device)
    tables = coupling.tables(False, K.device, K.real.dtype)
    _launch(tables, n, C, [(K, k1, n * k1), (P, C * k2, 0), (F, C * k3, 0)],
            [(y, coupling.n_out, 0), (y, 0, 0), (y, 0, 0)])
    return y


def _transpose(g: Tensor, coupling) -> Tuple[Tensor, Tensor, Tensor]:
    """The transposed map: ``(N, n_out)`` to the shapes of ``K``, ``P`` and ``F``."""
    n, C = g.shape[0], coupling.n_channels
    k1, k2, k3 = coupling.segment_sizes
    gK = torch.empty(C, n, k1, dtype=g.dtype, device=g.device)
    gP = torch.empty(n, C, k2, dtype=g.dtype, device=g.device)
    gF = torch.empty(n, C, k3, dtype=g.dtype, device=g.device)
    tables = coupling.tables(True, g.device, g.real.dtype)
    _launch(tables, n, C, [(g, coupling.n_out, 0), (g, 0, 0), (g, 0, 0)],
            [(gK, k1, n * k1), (gP, C * k2, 0), (gF, C * k3, 0)])
    return gK, gP, gF


class CoupleBlocks(torch.autograd.Function):
    """The coupling map of a layer (:class:`~xnn.gnn.fast.cormorant.CouplingMap`)."""

    @staticmethod
    def forward(ctx, K: Tensor, P: Tensor, F: Tensor, coupling) -> Tensor:
        ctx.coupling = coupling
        return _forward(K.contiguous(), P.contiguous(), F.contiguous(), coupling)

    @staticmethod
    def backward(ctx, g: Tensor):
        gK, gP, gF = CoupleBlocksTransposed.apply(g, ctx.coupling)
        return gK, gP, gF, None


class CoupleBlocksTransposed(torch.autograd.Function):
    """The transpose of the coupling map (the backward of :class:`CoupleBlocks`)."""

    @staticmethod
    def forward(ctx, g: Tensor, coupling) -> Tuple[Tensor, Tensor, Tensor]:
        ctx.coupling = coupling
        ctx.shapes = (g.shape[0],)
        return _transpose(g.contiguous(), coupling)

    @staticmethod
    def backward(ctx, gK, gP, gF):
        coupling = ctx.coupling
        n, C = ctx.shapes[0], coupling.n_channels
        k1, k2, k3 = coupling.segment_sizes
        like = next(t for t in (gK, gP, gF) if t is not None)
        gK = gK if gK is not None else like.new_zeros(C, n, k1)
        gP = gP if gP is not None else like.new_zeros(n, C, k2)
        gF = gF if gF is not None else like.new_zeros(n, C, k3)
        return CoupleBlocks.apply(gK, gP, gF, coupling), None


def couple(K: Tensor, P: Tensor, F: Tensor, coupling) -> Tensor:
    """The vertex inputs ``(N, n_out)`` of the aggregated products ``K`` ``(C, N, L_e^2 p^2)`` (channel-major,
    as the slot product writes them), the CG square ``P`` ``(N, C, p^4)`` and the packed parts ``F``
    ``(N, C, p^2)`` (see :class:`~xnn.gnn.fast.cormorant.CouplingMap`)."""
    return CoupleBlocks.apply(K, P, F, coupling)
