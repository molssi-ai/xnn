"""Triton kernels and multilinear blocks of the UMA fast path (see :mod:`xnn.gnn.fast.uma`).

Imported only when the fast path runs, so that ``triton`` is needed only there.

Edge-frame features have one row per coefficient in the order of
:func:`~xnn.common.models.escn.m_primary_order`: the orders ``0, +1, -1, +2, -2, ...``, each
with its degrees ``l >= |m|``. A rotation matrix ``R[e]`` has these rows and the
``(L + 1)^2`` coefficients as columns; it is nonzero only between equal degrees, so a program
handles one degree. Two blocks:

* ``y[e] = w[e] * (R[e] @ [x[src] | x[dst]])``, with one weight per channel, degree and ``|m|``;
* ``out[i] = sum_e R[e]^T msg[e]`` over the edges ``e`` with center ``i``.

Two kernels give both, and each other's adjoints: the rotation of gathered features, and the
rotation back summed per atom, whose programs walk the sorted edges of an atom and accumulate
in registers. A backward pass reads the edge features once: the same launch gives the gradients
of ``R`` and ``w``, outer products of the features. A third kernel gives only those.

Between them, the linear maps of all orders read and write slices of one tensor each
(:func:`linear_maps`), and one kernel applies the gates (:func:`gate`).
"""
# no postponed annotations: Triton's interpreter (TRITON_INTERPRET=1) recognizes the
# tl.constexpr parameters of a kernel only from evaluated annotations

from typing import List, Optional

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable

from xnn.common.models.csr import orderings
from xnn.common.models.escn import so2_weight
from xnn.common.models.fast import frozen
from xnn.common.models.mole import MoLELinear
from xnn.common.models.multilinear import MultilinearBlock, multilinear

# Row of the coefficient (l, +-k), k > 0, in an edge-frame feature:
#   (L + 1) + 2 (k - 1) (L + 1) - k (k - 1) + (l - k), and L - k + 1 further for -k.
# Row of its radial weight: (L + 1) + (k - 1) (L + 1) - k (k - 1) / 2 + (l - k). Both are l for k = 0.
# The orders 0, +1, -1, +2, ... are counted by s, so k = (s + 1) // 2 and -k is an even s.


@triton.jit
def _rotate(x_ptr, r_ptr, w_ptr, src_ptr, dst_ptr, out_ptr, m_ptr, gr_ptr, L: tl.constexpr, M: tl.constexpr,
            NR: tl.constexpr, NW: tl.constexpr, NY: tl.constexpr, C: tl.constexpr, F: tl.constexpr,
            CP: tl.constexpr, HAS_W: tl.constexpr, NEED_R: tl.constexpr):
    """``out[e] = w[e] * (R[e] @ x_e)``, with ``x_e = [x[src] | x[dst]]`` if ``F = 2 C``, else ``x[dst]``.
    For ``F = C`` also ``gR[e, r, q] = sum_c m[e, r, c] x_e[q, c]`` on the degree blocks (``NEED_R``)."""
    e = tl.program_id(0).to(tl.int64)
    NF: tl.constexpr = (L + 1) * (L + 1)
    c = tl.arange(0, CP)
    cm = c < C
    # the channels of one atom are contiguous: one tile per atom and degree
    for side in tl.static_range(F // C):
        node = tl.load((src_ptr if F > C and side == 0 else dst_ptr) + e).to(tl.int64)
        for l in tl.static_range(L + 1):
            a = tl.arange(0, 1 if l == 0 else 4 if l == 1 else 8 if l < 4 else 16 if l < 8 else 32)
            am = a < 2 * l + 1
            x = tl.load(x_ptr + (node * NF + l * l + a[:, None]) * C + c[None, :], mask=am[:, None] & cm[None, :],
                        other=0.0)
            for s in tl.static_range(2 * (l if l < M else M) + 1):
                k = (s + 1) // 2
                neg = 1 - s % 2
                row = l if s == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
                r = tl.load(r_ptr + (e * NR + row) * NF + l * l + a, mask=am, other=0.0)
                y = tl.sum(r[:, None] * x, axis=0)
                if HAS_W:
                    wrow = l if s == 0 else (L + 1) + (k - 1) * (L + 1) - k * (k - 1) // 2 + l - k
                    y = y * tl.load(w_ptr + (e * NW + wrow) * F + side * C + c, mask=cm, other=0.0)
                tl.store(out_ptr + (e * NY + row) * F + side * C + c, y, mask=cm)
                if NEED_R:
                    m = tl.load(m_ptr + (e * NY + row) * C + c, mask=cm, other=0.0)
                    tl.store(gr_ptr + (e * NR + row) * NF + l * l + a, tl.sum(m[None, :] * x, axis=1), mask=am)


@triton.jit
def _outer(g_ptr, x_ptr, r_ptr, w_ptr, src_ptr, dst_ptr, gr_ptr, gw_ptr, L: tl.constexpr, M: tl.constexpr,
           NR: tl.constexpr, NW: tl.constexpr, NY: tl.constexpr, C: tl.constexpr, F: tl.constexpr,
           CP: tl.constexpr, HAS_W: tl.constexpr, NEED_R: tl.constexpr, NEED_W: tl.constexpr):
    """``gR[e, r, q] = sum_c g[e, r, c] w[e, r, c] x_e[q, c]`` on the degree blocks, and
    ``gw[e] = g[e] * (R[e] @ x_e)`` summed over ``+m`` and ``-m`` (``x_e`` as in ``_rotate``)."""
    e = tl.program_id(0).to(tl.int64)
    NF: tl.constexpr = (L + 1) * (L + 1)
    c = tl.arange(0, CP)
    cm = c < C
    i = tl.load(dst_ptr + e).to(tl.int64)
    j = tl.load(src_ptr + e).to(tl.int64)
    for l in tl.static_range(L + 1):
        a = tl.arange(0, 1 if l == 0 else 4 if l == 1 else 8 if l < 4 else 16 if l < 8 else 32)
        am = a < 2 * l + 1
        xm = am[:, None] & cm[None, :]
        x = tl.load(x_ptr + (i * NF + l * l + a[:, None]) * C + c[None, :], mask=xm, other=0.0)
        if F > C:
            xs = tl.load(x_ptr + (j * NF + l * l + a[:, None]) * C + c[None, :], mask=xm, other=0.0)
        for k in tl.static_range((l if l < M else M) + 1):
            wrow = l if k == 0 else (L + 1) + (k - 1) * (L + 1) - k * (k - 1) // 2 + l - k
            near = (e * NW + wrow) * F + c
            if NEED_W:
                acc = tl.zeros([CP], dtype=g_ptr.dtype.element_ty)
                accs = tl.zeros([CP], dtype=g_ptr.dtype.element_ty)
            if HAS_W:
                w = tl.load(w_ptr + near + (F - C), mask=cm, other=0.0)
                if F > C:
                    ws = tl.load(w_ptr + near, mask=cm, other=0.0)
            for neg in tl.static_range(2 if k > 0 else 1):
                row = l if k == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
                block = (e * NR + row) * NF + l * l + a
                g = tl.load(g_ptr + (e * NY + row) * F + (F - C) + c, mask=cm, other=0.0)
                if F > C:
                    gs = tl.load(g_ptr + (e * NY + row) * F + c, mask=cm, other=0.0)
                if NEED_W:
                    r = tl.load(r_ptr + block, mask=am, other=0.0)
                    acc += g * tl.sum(r[:, None] * x, axis=0)
                    if F > C:
                        accs += gs * tl.sum(r[:, None] * xs, axis=0)
                if NEED_R:
                    if HAS_W:
                        g = g * w
                        if F > C:
                            gs = gs * ws
                    t = g[None, :] * x
                    if F > C:
                        t += gs[None, :] * xs
                    tl.store(gr_ptr + block, tl.sum(t, axis=1), mask=am)
            if NEED_W:
                tl.store(gw_ptr + near + (F - C), acc, mask=cm)
                if F > C:
                    tl.store(gw_ptr + near, accs, mask=cm)


@triton.jit
def _back_edge(acc, x, e, place, a, c, am, cm, g_ptr, r_ptr, w_ptr, gr_ptr, gw_ptr, side: tl.constexpr,
               l: tl.constexpr, L: tl.constexpr, M: tl.constexpr, NR: tl.constexpr, NW: tl.constexpr,
               NY: tl.constexpr, F: tl.constexpr, CP: tl.constexpr, HAS_W: tl.constexpr, NEED_R: tl.constexpr,
               NEED_W: tl.constexpr):
    """``acc`` plus the rows of degree ``l`` of ``R[e]^T (w[e] * g[e])``, for the channels from ``side`` on.
    Stores what this term gives the gradients of ``R`` (at edge ``place``) and ``w``, with ``x`` that of the atom."""
    NF: tl.constexpr = (L + 1) * (L + 1)
    for k in tl.static_range((l if l < M else M) + 1):
        wrow = l if k == 0 else (L + 1) + (k - 1) * (L + 1) - k * (k - 1) // 2 + l - k
        near = (e * NW + wrow) * F + side + c
        if HAS_W:
            w = tl.load(w_ptr + near, mask=cm, other=0.0)
        if NEED_W:
            gw = tl.zeros([CP], dtype=g_ptr.dtype.element_ty)
        for neg in tl.static_range(2 if k > 0 else 1):
            row = l if k == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
            r = tl.load(r_ptr + (e * NR + row) * NF + l * l + a, mask=am, other=0.0)
            g = tl.load(g_ptr + (e * NY + row) * F + side + c, mask=cm, other=0.0)
            if NEED_W:
                gw += g * tl.sum(r[:, None] * x, axis=0)
            if HAS_W:
                g = g * w
            acc += r[:, None] * g[None, :]
            if NEED_R:
                tl.store(gr_ptr + (place * NR + row) * NF + l * l + a, tl.sum(g[None, :] * x, axis=1), mask=am)
        if NEED_W:
            tl.store(gw_ptr + near, gw, mask=cm)
    return acc


@triton.jit
def _rotate_back(g_ptr, x_ptr, r_ptr, w_ptr, order_dst_ptr, ptr_dst_ptr, order_src_ptr, ptr_src_ptr, out_ptr,
                 gr_ptr, gw_ptr, atoms, edges, parts, l: tl.constexpr, L: tl.constexpr, M: tl.constexpr,
                 NR: tl.constexpr, NW: tl.constexpr, NY: tl.constexpr, C: tl.constexpr, F: tl.constexpr,
                 CP: tl.constexpr, RP: tl.constexpr, HAS_W: tl.constexpr, NEED_R: tl.constexpr,
                 NEED_W: tl.constexpr):
    """``out[q, i] = sum_e R[e]^T (w[e] * g[e])`` for degree ``l``, over part ``q`` of the edges of center ``i``
    and, if ``F = 2 C``, of the first ``C`` channels over part ``q`` of the edges of neighbor ``i``.

    In the same pass, the gradients of ``<g, w * (R x_e)>`` for ``w`` and ``R``; that of ``R`` in two tensors, one
    after the other: the terms of the centers and those of the neighbors."""
    i = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    NF: tl.constexpr = (L + 1) * (L + 1)
    a = tl.arange(0, RP)
    c = tl.arange(0, CP)
    am, cm = a < 2 * l + 1, c < C
    acc = tl.zeros([RP, CP], dtype=g_ptr.dtype.element_ty)
    x = acc
    if NEED_R or NEED_W:
        x = tl.load(x_ptr + (i * NF + l * l + a[:, None]) * C + c[None, :], mask=am[:, None] & cm[None, :], other=0.0)
    first = tl.load(ptr_dst_ptr + i).to(tl.int64)
    count = tl.load(ptr_dst_ptr + i + 1).to(tl.int64) - first
    p = first + count * q // parts
    end = first + count * (q + 1) // parts
    while p < end:
        e = tl.load(order_dst_ptr + p).to(tl.int64)
        acc = _back_edge(acc, x, e, e, a, c, am, cm, g_ptr, r_ptr, w_ptr, gr_ptr, gw_ptr, F - C, l, L, M, NR, NW, NY,
                         F, CP, HAS_W, NEED_R, NEED_W)
        p += 1
    if F > C:
        first = tl.load(ptr_src_ptr + i).to(tl.int64)
        count = tl.load(ptr_src_ptr + i + 1).to(tl.int64) - first
        p = first + count * q // parts
        end = first + count * (q + 1) // parts
        while p < end:
            e = tl.load(order_src_ptr + p).to(tl.int64)
            acc = _back_edge(acc, x, e, e + edges, a, c, am, cm, g_ptr, r_ptr, w_ptr, gr_ptr, gw_ptr, 0, l, L, M, NR,
                             NW, NY, F, CP, HAS_W, NEED_R, NEED_W)
            p += 1
    tl.store(out_ptr + ((q * atoms + i) * NF + l * l + a[:, None]) * C + c[None, :], acc,
             mask=am[:, None] & cm[None, :])


@triton.jit
def _gate(y_ptr, out_ptr, L: tl.constexpr, M: tl.constexpr, NY: tl.constexpr, C: tl.constexpr, CP: tl.constexpr):
    """``out[e, row] = y[e, L + row] * sigmoid(q)`` for degree ``l``, whose gates ``q`` are the row ``l - 1`` of
    ``y``, or for ``l = 0`` the scalars themselves (then this is SiLU)."""
    e = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, CP)
    cm = c < C
    for l in tl.static_range(L + 1):
        q = tl.load(y_ptr + (e * (L + NY) + (l + L) % (L + 1)) * C + c, mask=cm, other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-q))
        for s in tl.static_range(2 * (l if l < M else M) + 1):
            k = (s + 1) // 2
            neg = 1 - s % 2
            row = l if s == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
            t = tl.load(y_ptr + (e * (L + NY) + L + row) * C + c, mask=cm, other=0.0)
            tl.store(out_ptr + (e * NY + row) * C + c, t * sig, mask=cm)


@triton.jit
def _gate_back(g_ptr, y_ptr, out_ptr, L: tl.constexpr, M: tl.constexpr, NY: tl.constexpr, C: tl.constexpr,
               CP: tl.constexpr):
    """The gradient of ``_gate`` for ``y``, given that of its output."""
    e = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, CP)
    cm = c < C
    for l in tl.static_range(L + 1):
        gates = (e * (L + NY) + (l + L) % (L + 1)) * C + c
        q = tl.load(y_ptr + gates, mask=cm, other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-q))
        acc = tl.zeros([CP], dtype=y_ptr.dtype.element_ty)
        own = tl.zeros([CP], dtype=y_ptr.dtype.element_ty)
        for s in tl.static_range(2 * (l if l < M else M) + 1):
            k = (s + 1) // 2
            neg = 1 - s % 2
            row = l if s == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
            place = (e * (L + NY) + L + row) * C + c
            t = tl.load(y_ptr + place, mask=cm, other=0.0)
            g = tl.load(g_ptr + (e * NY + row) * C + c, mask=cm, other=0.0)
            acc += g * t
            tl.store(out_ptr + place, g * sig, mask=cm)
            if s == 0:
                own = g * sig
        # the scalars (l = 0) are their own gates: this adds to the entry written above
        tl.store(out_ptr + gates, (own if l == 0 else 0.0) + sig * (1.0 - sig) * acc, mask=cm)


@triton.jit
def _gate_second(c_ptr, g_ptr, y_ptr, out_g_ptr, out_y_ptr, L: tl.constexpr, M: tl.constexpr, NY: tl.constexpr,
                 C: tl.constexpr, CP: tl.constexpr):
    """The gradients of ``<c, _gate_back(g, y)>`` for ``g`` and ``y``."""
    e = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, CP)
    cm = c < C
    for l in tl.static_range(L + 1):
        gates = (e * (L + NY) + (l + L) % (L + 1)) * C + c
        q = tl.load(y_ptr + gates, mask=cm, other=0.0)
        cq = tl.load(c_ptr + gates, mask=cm, other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-q))
        slope = sig * (1.0 - sig)
        gt = tl.zeros([CP], dtype=y_ptr.dtype.element_ty)
        gc = tl.zeros([CP], dtype=y_ptr.dtype.element_ty)
        own = tl.zeros([CP], dtype=y_ptr.dtype.element_ty)
        for s in tl.static_range(2 * (l if l < M else M) + 1):
            k = (s + 1) // 2
            neg = 1 - s % 2
            row = l if s == 0 else (L + 1) + 2 * (k - 1) * (L + 1) - k * (k - 1) + neg * (L - k + 1) + l - k
            place = (e * (L + NY) + L + row) * C + c
            t = tl.load(y_ptr + place, mask=cm, other=0.0)
            ct = tl.load(c_ptr + place, mask=cm, other=0.0)
            g = tl.load(g_ptr + (e * NY + row) * C + c, mask=cm, other=0.0)
            gt += g * t
            gc += g * ct
            tl.store(out_g_ptr + (e * NY + row) * C + c, sig * ct + slope * cq * t, mask=cm)
            tl.store(out_y_ptr + place, slope * cq * g, mask=cm)
            if s == 0:
                own = slope * cq * g
        tl.store(out_y_ptr + gates, (own if l == 0 else 0.0) + slope * (gc + (1.0 - 2.0 * sig) * cq * gt), mask=cm)


#: Programs per launch that the sums per atom aim for.
PROGRAMS = 4096


def _pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _warps(channels: int) -> int:
    """Warps per program: one up to 128 channels, so that a thread holds all rows of a tile and their sums stay in
    its registers. More warps would share the rows and exchange them through shared memory."""
    return max(1, _pow2(channels) // 128)


class _Frames:
    """The edges of an evaluation and the layout of their features, with the kernels on them.

    ``rows`` is the number of coefficients of the edge features, of orders up to ``mmax``.
    """

    def __init__(self, src: Tensor, dst: Tensor, n: int, lmax: int, mmax: int, channels: int, pair: bool):
        self.src, self.dst, self.n, self.edges = src, dst, n, src.shape[0]
        self.lmax, self.channels = lmax, channels
        self.width = 2 * channels if pair else channels
        self.rows = (lmax + 1) + sum(2 * (lmax - m + 1) for m in range(1, mmax + 1))
        self.weights = (lmax + 1) + sum(lmax - m + 1 for m in range(1, mmax + 1))
        self.sizes = dict(L=lmax, M=mmax, NW=self.weights, NY=self.rows, C=channels, F=self.width,
                          num_warps=_warps(channels))

    def rotate(self, x: Tensor, rot: Tensor, w: Optional[Tensor], msg: Optional[Tensor] = None):
        """The rotated features, and with ``msg`` the gradient of ``rot`` for ``<x, rotate_back(msg)>``."""
        out = x.new_empty((self.edges, self.rows, self.width))
        g_rot = None if msg is None else torch.zeros_like(rot)
        if self.edges:
            _rotate[(self.edges,)](x, rot, x if w is None else w, self.src, self.dst, out,
                                   x if msg is None else msg, x if g_rot is None else g_rot, NR=rot.shape[1],
                                   CP=_pow2(self.channels), HAS_W=w is not None, NEED_R=msg is not None, **self.sizes)
        return out, g_rot

    def outer(self, g: Tensor, x: Tensor, rot: Tensor, w: Optional[Tensor], need_rot: bool, need_w: bool):
        g_rot = torch.zeros_like(rot) if need_rot else None
        g_w = torch.empty_like(w) if need_w else None
        if self.edges:
            _outer[(self.edges,)](
                g, x, rot, x if w is None else w, self.src, self.dst, x if g_rot is None else g_rot,
                x if g_w is None else g_w, NR=rot.shape[1], CP=_pow2(self.channels), HAS_W=w is not None,
                NEED_R=need_rot, NEED_W=need_w, **self.sizes)
        return g_rot, g_w

    def back(self, g: Tensor, rot: Tensor, w: Optional[Tensor], x: Optional[Tensor] = None, need_rot: bool = False,
             need_w: bool = False):
        """The sum per atom of the features rotated back, and with ``x`` what :meth:`outer` gives."""
        order_dst, ptr_dst, order_src, ptr_src = orderings(self.src, self.dst, self.n)
        # few atoms with many neighbors: several programs per atom keep the GPU busy
        parts = max(1, min(PROGRAMS // max(self.n, 1), self.edges // (4 * max(self.n, 1)), 16))
        out = g.new_empty((parts, self.n, (self.lmax + 1) ** 2, self.channels))
        g_rot = rot.new_zeros((2 if self.width > self.channels else 1, *rot.shape)) if need_rot else None
        g_w = torch.empty_like(w) if need_w else None
        for l in range(self.lmax + 1 if self.n else 0):
            _rotate_back[(self.n, parts)](
                g, g if x is None else x, rot, g if w is None else w, order_dst, ptr_dst, order_src, ptr_src, out,
                g if g_rot is None else g_rot, g if g_w is None else g_w, self.n, self.edges, parts, l=l,
                NR=rot.shape[1], CP=_pow2(self.channels), RP=_pow2(2 * l + 1), HAS_W=w is not None, NEED_R=need_rot,
                NEED_W=need_w, **self.sizes)
        return (out[0] if parts == 1 else out.sum(0), None if g_rot is None else g_rot.sum(0), g_w)


class _GatherRotate(MultilinearBlock):
    """``w * (R @ [x[src] | x[dst]])``; operands ``x`` ``(N, (L + 1)^2, C)``, ``R`` and ``w``."""

    def __init__(self, frames: _Frames):
        self.frames = frames

    def value(self, ops: List[Tensor], only: int = -1) -> Tensor:
        return self.frames.rotate(*(t.contiguous() for t in ops))[0]

    def adjoints(self, g: Tensor, ops: List[Tensor], needs: List[bool], only: int = -1) -> List[Optional[Tensor]]:
        g = g.contiguous()
        x, rot, w = (t.contiguous() for t in ops)
        if needs[0]:
            return list(self.frames.back(g, rot, w, x, needs[1], needs[2]))
        return [None, *self.frames.outer(g, x, rot, w, needs[1], needs[2])]


class _RotateBack(MultilinearBlock):
    """The sum per center of ``R^T msg``; operands ``msg`` ``(E, rows, C)`` and ``R``."""

    def __init__(self, frames: _Frames):
        self.frames = frames

    def value(self, ops: List[Tensor], only: int = -1) -> Tensor:
        return self.frames.back(ops[0].contiguous(), ops[1].contiguous(), None)[0]

    def adjoints(self, g: Tensor, ops: List[Tensor], needs: List[bool], only: int = -1) -> List[Optional[Tensor]]:
        g = g.contiguous()
        msg, rot = (t.contiguous() for t in ops)
        if needs[0]:
            return list(self.frames.rotate(g, rot, None, msg if needs[1] else None))
        return [None, self.frames.outer(msg, g, rot, None, True, False)[0]]


def gather_rotate(x: Tensor, rot: Tensor, w: Tensor, src: Tensor, dst: Tensor, lmax: int, mmax: int) -> Tensor:
    """The features of both atoms of every edge in the edge frame, times the radial weights.

    Parameters
    ----------
    x : Tensor
        Node features ``(N, (L + 1)^2, C)``.
    rot : Tensor
        Rotations into the edge frames ``(E, rows, (L + 1)^2)``.
    w : Tensor
        Radial weights ``(E, 2 C n)``, one per channel, order ``m >= 0`` and degree.
    src, dst : Tensor
        Neighbor and center of every edge.
    lmax, mmax : int
        Degrees, and orders of the edge-frame features.

    Returns
    -------
    Tensor
        ``(E, rows, 2 C)``.
    """
    return multilinear(_GatherRotate(_Frames(src, dst, x.shape[0], lmax, mmax, x.shape[2], True)), x, rot, w)


def rotate_back(msg: Tensor, rot: Tensor, src: Tensor, dst: Tensor, n: int, lmax: int, mmax: int) -> Tensor:
    """The messages rotated back from the edge frames and summed per center.

    Parameters
    ----------
    msg : Tensor
        Edge-frame features ``(E, rows, C)`` of the orders up to ``mmax``.
    rot : Tensor
        Rotations into the edge frames; those of higher orders are not read.
    src, dst : Tensor
        Neighbor and center of every edge.
    n : int
        Number of atoms.
    lmax, mmax : int
        Degrees and orders of ``msg``.

    Returns
    -------
    Tensor
        ``(N, (L + 1)^2, C)``.
    """
    return multilinear(_RotateBack(_Frames(src, dst, n, lmax, mmax, msg.shape[2], False)), msg, rot)


class _LinearMaps(MultilinearBlock):
    """``y[rows, out_k] = x[rows, in_k] @ W_k[b]^T`` for every order ``k`` and structure ``b``.

    Operands ``x`` ``(E, sum in_k)`` and the matrices ``W_k`` ``(B, out_k, in_k)``; ``sizes`` are the rows
    of every structure. The products read and write slices, so nothing is split or joined.
    """

    def __init__(self, sizes: List[int]):
        self.sizes = sizes

    def _slices(self, ops: List[Tensor], only: int):
        """The order, the matrix and the slices of every product with operand ``only``."""
        i = o = 0
        for k, w in enumerate(ops[1:]):
            if only < 1 or only == k + 1:
                start = 0
                for b, size in enumerate(self.sizes):
                    if size:
                        rows = slice(start, start + size)
                        yield k, b, w[b], (rows, slice(i, i + w.shape[2])), (rows, slice(o, o + w.shape[1]))
                    start += size
            i, o = i + w.shape[2], o + w.shape[1]

    def value(self, ops: List[Tensor], only: int = -1) -> Tensor:
        x = ops[0]
        shape = (x.shape[0], sum(w.shape[1] for w in ops[1:]))
        out = x.new_empty(shape) if only < 1 else x.new_zeros(shape)
        for _, _, w, i, o in self._slices(ops, only):
            torch.mm(x[i], w.t(), out=out[o])
        return out

    def adjoints(self, g: Tensor, ops: List[Tensor], needs: List[bool], only: int = -1) -> List[Optional[Tensor]]:
        x = ops[0]
        out: List[Optional[Tensor]] = [None] * len(ops)
        if needs[0]:
            out[0] = torch.empty_like(x) if only < 1 else torch.zeros_like(x)
        for k, need in enumerate(needs[1:]):
            if need:
                out[k + 1] = torch.zeros_like(ops[k + 1])
        for k, b, w, i, o in self._slices(ops, only):
            if needs[0]:
                torch.mm(g[o], w, out=out[0][i])
            if needs[k + 1]:
                torch.mm(g[o].t(), x[i], out=out[k + 1][b])
        return out


class _AddLeading(torch.autograd.Function):
    """``y[:, :n] += b`` in place, for a ``y`` no other function has kept."""

    @staticmethod
    def forward(ctx, y: Tensor, b: Tensor) -> Tensor:
        ctx.n = b.shape[0]
        ctx.mark_dirty(y)
        y[:, :ctx.n] += b
        return y

    @staticmethod
    def backward(ctx, g: Tensor):
        return g, g[:, :ctx.n].sum(0) if ctx.needs_input_grad[1] else None


def linear_maps(conv, x: Tensor, routing) -> Tensor:
    """The linear maps of an :class:`~xnn.common.models.escn.SO2Convolution` on joined features.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution; its radial weights are not applied.
    x : Tensor
        The inputs of all orders ``(E, rows C_in)``, one order after the other.
    routing : tuple, optional
        Coefficients of the experts and the edges of every structure.

    Returns
    -------
    Tensor
        ``(E, extra + rows C_out)``: the extra ``m = 0`` outputs, then the outputs of all orders.
    """
    layers = [conv.fc_m0] + [c.fc for c in conv.so2_m_conv]
    if isinstance(conv.fc_m0, MoLELinear):
        coefficients, sizes = routing
        matrices = [layer.combined(coefficients) for layer in layers]
    else:
        sizes = [x.shape[0]]
        matrices = [(layer.weight if k == 0 else so2_weight(layer.weight)).unsqueeze(0)
                    for k, layer in enumerate(layers)]
    y = multilinear(_LinearMaps(sizes), x, *(frozen(w) for w in matrices))
    return _AddLeading.apply(y, frozen(conv.fc_m0.bias))


class _GateGrad(torch.autograd.Function):
    """The backward of :class:`_Gate`, differentiable once more."""

    @staticmethod
    def forward(ctx, g: Tensor, y: Tensor, sizes: dict) -> Tensor:
        ctx.save_for_backward(g, y)
        ctx.sizes = sizes
        out = torch.empty_like(y)
        if y.shape[0]:
            _gate_back[(y.shape[0],)](g, y, out, num_warps=_warps(sizes["C"]), **sizes)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, c: Tensor):
        g, y = ctx.saved_tensors
        out_g, out_y = torch.empty_like(g), torch.empty_like(y)
        if y.shape[0]:
            _gate_second[(y.shape[0],)](c.contiguous(), g, y, out_g, out_y,
                                        num_warps=_warps(ctx.sizes["C"]), **ctx.sizes)
        return out_g, out_y, None


class _Gate(torch.autograd.Function):
    """:func:`gate`, which keeps only its input."""

    @staticmethod
    def forward(ctx, y: Tensor, sizes: dict) -> Tensor:
        ctx.save_for_backward(y)
        ctx.sizes = sizes
        out = y.new_empty((y.shape[0], sizes["NY"] * sizes["C"]))
        if y.shape[0]:
            _gate[(y.shape[0],)](y, out, num_warps=_warps(sizes["C"]), **sizes)
        return out

    @staticmethod
    def backward(ctx, g: Tensor):
        return _GateGrad.apply(g.contiguous(), *ctx.saved_tensors, ctx.sizes), None


def gate(y: Tensor, channels: int, lmax: int, mmax: int) -> Tensor:
    """The gate activation on the output of :func:`linear_maps`: SiLU on degree 0, gates on the others.

    Parameters
    ----------
    y : Tensor
        The gates ``(E, lmax C)`` followed by the features ``(E, rows C)``.
    channels : int
        Channels ``C``.
    lmax, mmax : int
        Degrees and orders.

    Returns
    -------
    Tensor
        ``(E, rows C)``.
    """
    return _Gate.apply(y.contiguous(), dict(L=lmax, M=mmax, NY=y.shape[1] // channels - lmax, C=channels,
                                            CP=_pow2(channels)))
