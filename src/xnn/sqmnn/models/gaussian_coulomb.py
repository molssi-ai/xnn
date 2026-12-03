"""Coulomb integrals over one-center products of contracted ``s`` and ``p`` Gaussian shells.

In NDDO both functions of a charge distribution sit on the same atom. Their product
``x^i y^j z^k exp(-p r_A^2)`` is a finite sum of Hermite Gaussians
``Lambda_tuv = (d/dA_x)^t (d/dA_y)^u (d/dA_z)^v exp(-p r_A^2)`` with the one-dimensional
coefficients (``P = A``)

    ``x^0 = Lambda_0``, ``x^1 = Lambda_1 / (2 p)``, ``x^2 = Lambda_2 / (4 p^2) + Lambda_0 / (2 p)``.

The attraction by a point charge and the repulsion of two such distributions then follow
(McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978)) as

    ``(ab | 1 / r_C) = 2 pi / p sum_tuv E_tuv R_tuv(p, A - C)``,

    ``(ab | cd) = 2 pi^(5/2) / (p q sqrt(p + q)) sum E^ab_tuv E^cd_t'u'v' (-1)^(t'+u'+v')
    R_(t+t')(u+u')(v+v')(p q / (p + q), A - B)``,

with the Hermite integrals ``R`` built from Boys functions. All lengths are in bohr and the
integrals in hartree. Every function is differentiable to any order in the centres, the
exponents and the coefficients.
"""
import functools
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .gaussian import primitive_norm
from .integrals import device_constant

# below this argument the Boys functions come from a Taylor table, above it from erf and upward recursion
_SERIES_LIMIT = 12.0
_SERIES_TERMS = 80
_TABLE_STEP = 0.05
_TABLE_TERMS = 8


def _boys_series(t: Tensor, m_max: int) -> Tensor:
    """``F_0 .. F_m_max`` at ``0 <= t <= 12`` from the series of the highest order and downward recursion."""
    # F_m(t) = exp(-t) sum_k (2t)^k / ((2m+1)(2m+3)...(2m+2k+1))
    term = torch.full_like(t, 1.0 / (2 * m_max + 1))
    total = term
    for k in range(1, _SERIES_TERMS):
        term = term * (2.0 * t) / (2 * m_max + 2 * k + 1)
        total = total + term
    es = torch.exp(-t)
    down = [total * es]
    for m in range(m_max - 1, -1, -1):
        down.append((2.0 * t * down[-1] + es) / (2 * m + 1))
    return torch.stack(down[::-1], -1)


@functools.lru_cache(maxsize=None)
def _boys_table(m_top: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """``F_0 .. F_m_top`` on the grid ``0, 0.05, .., 12.05``, shape ``(G, m_top + 1)``, made on ``device`` (no copy
    from the host, so that a table first needed by a derivative can be made while CUDA graphs are captured)."""
    grid = torch.arange(int(round(_SERIES_LIMIT / _TABLE_STEP)) + 2, dtype=torch.float64, device=device) * _TABLE_STEP
    return _boys_series(grid, m_top).to(dtype=dtype)


def _boys_values(t: Tensor, m_max: int, table: Tensor) -> Tensor:
    """``F_0 .. F_m_max`` at ``t >= 0``, shape ``(..., m_max + 1)``, from a :func:`_boys_table` of at least
    ``m_max + 8`` orders."""
    terms, limit, step = 8, 12.0, 0.05                       # _TABLE_TERMS, _SERIES_LIMIT, _TABLE_STEP
    table = table[:, :m_max + terms]
    small = t < limit
    ts = torch.where(small, t, torch.zeros_like(t))
    tl = torch.where(small, torch.full_like(t, limit), t)
    # Taylor expansion about the nearest grid point: F_m(t0 + d) = sum_k F_(m+k)(t0) (-d)^k / k!
    n = torch.round(ts / step)
    d = ts - n * step
    rows = table.index_select(0, n.long().flatten()).view(list(t.shape) + [table.shape[1]])
    powers = [torch.ones_like(d)]
    for k in range(1, terms):
        powers.append(powers[-1] * (-d) / k)
    down = (rows.unfold(-1, terms, 1) * torch.stack(powers, -1)[..., None, :]).sum(-1)
    # erf and upward recursion where the table ends
    el = torch.exp(-tl)
    up = [0.5 * torch.sqrt(math.pi / tl) * torch.erf(torch.sqrt(tl))]
    for m in range(m_max):
        up.append(((2 * m + 1) * up[-1] - el) / (2.0 * tl))
    return torch.where(small[..., None], down, torch.stack(up, -1))


class _Boys(torch.autograd.Function):
    """Boys functions with ``dF_m / dt = -F_(m+1)`` (differentiable again through itself)."""

    @staticmethod
    def forward(ctx, t, m_max):
        ctx.save_for_backward(t)
        ctx.m_max = m_max
        return _boys_values(t, m_max, _boys_table(m_max + _TABLE_TERMS - 1, t.dtype, t.device))

    @staticmethod
    def backward(ctx, grad):
        (t,) = ctx.saved_tensors
        higher = boys(t, ctx.m_max + 1)[..., 1:]
        return -(grad * higher).sum(-1), None


@torch.jit.unused
def boys(t: Tensor, m_max: int) -> Tensor:
    """Boys functions ``F_m(t) = int_0^1 u^(2m) exp(-t u^2) du`` for ``m = 0 .. m_max``.

    Parameters
    ----------
    t : Tensor
        Non-negative arguments, any shape.
    m_max : int
        Highest order.

    Returns
    -------
    Tensor
        Shape ``t.shape + (m_max + 1,)``.
    """
    return _Boys.apply(t, m_max)


def _boys_of(t: Tensor, m_max: int, c: Optional[Dict[str, Tensor]]) -> Tensor:
    """:func:`boys` in Python; from the table of the constants ``c`` in TorchScript (whose derivatives are those of
    the Taylor expansion, one term shorter: round-off at the table's step)."""
    if not torch.jit.is_scripting():
        return boys(t, m_max)
    assert c is not None
    return _boys_values(t, m_max, c["boys_table"])


def _hermite_orders(order: int) -> List[Tuple[int, int, int]]:
    """Hermite indices ``(t, u, v)`` with ``t + u + v <= order``, by total order."""
    out: List[Tuple[int, int, int]] = []
    for n in range(order + 1):
        for t in range(n, -1, -1):
            for u in range(n - t, -1, -1):
                out.append((t, u, n - t - u))
    return out


def _code(t: int, u: int, v: int, n: int) -> int:
    return ((t * 16 + u) * 16 + v) * 16 + n


def hermite_integrals(alpha: Tensor, vec: Tensor, order: int, c: Optional[Dict[str, Tensor]] = None) -> Tensor:
    """Hermite Coulomb integrals ``R_tuv`` for ``t + u + v <= order``, in the order of :func:`_hermite_orders`.

    The auxiliary integrals ``R^n_tuv`` follow from ``R^n_000 = (-2 alpha)^n F_n`` by
    ``R^n_(t+1)uv = t R^(n+1)_(t-1)uv + x R^(n+1)_tuv`` (and likewise in ``y`` and ``z``), built up by total order.

    Parameters
    ----------
    alpha : Tensor
        Reduced exponents, any shape ``S``.
    vec : Tensor
        Separations ``(S, 3)``, bohr.
    order : int
        Highest total order.
    c : dict, optional
        The constants of :func:`coulomb_constants` (needed in TorchScript).

    Returns
    -------
    Tensor
        ``(S, H)`` with ``H`` the number of Hermite indices.
    """
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    f = _boys_of(alpha * (vec * vec).sum(-1), order, c)
    r: Dict[int, Tensor] = {}
    for n in range(order + 1):
        r[_code(0, 0, 0, n)] = (-2.0 * alpha) ** n * f[..., n]
    orders = _hermite_orders(order)
    for h in orders:
        t, u, v = h
        for n in range(order - t - u - v + 1):
            if t + u + v == 0:
                continue
            if t > 0:
                val = x * r[_code(t - 1, u, v, n + 1)]
                if t > 1:
                    val = val + (t - 1) * r[_code(t - 2, u, v, n + 1)]
            elif u > 0:
                val = y * r[_code(t, u - 1, v, n + 1)]
                if u > 1:
                    val = val + (u - 1) * r[_code(t, u - 2, v, n + 1)]
            else:
                val = z * r[_code(t, u, v - 1, n + 1)]
                if v > 1:
                    val = val + (v - 1) * r[_code(t, u, v - 2, n + 1)]
            r[_code(t, u, v, n)] = val
    return torch.stack([r[_code(h[0], h[1], h[2], 0)] for h in orders], -1)


#: The distinct orbital pairs ``(mu, nu)``, ``mu <= nu``, of an ``s``/``p`` center.
PAIRS: List[Tuple[int, int]] = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]

#: The Hermite terms of the products: orbital pair (index into ``PAIRS``), Hermite function and the power of
#: ``1 / (2 p)`` that multiplies it. ``s p_x`` has ``Lambda_100``, ``p_x p_x`` has ``Lambda_000`` and ``Lambda_200``
#: and ``p_x p_y`` has ``Lambda_110``.
TERMS: List[Tuple[int, Tuple[int, int, int], int]] = [
    (0, (0, 0, 0), 0), (1, (1, 0, 0), 1), (2, (0, 1, 0), 1), (3, (0, 0, 1), 1),
    (4, (0, 0, 0), 1), (5, (0, 0, 0), 1), (6, (0, 0, 0), 1), (4, (2, 0, 0), 2), (5, (0, 2, 0), 2),
    (6, (0, 0, 2), 2), (7, (1, 1, 0), 2), (8, (1, 0, 1), 2), (9, (0, 1, 1), 2)]


def _n_orb(terms: int) -> int:
    return 4 if terms == 13 else 1                                              # len(TERMS)


def one_center_products(alpha: Tensor, coef_s: Tensor, coef_p: Tensor, n_orb: int) -> Tuple[Tensor, Tensor]:
    """Hermite expansions of the products of the ``s`` and ``p`` functions of one center.

    The products of primitives ``i`` and ``j`` and of ``j`` and ``i`` share their exponent, so each unordered
    pair of primitives appears once, and only the nonzero Hermite terms of the distinct orbital pairs are kept.

    Parameters
    ----------
    alpha : Tensor
        Primitive exponents ``(N, K)`` shared by the ``s`` and ``p`` shells, bohr^-2.
    coef_s, coef_p : Tensor
        Contraction coefficients ``(N, K)`` of normalized primitives.
    n_orb : int
        Orbitals per center (1 or 4).

    Returns
    -------
    p : Tensor
        Exponents of the primitive products ``(N, K (K + 1) / 2)``.
    C : Tensor
        Coefficients ``(N, K (K + 1) / 2, T)`` of the Hermite terms (``TERMS``, or its first term when
        ``n_orb`` is 1), including the contraction coefficients and primitive norms.
    """
    K = alpha.shape[1]
    i, j = torch.triu_indices(K, K, device=alpha.device)
    p = alpha[:, i] + alpha[:, j]
    s, pp = coef_s * primitive_norm(alpha, 0), coef_p * primitive_norm(alpha, 1)
    # the s and p coefficients at the first and second primitive of every pair, (N, 2, K (K + 1) / 2)
    ci, cj = torch.stack([s[:, i], pp[:, i]], 1), torch.stack([s[:, j], pp[:, j]], 1)
    off = (i != j).to(alpha.dtype)
    half = 0.5 / p
    T = len(TERMS) if n_orb == 4 else 1
    mu, nu, power = device_constant(("coulomb_term_shells", T), lambda: _term_shells(T), alpha.device).unbind(0)
    w = ci[:, mu] * cj[:, nu] + off * ci[:, nu] * cj[:, mu]
    return p, (w * half[:, None, :] ** power[None, :, None].to(alpha.dtype)).transpose(1, 2)


def _term_shells(n_terms: int) -> List[List[int]]:
    """Per Hermite term of ``TERMS``: the shells (0 for ``s``, 1 for ``p``) of its two orbitals and its power of
    ``1 / (2 p)``."""
    rows = [[min(PAIRS[pair][0], 1), min(PAIRS[pair][1], 1), power] for pair, _, power in TERMS[:n_terms]]
    return [list(col) for col in zip(*rows)]


def _pair_index() -> List[int]:
    full = [0] * 16
    for k, (mu, nu) in enumerate(PAIRS):
        full[4 * mu + nu] = full[4 * nu + mu] = k
    return full


def _expand_pairs(vals: Tensor, n: int, dim: int, c: Dict[str, Tensor]) -> Tensor:
    """Distinct orbital pairs (``PAIRS`` order, or one pair) along ``dim`` to ``n x n`` orbital indices."""
    if n == 1:
        return vals
    return vals.index_select(dim, c["pair_index"])


def _attraction(p: Tensor, C: Tensor, vec: Tensor, c: Dict[str, Tensor]) -> Tensor:
    """:func:`point_charge_attraction` with the constants ``c``."""
    P, T = p.shape[0], C.shape[-1]
    n = _n_orb(T)
    r = hermite_integrals(p, vec[:, None, :].expand(-1, p.shape[1], -1), 2 if n == 4 else 0, c)
    rv = r.index_select(-1, c["terms_" + str(T)])                               # (P, KK, T)
    vals = ((C * rv) * (2.0 * math.pi / p)[:, :, None]).sum(1)                 # (P, T)
    vals = vals @ c["term_pairs_" + str(n)]
    return _expand_pairs(vals, n, 1, c).view(P, n, n)


def point_charge_attraction(p: Tensor, C: Tensor, vec: Tensor) -> Tensor:
    """Integrals ``(mu nu | 1 / r_C)`` of the products of one center with a unit point charge.

    Parameters
    ----------
    p, C : Tensor
        Products of the centre (:func:`one_center_products`) gathered per pair, ``(P, KK)`` and ``(P, KK, T)``.
    vec : Tensor
        ``A - C`` per pair, ``(P, 3)``, bohr.

    Returns
    -------
    Tensor
        ``(P, n, n)``, hartree per unit charge (positive).
    """
    return _attraction(p, C, vec, coulomb_constants(vec.device, vec.dtype))


@functools.lru_cache(maxsize=None)
def _coupling(ta: int, tb: int) -> Tuple[List[Tuple[int, int, int]], List[int], List[float]]:
    """For ``ta`` bra and ``tb`` ket terms: the Hermite indices needed, the position of each term pair in
    the product of the kept integrals and the ket terms, and the sign ``(-1)^(t'+u'+v')`` of the ket."""
    ha, hb = [h for _, h, _ in TERMS[:ta]], [h for _, h, _ in TERMS[:tb]]
    keys = sorted({(a[0] + b[0], a[1] + b[1], a[2] + b[2]) for a in ha for b in hb}, key=lambda h: (sum(h), h))
    where = {h: k for k, h in enumerate(keys)}
    index, sign = [], []
    for a in ha:
        for b in hb:
            index.append(where[(a[0] + b[0], a[1] + b[1], a[2] + b[2])] * tb + len(sign) % tb)
            sign.append(-1.0 if sum(b) % 2 else 1.0)
    return keys, index, sign


def _repulsion_terms(pa: Tensor, Ca: Tensor, pb: Tensor, Cb: Tensor, vec: Tensor, c: Dict[str, Tensor]) -> Tensor:
    """``(P, TA, TB)`` repulsion of the Hermite terms of the bra and ket products."""
    TA, TB = Ca.shape[-1], Cb.shape[-1]
    tag = str(TA) + "_" + str(TB)
    keys = c["keys_" + tag]
    order = (2 if TA > 1 else 0) + (2 if TB > 1 else 0)
    p, q = pa[:, :, None], pb[:, None, :]
    P, KA, KB, K = pa.shape[0], pa.shape[1], pb.shape[1], keys.shape[0]
    alpha = p * q / (p + q)                                                    # (P, KA, KB)
    r = hermite_integrals(alpha, vec[:, None, None, :].expand(-1, KA, KB, -1), order, c)
    pref = 2.0 * math.pi ** 2.5 / (p * q * torch.sqrt(p + q))
    R = r.index_select(-1, keys).transpose(-1, -2) * pref[..., None, :]        # (P, KA, K, KB)
    X = torch.bmm(R.reshape(P, KA * K, KB), Cb).reshape(P, KA, K * TB)         # (P, KA, K TB)
    Y = X.index_select(-1, c["index_" + tag]) * c["sign_" + tag]               # (P, KA, TA * TB)
    return (Ca[..., None] * Y.reshape(P, KA, TA, TB)).sum(1)


def _repulsion(pa: Tensor, Ca: Tensor, pb: Tensor, Cb: Tensor, vec: Tensor, c: Dict[str, Tensor]) -> Tensor:
    """:func:`two_center_repulsion` with the constants ``c``."""
    P = pa.shape[0]
    na, nb = _n_orb(Ca.shape[-1]), _n_orb(Cb.shape[-1])
    # pairs of primitives of more atom pairs than a chunk are evaluated in pieces to bound the memory
    chunk = 4096
    parts: List[Tensor] = []
    for s in range(0, max(P, 1), chunk):
        parts.append(_repulsion_terms(pa[s:s + chunk], Ca[s:s + chunk], pb[s:s + chunk], Cb[s:s + chunk],
                                      vec[s:s + chunk], c))
    vals = torch.cat(parts) if len(parts) > 1 else parts[0]
    vals = c["term_pairs_" + str(na)].t() @ vals @ c["term_pairs_" + str(nb)]
    vals = _expand_pairs(_expand_pairs(vals, na, 1, c), nb, 2, c)
    return vals.view(P, na, na, nb, nb)


def two_center_repulsion(pa: Tensor, Ca: Tensor, pb: Tensor, Cb: Tensor, vec: Tensor) -> Tensor:
    """Repulsion integrals ``(mu nu | lambda sigma)`` of the products of center A with those of B.

    Parameters
    ----------
    pa, Ca : Tensor
        Products of the A centres per pair, ``(P, KK)`` and ``(P, KK, T)`` (:func:`one_center_products`).
    pb, Cb : Tensor
        The same for the B centres.
    vec : Tensor
        ``A - B`` per pair, ``(P, 3)``, bohr.

    Returns
    -------
    Tensor
        ``(P, na, na, nb, nb)``, hartree.
    """
    return _repulsion(pa, Ca, pb, Cb, vec, coulomb_constants(vec.device, vec.dtype))


_CONSTANTS: Dict[Tuple[str, torch.dtype], Dict[str, Tensor]] = {}


def coulomb_constants(device: torch.device, dtype: torch.dtype) -> Dict[str, Tensor]:
    """The fixed tables of the integrals on ``device`` (made once): the Boys table up to the orders of two ``p``
    products, the Hermite indices of the attraction and of each bra-ket coupling with the positions and signs of
    the term pairs, and the maps from the terms to the orbital pairs."""
    key = (str(device), dtype)
    if key in _CONSTANTS:
        return _CONSTANTS[key]
    long = dict(dtype=torch.long, device=device)
    out = {"boys_table": _boys_table(4 + _TABLE_TERMS - 1, dtype, device),
           "pair_index": torch.tensor(_pair_index(), **long)}
    for n, terms in ((4, TERMS), (1, TERMS[:1])):
        m = torch.zeros(len(terms), len(PAIRS) if n == 4 else 1, dtype=dtype, device=device)
        for t, (pair, _, _) in enumerate(terms):
            m[t, pair] = 1.0
        out[f"term_pairs_{n}"] = m
        orders = _hermite_orders(2 if n == 4 else 0)
        out[f"terms_{len(terms)}"] = torch.tensor([orders.index(h) for _, h, _ in terms], **long)
    for ta in (len(TERMS), 1):
        for tb in (len(TERMS), 1):
            keys, index, sign = _coupling(ta, tb)
            orders = _hermite_orders((2 if ta > 1 else 0) + (2 if tb > 1 else 0))
            out[f"keys_{ta}_{tb}"] = torch.tensor([orders.index(h) for h in keys], **long)
            out[f"index_{ta}_{tb}"] = torch.tensor(index, **long)
            out[f"sign_{ta}_{tb}"] = torch.tensor(sign, dtype=dtype, device=device)
    _CONSTANTS[key] = out
    return out
