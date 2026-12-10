"""The OMx matrix build of small molecules on the CPU in NumPy.

:func:`pair_matrices` evaluates :func:`~.omx.omx_pair_matrices` with the same formulas, pair groups and index maps
on NumPy arrays, for evaluations without gradients whose arrays are so small that the cost of a PyTorch operation
outweighs its arithmetic (see :func:`fits`). The PyTorch form stays the reference that it is tested against.
"""
import functools
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor

from .gaussian_coulomb import _code, _hermite_orders, coulomb_constants

#: Largest number of atom pairs of a batch whose matrices are built on the host (CPU, no gradients), and the bound
#: with more than one thread (PyTorch's threads take larger arrays sooner).
HOST_BUILD_PAIRS = 7500
HOST_BUILD_PAIRS_THREADED = 500


def fits(pos: Tensor, n_pairs: int, need_grad: bool) -> bool:
    """Whether the matrices of a batch of ``n_pairs`` atom pairs with positions ``pos`` are built on the host: on a
    CPU, without gradients and with at most :data:`HOST_BUILD_PAIRS` pairs (:data:`HOST_BUILD_PAIRS_THREADED`
    with more than one thread)."""
    limit = HOST_BUILD_PAIRS if torch.get_num_threads() == 1 else HOST_BUILD_PAIRS_THREADED
    return not pos.is_cuda and not need_grad and not torch.jit.is_scripting() and n_pairs <= limit


@functools.lru_cache(maxsize=None)
def _constants(single: bool = False) -> Dict[str, np.ndarray]:
    """The tables of the build as arrays: float64, or float32 (``single``) for float32 positions."""
    from .omx import _SP_BLOCKS
    dtype = torch.float32 if single else torch.float64
    out = {name: t.numpy() for name, t in coulomb_constants(torch.device("cpu"), dtype).items()}
    real = out["boys_table"].dtype
    out["eye3"], out["sp_blocks"] = np.eye(3, dtype=real), np.array(_SP_BLOCKS, dtype=real)
    return out


def _erf(x: np.ndarray) -> np.ndarray:
    return torch.erf(torch.from_numpy(x)).numpy()


def _boys(t: np.ndarray, m_max: int, table: np.ndarray) -> np.ndarray:
    """:func:`~.gaussian_coulomb._boys_values`: the Taylor table below the limit, erf and upward recursion above."""
    terms, limit, step = 8, 12.0, 0.05
    if t.size == 0:
        return np.zeros(t.shape + (m_max + 1,), dtype=t.dtype)
    small = t < limit
    down = up = None
    if small.any():
        ts = np.where(small, t, 0.0)
        n = np.round(ts / step)
        md = (n * step - ts)[..., None]
        rows = table[n.astype(np.intp), :m_max + terms]
        # the Taylor sum F_m(t0 + d) = sum_k F_(m+k)(t0) (-d)^k / k! in Horner's form
        down = rows[..., terms - 1:terms + m_max]
        for k in range(terms - 2, -1, -1):
            down = rows[..., k:k + m_max + 1] + md / (k + 1) * down
    if not small.all():
        tl = np.where(small, limit, t)
        el = np.exp(-tl)
        ups = [0.5 * np.sqrt(math.pi / tl) * _erf(np.sqrt(tl))]
        for m in range(m_max):
            ups.append(((2 * m + 1) * ups[-1] - el) / (2.0 * tl))
        up = np.stack(ups, -1)
    if down is None:
        return up
    if up is None:
        return down
    return np.where(small[..., None], down, up)


@functools.lru_cache(maxsize=None)
def _hermite_plan(order: int) -> Tuple[List[Tuple[int, int, int, int]], List[int]]:
    """The recursion of :func:`~.gaussian_coulomb.hermite_integrals` as slots: per auxiliary integral after the
    ``order + 1`` starting ones, its axis, the slot it multiplies, the factor of the second term and its slot
    (``-1`` for none); then the slots of the Hermite indices in the order of ``_hermite_orders``."""
    slot = {_code(0, 0, 0, n): n for n in range(order + 1)}
    steps = []
    orders = _hermite_orders(order)
    for t, u, v in orders:
        for n in range(order - t - u - v + 1):
            if t + u + v == 0:
                continue
            if t > 0:
                axis, first, factor, second = 0, _code(t - 1, u, v, n + 1), t - 1, _code(t - 2, u, v, n + 1)
            elif u > 0:
                axis, first, factor, second = 1, _code(t, u - 1, v, n + 1), u - 1, _code(t, u - 2, v, n + 1)
            else:
                axis, first, factor, second = 2, _code(t, u, v - 1, n + 1), v - 1, _code(t, u, v - 2, n + 1)
            steps.append((axis, slot[first], factor, slot[second] if factor > 0 else -1))
            slot[_code(t, u, v, n)] = len(slot)
    return steps, [slot[_code(h[0], h[1], h[2], 0)] for h in orders]


def _hermite(alpha: np.ndarray, vec: np.ndarray, order: int, table: np.ndarray) -> np.ndarray:
    """:func:`~.gaussian_coulomb.hermite_integrals` for ``alpha`` of any shape and ``vec`` broadcasting to it
    with a last axis of 3."""
    xyz = (vec[..., 0], vec[..., 1], vec[..., 2])
    f = _boys(alpha * (vec * vec).sum(-1), order, table)
    r = [(-2.0 * alpha) ** n * f[..., n] for n in range(order + 1)]
    steps, out = _hermite_plan(order)
    for axis, first, factor, second in steps:
        val = xyz[axis] * r[first]
        if factor > 0:
            val = val + factor * r[second]
        r.append(val)
    return np.stack([r[s] for s in out], -1)


def _expand_pairs(vals: np.ndarray, n: int, axis: int, c: Dict[str, np.ndarray]) -> np.ndarray:
    return vals if n == 1 else np.take(vals, c["pair_index"], axis=axis)


def _attraction(p: np.ndarray, C: np.ndarray, vec: np.ndarray, c: Dict[str, np.ndarray]) -> np.ndarray:
    """:func:`~.gaussian_coulomb._attraction`."""
    P, T = p.shape[0], C.shape[-1]
    n = 4 if T == 13 else 1
    r = _hermite(p, vec[:, None, :], 2 if n == 4 else 0, c["boys_table"])
    rv = r[..., c["terms_" + str(T)]]
    vals = ((C * rv) * (2.0 * math.pi / p)[:, :, None]).sum(1)
    vals = vals @ c["term_pairs_" + str(n)]
    return _expand_pairs(vals, n, 1, c).reshape(P, n, n)


def _repulsion(pa: np.ndarray, Ca: np.ndarray, pb: np.ndarray, Cb: np.ndarray, vec: np.ndarray,
               c: Dict[str, np.ndarray]) -> np.ndarray:
    """:func:`~.gaussian_coulomb._repulsion` (one piece: the host takes small batches only)."""
    P, TA, TB = pa.shape[0], Ca.shape[-1], Cb.shape[-1]
    tag = str(TA) + "_" + str(TB)
    keys = c["keys_" + tag]
    order = (2 if TA > 1 else 0) + (2 if TB > 1 else 0)
    p, q = pa[:, :, None], pb[:, None, :]
    KA, KB, K = pa.shape[1], pb.shape[1], keys.shape[0]
    alpha = p * q / (p + q)
    r = _hermite(alpha, vec[:, None, None, :], order, c["boys_table"])
    pref = 2.0 * math.pi ** 2.5 / (p * q * np.sqrt(p + q))
    R = r[..., keys].swapaxes(-1, -2) * pref[..., None, :]
    X = np.matmul(R.reshape(P, KA * K, KB), Cb).reshape(P, KA, K * TB)
    Y = X[..., c["index_" + tag]] * c["sign_" + tag]
    vals = (Ca[..., None] * Y.reshape(P, KA, TA, TB)).sum(1)
    na, nb = (4 if TA == 13 else 1), (4 if TB == 13 else 1)
    vals = c["term_pairs_" + str(na)].T @ vals @ c["term_pairs_" + str(nb)]
    vals = _expand_pairs(_expand_pairs(vals, na, 1, c), nb, 2, c)
    return vals.reshape(P, na, na, nb, nb)


def _pair_repulsion(pA, EA, pB, EB, vec, hA, hB, c, one_group: int) -> np.ndarray:
    """:func:`~.omx._pair_repulsion` (the groups from the hydrogen flags)."""
    if vec.shape[0] < one_group:
        return _repulsion(pA, EA, pB, EB, vec, c)
    parts = [np.flatnonzero((hA if g >= 2 else ~hA) & (hB if g % 2 == 1 else ~hB)) for g in range(4)]
    W = np.zeros((vec.shape[0], 4, 4, 4, 4), dtype=vec.dtype)
    for group in range(4):
        a_h, b_h = group >= 2, group % 2 == 1
        sel = parts[group]
        if sel.size > 0:
            ca, cb = EA[sel], EB[sel]
            w = _repulsion(pA[sel], ca[..., :1] if a_h else ca, pB[sel], cb[..., :1] if b_h else cb, vec[sel], c)
            W[sel, :w.shape[1], :w.shape[2], :w.shape[3], :w.shape[4]] = w
    return W


def _primitive_pairs(vec, aA, aB):
    p = aA[:, :, None] + aB[:, None, :]
    fa, fb = aA[:, :, None] / p, aB[:, None, :] / p
    K = (math.pi / p) ** 1.5 * np.exp(-(aA[:, :, None] * fb) * (vec * vec).sum(-1)[:, None, None])
    return K, fa, fb, 0.5 / p


def _sp_overlaps(vec, aA, sA, pA, aB, sB, pB, eye):
    """:func:`~.omx._sp_overlaps`."""
    K, fa, fb, half = _primitive_pairs(vec, aA, aB)
    ss = (sA[:, :, None] * sB[:, None, :] * K).sum((1, 2))
    sp = -(sA[:, :, None] * pB[:, None, :] * K * fa).sum((1, 2))
    ps = (pA[:, :, None] * sB[:, None, :] * K * fb).sum((1, 2))
    wpp = pA[:, :, None] * pB[:, None, :] * K
    pp_r, pp_d = -(wpp * fa * fb).sum((1, 2)), (wpp * half).sum((1, 2))
    pp = pp_r[:, None, None] * vec[:, :, None] * vec[:, None, :] + pp_d[:, None, None] * eye
    top = np.concatenate([ss[:, None], sp[:, None] * vec], -1)
    bottom = np.concatenate([(ps[:, None] * vec)[:, :, None], pp], -1)
    return np.concatenate([top[:, None, :], bottom], 1)


def _sp_s_overlaps(vec, aA, sA, pA, aB, sB):
    """:func:`~.omx._sp_s_overlaps`."""
    K, _, fb, _ = _primitive_pairs(vec, aA, aB)
    ss = (sA[:, :, None] * sB[:, None, :] * K).sum((1, 2))
    ps = (pA[:, :, None] * sB[:, None, :] * K * fb).sum((1, 2))
    return np.concatenate([ss[:, None], ps[:, None] * vec], -1)


def _diag_embed(v: np.ndarray) -> np.ndarray:
    out = np.zeros(v.shape + (v.shape[-1],), dtype=v.dtype)
    i = np.arange(v.shape[-1])
    out[..., i, i] = v
    return out


def pair_matrices(el: Dict[str, Tensor], layout, pos: Tensor, ea: Tensor, has: Tensor, valid: Tensor, k: int,
                  second_order: bool, one_group: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`~.omx.omx_pair_matrices` on NumPy copies of its inputs (CPU tensors without gradients), in the
    dtype of ``pos``; the outputs are tensors sharing the arrays' memory."""
    real = np.float32 if pos.dtype == torch.float32 else np.float64
    c = _constants(real == np.float32)
    hartree = 1.0 / 3.674932248e-2                                                 # HARTREE
    e = {name: t.detach().numpy() for name, t in el.items()}
    pa, pb = layout.pair_a.numpy(), layout.pair_b.numpy()
    ea_, pos_ = ea.numpy(), pos.detach().numpy()
    n_pairs, n_atoms = pa.shape[0], ea_.shape[0]
    mask = np.zeros((n_atoms, 4), dtype=real)
    mask[:, :k] = has.numpy()

    eA, eB = ea_[pa], ea_[pb]
    TA, TB = e["table"][eA], e["table"][eB]
    bpiA, apiA, bcA, acA, fcA, za, rhoA = TA[:, 8], TA[:, 9], TA[:, 10], TA[:, 11], TA[:, 12], TA[:, 13], TA[:, 14]
    bpiB, apiB, bcB, acB, fcB, zb, rhoB = TB[:, 8], TB[:, 9], TB[:, 10], TB[:, 11], TB[:, 12], TB[:, 13], TB[:, 14]
    ussA, uppA, f2A, g1A, g2A, hA = TA[:, 15], TA[:, 16], TA[:, 17], TA[:, 18], TA[:, 19], TA[:, 20]
    ussB, uppB, f2B, g1B, g2B, hB = TB[:, 15], TB[:, 16], TB[:, 17], TB[:, 18], TB[:, 19], TB[:, 20]
    bA, bB = e["basis"][eA], e["basis"][eB]
    ra, rb = pos_[pa], pos_[pb]
    vec = rb - ra
    R = np.sqrt((vec * vec).sum(-1))
    ev = vec / R[:, None]
    mA, mB = mask[pa], mask[pb]
    mAA, mBB, mAB = mA[:, :, None] * mA[:, None, :], mB[:, :, None] * mB[:, None, :], mA[:, :, None] * mB[:, None, :]

    pA, EA, pB, EB = e["p"][eA], e["E"][eA], e["p"][eB], e["E"][eB]
    W = _pair_repulsion(pA, EA, pB, EB, ra - rb, hA > 0.5, hB > 0.5, c, one_group)
    W = W * (mAA[:, :, :, None, None] * mBB[:, None, None, :, :])
    mndo = 1.0 / np.sqrt(R * R + (rhoA + rhoB) ** 2)
    f = mndo / W[:, 0, 0, 0, 0]
    W2 = f[:, None, None, None, None] * W
    V = _attraction(np.concatenate([pA, pB]), np.concatenate([EA, EB]), np.concatenate([-vec, vec]), c)
    VA = -(zb * f)[:, None, None] * V[:n_pairs] * mAA
    VB = -(za * f)[:, None, None] * V[n_pairs:] * mBB
    e_core = f * za * zb / R

    S = _sp_overlaps(vec, bA[:, 0:3], bA[:, 3:6], bA[:, 6:9], bB[:, 0:3], bB[:, 3:6], bB[:, 6:9], c["eye3"]) * mAB
    s_core = _sp_s_overlaps(np.concatenate([vec, -vec]), np.concatenate([bA[:, 0:3], bB[:, 0:3]]),
                            np.concatenate([bA[:, 3:6], bB[:, 3:6]]), np.concatenate([bA[:, 6:9], bB[:, 6:9]]),
                            np.concatenate([bB[:, 9:12], bA[:, 9:12]]), np.concatenate([bB[:, 12:15], bA[:, 12:15]]))
    s_coreB = s_core[:n_pairs] * mA
    s_coreA = s_core[n_pairs:] * mB

    xhA, xhB = (hB > 0.5) & (hA < 0.5), (hA > 0.5) & (hB < 0.5)
    sA_, sB_ = np.where(xhA[:, None], TA[:, 4:8], TA[:, :4]), np.where(xhB[:, None], TB[:, 4:8], TB[:, :4])
    bsA, bpA, asA, apA = sA_[:, 0], sA_[:, 1], sA_[:, 2], sA_[:, 3]
    bsB, bpB, asB, apB = sB_[:, 0], sB_[:, 1], sB_[:, 2], sB_[:, 3]
    b1 = np.stack([bsA, bpA, bsA, bpA, bpiA, TA[:, 0], TA[:, 1], TB[:, 0], TB[:, 1]], -1)
    b2 = np.stack([bsB, bsB, bpB, bpB, bpiB, bcB, bcB, bcA, bcA], -1)
    a1 = np.stack([asA, apA, asA, apA, apiA, TA[:, 2], TA[:, 3], TB[:, 2], TB[:, 3]], -1)
    a2 = np.stack([asB, asB, apB, apB, apiB, acB, acB, acA, acA], -1)
    Rc = R[:, None]
    v = 0.5 * (b1 + b2) * np.sqrt(Rc) * np.exp(-(a1 + a2) * Rc * Rc)
    v_ss, v_ps, v_sp, v_sig, v_pi = v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]
    ee = ev[:, :, None] * ev[:, None, :]
    pp = -v_sig[:, None, None] * ee + v_pi[:, None, None] * (c["eye3"] - ee)
    beta = np.concatenate([np.concatenate([v_ss[:, None, None], -(v_sp[:, None] * ev)[:, None, :]], -1),
                           np.concatenate([(v_ps[:, None] * ev)[:, :, None], pp], -1)], -2) * mAB

    sc = np.stack([s_coreB, s_coreA])
    g = np.stack([np.concatenate([v[:, 5:6], v[:, 6:7] * ev], -1) * mA,
                  np.concatenate([v[:, 7:8], v[:, 8:9] * -ev], -1) * mB])
    Ve = -(sc[:, :, :, None] * g[:, :, None, :] + g[:, :, :, None] * sc[:, :, None, :])
    Ve = Ve - np.stack([fcB, fcA])[:, :, None, None] * sc[:, :, :, None] * sc[:, :, None, :]
    Ve = Ve * (1.0 - np.stack([hB, hA]))[:, :, None, None]

    LA = (_diag_embed(np.stack([ussA, uppA, uppA, uppA], -1))
          - (zb * f)[:, None, None] * W[:, :, :, 0, 0] * c["sp_blocks"]) * mAA
    LB = (_diag_embed(np.stack([ussB, uppB, uppB, uppB], -1))
          - (za * f)[:, None, None] * W[:, 0, 0, :, :] * c["sp_blocks"]) * mBB

    atom_blocks = _diag_embed(e["diag"][ea_]) * (mask[:, :, None] * mask[:, None, :])
    np.add.at(atom_blocks, pa, VA + Ve[0])
    np.add.at(atom_blocks, pb, VB + Ve[1])
    if second_order:
        St = S.swapaxes(1, 2)
        M_A, M_B = S @ St, St @ S
        tA = LA @ M_A + M_A @ LA - 2.0 * S @ LB @ St
        tB = LB @ M_B + M_B @ LB - 2.0 * St @ LA @ S
        np.add.at(atom_blocks, pa, (f2A / 8.0)[:, None, None] * tA)
        np.add.at(atom_blocks, pb, (f2B / 8.0)[:, None, None] * tB)

    dense = layout._dense_map(False).numpy()
    shape = (layout.n_struct, layout.n_basis, layout.n_basis)

    def scatter(atom, pair):
        return np.concatenate([atom.reshape(-1), pair.reshape(-1), np.zeros(1, dtype=real)])[dense].reshape(shape)

    zero_atoms = np.zeros((n_atoms, k, k), dtype=real)
    S_full = scatter(zero_atoms, S[:, :k, :k])
    beta_full = scatter(zero_atoms, beta[:, :k, :k])
    ones_atom = mask[:, :k, None] * mask[:, None, :k]
    phi1 = scatter(e["f1"][ea_][:, None, None] * ones_atom, (0.5 * (g1A + g1B))[:, None, None] * mAB[:, :k, :k])
    X = S_full @ beta_full
    H = scatter(atom_blocks[:, :k, :k], beta[:, :k, :k]) - 0.5 * phi1 * (X + X.swapaxes(1, 2))
    if second_order:
        lpA = (LA[:, 1, 1] + LA[:, 2, 2] + LA[:, 3, 3]) / 3.0
        lpB = (LB[:, 1, 1] + LB[:, 2, 2] + LB[:, 3, 3]) / 3.0
        kappa = S * (np.stack([LA[:, 0, 0], lpA, lpA, lpA], -1)[:, :, None]
                     - np.stack([LB[:, 0, 0], lpB, lpB, lpB], -1)[:, None, :])
        K = np.triu(scatter(zero_atoms, kappa[:, :k, :k]), 1)
        K = K - K.swapaxes(1, 2)
        phi2 = scatter(zero_atoms, (0.5 * (g2A + g2B))[:, None, None] * mAB[:, :k, :k])
        H = H + phi2 / 8.0 * (K @ S_full - S_full @ K)
    H = (H + _diag_embed((~valid.numpy()).astype(real) * (1.0e4 / hartree))) * hartree

    m = mask[:, :k]
    W1 = e["W1"][ea_][:, :k, :k, :k, :k] * (m[:, :, None, None, None] * m[:, None, :, None, None]
                                             * m[:, None, None, :, None] * m[:, None, None, None, :])
    return (torch.from_numpy(H), torch.from_numpy(W1), torch.from_numpy(W2[:, :k, :k, :k, :k] * hartree),
            torch.from_numpy(e_core * hartree))
