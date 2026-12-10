"""The SCF iterations of small systems on the CPU in NumPy.

:class:`HostLoop` runs the stages of :class:`~.scf.SCFLoop` (Fock matrices, DIIS, diagonalization, occupations,
density, commit) with the same formulas and index maps on NumPy arrays, for runs without gradients whose arrays are
so small that the cost of a PyTorch operation outweighs its arithmetic. The eigenvalue problems and the orbital
rotations stay with PyTorch. :func:`~.scf.scf_solve` selects it (see :func:`fits`); the converged quantities,
restarts and everything differentiable are computed from its state in PyTorch as for any loop.
"""
import contextlib
import ctypes
import functools
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import Tensor

from .bond_order import BondOrder, fock_host

#: Largest batch, in Fock matrix elements per spin, whose SCF iterations run on the host (CPU, no gradients), and
#: the bound with more than one thread (PyTorch's threads take larger matrices sooner).
HOST_SCF_ELEMENTS = 4 * 110 * 110
HOST_SCF_ELEMENTS_THREADED = 110 * 110
#: Basis size from which the host iterations rotate the orbitals near convergence (the PyTorch loop's is
#: :data:`~.scf.PSEUDO_MIN_BASIS`).
HOST_PSEUDO_MIN_BASIS = 64
#: Most steps of the Fermi-level search of smeared host iterations (it settles on the last bit far sooner).
FERMI_STEPS = 100


#: The density change that sets the SCF's safeguards without a density criterion (``tol_density`` infinite, the
#: default of the PM models: the energy change alone): the orbital gradient's tolerance, the check of the aufbau
#: occupation and the density criterion of float32 iterations are then those of this change.
DENSITY_GUARD = 1e-5


def guarded_density(tol_density: float) -> float:
    """``tol_density``, or :data:`DENSITY_GUARD` where it is infinite (no density criterion)."""
    return tol_density if tol_density < float("inf") else 1e-5                # DENSITY_GUARD


def gradient_tolerance(tol_density: float, single: bool) -> float:
    """The tolerance of the orbital gradient ``F P - P F`` (eV) that goes with the density tolerance
    ``tol_density`` (:func:`guarded_density`: it guards against a stalled SCF whose energy no longer changes):
    ``1e4`` times it, or ``40`` times for float32 matrices (``single``), the ratio of the round-off of their
    gradient to that of their density (see :func:`~.scf.float32_tolerance`)."""
    return (40.0 if single else 1.0e4) * guarded_density(tol_density)


def energy_round_off(single: bool) -> float:
    """Sixteen units in the last place of an energy (relative): changes below it count as none."""
    return 16.0 * (1.1920928955078125e-07 if single else 2.220446049250313e-16)


def fits(H: Tensor) -> bool:
    """Whether the SCF iterations on the core Hamiltonians ``H`` ``(B, n, n)`` run on the host: on a CPU, without
    gradients and with at most :data:`HOST_SCF_ELEMENTS` elements (:data:`HOST_SCF_ELEMENTS_THREADED` with more
    than one thread)."""
    limit = HOST_SCF_ELEMENTS
    if torch.get_num_threads() > 1:
        limit = min(limit, HOST_SCF_ELEMENTS_THREADED)
    return not H.is_cuda and not H.requires_grad and H.shape[0] * H.shape[-1] * H.shape[-1] <= limit


@functools.lru_cache(maxsize=None)
def _numpy_openblas():
    """The thread-count functions ``(get, set)`` of the OpenBLAS bundled with NumPy's wheels, or None (another
    BLAS, or none found)."""
    root = Path(np.__file__).parent
    for folder in (root.parent / "numpy.libs", root / ".libs", root / ".dylibs"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*openblas*")):
            try:
                lib = ctypes.CDLL(str(path))
            except OSError:
                continue
            for prefix, suffix in (("scipy_openblas", "64_"), ("scipy_openblas", ""), ("openblas", "64_"),
                                   ("openblas", "")):
                get = getattr(lib, f"{prefix}_get_num_threads{suffix}", None)
                put = getattr(lib, f"{prefix}_set_num_threads{suffix}", None)
                if get is not None and put is not None:
                    get.restype, get.argtypes = ctypes.c_int, []
                    put.restype, put.argtypes = None, [ctypes.c_int]
                    return get, put
    return None


@contextlib.contextmanager
def one_blas_thread():
    """NumPy's BLAS on one thread within the block. The host iterations alternate small NumPy products with
    PyTorch operations; OpenBLAS threads that wait busily between products would take the cores from PyTorch's
    threads."""
    blas = _numpy_openblas()
    before = blas[0]() if blas is not None else 1
    if before > 1:
        blas[1](1)
    try:
        yield
    finally:
        if before > 1:
            blas[1](before)


def _spacing(dtype) -> float:
    # the relative spacing of :func:`~.scf.degenerate_boundary`: 1024 units of round-off
    return 1024.0 * (2.220446049250313e-16 if dtype == np.float64 else 1.1920928955078125e-07)


class AufbauBoundary:
    """The aufbau boundary of the fixed electron counts ``n_occ`` ``(S, B)`` in ``n`` orbitals, for
    :func:`~.scf.canonical_orbitals` on host arrays: the check of :func:`~.scf.degenerate_boundary` reads the two
    orbital energies around the boundary of each row (cheap), and the new orbitals come where it finds a
    cluster."""

    def __init__(self, n_occ: np.ndarray, n: int):
        self.n_occ = n_occ
        B = n_occ.shape[-1]
        # the structure of each row with a boundary and the flat index of its highest occupied orbital
        self.pairs = [(r % B, r * n + int(k) - 1) for r, k in enumerate(n_occ.reshape(-1).tolist()) if 0 < k < n]
        if len(self.pairs) > 8:
            self.rows, self.below = (np.array(x, dtype=np.int64) for x in zip(*self.pairs))

    def canonical(self, eps: np.ndarray, C: np.ndarray, active: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """The orbitals ``C`` with the degenerate clusters across the boundary replaced, or None where there is
        none (in the structures ``active``, default all)."""
        if not self.split(eps, active):
            return None
        from .scf import canonical_orbitals
        out = canonical_orbitals(torch.from_numpy(eps), torch.from_numpy(C), torch.from_numpy(self.n_occ),
                                 None if active is None else torch.from_numpy(np.ascontiguousarray(active)))
        return None if out is None else out.numpy()

    def split(self, eps: np.ndarray, active: Optional[np.ndarray] = None) -> bool:
        """Whether the boundary of a structure ``active`` (default all) lies inside degenerate orbitals."""
        flat, spacing = eps.reshape(-1), _spacing(eps.dtype)
        if len(self.pairs) <= 8:
            for b, i in self.pairs:
                lo, hi = float(flat[i]), float(flat[i + 1])
                if hi - lo <= spacing * (1.0 + abs(lo) + abs(hi)) and (active is None or active[b]):
                    return True
            return False
        else:
            lo, hi = flat[self.below], flat[self.below + 1]
            near = hi - lo <= spacing * (1.0 + np.abs(lo) + np.abs(hi))
            if active is not None:
                near &= active[self.rows]
            return bool(near.any())


def degenerate_mean(eps: np.ndarray) -> np.ndarray:
    """:func:`~.scf.degenerate_mean` of host arrays: each run of orbital energies degenerate to round-off and not
    already equal replaced by its mean (in the arrays' dtype); ``eps`` itself where there is none."""
    spacing = _spacing(eps.dtype)
    gap = eps[..., 1:] - eps[..., :-1]
    if gap.size == 0 or gap.min() > spacing * (1.0 + 2.0 * float(np.abs(eps).max())):
        return eps                                 # no two energies close enough (the usual case)
    size = np.abs(eps)
    near = gap <= spacing * (1.0 + size[..., 1:] + size[..., :-1])
    split = near & (gap != 0)
    if not split.any():
        return eps
    n = eps.shape[-1]
    out = eps.copy()
    rows, flat, near = eps.reshape(-1, n), out.reshape(-1, n), near.reshape(-1, n - 1)
    for r in np.flatnonzero(split.reshape(-1, n - 1).any(-1)):
        i = 0
        while i < n - 1:
            j = i
            while j < n - 1 and near[r, j]:
                j += 1
            if j > i:
                flat[r, i:j + 1] = rows[r, i:j + 1].mean(dtype=eps.dtype)
            i = j + 1
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # the exponent clipped where the result is zero to round-off anyway (no overflow warning to silence)
    limit = 80.0 if x.dtype == np.float32 else 700.0
    return 1.0 / (1.0 + np.exp(-np.clip(x, -limit, limit)))


class _TwoElectron:
    """:func:`~.scf.two_electron` on NumPy copies of the packed integrals of a layout, with the pairs grouped by
    the orbital counts of their atoms whatever the packing (a padded group costs NumPy more than more groups)."""

    def __init__(self, layout, one: Dict[str, Tensor], groups):
        n, k = layout.n_basis, layout.k
        self.shape = (layout.n_struct, n, n)
        ao, struct = layout.ao.numpy(), layout.atom_struct.numpy()
        n_orb = (ao < n).sum(1)
        # atom blocks (N, k, k): their elements in the flat matrices, the padding orbitals left out
        rows, cols = ao[:, :, None], ao[:, None, :]
        dest = ((struct[:, None, None] * n + rows) * n + cols).reshape(-1)
        self.atom_keep = np.flatnonzero(((rows < n) & (cols < n)).reshape(-1))
        self.atom_dest = dest[self.atom_keep]
        self.atom_size = ao.shape[0] * k * k
        self.coulomb = one["coulomb"].detach().numpy()
        self.exchange = one["exchange"].detach().numpy()
        self.closed = self.coulomb - 0.5 * self.exchange
        self.groups = []
        for (kpa, kpb, _, ia_p, ib_p), (_, _, _, Wc, Wx) in zip(layout.pair_groups(), groups):
            ia_p, ib_p = ia_p.numpy(), ib_p.numpy()
            Wc, Wx = Wc.detach().numpy(), Wx.detach().numpy()
            code = n_orb[ia_p] * 16 + n_orb[ib_p]
            for c in np.unique(code):
                ka, kb = int(c) // 16, int(c) % 16
                if ka == 0 or kb == 0:
                    continue                    # pairs with an atom without orbitals (the ghosts of a bucket)
                sel = np.flatnonzero(code == c)
                ia, ib = ia_p[sel], ib_p[sel]
                s = struct[ia][:, None, None]
                oa, ob = ao[ia, :ka], ao[ib, :kb]
                ra, rb = np.arange(ka), np.arange(kb)
                # the group's elements of the packed blocks: (mu nu | la si) at rows mu kpa + nu, columns
                # la kpb + si; the exchange form at rows mu kpb + la, columns nu kpb + si
                ca = (ra[:, None] * kpa + ra[None, :]).reshape(-1)
                cb = (rb[:, None] * kpb + rb[None, :]).reshape(-1)
                cx = (ra[:, None] * kpb + rb[None, :]).reshape(-1)
                self.groups.append({
                    "ka": ka, "kb": kb,
                    "Wc": np.ascontiguousarray(Wc[sel[:, None, None], ca[None, :, None], cb[None, None, :]]),
                    "Wx": np.ascontiguousarray(Wx[sel[:, None, None], cx[None, :, None], cx[None, None, :]]),
                    "aa": ((s * n + oa[:, :, None]) * n + oa[:, None, :]).reshape(-1),
                    "bb": ((s * n + ob[:, :, None]) * n + ob[:, None, :]).reshape(-1),
                    "ab": ((s * n + oa[:, :, None]) * n + ob[:, None, :]).reshape(-1),
                    "ba": ((s * n + ob[:, None, :]) * n + oa[:, :, None]).reshape(-1),
                    "acc_a": ((ia[:, None, None] * k + ra[:, None]) * k + ra[None, :]).reshape(-1),
                    "acc_b": ((ib[:, None, None] * k + rb[:, None]) * k + rb[None, :]).reshape(-1)})

    def _atom_blocks(self, P: np.ndarray) -> np.ndarray:
        out = np.zeros(self.atom_size, dtype=P.dtype)
        out[self.atom_keep] = P.reshape(-1)[self.atom_dest]
        return out.reshape(self.coulomb.shape[0], -1, 1)

    def __call__(self, P_total: np.ndarray, P_spin: np.ndarray, exchange: float, closed: bool) -> np.ndarray:
        Paa = self._atom_blocks(P_total)
        if closed:
            atom = np.matmul(self.closed, Paa)
        else:
            atom = np.matmul(self.coulomb, Paa) - exchange * np.matmul(self.exchange, self._atom_blocks(P_spin))
        flat = atom.reshape(-1)
        Pt, Ps = P_total.reshape(-1), P_spin.reshape(-1)
        out = np.zeros(P_total.size, dtype=P_total.dtype)
        for g in self.groups:
            ka, kb = g["ka"], g["kb"]
            coul_a = np.matmul(g["Wc"], Pt[g["bb"]].reshape(-1, kb * kb, 1))
            coul_b = np.matmul(Pt[g["aa"]].reshape(-1, 1, ka * ka), g["Wc"])
            if flat.dtype == np.float64:
                flat = (flat + np.bincount(g["acc_a"], coul_a.reshape(-1), self.atom_size)
                        + np.bincount(g["acc_b"], coul_b.reshape(-1), self.atom_size))
            else:
                # in the arrays' dtype (bincount sums in float64)
                np.add.at(flat, g["acc_a"], coul_a.reshape(-1))
                np.add.at(flat, g["acc_b"], coul_b.reshape(-1))
            pair = (-exchange * np.matmul(g["Wx"], Ps[g["ab"]].reshape(-1, ka * kb, 1))).reshape(-1)
            # each off-diagonal block at (A, B) and its transpose at (B, A); every element has one source
            out[g["ab"]] = pair
            out[g["ba"]] = pair
        out[self.atom_dest] = flat[self.atom_keep]
        return out.reshape(self.shape)


class _HostDIIS:
    """The host-count form of :class:`~.scf.DIIS` on NumPy arrays; after :meth:`reset_rows`, or an extrapolation
    that takes the matrices of some structures only, a count per structure (the device form)."""

    def __init__(self, nb: int, fock_shape: List[int], n_error: int, size: int, dtype):
        self.size = size
        self.n = 0
        self.shared = True
        self.count = np.zeros(nb, dtype=np.int64)
        self.focks = np.zeros([nb, size] + fock_shape, dtype=dtype)
        self.errors = np.zeros([nb, size, n_error], dtype=dtype)
        self.gram = np.zeros([nb, size, size], dtype=dtype)
        self.eye = np.eye(size, dtype=dtype)

    def reset(self) -> None:
        self.n = 0
        self.shared = True

    def _split(self) -> None:
        if self.shared:
            self.count.fill(self.n)
            self.shared = False

    def reset_rows(self, rows: np.ndarray) -> None:
        """Forget the history of the structures ``rows`` (a mask)."""
        if rows.all():
            self.reset()
        elif rows.any():
            self._split()
            self.count[rows] = 0
            self.gram[rows] = 0.0

    def extrapolate(self, F: np.ndarray, err: np.ndarray, rows: Optional[np.ndarray] = None) -> np.ndarray:
        if rows is not None or not self.shared:
            self._split()
            return self._rows(F, err, rows)
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        slot = self.n % self.size
        self.n += 1
        m = min(self.n, self.size)
        self.errors[:, slot] = e
        self.focks[:, slot] = F
        row = np.matmul(self.errors[:, :m], e[:, :, None])[..., 0]
        self.gram[:, slot, :m] = row
        self.gram[:, :m, slot] = row
        if m < 2:
            return F
        Bm = self.gram[:, :m, :m]
        scale = np.maximum(np.abs(np.diagonal(Bm, axis1=1, axis2=2)).max(-1), 1e-30)
        Bm = Bm / scale[:, None, None] + 1e-12 * self.eye[:m, :m]
        # min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1)
        y, ok = _solve(Bm)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = y / y.sum(-1, keepdims=True)
        out = np.matmul(c[:, None, :], self.focks[:, :m].reshape(nb, m, -1)).reshape(F.shape)
        return np.where(ok.reshape([-1] + [1] * (F.ndim - 1)), out, F)

    def _rows(self, F: np.ndarray, err: np.ndarray, rows: Optional[np.ndarray]) -> np.ndarray:
        # the device form: the whole ring, the slots a structure has not filled decoupled
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        idx = np.arange(nb) if rows is None else np.flatnonzero(rows)
        slot = self.count[idx] % self.size
        self.count[idx] += 1
        self.errors[idx, slot] = e[idx]
        self.focks[idx, slot] = F[idx]
        valid = np.arange(self.size)[None, :] < self.count[:, None]
        row = np.where(valid, np.matmul(self.errors, e[:, :, None])[..., 0], 0.0)[idx]
        self.gram[idx, slot, :] = row
        self.gram[idx, :, slot] = row
        pair = valid[:, :, None] & valid[:, None, :]
        scale = np.maximum(np.where(valid, np.abs(np.diagonal(self.gram, axis1=1, axis2=2)), 0.0).max(-1), 1e-30)
        Bm = np.where(pair, self.gram / scale[:, None, None] + 1e-12 * self.eye, self.eye)
        y, ok = _solve(Bm, valid.astype(Bm.dtype))
        with np.errstate(invalid="ignore", divide="ignore"):
            c = y / y.sum(-1, keepdims=True)
        out = np.matmul(c[:, None, :], self.focks.reshape(nb, self.size, -1)).reshape(F.shape)
        use = (self.count >= 2) & ok
        return np.where(use.reshape([-1] + [1] * (F.ndim - 1)), out, F)


def _solve(A: np.ndarray, rhs: Optional[np.ndarray] = None):
    """``A^-1 1`` (or ``A^-1 rhs``) of each matrix of ``A`` and whether it is regular (the singular ones keep
    zeros)."""
    ones = (np.ones(A.shape[:2], dtype=A.dtype) if rhs is None else rhs)[..., None]
    try:
        return np.linalg.solve(A, ones)[..., 0], np.ones(A.shape[0], dtype=bool)
    except np.linalg.LinAlgError:
        y, ok = np.zeros(A.shape[:2], dtype=A.dtype), np.zeros(A.shape[0], dtype=bool)
        for b in range(A.shape[0]):
            try:
                y[b] = np.linalg.solve(A[b], ones[b])[:, 0]
                ok[b] = True
            except np.linalg.LinAlgError:
                pass
        return y, ok


class HostLoop:
    """The stages of :class:`~.scf.SCFLoop` (its launched CPU form) on NumPy arrays, for :func:`~.scf.solve_scf`.

    The state that the PyTorch side reads (densities, orbitals, active structures, changes) is exposed as tensors
    sharing the arrays' memory.
    """

    def __init__(self, layout, H: Tensor, W1: Dict[str, Tensor], W2, n_occ: Tensor, weight: float,
                 unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
                 bond_order: Optional[BondOrder] = None, quasi_newton: bool = False):
        from .scf import RotationDIIS
        self.bond_order = bond_order
        self.blocks = blocks
        self.quasi_newton = quasi_newton
        self.rotations = RotationDIIS(diis_size)
        self.flag = torch.zeros([H.shape[0]], dtype=torch.bool)
        # with quasi_newton the structures whose last iteration was a rotation (see scf.SCFLoop)
        self.on = torch.zeros([H.shape[0]], dtype=torch.bool)
        self.on_all = self.on_any = self.holding = False
        self.schedule = None
        self.shift = 0.0
        self.H = H.detach().numpy()
        self.n_occ = n_occ.numpy()
        self._boundary = AufbauBoundary(self.n_occ, H.shape[-1])
        self.weight = weight
        self.unrestricted = unrestricted
        self.filled = filled
        self.two = _TwoElectron(layout, W1, W2)
        S = 2 if unrestricted else 1
        B, n = H.shape[0], H.shape[-1]
        dt = self.H.dtype
        self._P = np.zeros((S, B, n, n), dtype=dt)
        self._C = np.zeros((S, B, n, n), dtype=dt)
        self.Fx = np.zeros((S, B, n, n), dtype=dt)
        self.P_new = self._P
        self.C_new = np.zeros((S, B, n, n), dtype=dt)
        self.occ = np.zeros((S, B, n), dtype=dt)
        self.occ_new = self.occ
        self.eps = np.zeros((S, B, n), dtype=dt)
        self.aufbau: Optional[np.ndarray] = None
        self.e_old = np.full(B, np.inf, dtype=dt)
        self._dP = np.zeros(B, dtype=dt)
        self._dE = np.zeros(B, dtype=dt)
        self._dG = np.zeros(B, dtype=dt)
        self._active = np.ones(B, dtype=bool)
        self.settling = np.zeros(B, dtype=bool)
        self.stuck = np.zeros(B, dtype=bool)
        self.tol = np.zeros(3, dtype=dt)
        self.loose = np.zeros(B, dtype=dt)
        self.diis = _HostDIIS(B, [S, n, n], S * n * n, diis_size, dt)

    @property
    def P(self) -> Tensor:
        return torch.from_numpy(self._P)

    @property
    def C(self) -> Tensor:
        return torch.from_numpy(self._C)

    @property
    def active(self) -> Tensor:
        return torch.from_numpy(self._active)

    @property
    def dP(self) -> Tensor:
        return torch.from_numpy(self._dP)

    @property
    def dE(self) -> Tensor:
        return torch.from_numpy(self._dE)

    @property
    def dG(self) -> Tensor:
        return torch.from_numpy(self._dG)

    def start(self, P: Tensor) -> None:
        """Start from the densities ``P`` ``(S, B, n, n)`` (no orbitals: the first iteration diagonalizes)."""
        self._P = P.detach().numpy().copy()
        self.e_old.fill(np.inf)
        self._active.fill(True)
        self.stuck.fill(False)
        self.diis.reset()
        self.rotations.reset()
        self._set_on(torch.zeros_like(self.on))

    def _set_on(self, on: Tensor) -> None:
        self.on = on
        self.on_all = self.quasi_newton and bool(on.all())
        self.on_any = self.quasi_newton and bool(on.any())

    def set_loose(self, loose: Tensor) -> None:
        """A density tolerance per structure that holds where larger than the run's (see
        :meth:`~.scf.SCFLoop.set_loose`)."""
        self.loose[:] = loose.detach().cpu().numpy()

    def settle(self, on: bool, tol_density: float, tol_energy: float) -> None:
        self.tol[:] = (tol_density, tol_energy, gradient_tolerance(tol_density, self.tol.dtype == np.float32))
        self.settling.fill(on)

    def _fock_energy(self, P: np.ndarray):
        H = self.H
        if self.unrestricted:
            tot = P[0] + P[1]
            F = np.stack([H + self.two(tot, P[s], 1.0, False) for s in range(2)])
            energy = 0.5 * ((tot * H).sum((-1, -2)) + (P * F).sum((0, -1, -2)))
        else:
            p = P[0]
            F = (H + self.two(p, p, 0.5, True))[None]
            tot = p
            energy = 0.5 * (p * (H + F[0])).sum((-1, -2))
        if self.bond_order is not None:
            F_h, E_h = fock_host(self.bond_order, torch.from_numpy(tot))
            if F_h is not None:
                F = F + F_h.numpy()[None]
            energy = energy + E_h.numpy()
        return F, energy.astype(H.dtype, copy=False)

    def fock_step(self) -> None:
        F, energy = self._fock_energy(self._P)
        if self.on_all:
            # the rotation extrapolates and gives the orbital gradient
            self.Fx = F
        else:
            # F and P are symmetric: P F = (F P)^T
            FP = np.matmul(F, self._P)
            err = FP - FP.swapaxes(-1, -2)
            # err is antisymmetric to the bit, so its largest entry is its largest magnitude (no abs pass)
            grad = np.where(self._active, err.max(axis=(0, 2, 3)), 0.0)
            rows, plain = None, self.stuck
            if self.on_any:
                # the structures still rotating keep their rotation's gradient and take no extrapolation
                on = self.on.numpy()
                rows, plain = ~on, self.stuck | on
                grad = np.where(on & self._active, self._dG, grad)
            self._dG = grad.astype(F.dtype, copy=False)
            Fx = self.diis.extrapolate(F.transpose(1, 0, 2, 3), err.transpose(1, 0, 2, 3), rows)
            self.Fx = np.where(plain[None, :, None, None], F, Fx.transpose(1, 0, 2, 3))
        # changes within the round-off of the energy (16 units in its last place) count as none
        de = np.abs(energy - self.e_old) - energy_round_off(energy.dtype == np.float32) * np.abs(energy)
        self._dE = np.where(self._active, np.maximum(de, 0.0), 0.0).astype(F.dtype, copy=False)
        self.e_old = energy.copy()

    def rotate_step(self, rows: Optional[Tensor] = None) -> None:
        """The orbitals of the extrapolated Fock matrices by rotation of the previous ones (the PyTorch form of
        :class:`~.scf.SCFLoop` on views of the arrays: a few products in place of a diagonalization); ``rows``
        as there."""
        from .scf import _pseudo_diagonalize, quasi_newton_rotation
        Fx = torch.from_numpy(self.Fx)
        if self.quasi_newton:
            # the loop starts from a density, so the orbital energies are those of a diagonalization
            C, self.flag, grad = quasi_newton_rotation(Fx, self.C, torch.from_numpy(self.eps),
                                                       torch.from_numpy(self.occ), self.blocks, self.rotations)
            took = torch.ones_like(self.on) if rows is None else rows
            on, t = self.on.numpy(), took.numpy()
            self._dG = np.where(on & t & self._active, grad.numpy(), self._dG).astype(self.Fx.dtype, copy=False)
            if rows is not None:
                self.diis.reset_rows(on & ~t)
                self.rotations.reset_rows(~rows)
            self._set_on(took)
        else:
            C, self.flag = _pseudo_diagonalize(Fx, self.C, torch.from_numpy(self.occ > 0), self.blocks)
        self._changes(C.numpy(), self.occ, self.filled)

    def hold(self) -> List[np.ndarray]:
        """The rotated state before a diagonalization of the same iteration (see :meth:`~.scf.SCFLoop.hold`)."""
        self.holding = True
        return [x.copy() for x in (self.C_new, self.occ_new, self.P_new, self._dP, self.eps)]

    def merge(self, keep: Tensor, held: List[np.ndarray]) -> None:
        """The state of :meth:`hold` for the structures ``keep``, the diagonalized one for the others."""
        k = keep.numpy()
        self.C_new = np.where(k[None, :, None, None], held[0], self.C_new)
        self.occ_new = np.where(k[None, :, None], held[1], self.occ_new)
        self.P_new = np.where(k[None, :, None, None], held[2], self.P_new)
        self._dP = np.where(k, held[3], self._dP)
        self.eps = np.where(k[None, :, None], held[4], self.eps)
        self.holding = False
        if self.on_any:
            self.diis.reset_rows(self.on.numpy() & ~k)
            self.rotations.reset_rows(~keep)
            self._set_on(self.on & keep)

    def progress(self):
        """The density change of the last iteration and the structures still iterating (see
        :meth:`~.scf.SCFLoop.progress`)."""
        return self._dP.tolist(), self._active.tolist()

    def diagonalize(self) -> None:
        from .scf import eigh
        if self.on_any and not self.holding:
            # the rotations' history and the Fock matrices extrapolated before them are of other orbitals
            self.diis.reset_rows(self.on.numpy())
            self.rotations.reset()
            self._set_on(torch.zeros_like(self.on))
        idx = np.flatnonzero(self._active)
        if idx.size < self._active.size:
            # only the structures still iterating
            if idx.size > 0:
                eps, C = eigh(torch.from_numpy(np.ascontiguousarray(self.Fx[:, idx])))
                self.eps = self.eps.copy()
                self.eps[:, idx] = eps.numpy()
                self.C_new = self.C_new.copy()
                self.C_new[:, idx] = C.numpy()
                self._canonical(self._active)
            return
        eps, C = eigh(torch.from_numpy(np.ascontiguousarray(self.Fx)))
        self.eps, self.C_new = eps.numpy(), C.numpy()
        self._canonical()

    def _canonical(self, rows: Optional[np.ndarray] = None) -> None:
        C = self._boundary.canonical(self.eps, self.C_new, rows)
        if C is not None:
            self.C_new = C

    def _fermi(self, kt: float) -> np.ndarray:
        eps, w = degenerate_mean(self.eps), self.weight
        target = self.n_occ.astype(eps.dtype) * w
        lo = eps.min(-1) - 50.0 * kt - 1.0
        hi = eps.max(-1) + 50.0 * kt + 1.0
        # Newton steps on the electron count, kept inside a bisection bracket, until the count is the target to
        # round-off (the Fermi level of the PyTorch section search, in a few steps instead of a fixed many)
        done = 8.0 * np.finfo(eps.dtype).eps * np.maximum(target, 1.0)
        # first guess: halfway between the highest occupied and lowest empty orbital of the aufbau occupations
        n = eps.shape[-1]
        k = np.clip(self.n_occ, 1, n)[..., None]
        mu = 0.5 * (np.take_along_axis(eps, k - 1, -1) + np.take_along_axis(eps, np.minimum(k, n - 1), -1))[..., 0]
        for _ in range(FERMI_STEPS):
            f = w * _sigmoid((mu[..., None] - eps) / kt)
            excess = f.sum(-1) - target
            if bool((np.abs(excess) <= done).all()):
                return f
            more = excess > 0
            hi, lo = np.where(more, mu, hi), np.where(more, lo, mu)
            slope = (f * (1.0 - f / w)).sum(-1) / kt
            step = mu - np.divide(excess, slope, out=np.full_like(excess, np.inf), where=slope > 0)
            new = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
            if np.array_equal(new, mu):              # settled on the last bit
                return f
            mu = new
        return w * _sigmoid((mu[..., None] - eps) / kt)

    def _changes(self, C: np.ndarray, occ: np.ndarray, m: Optional[int]) -> None:
        if m is None:
            filled = np.flatnonzero((occ != 0).reshape(-1, occ.shape[-1]).any(0))
            m = int(filled.max()) + 1 if filled.size > 0 else 0
        Cm = C[..., :m]
        P_new = np.matmul(Cm * occ[..., None, :m], Cm.swapaxes(-1, -2))
        self.C_new, self.occ_new, self.P_new = C, occ, P_new
        change = np.abs(P_new - self._P).max(axis=(0, 2, 3))
        self._dP = np.where(self._active, change, 0.0).astype(P_new.dtype, copy=False)

    def occupy(self, kt: float = 0.0) -> None:
        if kt > 0.0:
            self._changes(self.C_new, self._fermi(kt), None)
            return
        # the eigenvalues come in ascending order, so the aufbau occupations are the same at every iteration
        occ = self.aufbau
        if occ is None:
            rank = np.arange(self.eps.shape[-1])
            occ = np.where(rank < self.n_occ[..., None], self.weight, 0.0).astype(self.eps.dtype)
            self.aufbau = occ
        self._changes(self.C_new, occ, self.filled)

    def commit(self) -> None:
        a = self._active
        if a.all():
            self._P, self._C, self.occ = self.P_new, self.C_new, self.occ_new
        else:
            self._P = np.where(a[None, :, None, None], self.P_new, self._P)
            self._C = np.where(a[None, :, None, None], self.C_new, self._C)
            self.occ = np.where(a[None, :, None], self.occ_new, self.occ)
        # the structures converged in this iteration stop here; those whose density and energy no longer change
        # while the orbital gradient stays take a plain step next (the density change by the guard of
        # :func:`guarded_density` without a density criterion)
        settled = (self._dE < self.tol[1]) & self.settling
        done = settled & (self._dP < np.maximum(self.loose, self.tol[0])) & (self._dG < self.tol[2])
        self.stuck = settled & (self._dP < guarded_density(float(self.tol[0]))) & ~done & a
        self._active = a & ~done

    def changes(self) -> List[float]:
        """The largest density and energy changes and orbital gradient of the last iteration."""
        return [float(self._dP.max()), float(self._dE.max()), float(self._dG.max())]
