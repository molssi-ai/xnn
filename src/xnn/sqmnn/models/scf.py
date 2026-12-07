"""Self-consistent field of the NDDO Hamiltonian, batched over structures.

The basis is orthonormal (zero differential overlap), so the Roothaan-Hall
equations are ordinary eigenvalue problems ``F C = C e``. A batch of
structures is solved together: every structure's matrices are padded to the
largest basis, padding orbitals get a large diagonal so they stay empty, and
the Fock matrix is assembled from atom blocks:

* one-center: ``F_mu nu += sum_la si P_la si [(mu nu|la si) - 1/2 (mu la|nu si)]``
  over the atom's own orbitals, plus the Coulomb term ``sum_B (mu nu|la si)_AB
  P_la si`` of every other atom;
* two-center: ``F_mu la -= 1/2 sum_nu si (mu nu|la si)_AB P_nu si``;

(spin-unrestricted: the Coulomb term from the total density and the
exchange terms, without the factor 1/2, from each spin density).
Convergence is accelerated with Pulay's DIIS on the commutator ``FP - PF``. A run that stops improving goes
on with plain level-shifted iterations (see :func:`solve_scf`).

:class:`SCFDensity` returns the converged densities as a differentiable
function of the core Hamiltonian and the two-electron integrals: its
backward pass solves the coupled-perturbed (linear-response) equations, so
properties that depend on the density (dipole moments, charges, forces of
force-trained parameters) have exact parameter gradients.
"""
import warnings
import weakref
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from torch import Tensor

from xnn.common.models.fast import graph_capture

from . import scf_cpp, scf_host
from .bond_order import (
    BondOrder,
    cloned,
    fock_host,
    kernel,
    kernel_at,
    kernel_host,
    linearized,
    linearized_host,
    total_density,
    with_values,
)
from .bond_order import fock as bond_order_fock
from .bond_order import index as bond_order_index
from .bond_order import load as load_bond_order
from .graphed import GraphedFunction, synchronizes
from .scf_host import energy_round_off, gradient_tolerance

PAD_ENERGY = 1.0e4   # diagonal of the padding orbitals (eV)
# below this many pairs, all pairs form one group padded to the largest orbital count (fewer, larger operations),
# per device type (measured crossovers; a GPU is bound by kernel launches longer), and on a CPU with one or two
# threads, where the padding's arithmetic weighs sooner (see group_min_pairs)
GROUP_MIN_PAIRS = {"cpu": 1500, "cuda": 15000}
GROUP_MIN_PAIRS_THREADS = {1: 300, 2: 900}
# below this basis size the iterations diagonalize in full (cheaper than the orbital rotations), per device type
PSEUDO_MIN_BASIS = {"cpu": 110, "cuda": 48}
# below this largest density change the iterations rotate the previous orbitals (on a GPU a full diagonalization
# costs several rotated iterations, so it rotates earlier)
PSEUDO_THRESHOLD = {"cpu": 0.05, "cuda": 0.5}
# whether a warm start (the previous geometry's orbitals given) rotates them from its first iteration instead of
# first diagonalizing the Fock matrix of the previous density
WARM_ORBITALS = {"cpu": False, "cuda": True}
# evaluations of a batch composition launched before its CUDA graphs are captured (a capture costs about as much
# as ten replays save, so compositions met once or twice never pay for one)
CAPTURE_AFTER = 2
# iterations without a new smallest density change (after the smeared ones) after which a run counts as stalled and
# goes on with level-shifted iterations (see solve_scf); 0 never
STALL_PATIENCE = 40
# the shift (eV) of the virtual orbitals in those iterations
LEVEL_SHIFT = 1.0
#: Fraction of a GPU's memory that the CUDA graphs of one model may hold (see :class:`SCFGraphCache`); compositions
#: met when it is taken run launched.
GRAPH_MEMORY = 0.2


def _host_eigh(n: int, count: int = 1) -> bool:
    """Whether ``count`` eigenvalue problems of ``n`` basis functions on a GPU are solved on the host: one or two
    small matrices (LAPACK, with the two transfers, is faster there than the GPU solver; a batch is not)."""
    return count <= 2 and count * n <= 200


def eigh(A: Tensor) -> Tuple[Tensor, Tensor]:
    """``torch.linalg.eigh`` of symmetric matrices; on a GPU one or two small ones on the host (see
    :func:`_host_eigh`; never inside a CUDA graph)."""
    count = 1
    for d in A.shape[:-2]:
        count *= d
    if A.is_cuda and _host_eigh(A.shape[-1], count):
        e, v = torch.linalg.eigh(A.cpu())
        return e.to(A.device), v.to(A.device)
    return torch.linalg.eigh(A)


def _per_device(limit, device: torch.device) -> int:
    return limit.get(device.type, limit["cuda"]) if isinstance(limit, dict) else limit


def _pseudo_min_basis(H: Tensor) -> int:
    """The basis size from which the iterations on ``H`` rotate the orbitals: :data:`PSEUDO_MIN_BASIS` of the
    device, or the host's own where they run on the host (see :mod:`.scf_host`) and it is smaller."""
    limit = _per_device(PSEUDO_MIN_BASIS, H.device)
    if not torch.jit.is_scripting():
        if scf_host.fits(H):
            return min(limit, scf_host.HOST_PSEUDO_MIN_BASIS)
    return limit


def group_min_pairs(device: torch.device) -> int:
    """The pair count below which the pairs on ``device`` form one padded group (:data:`GROUP_MIN_PAIRS`, or
    :data:`GROUP_MIN_PAIRS_THREADS` on a CPU with that many threads)."""
    if isinstance(GROUP_MIN_PAIRS, dict) and device.type == "cpu":
        threads = torch.get_num_threads()
        if threads in GROUP_MIN_PAIRS_THREADS:
            return GROUP_MIN_PAIRS_THREADS[threads]
    return _per_device(GROUP_MIN_PAIRS, device)


class Layout:
    """Index maps between atom blocks and the padded dense matrices.

    Attributes
    ----------
    n_struct, n_basis : int
        Structures in the batch and the padded basis size.
    k : int
        Orbitals per atom block (1, 4 or 9).
    atom_struct : Tensor
        Structure of every atom ``(N,)``.
    ao : Tensor
        Basis index of every atom orbital ``(N, k)``; ``n_basis`` (the sink
        row) for the orbitals an atom does not have.
    pair_a, pair_b : Tensor
        Atoms of every pair ``(P,)``.
    valid : Tensor
        Real (non-padding) basis functions ``(B, n_basis)``.
    group_min_pairs : int
        Below this many pairs, one padded group of all pairs (:meth:`pair_groups`); by default
        :data:`GROUP_MIN_PAIRS` of the device (see :func:`group_min_pairs`).
    """

    def __init__(self, n_struct: int, n_basis: int, k: int, atom_struct: Tensor, ao: Tensor, pair_a: Tensor,
                 pair_b: Tensor, valid: Tensor, group_min_pairs: int = -1):
        self.n_struct = n_struct
        self.n_basis = n_basis
        self.k = k
        self.atom_struct = atom_struct
        self.ao = ao
        self.pair_a = pair_a
        self.pair_b = pair_b
        self.valid = valid
        self.group_min_pairs = group_min_pairs
        self.padded_pairs = False
        # one padded group of all pairs whatever the orbital counts (the shapes of a bucket, see layout_tensors)
        self.fixed = False
        # caches (typed for TorchScript, which takes attribute types from these values)
        self._groups = torch.jit.annotate(Optional[List[Tuple[int, int, Tensor, Tensor, Tensor]]], None)
        self._group_maps = torch.jit.annotate(Optional[List[Dict[str, Tensor]]], None)
        self._dense_grouped = torch.jit.annotate(Optional[Tensor], None)
        self._dense_padded = torch.jit.annotate(Optional[Tensor], None)
        self._atom_index = torch.jit.annotate(Optional[Tensor], None)

    def flat(self, struct: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        n = self.n_basis + 1
        return (struct * n + rows) * n + cols

    def gather_atom(self, M: Tensor, with_sink: bool = False) -> Tensor:
        """Diagonal atom blocks ``(N, k, k)`` of padded matrices ``(B, n, n)`` (``(B, n + 1, n + 1)`` with the
        sink row and column of :meth:`_with_sink` when ``with_sink``)."""
        full = (M if with_sink else self._with_sink(M)).reshape(-1)
        idx = self._atom_index
        if idx is None:
            idx = self.flat(self.atom_struct[:, None, None], self.ao[:, :, None], self.ao[:, None, :]).reshape(-1)
            self._atom_index = idx
        return full.index_select(0, idx).reshape(-1, self.k, self.k)

    def gather_pair(self, M: Tensor) -> Tensor:
        """Off-diagonal blocks ``(P, k, k)`` (rows on atom A, columns on atom B)."""
        full = self._with_sink(M).reshape(-1)
        s = self.atom_struct[self.pair_a]
        idx = self.flat(s[:, None, None], self.ao[self.pair_a][:, :, None],
                        self.ao[self.pair_b][:, None, :])
        return full.index_select(0, idx.reshape(-1)).reshape(idx.shape)

    def scatter(self, atom_blocks: Tensor, pair_blocks: Tensor) -> Tensor:
        """Padded symmetric matrices from atom blocks ``(N, k, k)`` and (A, B) pair blocks ``(P, k, k)``."""
        src = torch.cat([atom_blocks.reshape(-1), pair_blocks.reshape(-1), atom_blocks.new_zeros(1)])
        out = src.index_select(0, self._dense_map(False))
        return out.reshape(self.n_struct, self.n_basis, self.n_basis)

    def scatter_groups(self, atom_blocks: Tensor, pair_blocks: List[Tensor]) -> Tensor:
        """:meth:`scatter` with one ``(P_g, ka, kb)`` block per group of :meth:`pair_groups`."""
        parts = [atom_blocks.reshape(-1)]
        for b in pair_blocks:
            parts.append(b.reshape(-1))
        parts.append(atom_blocks.new_zeros(1))
        out = torch.cat(parts).index_select(0, self._dense_map(True))
        return out.reshape(self.n_struct, self.n_basis, self.n_basis)

    def _dest(self, s: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        # flat index of (s, rows, cols), -1 for the sink of the orbitals an atom does not have
        nb = self.n_basis
        return torch.where((rows < nb) & (cols < nb), (s * nb + rows) * nb + cols, -1).reshape(-1)

    def _dense_map(self, grouped: bool) -> Tensor:
        """For every element of the dense matrices, its entry in the concatenated atom and pair blocks of
        :meth:`scatter` (the trailing zero where no block reaches). Each element has at most one: the atom blocks
        sit on the diagonal, a pair's blocks (A, B) and (B, A) off it."""
        cached = self._dense_grouped if grouped else self._dense_padded
        if cached is not None:
            return cached
        nb, device = self.n_basis, self.ao.device
        blocks: List[Tuple[Tensor, Tensor, int, int]] = []
        if grouped:
            for ka, kb, _, ia, ib in self.pair_groups():
                blocks.append((ia, ib, ka, kb))
        else:
            blocks.append((self.pair_a, self.pair_b, self.k, self.k))
        d_atom = self._dest(self.atom_struct[:, None, None], self.ao[:, :, None], self.ao[:, None, :])
        d_ab, d_ba = [d_atom], [torch.full_like(d_atom, -1)]
        for ia, ib, ka, kb in blocks:
            s = self.atom_struct[ia][:, None, None]
            ra, rb = self.ao[ia, :ka], self.ao[ib, :kb]
            d_ab.append(self._dest(s, ra[:, :, None], rb[:, None, :]))
            d_ba.append(self._dest(s, rb[:, None, :], ra[:, :, None]))
        total = 0
        for d in d_ab:
            total += d.shape[0]
        src = torch.arange(total, device=device)
        m = torch.full((self.n_struct * nb * nb,), total, dtype=torch.long, device=device)
        for d in (torch.cat(d_ab), torch.cat(d_ba)):
            keep = d >= 0
            m[d[keep]] = src[keep]
        if grouped:
            self._dense_grouped = m
        else:
            self._dense_padded = m
        return m

    def _with_sink(self, M: Tensor) -> Tensor:
        return torch.nn.functional.pad(M, [0, 1, 0, 1])

    def pair_groups(self) -> List[Tuple[int, int, Tensor, Tensor, Tensor]]:
        """The pairs by the orbital counts of their atoms: ``(ka, kb, rows, atoms A, atoms B)`` per group; below
        :attr:`group_min_pairs` pairs one group of all, padded to ``k`` (:attr:`padded_pairs`)."""
        groups = self._groups
        if groups is None and self.fixed:
            self.padded_pairs = True
            rows = torch.arange(self.pair_a.shape[0], device=self.pair_a.device)
            made_fixed: List[Tuple[int, int, Tensor, Tensor, Tensor]] = [(self.k, self.k, rows, self.pair_a,
                                                                           self.pair_b)]
            self._groups = made_fixed
            return made_fixed
        if groups is None:
            n_orb = (self.ao < self.n_basis).sum(1)
            key = n_orb[self.pair_a] * 16 + n_orb[self.pair_b]
            codes = torch.jit.annotate(List[int], torch.unique(key).tolist())
            limit = self.group_min_pairs
            if limit < 0:
                limit = 15000 if key.is_cuda else 1500            # GROUP_MIN_PAIRS
            self.padded_pairs = len(codes) > 1 and self.pair_a.shape[0] < limit
            made: List[Tuple[int, int, Tensor, Tensor, Tensor]] = []
            if self.padded_pairs:
                rows = torch.arange(self.pair_a.shape[0], device=key.device)
                made.append((self.k, self.k, rows, self.pair_a, self.pair_b))
            else:
                for code in codes:
                    rows = (key == code).nonzero().squeeze(-1)
                    made.append((code // 16, code % 16, rows, self.pair_a[rows], self.pair_b[rows]))
            self._groups = made
            return made
        return groups

    def pair_group_maps(self) -> List[Dict[str, Tensor]]:
        """Per group of :meth:`pair_groups`, flat indices into the dense matrices of the blocks ``(A, A)``,
        ``(B, B)`` and ``(A, B)`` of its pairs, and into the atom blocks ``(N, k, k)`` of ``(A, A)`` and
        ``(B, B)``. A padded group indexes matrices with the sink row and column (:meth:`_with_sink`)."""
        maps = self._group_maps
        if maps is None:
            groups = self.pair_groups()
            nb, k = self.n_basis + (1 if self.padded_pairs else 0), self.k
            made: List[Dict[str, Tensor]] = []
            for ka, kb, _, ia, ib in groups:
                s = self.atom_struct[ia][:, None, None]
                oa, ob = self.ao[ia, :ka], self.ao[ib, :kb]
                ra, rb = torch.arange(ka, device=s.device), torch.arange(kb, device=s.device)
                m: Dict[str, Tensor] = {
                    "aa": ((s * nb + oa[:, :, None]) * nb + oa[:, None, :]).reshape(-1),
                    "bb": ((s * nb + ob[:, :, None]) * nb + ob[:, None, :]).reshape(-1),
                    "ab": ((s * nb + oa[:, :, None]) * nb + ob[:, None, :]).reshape(-1),
                    "acc_a": ((ia[:, None, None] * k + ra[:, None]) * k + ra[None, :]).reshape(-1),
                    "acc_b": ((ib[:, None, None] * k + rb[:, None]) * k + rb[None, :]).reshape(-1)}
                made.append(m)
            self._group_maps = made
            return made
        return maps


PackedPairs = List[Tuple[int, int, Dict[str, Tensor], Tensor, Tensor]]

_MAP_KEYS = ("aa", "bb", "ab", "acc_a", "acc_b")


def layout_tensors(layout: Layout) -> List[Tensor]:
    """Every index tensor of a layout of fixed shapes (:attr:`Layout.fixed`), its maps included: the inputs of
    the graphs of a bucket, which replay for any batch of its shapes (see :func:`layout_from_tensors`)."""
    group = layout.pair_groups()[0]
    maps = layout.pair_group_maps()[0]
    if layout._atom_index is None:
        layout._atom_index = layout.flat(layout.atom_struct[:, None, None], layout.ao[:, :, None],
                                         layout.ao[:, None, :]).reshape(-1)
    return ([layout.atom_struct, layout.ao, layout.pair_a, layout.pair_b, layout.valid, layout._atom_index,
             layout._dense_map(True), group[2]] + [maps[key] for key in _MAP_KEYS])


def layout_from_tensors(n_struct: int, n_basis: int, k: int, tensors: List[Tensor]) -> Layout:
    """A layout of fixed shapes on the tensors of :func:`layout_tensors` (nothing derived from their values, so
    that it works inside a CUDA graph capture)."""
    atom_struct, ao, pair_a, pair_b, valid, atom_index, dense, rows = tensors[:8]
    layout = Layout(n_struct, n_basis, k, atom_struct, ao, pair_a, pair_b, valid)
    layout.fixed = True
    layout.padded_pairs = True
    layout._groups = [(k, k, rows, pair_a, pair_b)]
    layout._group_maps = [dict(zip(_MAP_KEYS, tensors[8:]))]
    layout._atom_index = atom_index
    layout._dense_grouped = layout._dense_padded = dense
    return layout


IndexSpec = List[Tuple[int, int, List[int], torch.dtype]]


def pack_index(tensors: List[Tensor]) -> Tuple[Tensor, IndexSpec]:
    """Tensors in one byte buffer (the wider types first, so that every one stays aligned) and the offsets,
    sizes, shapes and types of :func:`unpack_index`: one copy moves them all."""
    spec: IndexSpec = [(0, 0, [], torch.uint8) for _ in tensors]
    parts: List[Tensor] = []
    offset = 0
    for i in sorted(range(len(tensors)), key=lambda j: -tensors[j].element_size()):
        t = tensors[i]
        raw = t.contiguous().reshape(-1).view(torch.uint8)
        spec[i] = (offset, int(raw.numel()), list(t.shape), t.dtype)
        parts.append(raw)
        offset += int(raw.numel())
    return torch.cat(parts), spec


def unpack_index(buffer: Tensor, spec: IndexSpec) -> List[Tensor]:
    """The tensors of :func:`pack_index` as views of ``buffer``."""
    return [buffer[o:o + n].view(dtype).view(shape) for o, n, shape, dtype in spec]


def static_layout(layout: Layout) -> Layout:
    """A copy of a fixed-shape layout on buffers of its own (filled by :func:`load_layout`)."""
    return layout_from_tensors(layout.n_struct, layout.n_basis, layout.k,
                               [t.clone() for t in layout_tensors(layout)])


def load_layout(dst: Layout, src: Layout) -> None:
    """Copy the index tensors of ``src`` into the buffers of ``dst`` (layouts of the same shapes)."""
    for a, b in zip(layout_tensors(dst), layout_tensors(src)):
        a.copy_(b)


def _fixed_shapes(layout: Layout, H: Tensor, filled: int,
                  blocks: List[Optional[int]]) -> Tuple[int, List[Optional[int]]]:
    """The occupied orbital count and the per-spin shared counts of an SCF; for a fixed-shape layout (a bucket)
    every orbital and no shared count, so that nothing depends on the batch's electrons."""
    if not layout.fixed:
        return filled, blocks
    shared = torch.jit.annotate(List[Optional[int]], [])
    for _ in blocks:
        shared.append(None)
    return int(H.shape[-1]), shared


def _group_sizes(layout: Layout) -> List[int]:
    """The number of two-center integrals of each group of :meth:`Layout.pair_groups` at its own size."""
    sizes: List[int] = []
    for ka, kb, rows, _, _ in layout.pair_groups():
        sizes.append(int(rows.shape[0]) * ka * ka * kb * kb)
    return sizes


def pack_pairs(layout: Layout, W2: Tensor) -> PackedPairs:
    """The two-center integrals of each pair group at its own size, as ``(ka, kb, maps, coulomb, exchange)``:
    the Coulomb form ``(P_g, ka * ka, kb * kb)`` of ``(mu nu | la si)`` and the exchange form
    ``(P_g, ka * kb, ka * kb)`` (rows ``mu la``, columns ``nu si``), with the index maps of
    :meth:`Layout.pair_group_maps`. ``W2`` holds the integrals ``(P, k, k, k, k)`` of every pair, or (a 1-D
    tensor) the groups' own blocks concatenated in group order."""
    out: PackedPairs = []
    groups, group_maps = layout.pair_groups(), layout.pair_group_maps()
    pieces = torch.jit.annotate(List[Tensor], [])
    if W2.dim() == 1:
        pieces = W2.split(_group_sizes(layout))
    for g in range(len(groups)):
        ka, kb, rows, maps = groups[g][0], groups[g][1], groups[g][2], group_maps[g]
        if len(pieces) > 0:
            Wg = pieces[g].view(-1, ka, ka, kb, kb)
        # one group of all pairs in order (the padded form) is a view
        elif layout.padded_pairs:
            Wg = W2[:, :ka, :ka, :kb, :kb]
        elif W2.is_cuda:
            # index_select: its backward adds atomically (that of indexing sorts the indices)
            Wg = W2[:, :ka, :ka, :kb, :kb].index_select(0, rows)
        else:
            Wg = W2[rows, :ka, :ka, :kb, :kb]
        out.append((ka, kb, maps, Wg.reshape(-1, ka * ka, kb * kb),
                    Wg.permute(0, 1, 3, 2, 4).reshape(-1, ka * kb, ka * kb)))
    return out


def pack_one_center(W1: Tensor) -> Dict[str, Tensor]:
    """The one-center integrals ``(N, k, k, k, k)`` as the matrices ``(N, k * k, k * k)`` of the Coulomb
    term ``(mu nu | la si)`` (rows ``mu nu``) and of the exchange term ``(mu la | nu si)``."""
    n, k = W1.shape[0], W1.shape[1]
    out: Dict[str, Tensor] = {"coulomb": W1.reshape(n, k * k, k * k),
                              "exchange": W1.permute(0, 1, 3, 2, 4).reshape(n, k * k, k * k)}
    return out


def two_electron(layout: Layout, one: Dict[str, Tensor], groups: PackedPairs, P_total: Tensor, P_spin: Tensor,
                 exchange: float, closed: bool) -> Tensor:
    """Two-electron part ``G`` of the Fock matrix (padded ``(B, n, n)``).

    Parameters
    ----------
    one : dict
        One-center integrals of every atom packed by :func:`pack_one_center` (the closed-shell matrix is kept
        in it as ``"closed"``).
    groups : list
        Two-center integrals of every pair packed by :func:`pack_pairs`.
    P_total : Tensor
        Total density ``(B, n, n)`` (Coulomb term).
    P_spin : Tensor
        Density of the exchange term ``(B, n, n)``.
    exchange : float
        Weight of the exchange term: 1/2 for the closed-shell Fock matrix with
        ``P_spin = P_total``, 1 for one spin of the unrestricted one.
    closed : bool
        Whether ``P_spin`` is ``P_total`` (the closed-shell form).
    """
    n_atoms, kk = one["coulomb"].shape[0], one["coulomb"].shape[1]
    if layout.padded_pairs and layout.pair_a.shape[0] > 0:
        # the pair blocks index the matrices with the sink row and column: pad once for both
        P_total = layout._with_sink(P_total)
        P_spin = P_total if closed else layout._with_sink(P_spin)
    with_sink = layout.padded_pairs and layout.pair_a.shape[0] > 0
    Paa = layout.gather_atom(P_total, with_sink).reshape(n_atoms, kk, 1)
    if closed:
        # closed shell: one matrix of the Coulomb and exchange terms (kept for the calls of an SCF)
        if "closed" in one:
            M = one["closed"]
        else:
            M = one["coulomb"] - exchange * one["exchange"]
            one["closed"] = M
        atom = torch.bmm(M, Paa)
    else:
        Xaa = layout.gather_atom(P_spin, with_sink).reshape(n_atoms, kk, 1)
        atom = torch.bmm(one["coulomb"], Paa) - exchange * torch.bmm(one["exchange"], Xaa)
    atom = atom.reshape(n_atoms, layout.k, layout.k)
    pair: List[Tensor] = []
    if layout.pair_a.shape[0] > 0:
        Pt, Ps = P_total.reshape(-1), P_spin.reshape(-1)
        flat = atom.reshape(-1)
        # each group at the orbital counts of its atoms
        for ka, kb, maps, Wc, Wx in groups:
            coul_a = torch.bmm(Wc, Pt.index_select(0, maps["bb"]).reshape(-1, kb * kb, 1))
            coul_b = torch.bmm(Pt.index_select(0, maps["aa"]).reshape(-1, 1, ka * ka), Wc)
            flat = (flat.index_add(0, maps["acc_a"], coul_a.reshape(-1))
                    .index_add(0, maps["acc_b"], coul_b.reshape(-1)))
            X = Ps.index_select(0, maps["ab"]).reshape(-1, ka * kb, 1)
            pair.append(-exchange * torch.bmm(Wx, X).reshape(-1, ka, kb))
        atom = flat.reshape(atom.shape)
    # the scatter places each off-diagonal block at (A,B) and its transpose at
    # (B,A); the atom blocks are symmetric already
    return layout.scatter_groups(atom, pair)


def _occupations(eps: Tensor, n_occ: Tensor, weight: float) -> Tensor:
    """Aufbau occupation numbers ``(B, n)``: ``weight`` for the lowest ``n_occ``."""
    n = eps.shape[-1]
    rank = torch.arange(n, device=eps.device).expand_as(eps)
    return torch.where(rank < n_occ.unsqueeze(-1), torch.full_like(eps, weight),
                       torch.zeros_like(eps))


def _fermi_occupations(eps: Tensor, n_occ: Tensor, weight: float, kt: float) -> Tensor:
    """Fermi-Dirac occupations at temperature ``kt`` (eV) holding ``n_occ * weight`` electrons."""
    return _fermi_occupations_at(eps, n_occ, weight, eps.new_full([eps.shape[1]], kt))


def _fermi_occupations_at(eps: Tensor, n_occ: Tensor, weight: float, kt: Tensor, sections: int = 32,
                          steps: int = 13) -> Tensor:
    """:func:`_fermi_occupations` at a temperature ``kt`` ``(B,)`` (eV, positive) per structure.

    The Fermi level comes from a section search: each of ``steps`` steps tries ``sections - 1`` levels evenly
    spaced in the bracket and keeps the part between the two around the electron count, so the defaults narrow it
    by 2**65 (past the last bit of a float64), with a fixed number of operations and no host synchronization.
    """
    target = (n_occ.to(eps.dtype) * weight).unsqueeze(-1)
    lo = eps.amin(-1) - 50.0 * kt - 1.0
    hi = eps.amax(-1) + 50.0 * kt + 1.0
    t = kt[None, :, None, None]
    frac = torch.arange(1, sections, dtype=eps.dtype, device=eps.device) / sections
    for _ in range(steps):
        lo, hi = lo.unsqueeze(-1), hi.unsqueeze(-1)
        mu = lo + (hi - lo) * frac
        f = weight * torch.sigmoid((mu.unsqueeze(-1) - eps.unsqueeze(-2)) / t)
        below = (f.sum(-1) <= target).sum(-1, keepdim=True)
        levels = torch.cat([lo, mu, hi], -1)
        lo, hi = levels.gather(-1, below).squeeze(-1), levels.gather(-1, below + 1).squeeze(-1)
    mu = 0.5 * (lo + hi)
    return weight * torch.sigmoid((mu.unsqueeze(-1) - eps) / kt[None, :, None])


def _bmm(a: Tensor, b: Tensor) -> Tensor:
    """``a @ b`` over the same leading dimensions as one batched product: what ``torch.matmul`` computes, without
    its extra operations per call, which the SCF of a small system feels."""
    return torch.bmm(a.flatten(0, -3), b.flatten(0, -3)).unflatten(0, a.shape[:-2])


def density(C: Tensor, occ: Tensor, m: Optional[int] = None) -> Tensor:
    """``P = C diag(occ) C^T`` (any leading dimensions), over the first ``m`` orbitals when only those can be
    occupied."""
    if m is None:
        # only the orbitals some structure occupies (the lowest ones of an aufbau occupation)
        filled = (occ != 0).reshape(-1, occ.shape[-1]).any(0).nonzero()
        m = int(filled.max()) + 1 if filled.numel() > 0 else 0
    C = C[..., :m]
    return _bmm(C * occ[..., :m].unsqueeze(-2), C.transpose(-1, -2))


class DIIS:
    """Pulay extrapolation of the Fock matrices of a batch: a ring of the last ``size`` Fock matrices and errors
    and their overlap matrix. With ``static`` the count stays on the device and the subspace is the whole ring
    with the empty slots decoupled (no host synchronization, fixed shapes: capturable in a CUDA graph; the form
    of every GPU run); otherwise the count is a host number and the subspace the filled slots. Both solve the
    same equations. The device form keeps a count per structure, so that :meth:`reset_rows` can restart some.
    """

    def __init__(self, nb: int, fock_shape: List[int], n_error: int, size: int, dtype: torch.dtype,
                 device: torch.device, static: bool = False):
        self.size = size
        self.static = static
        self.n = 0
        self.focks = torch.zeros([nb, size] + fock_shape, dtype=dtype, device=device)
        self.errors = torch.zeros([nb, size, n_error], dtype=dtype, device=device)
        self.gram = torch.zeros([nb, size, size], dtype=dtype, device=device)
        self.count = torch.zeros([nb], dtype=torch.long, device=device)
        self.eye = torch.eye(size, dtype=dtype, device=device)
        self.slots = torch.arange(size, device=device)
        self.rows = torch.arange(nb, device=device)

    def reset(self) -> None:
        self.n = 0
        if self.static:
            self.count.zero_()
            self.gram.zero_()
            self.focks.zero_()
            self.errors.zero_()

    def reset_rows(self, rows: Tensor) -> None:
        """Forget the history of the structures ``rows`` (a mask; the device form)."""
        self.count.masked_fill_(rows, 0)
        self.gram.masked_fill_(rows[:, None, None], 0.0)

    def extrapolate(self, F: Tensor, err: Tensor) -> Tensor:
        if self.static:
            return self._static(F, err)
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        slot = self.n % self.size
        self.n += 1
        m = min(self.n, self.size)
        self.errors[:, slot] = e
        self.focks[:, slot] = F
        # the overlaps of the new error with the stored ones (the rest of the Gram matrix is kept)
        row = torch.bmm(self.errors[:, :m], e.unsqueeze(-1)).squeeze(-1)       # (B, m)
        self.gram[:, slot, :m] = row
        self.gram[:, :m, slot] = row
        if m < 2:
            return F
        Bm = self.gram[:, :m, :m]
        scale = Bm.diagonal(dim1=1, dim2=2).abs().amax(-1).clamp(min=1e-30)
        Bm = Bm / scale[:, None, None] + 1e-12 * self.eye[:m, :m]
        # min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1), the solution of the bordered system
        y, info = torch.linalg.solve_ex(Bm, Bm.new_ones((nb, m)))
        c = y / y.sum(-1, keepdim=True)
        out = torch.bmm(c.unsqueeze(1), self.focks[:, :m].reshape(nb, m, -1)).reshape(F.shape)
        solved = info == 0
        if not solved.is_cuda and bool(solved.all()):
            return out
        return torch.where(solved.reshape([-1] + [1] * (F.dim() - 1)), out, F)

    def _static(self, F: Tensor, err: Tensor) -> Tensor:
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        slot = self.count % self.size                                        # (B,)
        self.count.add_(1)
        valid = self.slots.unsqueeze(0) < self.count.unsqueeze(1)            # the stored slots (B, size)
        at = torch.jit.annotate(List[Optional[Tensor]], [self.rows, slot])
        self.errors.index_put_(at, e)
        self.focks.index_put_(at, F)
        # the overlaps of the new error with the stored ones (the rest of the Gram matrix is kept)
        row = torch.where(valid, torch.bmm(self.errors, e.unsqueeze(-1)).squeeze(-1), 0.0)   # (B, size)
        hit = self.slots.unsqueeze(0) == slot.unsqueeze(1)
        gram = torch.where(hit.unsqueeze(-1), row.unsqueeze(1), self.gram)
        self.gram.copy_(torch.where(hit.unsqueeze(1), row.unsqueeze(2), gram))
        pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        scale = torch.where(valid, self.gram.diagonal(dim1=1, dim2=2).abs(), 0.0).amax(-1).clamp(min=1e-30)
        # min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1), the solution of the bordered system; the slots
        # not yet filled are decoupled identity rows with a zero right-hand side
        Bm = torch.where(pair, self.gram / scale[:, None, None] + 1e-12 * self.eye, self.eye)
        y, info = torch.linalg.solve_ex(Bm, valid.to(F.dtype))
        c = y / y.sum(-1, keepdim=True)
        out = torch.bmm(c.unsqueeze(1), self.focks.reshape(nb, self.size, -1)).reshape(F.shape)
        use = (self.count >= 2) & (info == 0)
        return torch.where(use.reshape([-1] + [1] * (F.dim() - 1)), out, F)


class SCFResult(NamedTuple):
    """Converged SCF quantities (detached)."""

    densities: Tensor          # (S, B, n, n): one total density (RHF) or alpha, beta (UHF)
    orbitals: Tensor           # (S, B, n, n)
    energies: Tensor           # (S, B, n) orbital energies, eV
    occupations: Tensor        # (S, B, n)
    iterations: int
    converged: Tensor          # (B,) bool
    electronic: Tensor         # (B,) electronic energy, eV


class SCFLoop:
    """The SCF iteration of a batch as stages on one state, without host synchronization or data-dependent
    shapes (so that a stage can be captured in a CUDA graph and replayed on the same buffers):

    * :meth:`fock_step`: Fock matrices, electronic energy, its change, DIIS extrapolation ``Fx``;
    * :meth:`rotate_step`: the orbitals of ``Fx`` by rotation of the previous ones, the density and its change
      (and the flag of a near-degenerate occupied-virtual pair, which needs a diagonalization instead);
    * :meth:`diagonalize` (eigenvectors, outside any graph) and :meth:`occupy`: aufbau occupations, density
      and its change;
    * :meth:`commit`: the new density, orbitals and occupations become the state.

    With ``static`` the stages write into fixed buffers (copies), otherwise they rebind the attributes.
    """

    def __init__(self, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
                 weight: float, unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
                 static: bool = False, bond_order: Optional[BondOrder] = None):
        self.layout = layout
        self.bond_order = bond_order
        self.H = H
        self.W1 = W1
        self.W2 = W2
        self.n_occ = n_occ
        self.weight = weight
        self.unrestricted = unrestricted
        self.filled = filled
        self.blocks = blocks
        self.static = static
        S = 2 if unrestricted else 1
        B, n = H.shape[0], H.shape[-1]
        z = H.new_zeros([S, B, n, n])
        self.P = z
        self.C = z.clone()
        self.Fx = z.clone()
        self.P_new = z.clone()
        self.C_new = z.clone()
        self.occ = H.new_zeros([S, B, n])
        self.occ_new = self.occ.clone()
        self.eps = self.occ.clone()
        self.aufbau = torch.jit.annotate(Optional[Tensor], None)
        self.e_old = H.new_full([B], float("inf"))
        self.dP = H.new_zeros([B])
        self.dE = H.new_zeros([B])
        self.flag = torch.zeros([], dtype=torch.bool, device=H.device)
        # the structures still iterating: one that converges (after the smeared iterations) keeps its state
        self.active = torch.ones([B], dtype=torch.bool, device=H.device)
        # whether converged structures stop (not during smeared iterations), and the tolerances (density, energy)
        self.settling = torch.zeros([B], dtype=torch.bool, device=H.device)
        self.tol = H.new_zeros([3])
        # the largest orbital gradient (F P - P F) of every structure, and the structures whose density and energy
        # stopped changing away from a stationary point (a stagnant extrapolation: they take a plain step)
        self.dG = H.new_zeros([B])
        self.stuck = torch.zeros([B], dtype=torch.bool, device=H.device)
        # smearing per structure (initial temperatures, smeared iterations and their distinct counts); None: the
        # run's own
        self.schedule = torch.jit.annotate(Optional[Tuple[Tensor, Tensor, List[int]]], None)
        # the level shift of the virtual orbitals (eV): a stalled run's continuation, see solve_scf
        self.shift = 0.0
        # on a GPU the device-side form (that of the graphs), so that replays and launches compute the same numbers
        self.diis = DIIS(B, [S, n, n], S * n * n, diis_size, H.dtype, H.device, static or H.is_cuda)

    def _put(self, buffer: Tensor, value: Tensor) -> Tensor:
        """The new value of a state tensor: copied into its buffer when static (and the buffer returned)."""
        if self.static:
            buffer.copy_(value)
            return buffer
        return value

    def start(self, P: Tensor, C: Optional[Tensor] = None, occ: Optional[Tensor] = None) -> None:
        """Start from the density ``P``, and from the orbitals ``C`` with occupations ``occ`` where given."""
        self.P = self._put(self.P, P)
        if C is not None and occ is not None:
            self.C = self._put(self.C, C)
            self.occ = self._put(self.occ, occ)
        self.e_old.fill_(float("inf"))
        self.active.fill_(True)
        self.stuck.fill_(False)
        self.diis.reset()

    def settle_rows(self, rows: Tensor) -> None:
        """:meth:`settle` per structure (a mask; tolerances as set)."""
        self.settling.copy_(rows)

    def settle(self, on: bool, tol_density: float, tol_energy: float) -> None:
        """Whether structures that meet the tolerances stop from the next commit on (in place: graphs read it);
        the orbital gradient's tolerance is that of :func:`~.scf_host.gradient_tolerance` (eV)."""
        tol_gradient = gradient_tolerance(tol_density, self.tol.dtype == torch.float32)
        self.tol.copy_(torch.cat([torch.full([1], tol_density, dtype=self.tol.dtype, device=self.tol.device),
                                  torch.full([1], tol_energy, dtype=self.tol.dtype, device=self.tol.device),
                                  torch.full([1], tol_gradient, dtype=self.tol.dtype, device=self.tol.device)]))
        self.settling.fill_(on)

    def fock_step(self) -> None:
        F, energy = _fock_energy(self.layout, self.H, self.W1, self.W2, self.P, self.unrestricted, self.bond_order)
        if self.shift > 0.0:
            # the virtual orbitals of the current density raised (the same solutions, smaller steps)
            F = F + self.shift * _projectors(self.P, self.layout.valid, self.unrestricted)[1]
        # F and P are symmetric: P F = (F P)^T
        FP = _bmm(F, self.P)
        err = FP - FP.transpose(-1, -2)
        grad = err.abs().amax(dim=(0, 2, 3))
        self.dG = self._put(self.dG, torch.where(self.active, grad, torch.zeros_like(grad)))
        Fx = self.diis.extrapolate(F.transpose(0, 1), err.transpose(0, 1)).transpose(0, 1)
        if self._every(~self.stuck):
            self.Fx = Fx
        else:
            self.Fx = self._put(self.Fx, torch.where(self.stuck[None, :, None, None], F, Fx))
        # changes within the round-off of the energy (16 units in its last place) count as none
        de = (energy - self.e_old).abs() - energy_round_off(energy.dtype == torch.float32) * energy.abs()
        self.dE = self._put(self.dE, torch.where(self.active, de.clamp(min=0.0), torch.zeros_like(de)))
        self.e_old.copy_(energy)

    def _changes(self, C: Tensor, occ: Tensor, m: Optional[int]) -> None:
        P_new = density(C, occ, m)
        self.C_new = self._put(self.C_new, C)
        self.occ_new = self._put(self.occ_new, occ)
        self.P_new = self._put(self.P_new, P_new)
        change = (P_new - self.P).abs().amax(dim=(0, 2, 3))
        self.dP = self._put(self.dP, torch.where(self.active, change, torch.zeros_like(change)))

    def rotate_step(self) -> None:
        C, flag = _pseudo_diagonalize(self.Fx, self.C, self.occ > 0, self.blocks)
        self.flag.copy_(flag)
        self._changes(C, self.occ, self.filled)

    def diagonalize(self) -> None:
        if not self.static and not self.Fx.is_cuda:
            # on a CPU only the structures still iterating (a GPU solves a batch at about the cost of one)
            idx = self.active.nonzero().squeeze(-1)
            if idx.numel() < self.active.numel():
                if idx.numel() > 0:
                    eps, C = eigh(self.Fx.index_select(1, idx))
                    self.eps = self.eps.index_copy(1, idx, eps)
                    self.C_new = self.C_new.index_copy(1, idx, C)
                return
        eps, C = eigh(self.Fx)
        self.eps = self._put(self.eps, eps)
        self.C_new = self._put(self.C_new, C)

    def occupy(self, kt: float = 0.0) -> None:
        if kt > 0.0:
            self._changes(self.C_new, _fermi_occupations(self.eps, self.n_occ, self.weight, kt), self._smeared())
            return
        # the eigenvalues come in ascending order, so the aufbau occupations are the same at every iteration
        occ = self.aufbau
        if occ is None:
            occ = _occupations(self.eps, self.n_occ, self.weight)
            self.aufbau = occ
        self._changes(self.C_new, occ, self.filled)

    def occupy_at(self, kt: Tensor) -> None:
        """Fermi occupations at the temperatures ``kt`` ``(B,)`` where positive, aufbau ones elsewhere."""
        smeared = kt > 0
        fermi = _fermi_occupations_at(self.eps, self.n_occ, self.weight,
                                      torch.where(smeared, kt, torch.ones_like(kt)))
        occ = torch.where(smeared[None, :, None], fermi, _occupations(self.eps, self.n_occ, self.weight))
        self._changes(self.C_new, occ, self._smeared())

    def _smeared(self) -> Optional[int]:
        # on fixed buffers every orbital (no search of the occupied ones, a shape the graphs cannot hold)
        return self.eps.shape[-1] if self.static else None

    def _every(self, mask: Tensor) -> bool:
        """Whether ``mask`` is set for every structure, asked only where that needs no device synchronization
        (a whole-batch update then takes the new values as they are instead of selecting per structure)."""
        return not self.static and not mask.is_cuda and bool(mask.all())

    def commit(self) -> None:
        a = self.active
        if self._every(a):
            self.P, self.C, self.occ = self.P_new, self.C_new, self.occ_new
        else:
            self.P = self._put(self.P, torch.where(a[None, :, None, None], self.P_new, self.P))
            self.C = self._put(self.C, torch.where(a[None, :, None, None], self.C_new, self.C))
            self.occ = self._put(self.occ, torch.where(a[None, :, None], self.occ_new, self.occ))
        # the structures converged in this iteration stop here; those whose density and energy no longer change
        # while the orbital gradient stays take a plain step next
        still = (self.dP < self.tol[0]) & (self.dE < self.tol[1]) & self.settling
        done = still & (self.dG < self.tol[2])
        self.stuck.copy_(still & ~done & a)
        self.active.copy_(a & ~done)

    def changes(self) -> List[float]:
        """The largest density and energy changes and orbital gradient of the last iteration, on the host."""
        return torch.jit.annotate(List[float], torch.stack([self.dP.max(), self.dE.max(), self.dG.max()]).tolist())


class SCFGraphs:
    """CUDA graphs of the stages of :class:`SCFLoop` for one batch composition (shapes, layout, electrons).

    The loop runs on fixed buffers; :meth:`load` copies a new evaluation's core Hamiltonian, integrals and guess
    into them and :meth:`run` replays a stage instead of launching its kernels, so an iteration costs a few
    replays and one host synchronization. The eigenvalue problem (not capturable) runs between the replays.
    Replays compute exactly what the stages compute when launched. ``occupy_commit`` (aufbau occupations, the
    new state and the largest changes in :attr:`check`) is the end of a diagonalizing iteration in one replay, and
    ``occupy_at_commit`` that of a smeared one at the temperatures in :attr:`kt` (recorded at its first use); the
    eigenvalue problems the host solves (:func:`eigh`) go through pinned host buffers.
    """

    STAGES = ("fock_step", "rotate_step", "occupy", "commit", "occupy_commit")

    def __init__(self, layout: Layout, H: Tensor, W1: dict, W2: PackedPairs, n_occ: Tensor, weight: float,
                 unrestricted: bool, diis_size: int, filled: int, blocks, bond_order: Optional[BondOrder] = None):
        self.H = H.clone()
        self.W1 = {key: v.clone() for key, v in W1.items()}
        # a layout of fixed shapes (a bucket) is read from buffers that each evaluation fills
        self.layout = static_layout(layout) if layout.fixed else None
        maps = self.layout.pair_group_maps() if self.layout is not None else [m for _, _, m, _, _ in W2]
        self.W2 = [(ka, kb, mg, Wc.clone(), Wx.clone()) for (ka, kb, _, Wc, Wx), mg in zip(W2, maps)]
        self.bond_order = cloned(bond_order) if bond_order is not None else None
        self.loop = SCFLoop(self.layout if self.layout is not None else layout, self.H, self.W1, self.W2,
                            n_occ.clone(), weight, unrestricted, diis_size, filled, blocks, static=True,
                            bond_order=self.bond_order)
        self.check = H.new_zeros([3])
        self.host_check = torch.empty(3, dtype=H.dtype, pin_memory=True)
        # the energy changes of an iteration, kept when the next Fock step runs ahead (see _GraphedLoop)
        self.dE_kept = self.loop.dE.clone()
        self.host: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        if _host_eigh(H.shape[-1], self.loop.Fx.shape[0] * self.loop.Fx.shape[1]):
            self.host = tuple(torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
                              for x in (self.loop.Fx, self.loop.eps, self.loop.C_new))
        # the temperatures of the smeared iterations per structure, read by the occupy_at_commit stage
        self.kt = H.new_zeros([H.shape[0]])
        stages = {stage: getattr(self.loop, stage) for stage in self.STAGES[:-1]}
        stages["occupy_commit"] = self._occupy_commit
        self.graphs: Dict[str, torch.cuda.CUDAGraph] = {}
        self.pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # warm-up launches on a side stream before the capture
            self.loop.start(self.loop.P)
            for run in stages.values():
                run()
        torch.cuda.current_stream().wait_stream(side)
        for stage, run in stages.items():
            g = torch.cuda.CUDAGraph()
            with graph_capture(g, pool=self.pool):
                run()
            self.graphs[stage] = g

    def _occupy_commit(self) -> None:
        self.loop.occupy()
        self.loop.commit()
        self.check.copy_(torch.stack([self.loop.dP.max(), self.loop.dE.max(), self.loop.dG.max()]))
        self.dE_kept.copy_(self.loop.dE)

    def _occupy_at_commit(self) -> None:
        self.loop.occupy_at(self.kt)
        self.loop.commit()
        self.check.copy_(torch.stack([self.loop.dP.max(), self.loop.dE.max(), self.loop.dG.max()]))
        self.dE_kept.copy_(self.loop.dE)

    def diagonalize(self, prefetched: bool = False) -> None:
        """The eigenpairs of the loop's ``Fx`` into its buffers: on the host through the pinned buffers (one
        synchronization, none where ``Fx`` is already there; the copies back are asynchronous, and the next use
        of the buffers follows the next synchronization), else on the GPU."""
        if self.host is None:
            self.loop.diagonalize()
            return
        F, e, v = self.host
        if not prefetched:
            F.copy_(self.loop.Fx, non_blocking=True)
            if self.loop.Fx.is_cuda:
                torch.cuda.current_stream().synchronize()
        torch.linalg.eigh(F, out=(e, v))
        self.loop.eps.copy_(e, non_blocking=True)
        self.loop.C_new.copy_(v, non_blocking=True)

    def load(self, H: Tensor, W1: dict, W2: PackedPairs, P: Tensor, C: Optional[Tensor] = None,
             occ: Optional[Tensor] = None, layout: Optional[Layout] = None, n_occ: Optional[Tensor] = None,
             bond_order: Optional[BondOrder] = None) -> SCFLoop:
        """Copy the inputs of a new evaluation into the buffers and start the loop from the density ``P`` (and
        the orbitals ``C`` with occupations ``occ`` where given); a bucket's graphs also take its ``layout`` and
        electron counts ``n_occ``, and the pairs of the bond-order term."""
        if self.layout is not None and layout is not None:
            load_layout(self.layout, layout)
        if bond_order is not None and self.bond_order is not None:
            load_bond_order(self.bond_order, bond_order)
        if n_occ is not None:
            loop = self.loop
            loop.n_occ.copy_(n_occ)
            # the occupy graph reads the aufbau occupations of the electron counts from this buffer
            if loop.aufbau is not None:
                loop.aufbau.copy_(_occupations(loop.eps, loop.n_occ, loop.weight))
        self.H.copy_(H)
        for key, v in self.W1.items():
            if key in W1:
                v.copy_(W1[key])
            else:
                # the cached closed-shell matrix of two_electron
                v.copy_(W1["coulomb"] - 0.5 * W1["exchange"])
        for (_, _, _, Wc, Wx), (_, _, _, nc, nx) in zip(self.W2, W2):
            Wc.copy_(nc)
            Wx.copy_(nx)
        self.loop.start(P, C, occ)
        return self.loop

    def run(self, stage: str) -> None:
        g = self.graphs.get(stage)
        if g is not None:
            g.replay()
            return
        # the end of a smeared iteration (only runs with smearing need it): its first run on a side stream is
        # this iteration's (and the warm-up), then the recording, which does not execute
        run = self._occupy_at_commit
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with graph_capture(g, pool=self.pool):
            run()
        self.graphs[stage] = g


class SCFGraphCache:
    """:class:`SCFGraphs` per batch composition, captured after :data:`CAPTURE_AFTER` launched evaluations of a
    composition and kept for the ``capacity`` most recent ones.

    It also keeps the account of the device memory taken by the captures of a model (its own entries and those
    charged to it with :meth:`charged`): no new capture starts while they hold ``memory`` (a fraction of the
    GPU's memory, :data:`GRAPH_MEMORY`); the memory of evicted graphs is free again once they are released.
    """

    def __init__(self, capacity: int = 8, memory: Optional[float] = None):
        self.capacity = capacity
        self.memory = GRAPH_MEMORY if memory is None else memory
        self.entries: Dict[tuple, SCFGraphs] = {}
        self.seen: Dict[tuple, int] = {}
        self.held: "weakref.WeakKeyDictionary[object, int]" = weakref.WeakKeyDictionary()

    def room(self) -> bool:
        """Whether the graphs held leave room for another capture on the current GPU."""
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return sum(self.held.values()) < self.memory * total

    def charged(self, work: Callable[[], object], owner: Optional[object] = None):
        """``work()`` (a capture), with the device memory it takes charged to ``owner`` (else to its result)."""
        before = torch.cuda.memory_allocated()
        out = work()
        target = out if owner is None else owner
        self.held[target] = self.held.get(target, 0) + max(0, torch.cuda.memory_allocated() - before)
        return out

    def get(self, key: tuple, build) -> Optional[SCFGraphs]:
        if key in self.entries:
            self.entries[key] = self.entries.pop(key)        # most recent last
            return self.entries[key]
        # counted among the recent compositions only: one that recurs only after many others (a data set cycled
        # through in training) is never captured, since it would be evicted before its next use
        self.seen[key] = self.seen.pop(key, 0) + 1
        while len(self.seen) > 2 * self.capacity:
            self.seen.pop(next(iter(self.seen)))
        if self.seen[key] <= CAPTURE_AFTER or not self.room():
            return None
        graphs = self.charged(build)
        self.entries[key] = graphs
        while len(self.entries) > self.capacity:
            self.entries.pop(next(iter(self.entries)))
        return graphs

    def clear(self) -> None:
        self.entries.clear()
        self.seen.clear()

    # graphs belong to one process and device: copies and pickles of a model start with an empty cache
    def __getstate__(self):
        return {"capacity": self.capacity, "memory": self.memory}

    def __setstate__(self, state):
        self.__init__(state["capacity"], state.get("memory"))

    def __deepcopy__(self, memo):
        return SCFGraphCache(self.capacity, self.memory)


class _GraphedLoop:
    """The stages of an :class:`SCFLoop` replayed from its :class:`SCFGraphs` (the state is the loop's).

    The end of a diagonalizing iteration (occupations, new state, changes) is one replay, and the next
    iteration's Fock step runs right after it: its Fock matrices travel to the host with the changes, so that an
    iteration waits for the device once. The step runs ahead also after the last iteration, where it changes only
    what the converged quantities do not read but the energy changes, kept for them (:attr:`dE`).
    """

    def __init__(self, graphs: "SCFGraphs"):
        self.graphs = graphs
        self.loop = graphs.loop
        # whether the last occupy replay committed the new state too (and left the changes in graphs.check)
        self.committed = False
        # whether the next Fock step ran already, and whether its Fock matrices are on the host
        self.ahead = False
        self.prefetched = False

    def __getattr__(self, name):
        return getattr(self.loop, name)

    @property
    def dE(self) -> Tensor:
        return self.graphs.dE_kept if self.ahead else self.loop.dE

    def fock_step(self) -> None:
        if self.ahead:
            self.ahead = False
            return
        self.prefetched = False
        self.graphs.run("fock_step")

    def rotate_step(self) -> None:
        self.graphs.run("rotate_step")

    def diagonalize(self) -> None:
        self.graphs.diagonalize(self.prefetched)
        self.prefetched = False

    def occupy(self, kt: float = 0.0) -> None:
        if kt > 0.0:
            # one temperature for all: the Fermi occupations of occupy_at
            self.graphs.kt.fill_(kt)
            self._end("occupy_at_commit")
            return
        # aufbau occupations, then the commit that follows them in every iteration, in one replay
        self._end("occupy_commit")

    def occupy_at(self, kt: Tensor) -> None:
        self.graphs.kt.copy_(kt)
        self._end("occupy_at_commit")

    def _end(self, stage: str) -> None:
        g = self.graphs
        g.run(stage)
        self.committed = True
        # not after a smeared iteration: the next one may restart the extrapolation's history first
        if g.host is not None and stage == "occupy_commit":
            g.run("fock_step")
            g.host[0].copy_(self.loop.Fx, non_blocking=True)
            self.ahead = self.prefetched = True
        g.host_check.copy_(g.check, non_blocking=True)

    def changes(self) -> List[float]:
        if self.committed:
            if self.graphs.check.is_cuda:
                torch.cuda.current_stream().synchronize()
            return self.graphs.host_check.tolist()
        return self.loop.changes()

    def commit(self) -> None:
        if self.committed:
            self.committed = False
        else:
            self.graphs.run("commit")


def run_scf(layout: Layout, H: Tensor, W1: Tensor, W2: Union[Tensor, PackedPairs], n_alpha: Tensor, n_beta: Tensor,
            unrestricted: bool, guess: Tensor, max_iter: int = 300, tol_density: float = 1e-9,
            tol_energy: float = 1e-10, diis_size: int = 8, smearing: float = 2.0,
            smear_steps: int = 25, spin_guess: Optional[Tensor] = None,
            pseudo_diagonalization: Optional[float] = None, graph_cache: Optional[SCFGraphCache] = None,
            graph_key: tuple = (), orbitals: Optional[Tensor] = None,
            occupations: Optional[Tensor] = None, bond_order: Optional[BondOrder] = None,
            schedule: Optional[Tuple[Tensor, Tensor]] = None, kernels: bool = True) -> SCFResult:
    """Solve the SCF equations of a batch (no gradient tracking).

    Parameters
    ----------
    layout : Layout
        Index maps of the batch.
    H : Tensor
        Core Hamiltonian ``(B, n, n)`` (padding orbitals on a large diagonal).
    W1, W2 : Tensor
        One- and two-center integrals (``W2`` also packed by :func:`pack_pairs`).
    n_alpha, n_beta : Tensor
        Electrons of each spin ``(B,)``.
    unrestricted : bool
        UHF (two spin densities) instead of closed-shell RHF.
    guess : Tensor
        Initial total density ``(B, n, n)``.
    max_iter, tol_density, tol_energy, diis_size
        Iteration limit, convergence thresholds (largest density change,
        energy change in eV) and DIIS subspace size.
    smearing, smear_steps
        The first ``smear_steps`` iterations use Fermi-Dirac occupations
        with a temperature falling linearly from ``smearing`` (eV) to zero,
        which steers the aufbau occupation to the ground state (open shells,
        near-degenerate frontier orbitals); the converged density has integer
        occupations.
    spin_guess : Tensor, optional
        Initial spin densities ``(2, B, n, n)`` of an unrestricted calculation
        (in place of the split of ``guess``).
    pseudo_diagonalization : float, optional
        Below this largest density change (and with integer occupations) the
        iterations rotate the previous orbitals by first-order occupied-virtual
        mixing in place of a full diagonalization (by default
        :data:`PSEUDO_THRESHOLD` of the device; 0 disables; small bases, below
        :data:`PSEUDO_MIN_BASIS`, or the host's own for iterations on the host, always diagonalize). The converged
        density is checked against the aufbau occupation of a full
        diagonalization, and the iterations go on with full ones if they differ.
    graph_cache, graph_key : optional
        CUDA graphs of the iteration stages (see :class:`SCFGraphs`), looked up by ``graph_key`` (the batch
        composition) in ``graph_cache`` for a run on a GPU; the stages are replayed instead of launched, with the
        same results.
    orbitals, occupations : Tensor, optional
        The converged orbitals ``(S, B, n, n)`` and occupations ``(S, B, n)`` of the previous geometry of a warm
        start (``guess`` its density): where :data:`WARM_ORBITALS` of the device allows, without smeared
        iterations and with pseudo-diagonalization on, the iterations rotate them from the first one.
    bond_order : BondOrder, optional
        The pairs of the bond-order term (:mod:`~.bond_order`), whose energy and Fock matrices enter the SCF.
    schedule : tuple of Tensor, optional
        Smearing per structure, ``(smearing (B,), smear_steps (B,))``, in place of ``smearing`` and
        ``smear_steps``: runs of several schedules in one batch.
    kernels : bool, optional
        Whether the C++ kernels (:mod:`~.scf_cpp`) may run the iterations (default). Their float32 form sums
        in float64, so a ``pure_float32`` model turns them off.

    Returns
    -------
    SCFResult
    """
    if pseudo_diagonalization is None:
        pseudo_diagonalization = float(_per_device(PSEUDO_THRESHOLD, H.device))
    with torch.no_grad():
        H = H.detach()
        W1p = pack_one_center(W1.detach()) if isinstance(W1, Tensor) else W1
        W2p = pack_pairs(layout, W2.detach()) if isinstance(W2, Tensor) else W2
        P, n_occ, weight, filled, blocks = scf_start(guess, n_alpha, n_beta, unrestricted, spin_guess)
        filled, blocks = _fixed_shapes(layout, H, filled, blocks)
        rotate = pseudo_diagonalization if H.shape[-1] >= _per_device(PSEUDO_MIN_BASIS, H.device) else 0.0
        if not (_per_device(WARM_ORBITALS, H.device) and smear_steps == 0 and rotate > 0.0):
            orbitals = occupations = None
        graphs = None
        if graph_cache is not None and H.is_cuda:
            key = (graph_key, tuple(H.shape), H.dtype, unrestricted, diis_size, filled, tuple(blocks),
                   tuple(tuple(Wc.shape) for _, _, _, Wc, _ in W2p),
                   None if bond_order is None else (tuple(bond_order.gather.shape), bond_order.masked))
            graphs = graph_cache.get(key, lambda: SCFGraphs(layout, H, W1p, W2p, n_occ, weight, unrestricted,
                                                            diis_size, filled, blocks, bond_order))
        if graphs is None:
            return scf_solve(layout, H, W1p, W2p, n_alpha, n_beta, unrestricted, guess, max_iter, tol_density,
                             tol_energy, diis_size, smearing, smear_steps, spin_guess, pseudo_diagonalization,
                             _pseudo_min_basis(H), orbitals, occupations, bond_order,
                             STALL_PATIENCE, LEVEL_SHIFT, schedule, kernels)
        loop = graphs.load(H, W1p, W2p, P, orbitals, occupations, layout, n_occ, bond_order)
        loop.schedule = None
        if schedule is not None:
            # the graphs' DIIS is the device form, whose history restarts per structure
            smear_steps = _smear_per_structure(loop, schedule)
        return solve_scf(_GraphedLoop(graphs), layout, H, W1p, W2p, n_occ, weight, unrestricted, diis_size, filled,
                         blocks, max_iter, tol_density, tol_energy, smearing, smear_steps, rotate,
                         orbitals is not None, STALL_PATIENCE, LEVEL_SHIFT)


def scf_solve(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_alpha: Tensor, n_beta: Tensor,
              unrestricted: bool, guess: Tensor, max_iter: int, tol_density: float, tol_energy: float,
              diis_size: int, smearing: float, smear_steps: int, spin_guess: Optional[Tensor],
              pseudo_diagonalization: float, min_basis: int, orbitals: Optional[Tensor] = None,
              occupations: Optional[Tensor] = None, bond_order: Optional[BondOrder] = None,
              patience: int = 40, shift: float = 1.0,
              schedule: Optional[Tuple[Tensor, Tensor]] = None, kernels: bool = True) -> SCFResult:
    """:func:`run_scf` on packed integrals without graphs (detached inputs); pseudo-diagonalization from
    ``min_basis`` basis functions on, rotating the given ``orbitals`` (with their ``occupations``) from the
    first iteration where it is on and nothing is smeared; ``patience`` and ``shift`` as in :func:`solve_scf`
    (defaults :data:`STALL_PATIENCE`, :data:`LEVEL_SHIFT`); ``kernels`` as in :func:`run_scf`."""
    P, n_occ, weight, filled, blocks = scf_start(guess, n_alpha, n_beta, unrestricted, spin_guess)
    filled, blocks = _fixed_shapes(layout, H, filled, blocks)
    rotate = pseudo_diagonalization if H.shape[-1] >= min_basis else 0.0
    if smear_steps != 0 or rotate == 0.0:
        orbitals = occupations = None
    if not torch.jit.is_scripting():
        if schedule is None and orbitals is None and scf_host.fits(H):
            # small arrays on the CPU: the same stages in NumPy (in C++ where those kernels are on), without the
            # cost of a PyTorch operation per step
            make = scf_cpp.CppLoop if kernels and scf_cpp.supports(layout, H) else scf_host.HostLoop
            host = make(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, bond_order)
            host.start(P)
            with scf_host.one_blas_thread():
                return solve_scf(host, layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled,
                                 blocks, max_iter, tol_density, tol_energy, smearing, smear_steps, rotate, False,
                                 patience, shift)
    loop = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, False, bond_order)
    if schedule is not None:
        # the device form of DIIS, whose history restarts per structure
        smear_steps = _smear_per_structure(loop, schedule)
        S, n = P.shape[0], H.shape[-1]
        loop.diis = DIIS(H.shape[0], [S, n, n], S * n * n, diis_size, H.dtype, H.device, True)
    loop.start(P, orbitals, occupations)
    return solve_scf(loop, layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, max_iter,
                     tol_density, tol_energy, smearing, smear_steps, rotate,
                     orbitals is not None and occupations is not None, patience, shift)


def scf_with_starts(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_alpha: Tensor,
                    n_beta: Tensor, unrestricted: bool, guess: Tensor, max_iter: int, tol_density: float,
                    tol_energy: float, starts: List[Tuple[float, int]], restart_gap: float,
                    pseudo_diagonalization: float, min_basis: int, search: int = 0,
                    bond_order: Optional[BondOrder] = None) -> SCFResult:
    """The SCF from each start ``(smearing, smeared iterations)`` where the first may have settled in an
    excited aufbau state (:func:`needs_restart`), then from ``search`` perturbed starts (:func:`search_guess`),
    per structure the converged result of lowest energy (:func:`lowest`); the rule of :class:`~.nddo.NDDO`."""
    results = [scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, guess, max_iter, tol_density,
                         tol_energy, 8, starts[0][0], starts[0][1], None, pseudo_diagonalization, min_basis,
                         None, None, bond_order)]
    if len(starts) > 1 and needs_restart(results[0], unrestricted, restart_gap):
        for kt, steps in starts[1:]:
            results.append(scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, guess, max_iter,
                                     tol_density, tol_energy, 8, kt, steps, None, pseudo_diagonalization,
                                     min_basis, None, None, bond_order))
    for i in range(search):
        start, spin = search_guess(guess, layout, n_alpha, n_beta, unrestricted, i)
        kt, steps = search_schedule(i)
        results.append(scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, start, max_iter, tol_density,
                                 tol_energy, 8, kt, steps, spin, pseudo_diagonalization, min_basis, None, None,
                                 bond_order))
    return lowest(results)


def scf_start(guess: Tensor, n_alpha: Tensor, n_beta: Tensor, unrestricted: bool,
              spin_guess: Optional[Tensor]) -> Tuple[Tensor, Tensor, float, int, List[Optional[int]]]:
    """The starting densities ``(S, B, n, n)``, the electrons of each spin ``(S, B)``, the occupation weight,
    the highest occupied orbital count and, per spin, the count shared by all structures (``None`` where they
    differ; the aufbau orbitals of a spin are its first ``n_occ``, so a shared count allows the block form of
    the orbital rotations)."""
    if unrestricted:
        na = n_alpha.to(guess.dtype)
        nb = n_beta.to(guess.dtype)
        tot = (na + nb).clamp(min=1e-12)
        P = torch.stack([guess * (na / tot)[:, None, None], guess * (nb / tot)[:, None, None]])
        if spin_guess is not None:
            P = spin_guess.detach().clone()
        n_occ = torch.stack([n_alpha, n_beta])
        weight = 1.0
    else:
        P = guess.unsqueeze(0)
        n_occ = n_alpha.unsqueeze(0)
        weight = 2.0
    counts = torch.jit.annotate(List[List[int]], n_occ.tolist())
    filled = 0
    blocks: List[Optional[int]] = []
    for c in counts:
        same = True
        for x in c:
            filled = max(filled, x)
            same = same and x == c[0]
        if len(c) > 0 and same:
            blocks.append(c[0])
        else:
            blocks.append(None)
    return P, n_occ, weight, filled, blocks


def _smear_per_structure(loop: SCFLoop, schedule: Tuple[Tensor, Tensor]) -> int:
    """Smearing per structure on ``loop``: the initial temperatures and the numbers of smeared iterations of
    ``schedule``; the largest number."""
    steps = schedule[1].to(torch.long)
    ends = torch.jit.annotate(List[int], torch.unique(steps).tolist())
    loop.schedule = (schedule[0], steps, ends)
    return max(ends)


def float32_tolerance(H: Tensor, tol_density: float) -> float:
    """The density tolerance of an SCF on float32 core Hamiltonians ``H``: ``tol_density``, or where larger the
    round-off level of float32 iterations, ``0.4 eps`` times the largest element of ``H`` in eV (``eps`` of
    float32: 5e-6 at 100 eV). The orbital gradient's tolerance is then at least ``16 eps`` times that element
    (:func:`~.scf_host.gradient_tolerance`), and an energy change counts from 16 units in the last place of the
    float32 energy on."""
    if H.numel() == 0:
        return tol_density
    return max(tol_density, 0.4 * 1.1920928955078125e-07 * float(H.abs().max()))


def _iterate(loop: SCFLoop, max_iter: int, smear_steps: int, smearing: float, rotate: float, tol_density: float,
             tol_energy: float, seeded: bool = False, patience: int = 0,
             single: bool = False) -> Tuple[int, bool, bool]:
    """The SCF iterations on a started :class:`SCFLoop` (or the same replayed from graphs): the iteration count,
    whether the last one rotated the orbitals, and whether the run stalled (no new smallest density change for
    ``patience`` iterations after the smeared ones; 0 never). A loop ``seeded`` with orbitals rotates them from the
    first iteration; ``single`` tells a loop on float32 matrices (the orbital gradient's tolerance)."""
    it, have_orbitals, change, de_max, rotated = 0, seeded, 0.0 if seeded else float("inf"), float("inf"), False
    dg_max, tol_gradient = float("inf"), gradient_tolerance(tol_density, single)
    best, best_it, stalled = float("inf"), 0, False
    loop.settle(False, tol_density, tol_energy)
    schedule = loop.schedule
    ends = torch.jit.annotate(List[int], [])
    if schedule is not None:
        ends = schedule[2]
        smear_steps = max(ends)
    while it < max_iter:
        it += 1
        kt_at = torch.jit.annotate(Optional[Tensor], None)
        if schedule is not None:
            kt0, steps = schedule[0], schedule[1]
            for e in ends:
                if it == e:
                    loop.diis.reset_rows(steps == e)
            loop.settle_rows(steps.clamp(min=1) <= it)
            if it < smear_steps:
                kt_at = torch.where(steps > it, kt0 * (1.0 - it / steps.clamp(min=1).to(kt0.dtype)),
                                    torch.zeros_like(kt0))
        else:
            if it == smear_steps:
                loop.diis.reset()       # forget the fractional-occupation history
            if it == max(smear_steps, 1):
                loop.settle(True, tol_density, tol_energy)
        loop.fock_step()
        kt = smearing * (1.0 - it / smear_steps) if it < smear_steps else 0.0
        rotated = False
        if kt == 0.0 and it > smear_steps and change < rotate and have_orbitals:
            loop.rotate_step()
            values = torch.jit.annotate(List[float], torch.stack([loop.dP.max(), loop.dE.max(),
                                                                  loop.flag.to(loop.dP.dtype),
                                                                  loop.dG.max()]).tolist())
            change, de_max, dg_max = values[0], values[1], values[3]
            rotated = values[2] == 0.0
        if not rotated:
            loop.diagonalize()
            if kt_at is not None:
                loop.occupy_at(kt_at)
            else:
                loop.occupy(kt)
            values = loop.changes()
            change, de_max, dg_max = values[0], values[1], values[2]
        loop.commit()
        have_orbitals = True
        # every structure is converged when the largest changes are below the thresholds
        if change < tol_density and de_max < tol_energy and dg_max < tol_gradient and it >= smear_steps:
            break
        if patience > 0 and it > smear_steps:
            if change < best:
                best, best_it = change, it
            elif it - best_it >= patience:
                stalled = True
                break
    return it, rotated, stalled


def solve_scf(loop: SCFLoop, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
              weight: float, unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
              max_iter: int, tol_density: float, tol_energy: float, smearing: float, smear_steps: int,
              rotate: float, seeded: bool = False, patience: int = 0, shift: float = 0.0) -> SCFResult:
    """The iterations of a started loop and the converged quantities: after rotations the eigenpairs from the
    occupied and virtual blocks, and a check of the density against the aufbau occupation of the converged Fock
    matrix (a rotated solution with another occupation goes on with full diagonalizations).

    A run that stalls (no new smallest density change for ``patience`` iterations: DIIS wandering between nearby
    solutions, or over an energy far from quadratic in the density) goes on from its last density with plain
    iterations (no extrapolation) on the Fock matrices with the virtual orbitals raised by ``shift`` eV (level
    shifting: the same solutions, smaller steps that lower the energy), full diagonalizations and the aufbau
    check.

    On float32 matrices (a float32 model with ``pure_float32``) a density tolerance below their round-off is
    raised to it (:func:`float32_tolerance`)."""
    single = H.dtype == torch.float32
    if single:
        tol_density = float32_tolerance(H, tol_density)
    it, rotated, stalled = _iterate(loop, max_iter, smear_steps, smearing, rotate, tol_density, tol_energy, seeded,
                                    patience, single)
    check = rotate
    if stalled and shift > 0.0 and it < max_iter:
        shifted = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, 1, filled, blocks, False,
                          loop.bond_order)
        shifted.shift = shift
        shifted.start(loop.P.clone())
        shifted.active.copy_(loop.active)               # the converged structures stay as they are
        rest, rotated, _ = _iterate(shifted, max_iter - it, 0, smearing, 0.0, tol_density, tol_energy, False, 0,
                                    single)
        loop, it, check = shifted, it + rest, 1.0
    result, P_aufbau = _converged(loop, layout, H, W1, W2, n_occ, weight, unrestricted, filled, blocks, it, rotated,
                                  smear_steps, max_iter, tol_density, tol_energy, check)
    if P_aufbau is None:
        return result
    # a rotated solution with another occupation goes on with full diagonalizations (those structures, and the
    # ones still iterating)
    moved = (P_aufbau - result.densities).abs().amax(dim=(0, 2, 3)) > max(1e3 * tol_density, 1e-6)
    still = loop.active | moved
    loop = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, False,
                   loop.bond_order)
    loop.start(torch.where(moved[None, :, None, None], P_aufbau, result.densities))
    loop.active.copy_(still)
    rest, _, _ = _iterate(loop, max_iter - it, 0, smearing, 0.0, tol_density, tol_energy, False, 0, single)
    result, _ = _converged(loop, layout, H, W1, W2, n_occ, weight, unrestricted, filled, blocks, rest, False, 0,
                           max_iter - it, tol_density, tol_energy, 0.0)
    return SCFResult(result.densities, result.orbitals, result.energies, result.occupations, it + rest,
                     result.converged, result.electronic)


def _converged(loop: SCFLoop, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
               weight: float, unrestricted: bool, filled: int, blocks: List[Optional[int]], it: int, rotated: bool,
               smear_steps: int, max_iter: int, tol_density: float, tol_energy: float,
               rotate: float) -> Tuple[SCFResult, Optional[Tensor]]:
    """The converged quantities of the iterations of :func:`_iterate`, and the aufbau density of the converged
    Fock matrix where a rotated solution has another occupation (else ``None``)."""
    converged = (loop.dP < tol_density) & (loop.dE < tol_energy)
    if it < smear_steps:
        # not "& (it >= smear_steps)": TorchScript makes the flags integers with a Python bool
        converged = torch.zeros_like(converged)
    P = loop.P.clone()
    kernel = torch.jit.annotate(Optional[Tuple[Tensor, Tensor]], None)
    if not torch.jit.is_scripting():
        if isinstance(loop, scf_cpp.CppLoop) and loop.bond_order is None:
            kernel = loop.fock_energy()             # the same matrices in the loop's kernel
    if kernel is not None:
        F, e_el = kernel
    else:
        F, e_el = _fock_energy(layout, H, W1, W2, P, unrestricted, loop.bond_order)
    # and a stationary point: the orbital gradient of the final density
    FP = _bmm(F, P)
    tol_gradient = gradient_tolerance(tol_density, F.dtype == torch.float32)
    converged = converged & ((FP - FP.transpose(-1, -2)).abs().amax(dim=(0, 2, 3)) < tol_gradient)
    # after rotations the converged orbitals separate the occupied and virtual spaces of F (to the SCF
    # tolerance): the eigenpairs from the two smaller blocks, a full diagonalization otherwise
    pairs = _block_eigenpairs(F, loop.C, blocks) if rotated and it < max_iter else None
    if pairs is not None:
        eps, C = pairs
    else:
        eps, C = eigh(F)
    occ = _occupations(eps, n_occ, weight)
    restart = torch.jit.annotate(Optional[Tensor], None)
    if pairs is None and rotate > 0.0 and it < max_iter:
        P_aufbau = density(C, occ, filled)
        if float((P_aufbau - P).abs().max()) > max(1e3 * tol_density, 1e-6):
            restart = P_aufbau
    return SCFResult(P, C, eps, occ, it, converged, e_el), restart


def _block_eigenpairs(F: Tensor, C: Tensor, blocks: List[Optional[int]]) -> Optional[Tuple[Tensor, Tensor]]:
    """Eigenvalues and orbitals of the Fock matrices ``F`` ``(S, B, n, n)`` from the occupied (the first ``o`` of
    each spin, ``blocks``) and virtual blocks of the orbitals ``C`` that separate them: ``None`` where the blocks
    are not those of every structure, or where an occupied eigenvalue is not below every virtual one (then the
    aufbau occupation needs a full diagonalization)."""
    n = F.shape[-1]
    sizes: List[int] = []
    for o in blocks:
        if o is None or o == 0 or o == n:
            return None
        sizes.append(o)
    eps: List[Tensor] = []
    orbitals: List[Tensor] = []
    for s in range(len(sizes)):
        o = sizes[s]
        Fs, Cs = F[s], C[s]
        O, V = Cs[..., :o], Cs[..., o:]
        eo, Uo = eigh(torch.matmul(O.transpose(-1, -2), torch.matmul(Fs, O)))
        ev, Uv = eigh(torch.matmul(V.transpose(-1, -2), torch.matmul(Fs, V)))
        eps.append(torch.cat([eo, ev], -1))
        orbitals.append(torch.cat([torch.matmul(O, Uo), torch.matmul(V, Uv)], -1))
        if not bool((eo.amax(-1) < ev.amin(-1)).all()):
            return None
    return torch.stack(eps), torch.stack(orbitals)


def _pseudo_diagonalize(F: Tensor, C: Tensor, occupied: Tensor, blocks: Optional[List[Optional[int]]] = None,
                        min_gap: float = 0.5) -> Tuple[Tensor, Tensor]:
    """Orbitals of ``F`` ``(S, B, n, n)`` from the previous ones ``C`` by first-order occupied-virtual mixing,
    ``C (1 + K - K^T)`` with ``K_ia = F_ia / (F_aa - F_ii)`` in the basis of ``C``, orthonormalized (the occupied
    and the virtual spaces stay apart), and the flag (a 0-d tensor) of an occupied and a virtual orbital closer
    than ``min_gap`` (eV), which needs a full diagonalization instead. ``blocks`` (per spin, optional) gives the
    count of leading occupied orbitals shared by all structures, which allows the block form."""
    if blocks is not None:
        sizes: List[int] = []
        for o in blocks:
            if o is not None:
                sizes.append(o)
        if len(sizes) == len(blocks):
            if len(sizes) == 1 or sizes[0] == sizes[1]:
                return _pseudo_diagonalize_blocks(F, C, sizes[0], min_gap)
            c0, f0 = _pseudo_diagonalize_blocks(F[0:1], C[0:1], sizes[0], min_gap)
            c1, f1 = _pseudo_diagonalize_blocks(F[1:2], C[1:2], sizes[1], min_gap)
            return torch.cat([c0, c1]), f0 | f1
    Fm = torch.matmul(C.transpose(-1, -2), torch.matmul(F, C))
    d = Fm.diagonal(dim1=-2, dim2=-1)
    ov = occupied.unsqueeze(-1) & ~occupied.unsqueeze(-2)              # i occupied (rows), a virtual (columns)
    gap = d.unsqueeze(-2) - d.unsqueeze(-1)                            # F_aa - F_ii
    flag = (ov & (gap < min_gap)).any()
    K = torch.where(ov, Fm / torch.where(ov, gap, torch.ones_like(gap)), torch.zeros_like(Fm))
    C = C + torch.matmul(C, K - K.transpose(-1, -2))
    L = torch.linalg.cholesky_ex(torch.matmul(C.transpose(-1, -2), C))[0]
    return torch.linalg.solve_triangular(L, C.transpose(-1, -2), upper=False).transpose(-1, -2), flag


def _orthonormal(X: Tensor) -> Tensor:
    """``X L^-T`` with ``L L^T = X^T X``."""
    L = torch.linalg.cholesky_ex(torch.matmul(X.transpose(-1, -2), X))[0]
    return torch.linalg.solve_triangular(L.transpose(-1, -2), X, upper=True, left=False)


def _pseudo_diagonalize_blocks(F: Tensor, C: Tensor, o: int, min_gap: float) -> Tuple[Tensor, Tensor]:
    """:func:`_pseudo_diagonalize` where the occupied orbitals are the first ``o`` of every structure: the
    products run on the occupied and virtual blocks ``O``, ``V`` only, ``O - V K^T`` and ``V + O K``."""
    O, V = C[..., :o], C[..., o:]
    FC = torch.matmul(F, C)
    FO, FV = FC[..., :o], FC[..., o:]
    gap = (V * FV).sum(-2).unsqueeze(-2) - (O * FO).sum(-2).unsqueeze(-1)        # F_aa - F_ii, (S, B, o, v)
    flag = (gap < min_gap).any()
    K = torch.matmul(O.transpose(-1, -2), FV) / gap
    O, V = O - torch.matmul(V, K.transpose(-1, -2)), V + torch.matmul(O, K)
    return torch.cat([_orthonormal(O), _orthonormal(V)], dim=-1), flag


def frontier_gap(result: SCFResult) -> Tensor:
    """The HOMO-LUMO gap ``(B,)`` (eV) of each structure, the smaller of the two spins of an unrestricted
    result (a structure without a virtual orbital gets the padding's distance)."""
    occupied = result.occupations > 0.0
    eps = result.energies
    pad = 1.0e4                                                          # PAD_ENERGY
    homo = torch.where(occupied, eps, torch.full_like(eps, -pad)).amax(-1)
    lumo = torch.where(occupied | (eps > 0.5 * pad), torch.full_like(eps, pad), eps).amin(-1)
    return (lumo - homo).amin(0)


def homo_orbitals(result: SCFResult) -> Tuple[Tensor, Tensor]:
    """The highest occupied orbital ``(B, n)`` of each structure and its spin ``(B,)``: of an unrestricted
    result the higher of the two spins' highest occupied orbitals (a structure without electrons gets zeros)."""
    occupied = result.occupations > 0.0
    eps = torch.where(occupied, result.energies, torch.full_like(result.energies, -1.0e30))
    e_top, i_top = eps.max(-1)                                            # (S, B)
    spin = e_top.argmax(0)
    b = torch.arange(spin.shape[0], device=spin.device)
    vec = result.orbitals[spin, b, :, i_top[spin, b]]
    has = occupied.any(-1).any(0)
    return torch.where(has[:, None], vec, torch.zeros_like(vec)), spin


def search_schedule(index: int) -> Tuple[float, int]:
    """Fermi temperature (eV) and annealing iterations of search start ``index`` (:func:`search_guess`): the
    occupation kicks anneal, the density kicks run plain."""
    return (1.0, 80) if index % 2 == 0 else (0.0, 0)


def _hash_noise(seed: int, salt: float, numel: int, like: Tensor) -> Tensor:
    """``numel`` values in [-1, 1): the fractional part of a scaled sine of the index, the same on every device."""
    i = torch.arange(numel, dtype=torch.float64, device=like.device)
    x = torch.sin(i * 12.9898 + float(seed) * 78.233 + salt) * 43758.5453
    return ((x - torch.floor(x)) * 2.0 - 1.0).to(like.dtype)


def _kicked_occupations(d: Tensor, valid: Tensor, count: Tensor, seed: int, salt: float) -> Tensor:
    """Orbital occupations ``d`` ``(B, n)`` scaled by ``1 + u`` (``u`` of :func:`_hash_noise`) and renormalized to
    ``count`` electrons per structure."""
    u = _hash_noise(seed, salt, d.shape[0] * d.shape[1], d).reshape(d.shape)
    k = d * (1.0 + u) * valid
    total = k.sum(-1, keepdim=True)
    return k * (count.to(d.dtype)[:, None] / torch.where(total > 0.0, total, torch.ones_like(total)))


def search_guess(guess: Tensor, layout: Layout, n_alpha: Tensor, n_beta: Tensor, unrestricted: bool,
                 index: int) -> Tuple[Tensor, Optional[Tensor]]:
    """The starting densities of search start ``index`` (seed ``index // 2``), deterministic: an even start scales
    each orbital's occupation of ``guess`` by a factor in [0, 2) and renormalizes to the electron count (an
    unrestricted one then scales each spin's share of it again, the two spins apart), an odd one adds symmetric
    noise of amplitude 0.3 to ``guess``. Returns the total density and, of an unrestricted even start, the spin
    densities (else ``None``: the split of the total)."""
    B, n = guess.shape[0], guess.shape[-1]
    seed = index // 2
    valid = layout.valid.to(guess.dtype)
    if index % 2 == 1:
        N = _hash_noise(seed, 0.0, B * n * n, guess).reshape(B, n, n)
        N = 0.5 * (N + N.transpose(-1, -2)) * valid[:, :, None] * valid[:, None, :]
        return guess + 0.3 * N, None
    d = _kicked_occupations(torch.diagonal(guess, dim1=-2, dim2=-1) * valid, valid, n_alpha + n_beta, seed, 0.0)
    if not unrestricted:
        return torch.diag_embed(d), None
    # each spin kicked again from the kicked total: the wider spread reaches more open-shell states
    a = _kicked_occupations(d, valid, n_alpha, seed, 17.0)
    b = _kicked_occupations(d, valid, n_beta, seed, 18.0)
    return torch.diag_embed(a + b), torch.stack([torch.diag_embed(a), torch.diag_embed(b)])


def restart_mask(first: SCFResult, open_shell: Tensor, restart_gap: float) -> Tensor:
    """The structures ``(B,)`` whose cold start runs its further starts after ``first``: the open shells
    (``open_shell``, those solved unrestricted), those not converged, and those with a frontier gap below
    ``restart_gap`` (eV), where the first run may have settled in an excited aufbau state."""
    return open_shell | (~first.converged) | (frontier_gap(first) < restart_gap)


def needs_restart(first: SCFResult, unrestricted: bool, restart_gap: float) -> bool:
    """Whether a batch solved unrestricted, or any of its structures, needs the further starts
    (:func:`restart_mask`)."""
    return unrestricted or bool(restart_mask(first, torch.zeros_like(first.converged), restart_gap).any())


def restrict(layout: Layout, idx: Tensor, H: Tensor, W1: Tensor, W2: Tensor,
             bond_order: Optional[BondOrder] = None) -> Tuple[Layout, Tensor, Tensor, Tensor, Optional[BondOrder]]:
    """The SCF inputs of the structures ``idx`` of a batch, in that order (a structure may come more than once):
    their layout (same basis size), core Hamiltonians, one- and two-center integrals (``(N, ...)`` and
    ``(P, ...)``) and bond-order pairs. Atoms without orbitals (the ghosts of a bucket) and their pairs are left
    out."""
    device = H.device
    keep = (layout.ao < layout.n_basis).any(1)
    struct = torch.where(keep, layout.atom_struct, torch.full_like(layout.atom_struct, -1))
    # the position of every kept atom among the kept atoms of its structure
    onehot = (struct.unsqueeze(1) == torch.arange(layout.n_struct, device=device).unsqueeze(0)).to(torch.long)
    local = (onehot.cumsum(0) - onehot).gather(1, layout.atom_struct.clamp(min=0).unsqueeze(1)).squeeze(1)
    pair_struct = torch.where(keep[layout.pair_a] & keep[layout.pair_b], layout.atom_struct[layout.pair_a],
                              torch.full_like(layout.pair_a, -1))
    atoms, owner, pairs, pa, pb = [], [], [], [], []
    bo_rows, bo_a, bo_b = [], [], []
    bo_struct = torch.full([0], -1, dtype=torch.long, device=device)
    if bond_order is not None:
        bo_struct = torch.where(keep[bond_order.atom_a] & keep[bond_order.atom_b], bond_order.struct,
                                torch.full_like(bond_order.struct, -1))
    offset = 0
    for j, s in enumerate(torch.jit.annotate(List[int], idx.tolist())):
        a = (struct == s).nonzero().squeeze(-1)
        atoms.append(a)
        owner.append(torch.full_like(a, j))
        p = (pair_struct == s).nonzero().squeeze(-1)
        pairs.append(p)
        pa.append(offset + local[layout.pair_a[p]])
        pb.append(offset + local[layout.pair_b[p]])
        if bond_order is not None:
            q = (bo_struct == s).nonzero().squeeze(-1)
            bo_rows.append(q)
            bo_a.append(offset + local[bond_order.atom_a[q]])
            bo_b.append(offset + local[bond_order.atom_b[q]])
        offset += int(a.numel())
    atom_idx, pair_idx = torch.cat(atoms), torch.cat(pairs)
    n_sub = int(idx.numel())
    sub = Layout(n_sub, layout.n_basis, layout.k, torch.cat(owner), layout.ao[atom_idx], torch.cat(pa),
                 torch.cat(pb), layout.valid[idx], layout.group_min_pairs)
    bo: Optional[BondOrder] = None
    if bond_order is not None:
        rows = torch.cat(bo_rows)
        if rows.numel() > 0:
            bo = bond_order_index(sub.atom_struct, sub.ao, torch.cat(bo_a), torch.cat(bo_b), n_sub, layout.n_basis,
                                  bond_order.coef[rows], bond_order.lower[rows], bond_order.width[rows])
    return sub, H[idx], W1[atom_idx], padded_pair_integrals(layout, W2)[pair_idx], bo


def padded_pair_integrals(layout: Layout, W2: Tensor) -> Tensor:
    """The two-center integrals ``(P, k, k, k, k)`` of every pair from either form of :func:`pack_pairs`."""
    if W2.dim() != 1:
        return W2
    k = layout.k
    out = W2.new_zeros([int(layout.pair_a.shape[0]), k, k, k, k])
    pieces = W2.split(_group_sizes(layout))
    groups = layout.pair_groups()
    for g in range(len(groups)):
        ka, kb, rows = groups[g][0], groups[g][1], groups[g][2]
        block = pieces[g].view(-1, ka, ka, kb, kb)
        out = out.index_copy(0, rows, torch.nn.functional.pad(block, [0, k - kb, 0, k - kb, 0, k - ka, 0, k - ka]))
    return out


def take_structures(result: SCFResult, idx: Tensor) -> SCFResult:
    """The structures ``idx`` of a result."""
    return SCFResult(result.densities[:, idx], result.orbitals[:, idx], result.energies[:, idx],
                     result.occupations[:, idx], result.iterations, result.converged[idx], result.electronic[idx])


def put_structures(result: SCFResult, part: SCFResult, idx: Tensor) -> SCFResult:
    """``result`` with the structures ``idx`` replaced by those of ``part`` (of the same spin form)."""
    return SCFResult(result.densities.index_copy(1, idx, part.densities),
                     result.orbitals.index_copy(1, idx, part.orbitals),
                     result.energies.index_copy(1, idx, part.energies),
                     result.occupations.index_copy(1, idx, part.occupations),
                     max(result.iterations, part.iterations), result.converged.index_copy(0, idx, part.converged),
                     result.electronic.index_copy(0, idx, part.electronic))


def unrestricted_form(result: SCFResult) -> SCFResult:
    """A closed-shell (RHF) result as the equal-spin solution of the unrestricted equations."""
    if result.densities.shape[0] == 2:
        return result
    return SCFResult(torch.cat([0.5 * result.densities] * 2), torch.cat([result.orbitals] * 2),
                     torch.cat([result.energies] * 2), torch.cat([0.5 * result.occupations] * 2),
                     result.iterations, result.converged, result.electronic)


def empty_result(B: int, like: SCFResult) -> SCFResult:
    """A result of ``B`` structures of the shapes of ``like`` (filled by :func:`put_structures`)."""
    S, n = like.densities.shape[0], like.densities.shape[-1]
    z = like.densities.new_zeros([S, B, n, n])
    e = like.energies.new_zeros([S, B, n])
    return SCFResult(z, z.clone(), e, e.clone(), 0, like.converged.new_zeros([B]), like.electronic.new_zeros([B]))


def lowest(results: List[SCFResult]) -> SCFResult:
    """Per structure, the converged result of lowest electronic energy (any if none converged)."""
    best = results[0]
    for r in results[1:]:
        e_best = torch.where(best.converged, best.electronic, torch.full_like(best.electronic, float("inf")))
        e_new = torch.where(r.converged, r.electronic, torch.full_like(r.electronic, float("inf")))
        take = (e_new < e_best - 1e-9) | (~best.converged & r.converged)
        if not bool(take.any()):
            continue
        t2 = take[None, :, None, None]
        best = SCFResult(torch.where(t2, r.densities, best.densities), torch.where(t2, r.orbitals, best.orbitals),
                         torch.where(take[None, :, None], r.energies, best.energies),
                         torch.where(take[None, :, None], r.occupations, best.occupations),
                         max(best.iterations, r.iterations), torch.where(take, r.converged, best.converged),
                         torch.where(take, r.electronic, best.electronic))
    return best


def _fock(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor,
          unrestricted: bool) -> Tensor:
    if unrestricted:
        tot = P[0] + P[1]
        return torch.stack([H + two_electron(layout, W1, W2, tot, P[s], 1.0, False) for s in range(2)])
    p = P[0]
    return (H + two_electron(layout, W1, W2, p, p, 0.5, True)).unsqueeze(0)


def _electronic_energy(H: Tensor, F: Tensor, P: Tensor, unrestricted: bool) -> Tensor:
    if unrestricted:
        tot = P[0] + P[1]
        return 0.5 * ((tot * H).sum((-1, -2)) + (P * F).sum((0, -1, -2)))
    return 0.5 * (P[0] * (H + F[0])).sum((-1, -2))


def _fock_energy(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor, unrestricted: bool,
                 bond_order: Optional[BondOrder]) -> Tuple[Tensor, Tensor]:
    """The Fock matrices and electronic energies of densities ``P``, with the bond-order term where given (its
    derivative in both spins' Fock matrices, its energy added to that of the quadratic Hamiltonian)."""
    F = _fock(layout, H, W1, W2, P, unrestricted)
    energy = _electronic_energy(H, F, P, unrestricted)
    if bond_order is None:
        return F, energy
    if not torch.jit.is_scripting():
        if not P.is_cuda and not P.requires_grad:
            # the iterations on the CPU: the same formulas in NumPy (small arrays, no gradients)
            F_h, E_h = fock_host(bond_order, total_density(P))
            return (F if F_h is None else F + F_h.unsqueeze(0)), energy + E_h
    F_w, E_w = bond_order_fock(bond_order, total_density(P))
    return F + F_w.unsqueeze(0), energy + E_w


def two_electron_fock(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor,
                      unrestricted: bool) -> Tensor:
    """The two-electron parts ``G(P)`` ``(S, B, n, n)`` of the Fock matrices of densities ``P`` (linear in ``P``)."""
    if unrestricted:
        tot = P[0] + P[1]
        return torch.stack([two_electron(layout, W1, W2, tot, P[s], 1.0, False) for s in range(2)])
    p = P[0]
    return two_electron(layout, W1, W2, p, p, 0.5, True).unsqueeze(0)


def fock_matrices(layout: Layout, H: Tensor, W1: Tensor, W2: Tensor, P: Tensor,
                  unrestricted: bool, kernels: bool = True) -> Tensor:
    """Fock matrices ``(S, B, n, n)`` of densities ``P`` ``(S, B, n, n)`` (differentiable); ``kernels`` as in
    :func:`run_scf`."""
    W1p, W2p = pack_one_center(W1), pack_pairs(layout, W2)
    if not torch.jit.is_scripting():
        if (kernels and not (W1.requires_grad or W2.requires_grad or P.requires_grad) and scf_host.fits(H)
                and scf_cpp.supports(layout, H)):
            # small arrays on the CPU without gradients: the kernel of the SCF iterations
            return scf_cpp.fock_matrices(layout, H, W1p, W2p, P, unrestricted)
    return _fock(layout, H, W1p, W2p, P, unrestricted)


def electronic_energy(H: Tensor, F: Tensor, P: Tensor, unrestricted: bool) -> Tensor:
    """``E_el = 1/2 sum P (H + F)`` per structure ``(B,)`` (differentiable)."""
    return _electronic_energy(H, F, P, unrestricted)


class CPHFLoop:
    """The coupled-perturbed SCF equations of converged orbitals as stages on one state (see :class:`SCFDensity`):
    :meth:`start` (the occupied-virtual masks, denominators and the first residual of the gradient ``gP``) and
    :meth:`step` (one preconditioned conjugate-gradient iteration, with the largest residual of the structures
    still iterating in ``res``). Without host synchronization or data-dependent shapes; with ``static`` the
    stages write into fixed buffers (the form of :class:`CPHFGraphs`)."""

    def __init__(self, layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor, occ: Tensor,
                 gP: Tensor, unrestricted: bool, static: bool = False, bond_order: Optional[BondOrder] = None):
        self.layout, self.W1, self.W2 = layout, W1, W2
        self.C, self.eps, self.occ, self.gP = C, eps, occ, gP
        self.unrestricted, self.static = unrestricted, static
        # the bond-order term's response at the converged density (pair blocks and factors, set by start)
        self.bond_order = bond_order
        n_bo = bond_order.coef.shape[0] if bond_order is not None else 0
        k_bo = bond_order.k if bond_order is not None else 1
        self.bo_P = C.new_zeros([n_bo, k_bo, k_bo])
        self.bo_a1, self.bo_a2 = C.new_zeros([n_bo]), C.new_zeros([n_bo])
        self.bo_host = None
        self.weight = 1.0 if unrestricted else 2.0
        self.ov = torch.zeros(C.shape, dtype=torch.bool, device=C.device)
        self.D = torch.ones_like(C)
        self.u, self.r, self.p = torch.zeros_like(C), torch.zeros_like(C), torch.zeros_like(C)
        self.rz = C.new_zeros([C.shape[1]])
        self.unstable = torch.zeros([C.shape[1]], dtype=torch.bool, device=C.device)
        self.res = C.new_zeros([])

    def _put(self, buffer: Tensor, value: Tensor) -> Tensor:
        if self.static:
            buffer.copy_(value)
            return buffer
        return value

    def _to_mo(self, X: Tensor) -> Tensor:
        return torch.matmul(self.C.transpose(-1, -2), torch.matmul(X, self.C))

    def from_mo(self, U: Tensor) -> Tensor:
        Uov = torch.where(self.ov, U, torch.zeros_like(U))
        return torch.matmul(self.C, torch.matmul(Uov + Uov.transpose(-1, -2), self.C.transpose(-1, -2)))

    def _G(self, Z: Tensor) -> Tensor:
        G = two_electron_fock(self.layout, self.W1, self.W2, Z, self.unrestricted)
        bo = self.bond_order
        if bo is None:
            return G
        if self.bo_host is not None:
            return G + kernel_host(bo, *self.bo_host, Z.sum(0)).unsqueeze(0)
        return G + kernel_at(bo, self.bo_P, self.bo_a1, self.bo_a2, Z.sum(0)).unsqueeze(0)

    def _A(self, u: Tensor) -> Tensor:
        # A u = (D / w) u + [G(z(u))]_ov with z(u) = from_mo(u)
        return torch.where(self.ov, self.D / self.weight * u + self._to_mo(self._G(self.from_mo(u))),
                           torch.zeros_like(u))

    def start(self) -> None:
        bo = self.bond_order
        if bo is not None:
            P = density(self.C, self.occ, self.C.shape[-1]).sum(0)
            if not P.is_cuda and not torch.is_grad_enabled():
                self.bo_host = linearized_host(bo, P)             # the iterations on the CPU, in NumPy
            else:
                Pab, a1, a2 = linearized(bo, P)
                self.bo_P = self._put(self.bo_P, Pab)
                self.bo_a1 = self._put(self.bo_a1, a1)
                self.bo_a2 = self._put(self.bo_a2, a2)
        gP = 0.5 * (self.gP + self.gP.transpose(-1, -2))
        occ_mask = self.occ > 0
        denom = self.eps.unsqueeze(-1) - self.eps.unsqueeze(-2)              # (S,B,n,n) e_i - e_a
        valid = self.layout.valid.unsqueeze(0)
        ov = occ_mask.unsqueeze(-1) & ~occ_mask.unsqueeze(-2) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
        self.ov = self._put(self.ov, ov)
        self.D = self._put(self.D, torch.where(ov, -denom, torch.ones_like(denom)))   # e_a - e_i > 0
        D = self.D
        # solve (I - R G) z = R g by conjugate gradients on the symmetric form A u = -g_ov
        b = -torch.where(ov, self._to_mo(gP), torch.zeros_like(gP))
        u = torch.where(ov, b * self.weight / D, torch.zeros_like(b))
        r = b - self._A(u)
        zp = torch.where(ov, r * self.weight / D, torch.zeros_like(r))
        self.u = self._put(self.u, u)
        self.r = self._put(self.r, r)
        self.p = self._put(self.p, zp)
        self.rz = self._put(self.rz, (r * zp).sum((0, 2, 3)))
        self.unstable = self._put(self.unstable, torch.zeros_like(self.unstable))

    def step(self) -> None:
        p, rz = self.p, self.rz
        Ap = self._A(p)
        pAp = (p * Ap).sum((0, 2, 3))
        # A is positive definite at an SCF minimum; a non-positive curvature marks a saddle-point solution,
        # whose iteration stops
        unstable = self.unstable | ((pAp <= 0) & (rz > 0))
        step = ~unstable & (pAp > 0)
        alpha = torch.where(step, rz / torch.where(step, pAp, torch.ones_like(pAp)), torch.zeros_like(pAp))
        u = self.u + alpha[None, :, None, None] * p
        r = self.r - alpha[None, :, None, None] * Ap
        # the largest residual of the structures still iterating (0 when none is)
        res = torch.where((~unstable)[None, :, None, None], r.abs(), torch.zeros_like(r)).amax()
        zp = torch.where(self.ov, r * self.weight / self.D, torch.zeros_like(r))
        rz_new = (r * zp).sum((0, 2, 3))
        beta = torch.where(rz > 0, rz_new / torch.where(rz > 0, rz, torch.ones_like(rz)), torch.zeros_like(rz))
        self.u = self._put(self.u, u)
        self.r = self._put(self.r, r)
        self.p = self._put(self.p, zp + beta[None, :, None, None] * p)
        self.rz = self._put(self.rz, rz_new)
        self.unstable = self._put(self.unstable, unstable)
        self.res = self._put(self.res, res)


class CPHFGraphs:
    """CUDA graphs of the stages of :class:`CPHFLoop` for one batch composition; :meth:`load` copies a new
    backward's inputs into the buffers and :meth:`run` replays a stage."""

    STAGES = ("start", "step")

    def __init__(self, layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor,
                 occ: Tensor, gP: Tensor, unrestricted: bool, bond_order: Optional[BondOrder] = None):
        self.W1 = {key: v.clone() for key, v in W1.items()}
        self.W2 = [(ka, kb, maps, Wc.clone(), Wx.clone()) for ka, kb, maps, Wc, Wx in W2]
        self.layout = static_layout(layout) if layout.fixed else None
        if self.layout is not None:
            self.W2 = [(ka, kb, mg, Wc, Wx) for (ka, kb, _, Wc, Wx), mg in zip(self.W2,
                                                                            self.layout.pair_group_maps())]
        self.bond_order = cloned(bond_order) if bond_order is not None else None
        self.loop = CPHFLoop(self.layout if self.layout is not None else layout, self.W1, self.W2, C.clone(),
                             eps.clone(), occ.clone(), gP.clone(),
                             unrestricted, static=True, bond_order=self.bond_order)
        # graphs of the gradients of ResponseSolve.backward per pattern of the inputs that need them (False where
        # they would synchronize), and the pattern a backward pass asked for (captured by the next forward pass)
        self.gradients: Dict[tuple, object] = {}
        self.wanted: Optional[tuple] = None
        # the state a step starts from (see step_pair)
        self.kept_u, self.kept_unstable = self.loop.u.clone(), self.loop.unstable.clone()
        self.kept_res = self.loop.res.clone()
        stages = {"start": self.loop.start, "step": self._step}
        self.graphs: Dict[str, torch.cuda.CUDAGraph] = {}
        pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for run in stages.values():
                run()
        torch.cuda.current_stream().wait_stream(side)
        for stage, run in stages.items():
            g = torch.cuda.CUDAGraph()
            with graph_capture(g, pool=pool):
                run()
            self.graphs[stage] = g

    def capture_gradient(self, layout: Layout, P: Tensor, W1: Tensor, W2: Tensor, unrestricted: bool) -> None:
        """The graphs of ``<lambda, M X>`` of :class:`ResponseSolve` and of its gradients in the inputs ``F``,
        ``P``, ``W1``, ``W2`` that :attr:`wanted` names (on the calling thread, from a forward pass)."""
        need, self.wanted = self.wanted, None
        lay = self.layout if self.layout is not None else layout

        def fn(F, P, W1, W2, X, lam):
            return ((lam * response_operator(lay, F, P, W1, W2, X, unrestricted)).sum(),)
        inputs = [x.detach().clone().requires_grad_(n) for x, n in zip((P, P, W1, W2), need)]
        inputs += [torch.zeros_like(P), torch.zeros_like(P)]

        def work():
            with torch.enable_grad():
                xs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
                torch.autograd.grad(fn(*xs)[0], [x for x in xs if x.requires_grad], allow_unused=True)
        self.gradients[need] = False if synchronizes(work) else GraphedFunction(fn, inputs)

    def _step(self) -> None:
        loop = self.loop
        self.kept_u.copy_(loop.u)
        self.kept_unstable.copy_(loop.unstable)
        self.kept_res.copy_(loop.res)
        loop.step()

    def step_pair(self, tol: float) -> bool:
        """Two conjugate-gradient steps and one read of both residuals; whether the iterations stop (where the
        first step met ``tol``, the solution and flags of that step: where a step-by-step loop stops)."""
        self.run("step")
        self.run("step")
        first, second = torch.stack([self.kept_res, self.loop.res]).tolist()
        if first < tol:
            self.loop.u.copy_(self.kept_u)
            self.loop.unstable.copy_(self.kept_unstable)
            return True
        return second < tol

    def load(self, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor, occ: Tensor,
             gP: Tensor, layout: Optional[Layout] = None, bond_order: Optional[BondOrder] = None) -> CPHFLoop:
        if self.layout is not None and layout is not None:
            load_layout(self.layout, layout)
        if bond_order is not None and self.bond_order is not None:
            load_bond_order(self.bond_order, bond_order)
        for key, v in self.W1.items():
            if key in W1:
                v.copy_(W1[key])
            else:
                v.copy_(W1["coulomb"] - 0.5 * W1["exchange"])        # the cached closed-shell matrix
        for (_, _, _, Wc, Wx), (_, _, _, nc, nx) in zip(self.W2, W2):
            Wc.copy_(nc)
            Wx.copy_(nx)
        for buf, x in ((self.loop.C, C), (self.loop.eps, eps), (self.loop.occ, occ), (self.loop.gP, gP)):
            buf.copy_(x)
        return self.loop

    def run(self, stage: str) -> None:
        self.graphs[stage].replay()


def _cphf(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, result: SCFResult, gP: Tensor,
          unrestricted: bool, tol: float, graphs: Optional[CPHFGraphs] = None,
          bond_order: Optional[BondOrder] = None) -> CPHFLoop:
    """The coupled-perturbed equations of the converged ``result`` for the density gradient ``gP``, solved by
    :class:`CPHFLoop` (replayed from ``graphs`` when given), with the response of the bond-order term where
    given. In float32 the residual tolerance is at least ``16 eps`` times the largest element of ``gP``."""
    C, eps, occ = result.orbitals, result.energies, result.occupations
    if gP.dtype == torch.float32 and gP.numel() > 0:
        # the round-off level of float32 residuals
        tol = max(tol, 16.0 * 1.1920928955078125e-07 * float(gP.abs().max()))
    if graphs is not None:
        loop = graphs.load(W1, W2, C, eps, occ, gP, layout, bond_order)
        run = graphs.run
    else:
        loop = CPHFLoop(layout, W1, W2, C, eps, occ, gP, unrestricted, False, bond_order)

        def run(stage: str) -> None:
            getattr(loop, stage)()
    run("start")
    if graphs is not None:
        # two replayed steps per read of the residuals (the same solution as one step per read)
        for _ in range(100):
            if graphs.step_pair(tol):
                break
    else:
        for _ in range(200):
            run("step")
            if float(loop.res) < tol:
                break
    unstable = loop.unstable
    if bool(unstable.any()):
        warnings.warn(f"the SCF solution of structure(s) {unstable.nonzero().flatten().tolist()} "
                      "is not a minimum; their density response is incomplete", RuntimeWarning, stacklevel=3)
    return loop


def _projectors(P: Tensor, valid: Tensor, unrestricted: bool) -> Tuple[Tensor, Tensor]:
    """The occupied ``D`` and virtual ``Q = 1 - D`` projectors (on the real basis functions) of converged
    densities ``P`` ``(S, B, n, n)``."""
    D = P if unrestricted else 0.5 * P
    return D, torch.diag_embed(valid.to(P.dtype)).unsqueeze(0) - D


def response_operator(layout: Layout, F: Tensor, P: Tensor, W1: Tensor, W2: Tensor, X: Tensor,
                      unrestricted: bool, bond_order: Optional[BondOrder] = None) -> Tensor:
    """The linearized SCF equations of converged densities as a symmetric operator on ``X`` ``(S, B, n, n)``.

    With the projectors ``D``, ``Q`` of :func:`_projectors` and ``Y = Q X D`` (the occupied-to-virtual part),
    ``M X = Q (F Y - Y F + G(w (Y + Y^T))) D + X - Y``, ``w`` the occupation of an orbital and ``G`` the
    two-electron part of the Fock matrix (with the response of the bond-order term where given, on the total
    density). The first-order density change of a Fock perturbation ``dF`` is ``w (Y + Y^T)`` with
    ``M Y = -Q dF D``. Every input enters differentiably, so solutions of ``M`` can be differentiated again
    (:class:`ResponseSolve`).
    """
    D, Q = _projectors(P, layout.valid, unrestricted)
    Y = torch.matmul(Q, torch.matmul(X, D))
    w = 1.0 if unrestricted else 2.0
    dP = w * (Y + Y.transpose(-1, -2))
    G = two_electron_fock(layout, pack_one_center(W1), pack_pairs(layout, W2), dP, unrestricted)
    if bond_order is not None:
        G = G + kernel(bond_order, total_density(P), dP.sum(0)).unsqueeze(0)
    inner = torch.matmul(F, Y) - torch.matmul(Y, F) + G
    return torch.matmul(Q, torch.matmul(inner, D)) + X - Y


def _alias(t: Tensor, create_graph: bool) -> Tensor:
    """A new node for ``t`` (its partial derivatives exclude the paths that reach ``t`` otherwise), connected to
    ``t``'s graph under ``create_graph``."""
    if create_graph and t.requires_grad:
        return t.view_as(t)
    return t.detach().requires_grad_(True)


def _with_values(bond_order: Optional[BondOrder], values) -> Optional[BondOrder]:
    return None if bond_order is None else with_values(bond_order, values[0], values[1], values[2])


def _bond_order_grads(bond_order: Optional[BondOrder], values, need, P: Tensor, z: Tensor, create_graph: bool):
    """The gradients of ``<z, F_W(P)>`` (the bond-order Fock matrices at fixed densities, summed over the spins of
    ``z``) with respect to the values of the bond-order term that ``need`` them (the source of their response)."""
    grads = [None, None, None]
    if bond_order is None or not any(need):
        return grads
    with torch.enable_grad():
        vs = [_alias(v, create_graph) if n else v.detach() for v, n in zip(values, need)]
        F_w = bond_order_fock(with_values(bond_order, vs[0], vs[1], vs[2]), total_density(P))[0]
        wrt = [v for v, n in zip(vs, need) if n]
        out = iter(torch.autograd.grad((F_w * z.sum(0)).sum(), wrt, create_graph=create_graph, allow_unused=True))
    return [next(out) if n else None for n in need]


class ResponseSolve(torch.autograd.Function):
    """``X = M^-1 b`` for the operator ``M`` of :func:`response_operator`, differentiable to any order.

    The forward pass solves the occupied-virtual part by the conjugate gradients of :class:`CPHFLoop`, replayed
    from ``graphs`` where given (the rest of ``M`` is the identity). ``M`` is symmetric, so the backward pass is
    another solve, ``lambda = M^-1 gX``, and the gradients of ``F``, ``P``, the integrals and the values of the
    bond-order term are those of ``-<lambda, M X>`` at fixed ``lambda`` and ``X``: made of differentiable
    operations, they give the second and higher derivatives of the SCF density (implicit differentiation of the SCF
    equations).
    """

    @staticmethod
    def forward(ctx, b, F, P, W1, W2, result: SCFResult, layout: Layout, unrestricted: bool, tol: float,
                bond_order: Optional[BondOrder] = None, coef=None, lower=None, width=None,
                graphs: Optional[CPHFGraphs] = None):
        D, Q = _projectors(P, layout.valid, unrestricted)
        inside = torch.matmul(Q, torch.matmul(b, D))
        w = 1.0 if unrestricted else 2.0
        # the CPHF loop solves A u = -[C^T sym(g) C]_ov with M = w A; [C^T sym(Q b D) C]_ia = (C^T b C)_ai / 2
        loop = _cphf(layout, pack_one_center(W1), pack_pairs(layout, W2), result, (-2.0 / w) * inside,
                     unrestricted, tol, graphs, bond_order)
        C = result.orbitals
        X = torch.matmul(C, torch.matmul(loop.u.transpose(-1, -2), C.transpose(-1, -2))) + (b - inside)
        ctx.save_for_backward(F, P, W1, W2, X, coef, lower, width)
        ctx.result, ctx.layout, ctx.unrestricted, ctx.tol = result, layout, unrestricted, tol
        ctx.bond_order, ctx.graphs = bond_order, graphs
        return X

    @staticmethod
    def backward(ctx, gX):
        F, P, W1, W2, X, coef, lower, width = ctx.saved_tensors
        bo = ctx.bond_order
        lam = ResponseSolve.apply(gX, F, P, W1, W2, ctx.result, ctx.layout, ctx.unrestricted, ctx.tol,
                                  _with_values(bo, (coef, lower, width)), coef, lower, width, ctx.graphs)
        need = list(ctx.needs_input_grad[1:5]) + (list(ctx.needs_input_grad[10:13]) if bo is not None
                                                  else [False, False, False])
        grads = [None] * 7
        graphs, key = ctx.graphs, tuple(need[:4])
        graphed = None
        if graphs is not None and bo is None and any(need) and not torch.is_grad_enabled():
            graphed = graphs.gradients.get(key)
            if graphed is None:
                graphs.wanted = key                 # captured by the composition's next forward pass
        if graphed:
            out = iter(graphed.gradients([F, P, W1, W2, X, lam.detach()], [torch.ones((), dtype=X.dtype,
                                                                                       device=X.device)]))
            for i, n in enumerate(need[:4]):
                if n:
                    grads[i] = -next(out)
        elif any(need):
            create = torch.is_grad_enabled()
            inputs = (F, P, W1, W2, coef, lower, width)
            with torch.enable_grad():
                xs = [_alias(t, create) if n else (t.detach() if t is not None else None)
                      for t, n in zip(inputs, need)]
                MX = response_operator(ctx.layout, xs[0], xs[1], xs[2], xs[3], X if create else X.detach(),
                                       ctx.unrestricted, _with_values(bo, xs[4:]))
                wrt = [x for x, n in zip(xs, need) if n]
                out = torch.autograd.grad(((lam if create else lam.detach()) * MX).sum(), wrt,
                                          create_graph=create, allow_unused=True)
            it = iter(out)
            for i, n in enumerate(need):
                if n:
                    g = next(it)
                    grads[i] = None if g is None else -g
        return (lam, grads[0], grads[1], grads[2], grads[3], None, None, None, None, None, grads[4], grads[5],
                grads[6], None)


class SCFDensity(torch.autograd.Function):
    """Converged densities as a function of ``H``, ``W1`` and ``W2`` (and of the values of a bond-order term).

    The forward pass returns the densities of a converged :class:`SCFResult`
    (computed outside, passed through ``ctx``); the backward pass solves the
    coupled-perturbed SCF equations in the occupied-virtual space by
    preconditioned conjugate gradients and returns the gradients with respect
    to the core Hamiltonian, the two-electron integrals and the values
    ``coef``, ``lower``, ``width`` of ``bond_order`` (:mod:`~.bond_order`, whose
    Fock matrices and response enter the equations). Under
    ``create_graph`` the backward pass is formed of differentiable operations
    (:class:`ResponseSolve` on the Fock matrix of the returned densities), so
    the densities are differentiable to any order: Hessians of the energy, and
    parameter gradients of Hessians, are exact.
    """

    @staticmethod
    def forward(ctx, H, W1, W2, result: SCFResult, layout: Layout, unrestricted: bool,
                tol: float, graph_cache: Optional[SCFGraphCache] = None, graph_key: tuple = (),
                bond_order: Optional[BondOrder] = None, coef=None, lower=None, width=None):
        P = result.densities.clone()
        ctx.save_for_backward(H, W1, W2, P, coef, lower, width)
        ctx.result, ctx.layout, ctx.unrestricted, ctx.tol = result, layout, unrestricted, tol
        ctx.bond_order = bond_order
        ctx.graphs = None
        C = result.orbitals
        if graph_cache is not None and C.is_cuda:
            # the conjugate-gradient iterations replayed from CUDA graphs of a recurring composition, captured
            # here on the calling thread (a capture in the backward pass could meet autograd's other threads)
            W1p, W2p = pack_one_center(W1.detach()), pack_pairs(layout, W2.detach())
            key = ("cphf", graph_key, tuple(C.shape), C.dtype, unrestricted,
                   tuple(tuple(Wc.shape) for _, _, _, Wc, _ in W2p),
                   None if bond_order is None else (tuple(bond_order.gather.shape), bond_order.masked))
            ctx.graphs = graph_cache.get(key, lambda: CPHFGraphs(layout, W1p, W2p, C, result.energies,
                                                                 result.occupations, torch.zeros_like(C),
                                                                 unrestricted, bond_order))
            graphs = ctx.graphs
            if graphs is not None and graphs.wanted is not None and graph_cache.room():
                # the gradients a backward pass of the response solves asked for, from graphs from now on
                graph_cache.charged(lambda: graphs.capture_gradient(layout, P, W1, W2, unrestricted), graphs)
        return P

    @staticmethod
    def backward(ctx, gP):
        if torch.is_grad_enabled():
            return SCFDensity._differentiable_backward(ctx, gP)
        H, W1, W2, _, coef, lower, width = ctx.saved_tensors
        res, layout, uhf = ctx.result, ctx.layout, ctx.unrestricted
        bo = ctx.bond_order
        values = (coef, lower, width)
        with torch.no_grad():
            W1d, W2d = W1.detach(), W2.detach()
            bo_d = _with_values(bo, [v.detach() for v in values] if bo is not None else values)
            loop = _cphf(layout, pack_one_center(W1d), pack_pairs(layout, W2d), res, gP.detach(), uhf, ctx.tol,
                         ctx.graphs, bo_d)
            z = loop.from_mo(loop.u)          # dL/dF (AO), one per spin
        # dL/dH = sum over spins of z; dL/dW from <z, G_W(P)>
        gH = z.sum(0)
        with torch.enable_grad():
            W1g = W1d.clone().requires_grad_(True)
            W2g = W2d.clone().requires_grad_(True)
            Gs = two_electron_fock(layout, pack_one_center(W1g), pack_pairs(layout, W2g), res.densities, uhf)
            gW1, gW2 = torch.autograd.grad((Gs * z).sum(), (W1g, W2g), allow_unused=True)
        g = _bond_order_grads(bo, values, ctx.needs_input_grad[10:13], res.densities, z, False)
        return gH, gW1, gW2, None, None, None, None, None, None, None, g[0], g[1], g[2]

    @staticmethod
    def _differentiable_backward(ctx, gP):
        """The backward pass under ``create_graph``: ``dL/dF = -sym(Z)`` with ``M Z = 2 w Q sym(gP) D``
        (:func:`response_operator` at the returned densities), in differentiable operations."""
        H, W1, W2, P, coef, lower, width = ctx.saved_tensors
        layout, uhf = ctx.layout, ctx.unrestricted
        values = (coef, lower, width)
        bo = _with_values(ctx.bond_order, values)
        F = H + two_electron_fock(layout, pack_one_center(W1), pack_pairs(layout, W2), P, uhf)
        if bo is not None:
            F = F + bond_order_fock(bo, total_density(P))[0].unsqueeze(0)
        D, Q = _projectors(P, layout.valid, uhf)
        w = 1.0 if uhf else 2.0
        rhs = (2.0 * w) * torch.matmul(Q, torch.matmul(0.5 * (gP + gP.transpose(-1, -2)), D))
        Z = ResponseSolve.apply(rhs, F, P, W1, W2, ctx.result, layout, uhf, ctx.tol, bo, coef, lower, width,
                                ctx.graphs)
        z = -0.5 * (Z + Z.transpose(-1, -2))
        need = ctx.needs_input_grad[:3]
        gH = z.sum(0) if need[0] else None
        gW = [None, None]
        if need[1] or need[2]:
            Ws = [_alias(W, True) if n else W.detach() for W, n in zip((W1, W2), need[1:])]
            Gs = two_electron_fock(layout, pack_one_center(Ws[0]), pack_pairs(layout, Ws[1]), P, uhf)
            wrt = [W for W, n in zip(Ws, need[1:]) if n]
            out = iter(torch.autograd.grad((Gs * z).sum(), wrt, create_graph=True, allow_unused=True))
            gW = [next(out) if n else None for n in need[1:]]
        g = _bond_order_grads(ctx.bond_order, values, ctx.needs_input_grad[10:13], P, z, True)
        return gH, gW[0], gW[1], None, None, None, None, None, None, None, g[0], g[1], g[2]
