"""Cormorant (Anderson, Hy and Kondor, NeurIPS 2019): covariant molecular neural networks.

The rotationally covariant network of

* B. Anderson, T.-S. Hy, R. Kondor, "Cormorant: Covariant Molecular Neural Networks", Advances in Neural
  Information Processing Systems 32 (2019), arXiv:1906.04015,

written from the paper's equations on the xnn abstractions. Every activation is an SO(3)-vector: a list of
complex parts ``F_l`` of shape ``(channels, 2l + 1)`` that rotate as ``F_l -> D^l(R) F_l``. The only
nonlinearity is the channel-wise Clebsch-Gordan product ``[F (x)cg G]_L``, the concatenation over
``(l1, l2)`` (``l1`` outer) of ``sum_{m1 m2} <l1 m1 l2 m2 | L M> F_{l1, m1} G_{l2, m2}``.

Each of the ``S`` CG layers updates the edge scalars ``g_ij`` and the atom vectors ``F_i`` (eq 8, 9 and
S2 to S5), with ``r_ij = r_i - r_j``::

    g_ij,l  = mu(r_ij) [ g_ij,l (+) d_ij (+) eta(r_ij) ] W^edge_l
    G_ij,l  = g_ij,l Y_l(r_ij)
    F_i,L  <- [ sum_j G_ij (x)cg F_j  (+)  F_i,L  (+)  F_i (x)cg F_i ]_L W^vertex_L

``d_ij`` concatenates the products ``sum_m (-1)^m F_i,l,m F_j,l,-m`` of every part of ``F``, ``eta`` are the
radial functions ``r^-p sin(2 pi kappa r + phi)`` with learnable frequencies and phases, ``mu`` the soft
cutoff ``sigmoid(-(r - r_c) / w)`` with a learnable radius and width per channel, and ``Y_l`` the
conjugated regular solid harmonics ``r^l C_lm(r)``. The sum over ``j`` includes ``j = i``: the self pair
carries the scalar edge state ``g_ii,0`` (no radial term, ``Y_0 = 1``).

The input ``F_i^0`` mixes the one-hot species times powers of the scaled atomic number into ``C`` complex
scalars (linearly, or through one message passing step, ``input_featurization="mpnn"``). The output reads
the invariants of every CG layer: the ``l = 0`` parts, ``Re sum_m (-1)^m F_l,m F_l,-m`` and
``sum_m |F_l,m|^2``, and maps them to the energy linearly (``E = A sum_i x_i + b``) or through two
networks around the sum over atoms (``readout="pmlp"``).

Works for molecules and periodic systems through ``data.edge_vectors()`` (energy, forces, stress).
"""
# NOTE: no `from __future__ import annotations` here: TorchScript needs the annotations of the
# scriptable cores (`node_energy` is what LAMMPS deployment uses).
import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.models.base import InteratomicPotential
from xnn.common.models.constants import ExactFloat64Constants, register_constant
from xnn.common.models.fast import FastPathModule
from xnn.common.models.ops import add_energies, make_activation, scatter_sum
from xnn.common.models.registry import register_model

#: Rows of the per-element reference energies (atomic numbers 0 to 118).
N_ELEMENTS = 119
CUTOFF_TYPES = ("learn", "learn_rad", "learn_width", "soft", "hard")


def clebsch_gordan(l1: int, m1: int, l2: int, m2: int, L: int, M: int) -> float:
    """The Clebsch-Gordan coefficient ``<l1 m1 l2 m2 | L M>`` (Condon-Shortley phase).

    Evaluated exactly in rational arithmetic from the Racah formula; only the final square root is rounded.

    Parameters
    ----------
    l1, m1, l2, m2, L, M : int
        Degrees and orders of the two coupled states and of the result.

    Returns
    -------
    float
        The coefficient (zero outside the selection rules).
    """
    if m1 + m2 != M or not abs(l1 - l2) <= L <= l1 + l2 or abs(m1) > l1 or abs(m2) > l2 or abs(M) > L:
        return 0.0
    f = math.factorial
    pre = Fraction((2 * L + 1) * f(L + l1 - l2) * f(L - l1 + l2) * f(l1 + l2 - L), f(l1 + l2 + L + 1))
    pre *= f(L + M) * f(L - M) * f(l1 - m1) * f(l1 + m1) * f(l2 - m2) * f(l2 + m2)
    total = Fraction(0)
    for k in range(l1 + l2 - L + 1):
        d = (k, l1 + l2 - L - k, l1 - m1 - k, l2 + m2 - k, L - l2 + m1 + k, L - l1 - m2 + k)
        if min(d) < 0:
            continue
        den = 1
        for x in d:
            den *= f(x)
        total += Fraction((-1) ** k, den)
    sign = -1.0 if total < 0 else 1.0
    return sign * math.sqrt(float(total * total * pre))


def clebsch_gordan_matrix(l1: int, l2: int) -> Tensor:
    """The unitary matrix that reduces ``D^l1 (x) D^l2`` to ``(+)_L D^L``.

    Parameters
    ----------
    l1, l2 : int
        Degrees of the two factors.

    Returns
    -------
    Tensor
        Float64 matrix of shape ``((2 l1 + 1)(2 l2 + 1),) * 2``: rows ``(L, M)`` for
        ``L = |l1 - l2| .. l1 + l2``, columns ``(m1, m2)`` with ``m1`` outer.
    """
    rows = []
    for L in range(abs(l1 - l2), l1 + l2 + 1):
        for M in range(-L, L + 1):
            rows.append([clebsch_gordan(l1, m1, l2, m2, L, M)
                         for m1 in range(-l1, l1 + 1) for m2 in range(-l2, l2 + 1)])
    return torch.tensor(rows, dtype=torch.float64)


def _parts(x: Tensor) -> Tuple[Tensor, Tensor]:
    """The real and imaginary parts of a real or complex tensor."""
    if torch.is_complex(x):
        return x.real, x.imag
    return x, torch.zeros_like(x)


def _times(a: Tensor, b: Tensor) -> Tensor:
    """``a * b`` for complex ``a`` and real or complex ``b``.

    TorchScript differentiates products by rules for real numbers, so an exported model multiplies the
    real and imaginary parts.
    """
    if not torch.jit.is_scripting():
        return a * b
    ar, ai = _parts(a)
    br, bi = _parts(b)
    return torch.complex(ar * br - ai * bi, ar * bi + ai * br)


def _matmul(a: Tensor, b: Tensor) -> Tensor:
    """``a @ b`` of complex tensors, by parts in an exported model (see :func:`_times`)."""
    if not torch.jit.is_scripting():
        return a @ b
    ar, ai = _parts(a)
    br, bi = _parts(b)
    return torch.complex(ar @ br - ai @ bi, ar @ bi + ai @ br)


def _complex_mix(weight: Tensor, x: Tensor) -> Tensor:
    """``sum_c W[o, c] x[n, c, m]`` with the complex weight stored as ``(out, in, 2)``."""
    return torch.einsum("oc,ncm->nom", torch.view_as_complex(weight), x)


def _block_sum(x: Tensor, blocks: Tensor) -> Tensor:
    """Sum the packed orders of a complex ``(..., C, n)`` over each degree: ``(..., C, n_degrees)``."""
    summed = torch.stack([x.real, x.imag], -2) @ blocks
    return torch.complex(summed[..., 0, :], summed[..., 1, :])


class PackedDegrees(nn.Module):
    """Index tables of SO(3)-vectors packed along the last axis, degree-major: ``(l, m)`` at ``l^2 + l + m``.

    A vector with parts of degrees ``0 .. p - 1`` occupies the first ``p^2`` positions, so the tables of the
    largest degree serve every smaller vector.

    Parameters
    ----------
    l_max : int
        Largest degree.
    """

    def __init__(self, l_max: int):
        super().__init__()
        n = (l_max + 1) ** 2
        flip, signs, degree = [], [], []
        blocks = torch.zeros(n, l_max + 1)
        for l in range(l_max + 1):
            for m in range(-l, l + 1):
                flip.append(l * l + l - m)
                signs.append(-1.0 if m % 2 else 1.0)
                degree.append(l)
                blocks[l * l + l + m, l] = 1.0
        self.register_buffer("flip", torch.tensor(flip), persistent=False)
        self.register_buffer("degree", torch.tensor(degree), persistent=False)
        self.register_buffer("signs", torch.tensor(signs), persistent=False)
        self.register_buffer("blocks", blocks, persistent=False)

    def pairing(self, a: Tensor, b: Tensor, n_degrees: int) -> Tensor:
        """``sum_m (-1)^m a_l,m b_l,-m`` of every degree of two vectors with ``n_degrees`` parts,
        ``(..., C, n_degrees)`` complex.

        The product is invariant: it is the ``L = 0`` coupling of two degree-``l`` parts up to a factor.
        """
        k = n_degrees * n_degrees
        flipped = _times(b.index_select(-1, self.flip[:k]), self.signs[:k])
        return _block_sum(_times(a, flipped), self.blocks[:k, :n_degrees])

    def norms(self, a: Tensor, n_degrees: int) -> Tensor:
        """``sum_m |a_l,m|^2`` of every degree of a vector with ``n_degrees`` parts, ``(..., C, n_degrees)`` real."""
        k = n_degrees * n_degrees
        return (a.real ** 2 + a.imag ** 2) @ self.blocks[:k, :n_degrees]


def _outer(a: Tensor, b: Tensor) -> Tensor:
    """Channel-wise outer product of the orders: ``(..., C, d1)``, ``(..., C, d2)`` -> ``(..., C, d1, d2)``."""
    return _times(a.unsqueeze(-1), b.unsqueeze(-2))


def neighbor_slots(src: Tensor, dst: Tensor, edge_vec: Tensor, n_atoms: int,
                   n_slots: int = 0) -> Tuple[Tensor, Tensor, Tensor]:
    """The neighbors of every atom as a padded table whose slot 0 is the atom itself.

    Parameters
    ----------
    src, dst : Tensor
        Neighbor ``j`` and center ``i`` of every edge.
    edge_vec : Tensor
        Edge vectors ``pos[i] - pos[j]`` ``(E, 3)``.
    n_atoms : int
        Number of atoms ``N``.
    n_slots : int, optional
        The width of the table; ``0`` (default) is one more than the largest number of neighbors. A
        captured evaluation fixes it from its plan (:class:`SlotPlanner`), so the table is built without
        reading a value back from the device; neighbors beyond it (only those of its padding atoms) are left
        out.

    Returns
    -------
    tuple of Tensor
        The atom in every slot ``(N, S)`` (empty slots hold the atom itself), the vectors ``r_i - r_j``
        ``(N, S, 3)`` (zero in slot 0 and in empty slots) and whether a slot holds an edge ``(N, S)``.
    """
    n_edges = src.shape[0]
    counts = torch.zeros(n_atoms, dtype=torch.long, device=dst.device).index_add(0, dst, torch.ones_like(dst))
    if n_slots <= 0:
        n_slots = int(counts.max().item()) + 1 if n_edges > 0 else 1
    order = torch.argsort(dst, stable=True)
    rows = dst.index_select(0, order)
    slot = torch.arange(n_edges, device=dst.device) - (torch.cumsum(counts, 0) - counts).index_select(0, rows) + 1
    # one extra column takes the neighbors beyond the width and is dropped
    slot = torch.clamp(slot, max=n_slots)
    edge_of = torch.full((n_atoms, n_slots + 1), -1, dtype=torch.long, device=dst.device)
    edge_of[rows, slot] = order
    atoms = torch.arange(n_atoms, device=dst.device).unsqueeze(1).expand(n_atoms, n_slots + 1).clone()
    atoms[rows, slot] = src.index_select(0, order)
    edge_of, atoms = edge_of[:, :n_slots], atoms[:, :n_slots].contiguous()
    vec = torch.cat([edge_vec.new_zeros(1, 3), edge_vec]).index_select(0, (edge_of + 1).flatten())
    return atoms, vec.view(n_atoms, n_slots, 3), edge_of >= 0


def check_species(z_to_index: Tensor, species: List[int], z: Tensor) -> None:
    """Raise a ``ValueError`` for atomic numbers ``z`` outside ``species`` (``z_to_index`` maps an atomic number
    to its species index, -1 outside)."""
    index = z_to_index.to(z.device)[z]
    if bool((index < 0).any()):
        missing = sorted(set(z[index < 0].tolist()))
        raise ValueError(f"elements {missing} are not in the species list {list(species)} of this Cormorant model")


class SlotPlanner:
    """The planner of a captured Cormorant evaluation or training step (:mod:`xnn.common.deploy.graphed_eval`,
    :mod:`xnn.common.train.graphed`).

    A captured step needs fixed shapes and no reads from the device. The width of the neighbor table
    (:func:`neighbor_slots`) is the only size Cormorant derives from the input: the planner finds it on the
    host, as a maximum over the structures, and checks the elements. The plan carries no index tensors.

    Parameters
    ----------
    check : callable or None
        Validates the atomic numbers of each structure, raising on invalid input.
    """

    #: The plan entry ``"slots"`` indexes no count.
    offsets = {"slots": None}
    #: ``"slots"`` is a maximum, not a count.
    maxima = ("slots",)
    #: A batch is padded by an inert structure to fixed counts.
    pads = True

    def __init__(self, check=None):
        self.check = check

    def __call__(self, data: AtomicGraph) -> Dict[str, Tensor]:
        if self.check is not None:
            self.check(data.atomic_numbers)
        dst = data.edge_index[1]
        counts = torch.zeros(data.num_nodes, dtype=torch.long).index_add(0, dst.cpu(), torch.ones_like(dst.cpu()))
        return {"slots": counts.max().reshape(1) + 1 if counts.numel() > 0 else torch.ones(1, dtype=torch.long)}

    @staticmethod
    def sizes(plan: Dict[str, Tensor]) -> Dict[str, int]:
        """The width of the neighbor table: the largest of the structures'."""
        return {"slots": int(plan["slots"].max())}

    @staticmethod
    def pad(plan: Dict[str, Tensor], sizes: Dict[str, int], dummy_edge: int) -> Dict[str, Tensor]:
        """No index tensors: the model reads the width from the batch's ``index_sizes``."""
        return {}


class ClebschGordanProducts(nn.Module):
    """The coupling matrices of every pair of degrees up to ``l_max``, kept exact in float64.

    Parameters
    ----------
    l_max : int
        Largest degree of either factor.
    """

    offsets: List[int]

    def __init__(self, l_max: int):
        super().__init__()
        self.l_max = int(l_max)
        mats, offsets, pos = [], [], 0
        for l1 in range(self.l_max + 1):
            for l2 in range(self.l_max + 1):
                m = clebsch_gordan_matrix(l1, l2)
                mats.append(m.flatten())
                offsets.append(pos)
                pos += m.numel()
        self.offsets = offsets
        register_constant(self, "coefficients", torch.cat(mats), persistent=False)

    def matrix(self, l1: int, l2: int) -> Tensor:
        """The matrix of :func:`clebsch_gordan_matrix` ``(l1, l2)``."""
        d = (2 * l1 + 1) * (2 * l2 + 1)
        start = self.offsets[l1 * (self.l_max + 1) + l2]
        return self.coefficients[start:start + d * d].view(d, d)

    def reduce(self, outer: Tensor, l1: int, l2: int, l_max: int) -> List[Tensor]:
        """Couple an outer product of a degree-``l1`` and a degree-``l2`` part.

        Parameters
        ----------
        outer : Tensor
            Complex ``(..., C, 2 l1 + 1, 2 l2 + 1)``, as from :func:`_outer`.
        l1, l2 : int
            The degrees of the two factors.
        l_max : int
            Largest output degree kept.

        Returns
        -------
        list of Tensor
            The parts ``(..., C, 2L + 1)`` for ``L = |l1 - l2| .. min(l1 + l2, l_max)``.
        """
        both = torch.stack([outer.real, outer.imag], -3)                      # (..., C, 2, d1, d2)
        coupled = both.flatten(-2) @ self.matrix(l1, l2).transpose(0, 1)
        coupled = torch.complex(coupled[..., 0, :], coupled[..., 1, :])
        sizes = [2 * L + 1 for L in range(abs(l1 - l2), l1 + l2 + 1)]
        parts = coupled.split(sizes, -1)
        return [parts[k] for k in range(min(l1 + l2, l_max) - abs(l1 - l2) + 1)]

    def channelwise(self, a: List[Tensor], b: List[Tensor], l_max: int) -> List[Tensor]:
        """The channel-wise CG product of two SO(3)-vectors with equal channels.

        Parameters
        ----------
        a, b : list of Tensor
            Parts ``(..., C, 2l + 1)`` of degrees ``0, 1, ...``.
        l_max : int
            Largest output degree.

        Returns
        -------
        list of Tensor
            For each ``L = 0 .. min(l_max, l_a + l_b)`` the concatenation over ``(l1, l2)`` (``l1`` outer) along the
            channel axis, ``(..., C n_L, 2L + 1)``.
        """
        l_out = min(l_max, len(a) + len(b) - 2)
        blocks: List[List[Tensor]] = [[] for _ in range(l_out + 1)]
        for l1 in range(len(a)):
            for l2 in range(len(b)):
                if abs(l1 - l2) > l_out:
                    continue
                for k, part in enumerate(self.reduce(_outer(a[l1], b[l2]), l1, l2, l_out)):
                    blocks[abs(l1 - l2) + k].append(part)
        return [torch.cat(bl, -2) for bl in blocks]


class SolidHarmonics(nn.Module):
    """Conjugated regular solid harmonics ``conj(r^l C_lm(r))`` up to degree ``l_max``.

    ``C_lm = sqrt(4 pi / (2l + 1)) Y_lm`` (Condon-Shortley phase), so ``sum_m |C_lm(u)|^2 = 1`` on unit
    vectors. Each harmonic is the polynomial ``sqrt((l+m)!(l-m)!) sum_k a^(m+k) b^k z^(l-m-2k) /
    ((m+k)! k! (l-m-2k)!)`` with ``a = -(x - iy) / 2`` and ``b = (x + iy) / 2`` (the conjugate of the
    usual ``a = -(x + iy) / 2``, ``b = (x - iy) / 2``).

    Parameters
    ----------
    l_max : int
        Largest degree.
    """

    def __init__(self, l_max: int):
        super().__init__()
        self.l_max = int(l_max)
        f = math.factorial
        pa, pb, pz, target, coef = [], [], [], [], []
        row = 0
        for l in range(self.l_max + 1):
            for m in range(-l, l + 1):
                for k in range(l + 1):
                    p, q, s = m + k, k, l - m - 2 * k
                    if p < 0 or s < 0:
                        continue
                    pa.append(p)
                    pb.append(q)
                    pz.append(s)
                    target.append(row)
                    coef.append(math.sqrt(f(l + m) * f(l - m)) / (f(p) * f(q) * f(s)))
                row += 1
        self.n_rows = row
        self.register_buffer("power_a", torch.tensor(pa), persistent=False)
        self.register_buffer("power_b", torch.tensor(pb), persistent=False)
        self.register_buffer("power_z", torch.tensor(pz), persistent=False)
        self.register_buffer("target", torch.tensor(target), persistent=False)
        register_constant(self, "coefficient", coef, persistent=False)

    def forward(self, vec: Tensor) -> List[Tensor]:
        """Evaluate the harmonics of ``vec`` ``(E, 3)``.

        Returns
        -------
        list of Tensor
            Complex parts ``(E, 2l + 1)``, ``m = -l .. l``.
        """
        x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
        a = torch.complex(-x / 2, y / 2)
        b = torch.complex(x / 2, y / 2)
        powers_a = [torch.ones_like(a)]
        powers_b = [torch.ones_like(b)]
        powers_z = [torch.ones_like(z)]
        for _ in range(self.l_max):
            powers_a.append(_times(powers_a[-1], a))
            powers_b.append(_times(powers_b[-1], b))
            powers_z.append(powers_z[-1] * z)
        terms = _times(_times(torch.stack(powers_a, -1)[:, self.power_a], torch.stack(powers_b, -1)[:, self.power_b]),
                       torch.stack(powers_z, -1)[:, self.power_z] * self.coefficient)
        zero = torch.zeros(vec.shape[0], self.n_rows, dtype=vec.dtype, device=vec.device)
        out = torch.complex(zero.index_add(1, self.target, terms.real), zero.index_add(1, self.target, terms.imag))
        parts: List[Tensor] = []
        for l in range(self.l_max + 1):
            parts.append(out[:, l * l:(l + 1) * (l + 1)])
        return parts


class RadialTrig(nn.Module):
    """Learnable radial functions ``sin(2 pi kappa_t r + phi_t) r^-p`` (Supplement eq S2).

    Two sets of ``n + 1`` frequencies (``kappa = 0 .. n`` each) start as sines (the zero frequency as the
    constant one) and cosines. Every function is multiplied by the powers ``r^0 .. r^-max_power``.

    Parameters
    ----------
    max_frequency : int
        Largest initial frequency ``n`` of each set.
    max_power : int
        Largest inverse power of the distance.
    pairing : str, optional
        How the ``2 (n + 1)(max_power + 1)`` real functions form complex ones. ``"powers"`` (default):
        consecutive powers of each function are the real and imaginary part. ``"frequencies"``: the
        first set is the real, the second the imaginary part at the same power (the paper's eq S2).
    """

    def __init__(self, max_frequency: int = 3, max_power: int = 3, pairing: str = "powers"):
        super().__init__()
        if pairing not in ("powers", "frequencies"):
            raise ValueError(f"pairing must be 'powers' or 'frequencies', got {pairing!r}")
        n = int(max_frequency) + 1
        self.max_power = int(max_power)
        self.pairing = pairing
        self.n_real = 2 * n * (self.max_power + 1)
        self.n_complex = self.n_real // 2
        freqs = torch.cat([torch.arange(n, dtype=torch.float64)] * 2)
        phases = torch.zeros(2 * n, dtype=torch.float64)
        phases[0] = math.pi / 2
        phases[n:] = math.pi / 2
        self.frequencies = nn.Parameter(freqs.to(torch.get_default_dtype()))
        self.phases = nn.Parameter(phases.to(torch.get_default_dtype()))

    def real_features(self, r: Tensor) -> Tensor:
        """The real functions ``(E, 2 (n + 1)(max_power + 1))``, frequency-major."""
        trig = torch.sin(2 * math.pi * self.frequencies * r.unsqueeze(-1) + self.phases)
        powers = [torch.ones_like(r)]
        inv = 1.0 / r
        for _ in range(self.max_power):
            powers.append(powers[-1] * inv)
        return (trig.unsqueeze(-1) * torch.stack(powers, -1).unsqueeze(-2)).flatten(-2)

    def forward(self, r: Tensor) -> Tensor:
        """The complex radial functions ``(E, n_complex)``."""
        flat = self.real_features(r)
        if self.pairing == "powers":
            return torch.view_as_complex(flat.reshape(flat.shape[0], self.n_complex, 2))
        halves = flat.split([self.n_complex, self.n_complex], 1)
        return torch.complex(halves[0], halves[1])


class SoftCutoff(nn.Module):
    """The edge mask ``mu(r)`` of every channel: a soft sigmoid and an optional hard cutoff.

    Parameters
    ----------
    n_channels : int
        Number of edge channels.
    radius, width : float
        Initial soft cutoff radius and width.
    learn_radius, learn_width : bool
        Make the radius or width of every channel a parameter.
    soft : bool
        Apply the soft cutoff ``sigmoid(-(r - radius) / width)``.
    hard : float
        Zero beyond this distance; ``0`` for none.
    """

    def __init__(self, n_channels: int, radius: float, width: float, learn_radius: bool, learn_width: bool,
                 soft: bool, hard: float):
        super().__init__()
        r0 = torch.full((n_channels,), float(radius))
        w0 = torch.full((n_channels,), float(width))
        if learn_radius:
            self.radius = nn.Parameter(r0)
        else:
            self.register_buffer("radius", r0)
        if learn_width:
            self.width = nn.Parameter(w0)
        else:
            self.register_buffer("width", w0)
        self.soft = bool(soft)
        self.hard = float(hard)

    def forward(self, r: Tensor) -> Tensor:
        """The mask ``(E, C)`` of the distances ``r`` ``(E,)``."""
        r = r.unsqueeze(-1)
        if self.soft:
            mask = torch.sigmoid(-(r - self.radius) / self.width)
        else:
            mask = torch.ones_like(r).expand(-1, self.radius.shape[0])
        if self.hard > 0:
            mask = mask * (r < self.hard).to(mask.dtype)
        return mask


class ComplexMix(nn.Module):
    """A complex linear map of the channels, ``W`` stored as ``(out, in, 2)`` (real, imaginary).

    Parameters
    ----------
    n_in, n_out : int
        Input and output channels.
    init : str
        ``"uniform"`` (``U(-scale, scale)``) or ``"normal"`` (``N(0, scale^2)``), both parts alike.
    scale : float
        Scale of the initial weights.
    """

    def __init__(self, n_in: int, n_out: int, init: str, scale: float):
        super().__init__()
        self.n_in = int(n_in)
        w = torch.empty(n_out, n_in, 2)
        if init == "uniform":
            nn.init.uniform_(w, -scale, scale)
        else:
            nn.init.normal_(w, 0.0, scale)
        self.weight = nn.Parameter(w)

    def forward(self, x: Tensor) -> Tensor:
        """Mix ``(N, in, 2l + 1)`` complex inputs."""
        return _complex_mix(self.weight, x)


class CGLayer(nn.Module, FastPathModule):
    """One Cormorant CG layer: the edge network, the edge-to-vertex step and the vertex network.

    Parameters
    ----------
    n_channels : int
        Channels ``C`` of every part.
    n_parts_in : int
        Number of parts of the input atom vectors (one at the first layer).
    l_max : int
        Largest degree of the atom vectors.
    sh_l_max : int
        Largest degree of the edge vectors (spherical harmonics).
    first : bool
        No edge state from a previous layer.
    radial : RadialTrig
        The radial functions of this layer.
    cutoff : SoftCutoff
        The edge mask of this layer.
    gain : float
        Initial scale of the vertex weights (times ``1 / tau_in`` or ``1 / (tau_in + tau_out)``).
    fan : str
        ``"in"`` or ``"in_out"``: the denominator of the vertex weight scale.

    Notes
    -----
    The pairs of every atom are the slots of :func:`neighbor_slots`, slot 0 the atom itself (the paper's sum
    over ``j`` includes ``j = i``). The atom vectors are packed (:class:`PackedDegrees`), so the dot products
    of the edge network and the sum over the slots of the CG aggregation each run on every degree at once.
    With :attr:`fast_active` (see :meth:`Cormorant.set_use_fast`) one GPU kernel couples every block of the
    vertex network (:mod:`xnn.gnn.fast.cormorant`).
    """

    def __init__(self, n_channels: int, n_parts_in: int, l_max: int, sh_l_max: int, first: bool,
                 radial: RadialTrig, cutoff: SoftCutoff, gain: float, fan: str):
        super().__init__()
        C = int(n_channels)
        self.n_channels = C
        self.n_parts_in = int(n_parts_in)
        self.l_max = int(l_max)
        self.sh_l_max = int(sh_l_max)
        self.first = bool(first)
        self.radial = radial
        self.cutoff = cutoff
        self.cg = ClebschGordanProducts(max(self.l_max, self.sh_l_max))
        self.degrees = PackedDegrees(max(self.l_max, self.sh_l_max))
        self.n_dot = C * self.n_parts_in
        edge_in = [(0 if first else C) + (self.n_dot if l < self.n_parts_in else 0) + radial.n_complex
                   for l in range(self.sh_l_max + 1)]
        self.edge_mix = nn.ModuleList([ComplexMix(n, C, "normal", 1.0 / n) for n in edge_in])
        vertex_in = []
        for L in range(self.l_max + 1):
            agg = sum(1 for l1 in range(self.sh_l_max + 1) for l2 in range(self.n_parts_in)
                      if abs(l1 - l2) <= L <= l1 + l2)
            power = sum(1 for l1 in range(self.n_parts_in) for l2 in range(self.n_parts_in)
                        if abs(l1 - l2) <= L <= l1 + l2)
            vertex_in.append(C * (agg + power) + (C if L < self.n_parts_in else 0))
        self.vertex_mix = nn.ModuleList([
            ComplexMix(n, C, "uniform", gain / (n if fan == "in" else n + C)) for n in vertex_in])
        self.fast_active = False

    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Triton on ``device`` in float32 or float64."""
        from xnn.gnn.fast.cormorant import supported
        return supported(device, dtype)

    @torch.jit.unused
    def _vertex_fast(self, summed: Tensor, packed: Tensor) -> List[Tensor]:
        """The vertex network with every block coupled by one kernel (the same numbers as the reference), from
        the aggregated products as the slot product writes them, ``(C, N, L_e^2, p^2)``."""
        from xnn.gnn.fast.cormorant import CouplingMap
        from xnn.gnn.fast.cormorant_kernels import couple
        coupling = self.__dict__.get("_coupling")
        if coupling is None:
            coupling = CouplingMap(self.n_channels, self.n_parts_in, self.l_max, self.sh_l_max)
            self.__dict__["_coupling"] = coupling
        n, C = packed.shape[0], self.n_channels
        power = (packed.unsqueeze(-1) * packed.unsqueeze(-2)).reshape(n, C, -1)
        y = couple(summed.reshape(C, n, -1), power, packed, coupling)
        parts = y.split([size * d for size, d in coupling.sizes], 1)
        return [mix(part.view(n, size, d)) for (size, d), part, mix in zip(coupling.sizes, parts, self.vertex_mix)]

    def _edge_weights(self) -> Tuple[Tensor, Tensor, Tensor]:
        """The blocks of the edge weights acting on the previous state, the dot products and the radial
        functions, stacked over the degrees: ``(L_e, C, C)``, ``(L_d C, n_dot)`` and ``(L_e C, R)``."""
        C = self.n_channels
        prev: List[Tensor] = []
        dot: List[Tensor] = []
        rad: List[Tensor] = []
        for l, mix in enumerate(self.edge_mix):
            w = torch.view_as_complex(mix.weight)
            sizes: List[int] = []
            if not self.first:
                sizes.append(C)
            if l < self.n_parts_in:
                sizes.append(self.n_dot)
            sizes.append(w.shape[1] - sum(sizes))
            blocks = w.split(sizes, 1)
            if not self.first:
                prev.append(blocks[0])
            if l < self.n_parts_in:
                dot.append(blocks[len(sizes) - 2])
            rad.append(blocks[len(sizes) - 1])
        w_prev = torch.stack(prev) if len(prev) > 0 else rad[0].new_zeros(0)
        return w_prev, torch.cat(dot, 0), torch.cat(rad, 0)

    def forward(self, F: List[Tensor], g: Tensor, Y: Tensor, r: Tensor, r_safe: Tensor, is_edge: Tensor,
                present: Tensor, atoms: Tensor) -> Tuple[List[Tensor], Tensor]:
        """Update the atom vectors and the pair scalars.

        Parameters
        ----------
        F : list of Tensor
            Atom parts ``(N, C, 2l + 1)``.
        g : Tensor
            Pair scalars ``(N, S, L_e, C)`` of the previous layer, one row per degree (ignored at the first
            layer); ``S`` slots per atom, slot 0 the atom itself (see :func:`neighbor_slots`).
        Y : Tensor
            Conjugated solid harmonics of the pairs, packed, ``(N, L_e^2, S)``.
        r : Tensor
            Pair distances ``(N, S)``, zero in slot 0 and in empty slots.
        r_safe : Tensor
            The same with one in place of zero (for the radial functions).
        is_edge : Tensor
            One for a slot that holds an edge, else zero ``(N, S)``.
        present : Tensor
            One for a slot that holds an edge or the atom itself ``(N, S)``.
        atoms : Tensor
            The atom in every slot ``(N, S)``.

        Returns
        -------
        tuple
            The new atom parts and pair scalars.
        """
        n, n_slots = atoms.shape[0], atoms.shape[1]
        C, p = self.n_channels, len(F)
        k = p * p
        n_e = self.sh_l_max + 1
        packed = torch.cat(F, -1)                                                   # (N, C, p^2)
        # the parts of the atom in every slot, channel-major for the sums over the slots
        f_slot = packed.permute(1, 0, 2).index_select(1, atoms.flatten()).view(C, n, n_slots, k)
        # edge network (eq 9, S2): dot products sum_m (-1)^m F_i,m F_j,-m of every part, radial
        # functions (zero for the atom itself) and the previous state
        center = _times(packed.index_select(-1, self.degrees.flip[:k]), self.degrees.signs[:k]).permute(1, 0, 2)
        dot = _block_sum(_times(center.unsqueeze(2), f_slot), self.degrees.blocks[:k, :p])  # (C, N, S, p)
        dot = dot.permute(1, 2, 3, 0).reshape(n, n_slots, p * C)
        rad = _times(self.radial(r_safe.flatten()).view(n, n_slots, -1), is_edge.unsqueeze(-1))
        w_prev, w_dot, w_rad = self._edge_weights()
        y = _matmul(rad, w_rad.transpose(0, 1)).view(n, n_slots, n_e, C)
        y_dot = _matmul(dot, w_dot.transpose(0, 1)).view(n, n_slots, w_dot.shape[0] // C, C)
        if y_dot.shape[2] < n_e:
            y_dot = torch.cat([y_dot, y_dot.new_zeros(n, n_slots, n_e - y_dot.shape[2], C)], 2)
        y = y + y_dot
        if not self.first:
            y = y + torch.einsum("nslc,loc->nslo", g, w_prev)
        mask = self.cutoff(r.flatten()).view(n, n_slots, C) * present.unsqueeze(-1)
        g = _times(y, mask.unsqueeze(2))
        # edge to vertex (eq S3) and the CG aggregation sum_j G_ij (x) F_j: a product over the slots
        G = _times(g.permute(3, 0, 2, 1).index_select(2, self.degrees.degree[:n_e * n_e]), Y)   # (C, N, L_e^2, S)
        summed = _matmul(G, f_slot)                                                     # (C, N, L_e^2, p^2)
        if self.fast_active and not torch.jit.is_scripting():
            return self._vertex_fast(summed, packed), g
        summed = summed.permute(1, 0, 2, 3)
        # coupling of the aggregated products and of the CG square F (x) F, which share their pairs; the
        # blocks are taken with split, whose backward is one concatenation
        aggregate: List[List[Tensor]] = [[] for _ in range(self.l_max + 1)]
        power: List[List[Tensor]] = [[] for _ in range(self.l_max + 1)]
        rows = summed.split([2 * l + 1 for l in range(n_e)], 2)
        for l1 in range(n_e):
            blocks = rows[l1].split([2 * l + 1 for l in range(p)], 3)
            for l2 in range(p):
                if abs(l1 - l2) > self.l_max:
                    continue
                pair = blocks[l2]
                if l1 < p:
                    pair = torch.cat([pair, _outer(F[l1], F[l2])], 1)
                for j, part in enumerate(self.cg.reduce(pair, l1, l2, self.l_max)):
                    if l1 < p:
                        halves = part.split([C, C], 1)
                        aggregate[abs(l1 - l2) + j].append(halves[0])
                        power[abs(l1 - l2) + j].append(halves[1])
                    else:
                        aggregate[abs(l1 - l2) + j].append(part)
        # vertex network (eq S4, S5): [aggregate, identity, CG square] mixed per degree
        out: List[Tensor] = []
        for L, mix in enumerate(self.vertex_mix):
            x = aggregate[L]
            if L < p:
                x = x + [F[L]]
            out.append(mix(torch.cat(x + power[L], -2)))
        return out, g


class _InputLinear(nn.Module):
    """The linear input map (the MD17 input of the Supplement, 7.3.1)."""

    def __init__(self, n_in: int, n_channels: int):
        super().__init__()
        self.linear = nn.Linear(n_in, 2 * n_channels)

    def forward(self, feat: Tensor, r: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        """``W feat + b``, read as ``C`` complex channels."""
        return self.linear(feat)


class _LinearReadout(nn.Module):
    """``E = A sum_i x_i + b``, the bias shared out over the atoms of each structure."""

    def __init__(self, n_in: int):
        super().__init__()
        self.linear = nn.Linear(n_in, 1)

    def node_energy(self, x: Tensor, n_atoms: Tensor) -> Tensor:
        """Per-atom energies ``A x_i + b / N``."""
        return x @ self.linear.weight[0] + self.linear.bias[0] / n_atoms


class _PMLPReadout(nn.Module):
    """``E = MLP2(sum_i MLP1(x_i))`` (the QM9 output of the Supplement, 7.5.2)."""

    def __init__(self, n_in: int, hidden: int, n_mixed: int, activation: str):
        super().__init__()
        self.atom = nn.Sequential(nn.Linear(n_in, hidden), make_activation(activation), nn.Linear(hidden, n_mixed))
        self.structure = nn.Sequential(nn.Linear(n_mixed, hidden), make_activation(activation),
                                       nn.Linear(hidden, 1))

    def node_energy(self, x: Tensor, n_atoms: Tensor) -> Tensor:
        """Not defined: the energy is not a sum over atoms."""
        raise RuntimeError("a Cormorant with readout='pmlp' has no per-atom energies")


class _InputMPNN(nn.Module):
    """One message passing step on the scalar atom features (the QM9 input of the Supplement, 7.3.2)."""

    def __init__(self, n_in: int, n_channels: int, radial: RadialTrig, soft: float, width: float, hard: float,
                 hidden: int, activation: str):
        super().__init__()
        self.radial = radial
        self.filter = nn.Linear(radial.n_real, n_in)
        self.soft = float(soft)
        self.width = float(width)
        self.hard = float(hard)
        self.mlp = nn.Sequential(nn.Linear(2 * n_in, hidden), make_activation(activation),
                                 nn.Linear(hidden, 2 * n_channels))

    def forward(self, feat: Tensor, r: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        """``MLP([sum_j mu_ij R(r_ij) feat_j, feat_i])``, the self pair included (``R(0)`` is the bias).

        ``mu = sigmoid(-(r - soft) / width)`` up to the hard cutoff, fixed."""
        mask = torch.sigmoid(-(r - self.soft) / self.width) * (r < self.hard).to(r.dtype)
        msg = (mask.unsqueeze(-1) * self.filter(self.radial.real_features(r))) * feat.index_select(0, src)
        agg = scatter_sum(msg, dst, feat.shape[0])
        agg = agg + 1.0 / (1.0 + math.exp(-self.soft / self.width)) * self.filter.bias * feat
        return self.mlp(torch.cat([agg, feat], -1))


@register_model("cormorant")
class Cormorant(ExactFloat64Constants, InteratomicPotential):
    """Cormorant interatomic potential (see the module docstring for the equations).

    The defaults follow the authors' code as shipped for MD17: ``S = 4`` CG layers of ``C = 10`` channels,
    degrees up to ``L = 3``, radial functions of frequencies ``0 .. 3`` and powers ``r^0 .. r^-3``, a soft
    cutoff at 1.73 Angstrom of width 0.2 with learnable radius and width, the linear input and output and
    the vertex weights ``U(-1, 1) gain / tau_in`` with ``gain = 10``. The paper's choices are options:
    ``n_features=16``, ``gain=5``, ``fan="in_out"``, ``radial_pairing="frequencies"``; its QM9 model adds
    ``input_featurization="mpnn"`` and ``readout="pmlp"``.

    Parameters
    ----------
    n_features : int, optional
        Channels ``C`` of every part, by default 10.
    n_interactions : int, optional
        Number of CG layers ``S``, by default 4.
    cutoff : float, optional
        Neighbor-list radius (Angstrom), by default 10.0. The authors' code couples all pairs of a
        molecule; the radius only has to exceed the range of the soft cutoff.
    l_max : int, optional
        Largest degree of the atom vectors, by default 3.
    sh_l_max : int, optional
        Largest degree of the spherical harmonics and edge vectors, by default 3.
    max_frequency : int, optional
        Largest initial frequency of the radial functions, by default 3.
    max_power : int, optional
        Largest inverse power of the distance in the radial functions, by default 3.
    radial_pairing : str, optional
        ``"powers"`` (default) or ``"frequencies"`` (eq S2); see :class:`RadialTrig`.
    cutoff_types : list of str, optional
        Any of ``"learn"`` (soft cutoff, learnable radius and width), ``"learn_rad"``, ``"learn_width"``,
        ``"soft"`` (fixed) and ``"hard"``; by default ``["learn"]``.
    soft_cutoff : float, optional
        Initial soft cutoff radius, by default 1.73.
    soft_width : float, optional
        Initial soft cutoff width, by default 0.2.
    hard_cutoff : float, optional
        Hard cutoff radius, used with ``"hard"`` and always by the message passing input, by default 1.73.
    charge_power : int, optional
        Largest power of the scaled atomic number in the input features, by default 2.
    charge_scale : float or None, optional
        Scale of the atomic number in the input features; ``None`` (default) is the largest of ``species``.
    gain : float, optional
        Initial scale of the vertex weights, by default 10.0.
    fan : str, optional
        ``"in"`` (default, ``gain / tau_in``) or ``"in_out"`` (``gain / (tau_in + tau_out)``, the paper).
    input_featurization : str, optional
        ``"linear"`` (default) or ``"mpnn"`` (one message passing step with the fixed soft cutoff
        ``soft_cutoff``, ``soft_width`` up to ``hard_cutoff``).
    readout : str, optional
        ``"linear"`` (default, ``E = A sum_i x_i + b``) or ``"pmlp"`` (``E = MLP2(sum_i MLP1(x_i))``).
    hidden : int, optional
        Hidden width of the message passing and readout networks, by default 256.
    pmlp_features : int, optional
        Width of the summed features of the ``"pmlp"`` readout, by default 64.
    activation : str, optional
        Nonlinearity of those networks, by default ``"leaky_relu"``.
    energy_shift : float, optional
        Additive per-atom energy standardization, by default 0.0.
    energy_scale : float, optional
        Multiplicative energy standardization, by default 1.0.
    species : list of int, optional
        Atomic numbers of the one-hot input, by default ``[1, 6, 7, 8, 9]``.
    atomic_energies : array-like or None, optional
        Per-species reference energies loaded into ``atom_ref``.

    Attributes
    ----------
    embedding : torch.nn.Module
        The input map (a ``Linear`` or the message passing step).
    layers : torch.nn.ModuleList
        The ``S`` :class:`CGLayer` blocks.
    harmonics : SolidHarmonics
        The spherical harmonics of the edges.
    readout : torch.nn.Module
        The output map.
    """

    head_modules = ("readout", "energy_scale", "energy_shift", "atom_ref")

    def __init__(self, n_features: int = 10, n_interactions: int = 4, cutoff: float = 10.0, l_max: int = 3,
                 sh_l_max: int = 3, max_frequency: int = 3, max_power: int = 3, radial_pairing: str = "powers",
                 cutoff_types: Optional[List[str]] = None, soft_cutoff: float = 1.73, soft_width: float = 0.2,
                 hard_cutoff: float = 1.73, charge_power: int = 2, charge_scale: Optional[float] = None,
                 gain: float = 10.0, fan: str = "in", input_featurization: str = "linear", readout: str = "linear",
                 hidden: int = 256, pmlp_features: int = 64, activation: str = "leaky_relu",
                 energy_shift: float = 0.0, energy_scale: float = 1.0, species: Optional[List[int]] = None,
                 atomic_energies=None):
        super().__init__()
        types = list(cutoff_types) if cutoff_types is not None else ["learn"]
        unknown = [t for t in types if t not in CUTOFF_TYPES]
        if unknown:
            raise ValueError(f"unknown cutoff_types {unknown}; choose from {list(CUTOFF_TYPES)}")
        if fan not in ("in", "in_out"):
            raise ValueError(f"fan must be 'in' or 'in_out', got {fan!r}")
        if input_featurization not in ("linear", "mpnn"):
            raise ValueError(f"input_featurization must be 'linear' or 'mpnn', got {input_featurization!r}")
        if readout not in ("linear", "pmlp"):
            raise ValueError(f"readout must be 'linear' or 'pmlp', got {readout!r}")
        if l_max > sh_l_max:
            raise ValueError(f"l_max ({l_max}) must not exceed sh_l_max ({sh_l_max})")
        self.species = [int(z) for z in (species if species is not None else [1, 6, 7, 8, 9])]
        self.cutoff = float(cutoff)
        self.n_features = int(n_features)
        self.n_interactions = int(n_interactions)
        self.l_max = int(l_max)
        self.sh_l_max = int(sh_l_max)
        self.charge_power = int(charge_power)
        self.charge_scale = float(charge_scale) if charge_scale is not None else float(max(self.species))
        self.input_featurization = input_featurization
        self.readout_type = readout
        self.cutoff_types = types
        z_to_index = torch.full((N_ELEMENTS,), -1, dtype=torch.long)
        for i, z in enumerate(self.species):
            z_to_index[z] = i
        self.register_buffer("z_to_index", z_to_index, persistent=False)

        n_in = len(self.species) * (self.charge_power + 1)
        if input_featurization == "linear":
            self.embedding: nn.Module = _InputLinear(n_in, self.n_features)
        else:
            self.embedding = _InputMPNN(n_in, self.n_features, RadialTrig(max_frequency, max_power, radial_pairing),
                                        soft_cutoff, soft_width, hard_cutoff, hidden, activation)
        soft = any(t in ("learn", "learn_rad", "learn_width", "soft") for t in types)
        learn_radius = "learn" in types or "learn_rad" in types
        learn_width = "learn" in types or "learn_width" in types
        self.harmonics = SolidHarmonics(self.sh_l_max)
        self.degrees = PackedDegrees(self.l_max)
        self.layers = nn.ModuleList([
            CGLayer(self.n_features, 1 if s == 0 else self.l_max + 1, self.l_max, self.sh_l_max, s == 0,
                    RadialTrig(max_frequency, max_power, radial_pairing),
                    SoftCutoff(self.n_features, soft_cutoff, soft_width, learn_radius, learn_width, soft,
                               hard_cutoff if "hard" in types else 0.0),
                    gain, fan)
            for s in range(self.n_interactions)])
        self.num_scalars = self.n_features * self.n_interactions * (self.l_max + 2)
        self.node_feature_dim = 2 * self.num_scalars
        if readout == "linear":
            self.readout: nn.Module = _LinearReadout(self.node_feature_dim)
        else:
            self.readout = _PMLPReadout(self.node_feature_dim, hidden, pmlp_features, activation)
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))
        self._register_reference("energy_shift", float(energy_shift))
        self.atom_ref = self._reference_embedding(N_ELEMENTS)
        if atomic_energies is not None:
            self.set_atomic_energies(self.species, atomic_energies)
        # the fused coupling of the vertex networks (see set_use_fast); "auto" takes it where measured faster
        self.use_fast = "auto"

    @torch.jit.unused
    def set_use_fast(self, use_fast) -> "Cormorant":
        """Choose the implementation of the vertex networks.

        Parameters
        ----------
        use_fast : bool or str
            ``"auto"`` (the default): the coupling kernel of :mod:`xnn.gnn.fast.cormorant` where it is
            available and faster for the input (a CUDA device, Triton, a graph above the size crossover measured
            for evaluation, ``AUTO_POLICY``, or for training, ``AUTO_POLICY_TRAINING``); ``True``: wherever it is
            available; ``False``: always the reference implementation. The kernel gives the reference's numbers
            to round-off and is differentiable to any order, so force training takes it as well.

        Returns
        -------
        Cormorant
            ``self``.
        """
        from xnn.common.models.fast import resolve_use_fast
        self.use_fast = resolve_use_fast(use_fast)
        return self

    @torch.jit.unused
    def index_planner(self) -> SlotPlanner:
        """The planner of a captured evaluation (``XNNCalculator(..., cuda_graph=True)``) or training step:
        the width of the neighbor table and the element check (:class:`SlotPlanner`)."""
        import functools
        return SlotPlanner(check=functools.partial(check_species, self.z_to_index.cpu(), list(self.species)))

    @torch.jit.unused
    def _select_fast(self, num_edges: int) -> None:
        """Switch the coupling kernel on or off for one evaluation."""
        from xnn.common.models.fast import fast_modules, select
        from xnn.gnn.fast.cormorant import AUTO_POLICY, AUTO_POLICY_TRAINING
        blocks = self.__dict__.get("_fast_blocks")
        if blocks is None:
            blocks = fast_modules(self)
            self.__dict__["_fast_blocks"] = blocks
        like = self._network_like
        policy = AUTO_POLICY_TRAINING if self.training else AUTO_POLICY
        select(blocks, self.use_fast, policy, like.device, like.dtype, num_edges)

    @torch.jit.ignore
    def set_energy_scale_shift(self, scale: float, shift: float) -> None:
        """Set the energy standardization from training statistics.

        Parameters
        ----------
        scale : float
            Standard deviation of the training-set energy per atom.
        shift : float
            Mean training-set energy per atom.
        """
        with torch.no_grad():
            self.energy_scale.fill_(float(scale))
            self.energy_shift.fill_(float(shift))

    @torch.jit.ignore
    def set_atomic_energies(self, species, values) -> None:
        """Initialize the per-element reference energies ``atom_ref``.

        Parameters
        ----------
        species : list of int
            Atomic numbers the values refer to, in order.
        values : array-like
            One reference energy per entry of ``species``.

        Raises
        ------
        ValueError
            If the number of values does not match the number of species.
        """
        ae = torch.as_tensor(values, dtype=self.atom_ref.weight.dtype)
        if ae.numel() != len(list(species)):
            raise ValueError(f"got {ae.numel()} atomic energies for {len(list(species))} species")
        with torch.no_grad():
            self.atom_ref.weight[torch.tensor(list(species)), 0] = ae

    def _input_features(self, atomic_numbers: Tensor, check: bool = True) -> Tensor:
        """One-hot species times ``(Z / charge_scale)^k``, ``k = 0 .. charge_power`` (species-major); a captured
        step checks the elements in its planner (``check=False``)."""
        idx = self.z_to_index[atomic_numbers]
        if check:
            if bool((idx < 0).any()):
                raise ValueError("an atomic number is not in the species list of this Cormorant model")
        else:
            idx = idx.clamp(min=0)
        dtype = self._network_like.dtype
        onehot = torch.nn.functional.one_hot(idx, len(self.species)).to(dtype)
        z = atomic_numbers.to(dtype) / self.charge_scale
        powers = torch.stack([z ** k for k in range(self.charge_power + 1)], -1)
        return (onehot.unsqueeze(-1) * powers.unsqueeze(-2)).flatten(1)

    @torch.jit.export
    def representation(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor) -> Tensor:
        """TorchScript-compatible trunk: the invariant scalars of every atom.

        Parameters
        ----------
        atomic_numbers : Tensor
            Per-atom atomic numbers ``(N,)``.
        edge_index : Tensor
            Edge index ``(2, E)``; row 0 the neighbor ``j``, row 1 the center ``i``.
        edge_vec : Tensor
            Edge vectors ``pos[i] - pos[j]`` ``(E, 3)`` (with any periodic image shift applied).

        Returns
        -------
        Tensor
            The real scalars ``(N, 2 num_scalars)``: the ``l = 0`` parts of every layer, then for every
            degree and layer the pairs ``(Re sum_m (-1)^m F_m F_-m, sum_m |F_m|^2)``.
        """
        return self._scalars(atomic_numbers, edge_index, edge_vec, 0)

    def _scalars(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor, n_slots: int) -> Tensor:
        """:meth:`representation` with a neighbor table of width ``n_slots`` (``0``: from the edges)."""
        src, dst = edge_index[0], edge_index[1]
        feat = self._input_features(atomic_numbers, n_slots <= 0)
        n = feat.shape[0]
        y = self.embedding(feat, torch.linalg.norm(edge_vec, dim=-1), src, dst)
        F = [torch.view_as_complex(y.view(n, self.n_features, 2)).unsqueeze(-1)]
        # the pairs of every atom, slot 0 the atom itself (zero vector)
        atoms, vec, edge = neighbor_slots(src, dst, edge_vec, n, n_slots)
        n_slots = atoms.shape[1]
        is_edge = edge.to(vec.dtype)
        present = is_edge.clone()
        present[:, 0] = 1.0
        r_safe = torch.linalg.norm(torch.where(edge.unsqueeze(-1), vec, torch.ones_like(vec)), dim=-1)
        r = r_safe * is_edge
        Y = torch.cat(self.harmonics(vec.view(-1, 3)), -1).view(n, n_slots, -1).transpose(1, 2)
        g = F[0].new_zeros(0)
        levels: List[Tensor] = []
        for layer in self.layers:
            F, g = layer(F, g, Y, r, r_safe, is_edge, present, atoms)
            levels.append(torch.cat(F, -1))
        # (N, S, C, l_max + 1): the invariants of every layer, channel and degree
        packed = torch.stack(levels, 1)
        nl = self.l_max + 1
        z = self.degrees.pairing(packed, packed, nl).real
        p = self.degrees.norms(packed, nl)
        scalars = [torch.view_as_real(packed[..., 0]).reshape(n, -1, 2),
                   torch.stack([z, p], -1).permute(0, 3, 1, 2, 4).reshape(n, -1, 2)]
        return torch.cat(scalars, 1).flatten(1)

    def _node_energy(self, x: Tensor, atomic_numbers: Tensor, n_atoms: Tensor) -> Tensor:
        """Per-atom energies of the linear readout, the bias shared out over the atoms of each structure."""
        e = self.readout.node_energy(x, n_atoms)
        return add_energies(self.energy_scale * e, self.energy_shift + self.atom_ref(atomic_numbers).squeeze(-1))

    @torch.jit.export
    def node_features_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                             edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible core: scalars and per-atom energies of one structure.

        Parameters
        ----------
        atomic_numbers : Tensor
            Per-atom atomic numbers ``(N,)``.
        edge_index : Tensor
            Edge index ``(2, E)``.
        edge_vec : Tensor
            Edge vectors ``(E, 3)``.

        Returns
        -------
        tuple of Tensor
            The scalars ``(N, 2 num_scalars)`` and the per-atom energy ``(N,)``.

        Raises
        ------
        RuntimeError
            With ``readout="pmlp"``, whose energy is not a sum over atoms.
        """
        x = self.representation(atomic_numbers, edge_index, edge_vec)
        n_atoms = torch.full_like(x[:, 0], float(x.shape[0]))
        return x, self._node_energy(x, atomic_numbers, n_atoms)

    @torch.jit.export
    def node_energy(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor) -> Tensor:
        """Per-atom energy ``(N,)`` of one structure (the LAMMPS / TorchScript entry point)."""
        return self.node_features_energy(atomic_numbers, edge_index, edge_vec)[1]

    @torch.jit.ignore
    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """Energies of a batch of structures.

        Parameters
        ----------
        data : AtomicGraph
            Batched atomic graph.

        Returns
        -------
        dict of str to Tensor
            ``"energy"`` ``(B,)`` and ``"node_features"`` ``(N, 2 num_scalars)``; with the linear readout
            also ``"node_energy"`` ``(N,)``.
        """
        self._select_fast(int(data.edge_index.shape[1]))
        # a captured step fixes the width of the neighbor table (SlotPlanner)
        n_slots = int((getattr(data, "index_sizes", None) or {}).get("slots", 0))
        x = self._scalars(data.atomic_numbers, data.edge_index, data.edge_vectors(), n_slots)
        if self.readout_type == "linear":
            counts = scatter_sum(torch.ones_like(x[:, 0]), data.batch, data.num_graphs)
            node_energy = self._node_energy(x, data.atomic_numbers, counts[data.batch])
            return {"node_energy": node_energy, "energy": self.aggregate_energy(node_energy, data),
                    "node_features": x}
        h = scatter_sum(self.readout.atom(x), data.batch, data.num_graphs)
        y = self.readout.structure(h).squeeze(-1)
        per_atom = self.energy_shift + self.atom_ref(data.atomic_numbers).squeeze(-1)
        energy = self.energy_scale * y + scatter_sum(per_atom, data.batch, data.num_graphs)
        return {"energy": energy, "node_features": x}

    @classmethod
    def from_config(cls, cfg) -> "Cormorant":
        """Build a :class:`Cormorant` from a configuration object.

        Core fields: ``cfg.n_features``, ``cfg.n_interactions``, ``cfg.cutoff``. Everything else is read
        from ``cfg.extra`` (the keyword arguments of :class:`Cormorant`); other codes' key spellings are
        translated by :mod:`xnn.common.config.translate`.

        Parameters
        ----------
        cfg : xnn.common.config.schema.ModelConfig
            The core model config.

        Returns
        -------
        Cormorant
            Instantiated model.
        """
        from xnn.common.config.coerce import coerce_per_species, coerce_species
        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        species = coerce_species(extra.get("species")) if extra.get("species") is not None else None
        types = extra.get("cutoff_types")
        scale = extra.get("charge_scale")
        return cls(
            n_features=cfg.n_features,
            n_interactions=cfg.n_interactions,
            cutoff=cfg.cutoff,
            l_max=int(extra.get("l_max", 3)),
            sh_l_max=int(extra.get("sh_l_max", 3)),
            max_frequency=int(extra.get("max_frequency", 3)),
            max_power=int(extra.get("max_power", 3)),
            radial_pairing=str(extra.get("radial_pairing", "powers")),
            cutoff_types=None if types is None else [str(t) for t in ([types] if isinstance(types, str) else types)],
            soft_cutoff=float(extra.get("soft_cutoff", 1.73)),
            soft_width=float(extra.get("soft_width", 0.2)),
            hard_cutoff=float(extra.get("hard_cutoff", 1.73)),
            charge_power=int(extra.get("charge_power", 2)),
            charge_scale=None if scale is None else float(scale),
            gain=float(extra.get("gain", 10.0)),
            fan=str(extra.get("fan", "in")),
            input_featurization=str(extra.get("input_featurization", "linear")),
            readout=str(extra.get("readout", "linear")),
            hidden=int(extra.get("hidden", 256)),
            pmlp_features=int(extra.get("pmlp_features", 64)),
            activation=str(extra.get("activation", "leaky_relu")),
            energy_shift=float(extra.get("energy_shift", 0.0)),
            energy_scale=float(extra.get("energy_scale", 1.0)),
            species=species,
            atomic_energies=coerce_per_species(extra.get("atomic_energies"), species or [], "atomic_energies"),
        )
