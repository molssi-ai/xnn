"""MACE (Batatia et al. 2022): higher body-order equivariant message passing.

A faithful, self-contained MACE built on the xnn equivariant-GNN abstractions:
it subclasses :class:`~xnn.gnn.models.base.EquivariantGNN` (species bookkeeping,
per-element reference energy ``atom_ref``, and the
:class:`~xnn.gnn.featurizers.SphericalHarmonicEdgeEmbedding` edge featurizer) and
adds the genuinely MACE-specific pieces -- the real
``RealAgnostic(Residual)InteractionBlock`` and a *learned symmetric contraction*
over Clebsch-Gordan paths (``correlation`` order).

The CG ``U`` basis (:func:`U_matrix_real`) is bit-identical to ``mace-torch`` and
the symmetric contraction reproduces it to ~1e-16 given the same weights
(see ``tests/common/test_gnn.py``). Only ``e3nn`` is required -- no ``mace-torch``,
``cuequivariance`` or ``opt_einsum_fx``.

The model is TorchScript-deployable: the tensor-only :meth:`MACE.node_energy`
core compiles under ``torch.jit.script`` (used by the LAMMPS/TorchScript
exporters in :mod:`xnn.common.deploy`) and reproduces the eager model to
machine precision (see ``tests/gnn/test_mace.py``).

Difference from upstream MACE: ``num_interactions`` (the number of message-passing
layers *T*) is fully flexible -- ``T = 0`` (a pure ``atom_ref``/pair-repulsion
baseline) through any ``T = N`` -- rather than being fixed to 2. All architecture
options are read from ``ModelConfig.extra`` (see :meth:`MACE.from_config`);
upstream MACE-CLI spellings (``r_max``, ``atomic_numbers``, ``E0s``, ...) are
translated to the xnn names at config-load time by the key-translation registry
in :mod:`xnn.common.config.translate`.

The CG coupling and the symmetric contraction are independent implementations
(plain ``torch.einsum``, built on e3nn's ``o3.wigner_3j``; no codegen/cueq
deps), verified bit-identical against ACEsuit/mace (MIT licence). All
conventions -- CG normalization, coupling-path ordering, parameter and buffer
names -- follow upstream so trained ``mace-torch`` weights transplant directly.
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies the
# class-level attribute annotations that TorchScript needs to resolve (e.g.
# `widths: List[int]` on _ReshapeIrreps), breaking `torch.jit.script`.
import functools
import itertools
import logging
from typing import Final, List, Optional, Tuple, Union

import torch
from e3nn import nn as e3nn_nn
from e3nn import o3
from torch import Tensor, nn
from torch.nn import functional as F

from xnn.common.data import AtomicGraph
from xnn.common.models.constants import register_constant, restore_exact
from xnn.common.models.fast import FastPathModule, preparing_capture
from xnn.common.models.ops import add_energies, refresh_ghosts, scatter_sum
from xnn.common.models.registry import register_model

from ..fast import ConvTensorProduct, _cueq
from ..fast import symmetric_contraction as _fast_sc
from ..fast.conv import edge_pairs
from ..fast.linear import EquivariantLinear, SpeciesTensorProduct
from ..featurizers import DISTANCE_TRANSFORMS
from .base import EquivariantGNN
from .blocks import SCALAR_ACTIVATIONS as GATES
from .blocks import RadialNet, tp_out_irreps_with_instructions
from .blocks import ScalarActivation as _ScalarActivation
from .blocks import hidden_irreps as _hidden_irreps


# Clebsch-Gordan symmetric coupling basis (the ``U`` tensors)
def _wigner_nj(irrepss, normalization: str = "component", filter_ir_mid=None, dtype=None):
    """Generalized Clebsch-Gordan coupling of ``len(irrepss)`` irreps factors.

    Enumerates every coupling path that combines one irrep occurrence from each
    factor in ``irrepss`` into a single output irrep, together with the coupling
    tensor of that path. The coupling is built as a left fold: the paths for the
    first ``d`` factors are extended by contracting a Wigner-3j symbol with each
    irrep occurrence of factor ``d + 1``, and the path list is re-sorted by
    output irrep after every stage (ties keep enumeration order).

    Parameters
    ----------
    irrepss : list of e3nn.o3.Irreps
        The list of input irreps (one entry per body factor) to couple together.
    normalization : {"component", "norm"}, optional
        Clebsch-Gordan normalization convention. ``"component"`` scales each
        3j block by ``sqrt(dim)`` of the coupled output irrep; ``"norm"``
        scales by ``sqrt(dim)`` of both coupled inputs. Defaults to
        ``"component"``.
    filter_ir_mid : list of e3nn.o3.Irrep or None, optional
        If given, restricts the intermediate/output irreps to this set (used to
        keep the coupling tractable at high correlation order). ``None`` keeps
        every reachable irrep.
    dtype : torch.dtype or None, optional
        Dtype for the coupling tensors. ``None`` uses the tensor default.

    Returns
    -------
    list of tuple
        Entries ``(ir_out, C)``: the coupled output :class:`e3nn.o3.Irrep` and
        the coupling tensor of shape ``(ir_out.dim, in_0.dim, ..., in_last.dim)``
        (each ``in_d.dim`` the full dimension of factor ``d``, zero outside the
        occurrence the path passes through). Sorted by output irrep whenever
        more than one factor is coupled.
    """
    factors = [o3.Irreps(irreps) for irreps in irrepss]
    keep = None
    if filter_ir_mid is not None:
        keep = frozenset(o3.Irrep(ir) for ir in filter_ir_mid)

    # correlation-1 seed: each irrep occurrence of the first factor couples to
    # itself through the identity (its rows of the full-dimension identity)
    seed = factors[0]
    identity = torch.eye(seed.dim, dtype=dtype)
    paths: List[Tuple[o3.Irrep, Tensor]] = []
    row = 0
    for mul, ir in seed:
        for _ in range(mul):
            paths.append((ir, identity[row : row + ir.dim]))
            row += ir.dim

    for depth in range(1, len(factors)):
        factor = factors[depth]
        lead_shape = [f.dim for f in factors[:depth]]
        grown: List[Tuple[o3.Irrep, Tensor]] = []
        for ir_acc, w_acc in paths:
            col = 0  # running offset of the occurrence within `factor`
            for mul, ir_f in factor:
                for ir_tot in ir_acc * ir_f:
                    if keep is not None and ir_tot not in keep:
                        continue
                    w3j = o3.wigner_3j(ir_tot.l, ir_acc.l, ir_f.l, dtype=dtype)
                    if normalization == "component":
                        w3j = w3j * ir_tot.dim**0.5
                    if normalization == "norm":
                        w3j = w3j * (ir_acc.dim**0.5 * ir_f.dim**0.5)
                    coupled = torch.einsum("ap,oaf->opf", w_acc.flatten(1), w3j)
                    coupled = coupled.reshape(ir_tot.dim, *lead_shape, ir_f.dim)
                    for copy in range(mul):
                        lo = col + copy * ir_f.dim
                        embedded = torch.zeros(
                            ir_tot.dim, *lead_shape, factor.dim, dtype=dtype
                        )
                        embedded[..., lo : lo + ir_f.dim] = coupled
                        grown.append((ir_tot, embedded))
                col += mul * ir_f.dim
        grown.sort(key=lambda entry: entry[0])
        paths = grown
    return paths


def U_matrix_real(irreps_in, irreps_out, correlation: int, normalization: str = "component",
                  filter_ir_mid=None, dtype=None):
    """Symmetric coupling basis of ``correlation`` copies of ``irreps_in`` -> ``irreps_out``.

    Assembles the generalized Clebsch-Gordan ``U`` basis for the MACE symmetric
    contraction: it couples ``correlation`` copies of ``irreps_in`` (via
    :func:`_wigner_nj`) and stacks the paths reaching each target irrep along a
    trailing ``n_paths`` axis. The result is bit-identical to ``mace-torch``.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        The input irreps; ``correlation`` copies are coupled together.
    irreps_out : e3nn.o3.Irreps
        The target output irreps to keep coupling paths for.
    correlation : int
        Correlation order (number of copies of ``irreps_in`` to couple), i.e.
        the body order minus one. When ``correlation == 4`` the intermediate
        irreps are filtered (upstream restriction) for tractability.
    normalization : {"component", "norm"}, optional
        Clebsch-Gordan normalization convention passed through to
        :func:`_wigner_nj`. Defaults to ``"component"``.
    filter_ir_mid : list of e3nn.o3.Irrep or None, optional
        Intermediate-irrep filter passed to :func:`_wigner_nj`; overridden
        internally when ``correlation == 4``.
    dtype : torch.dtype or None, optional
        Dtype for the coupling tensors. ``None`` uses the tensor default.

    Returns
    -------
    list
        Alternating ``[ir, U, ir, U, ...]`` pairs, one per contiguous run of
        coupling paths reaching an irrep of ``irreps_out``; each ``U`` has
        shape ``([out.dim,] in.dim, ..., in.dim, n_paths)`` (leading output
        axis squeezed away for scalar outputs, so callers typically take the
        final element). When no coupling path exists, a single
        ``[label, zeros]`` pair with one all-zero path is returned instead.
    """
    irreps_out = o3.Irreps(irreps_out)
    if correlation == 4:
        # tractability restriction inherited from upstream: 4-body
        # intermediates are limited to the natural-parity irreps p = (-1)^l
        # (the spherical-harmonic series) up to l = 11
        filter_ir_mid = [o3.Irrep(l, (-1) ** l) for l in range(12)]
    couplings = _wigner_nj(
        [o3.Irreps(irreps_in)] * correlation, normalization, filter_ir_mid, dtype
    )

    # group the (sorted) paths by output irrep; stack every run reaching a
    # requested irrep along a trailing path axis
    result = []
    for ir, run in itertools.groupby(couplings, key=lambda entry: entry[0]):
        if ir in irreps_out:
            result.append(ir)
            result.append(torch.stack([w.squeeze() for _, w in run], dim=-1))
    if result:
        return result

    # nothing couples into irreps_out: emit one all-zero path so downstream
    # contraction shapes stay well-defined
    shape = [o3.Irreps(irreps_in).dim] * correlation + [1]
    if irreps_out.dim != 1:
        shape.insert(0, irreps_out.dim)
    # upstream labels this placeholder with the target irreps string minus its
    # final two characters; the odd value is kept for bit-compatibility
    text = format(irreps_out)
    return [text[: len(text) - 2], torch.zeros(shape, dtype=dtype)]


@functools.lru_cache(maxsize=None)
def _exact_U(irreps_in: str, irrep_out: str, nu: int) -> Tensor:
    """The float64 ``U`` basis of :func:`U_matrix_real` (CPU, cached)."""
    return U_matrix_real(o3.Irreps(irreps_in), o3.Irreps(irrep_out), nu, dtype=torch.float64)[-1]


# Symmetric contraction (MACE Eq. 10-11): the learned product basis
@functools.lru_cache(maxsize=None)
def _capability(index: int) -> Tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def _product_sum_contraction(t: Tensor) -> bool:
    """Whether :class:`_Contraction` contracts the features as a product and a sum.

    Float32 on CUDA devices of compute capability 8.0 and newer, where the
    backward of the small batched products takes cuBLAS's slow small-matrix
    kernels; elsewhere (float64, older GPUs, the CPU) the products are the
    faster form.
    """
    if t.dtype != torch.float32 or not t.is_cuda:
        return False
    index = t.device.index if t.device.index is not None else torch.cuda.current_device()
    return _capability(index) >= (8, 0)


class _Contraction(nn.Module):
    """Contract ``correlation`` symmetric powers of the input into one ``irrep_out``.

    Implements the per-output-irrep piece of the MACE symmetric contraction
    (Batatia et al. 2022, Eq. 10-11). For each correlation order ``nu`` from 1
    to ``correlation`` it registers the generalized Clebsch-Gordan basis
    ``U_matrix_{nu}`` (from :func:`U_matrix_real`) as a buffer and a
    per-element learnable weight over the coupling paths. The ``forward``
    contracts these in a Horner-style nested evaluation.

    Every weighting is evaluated as matrix products in the cheaper of two
    orders, chosen per correlation order in ``__init__``. With fewer elements
    than coupling paths, each element's weights are contracted into ``U``
    first (a product independent of the atoms), and for the highest order the
    outer product of the attributes with the features meets it over the
    element and last coupling axes, one product per channel. Otherwise the
    element's weights are selected first (a product with the attributes), and
    for the highest order the outer product of those per-atom weights with the
    features meets ``U`` over its path and last coupling axis together. The
    evaluation runs channel-major, so both are plain or channel-batched
    matrix products. Each power of the features is contracted away over the
    coupling axis as small matrix products, and in float32 on GPUs of compute
    capability 8.0 and newer as a product and a sum, whose backward (forces
    always take it) avoids cuBLAS's slow single-precision kernels for small
    matrices there. The axis
    permutations are precomputed in ``__init__`` and the ``U`` buffers are
    accessed statically (empty non-persistent placeholders fill the unused
    orders up to 4) so ``forward`` is ``torch.jit.script``-compatible for
    LAMMPS/TorchScript deployment. This caps ``correlation`` at 4, matching the
    practical upstream MACE range (its intermediate-irrep filter also special-
    cases ``correlation == 4``).

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Input node-feature irreps; the ``0e`` multiplicity defines
        ``num_features`` (the channel count carried through the contraction).
    irrep_out : e3nn.o3.Irreps
        The single output irrep this contraction produces.
    correlation : int
        Maximum correlation order (body order minus one) to sum over. Must be
        in ``1..4``.
    num_elements : int
        Number of chemical elements; the learnable weights are indexed
        per-element (element-dependent product basis).

    Attributes
    ----------
    num_features : int
        Number of ``0e`` channels in ``irreps_in``.
    coupling_irreps : e3nn.o3.Irreps
        The irrep list (multiplicities stripped) used to build the ``U`` basis.
    correlation : int
        The maximum correlation order.
    lmax_out : int
        The maximum ``l`` of ``irrep_out``.
    weights : torch.nn.ParameterList
        One ``(num_elements, n_paths, num_features)`` weight per correlation
        order.

    Raises
    ------
    NotImplementedError
        If ``correlation`` is outside ``1..4``.
    """

    correlation: int
    by_element: List[bool]
    perm_main: List[int]

    def __init__(self, irreps_in: o3.Irreps, irrep_out: o3.Irreps, correlation: int,
                 num_elements: int):
        super().__init__()
        if not 1 <= correlation <= 4:
            raise NotImplementedError(
                f"correlation={correlation} is not supported; the scriptable "
                "symmetric contraction covers 1..4 (the practical MACE range)"
            )
        self.num_features = irreps_in.count((0, 1))
        self.coupling_irreps = o3.Irreps([ir.ir for ir in irreps_in])
        self.correlation = correlation
        self.lmax_out = o3.Irreps(irrep_out).lmax
        dtype = torch.get_default_dtype()
        for nu in range(1, correlation + 1):
            U = U_matrix_real(self.coupling_irreps, irrep_out, nu, dtype=dtype)[-1]
            self.register_buffer(f"U_matrix_{nu}", U)
        # what exact_constants rebuilds U from (python-only, outside TorchScript)
        self.__dict__["_irrep_out"] = str(o3.Irreps(irrep_out))
        # empty placeholders keep the static buffer references in `forward`
        # compilable; non-persistent, so the state_dict layout is unchanged
        for nu in range(correlation + 1, 5):
            self.register_buffer(f"U_matrix_{nu}", torch.zeros(0, dtype=dtype),
                                 persistent=False)
        self.weights = nn.ParameterList([])
        for nu in range(1, correlation + 1):
            n_paths = self._U(nu).size(-1)
            self.weights.append(
                nn.Parameter(torch.randn(num_elements, n_paths, self.num_features) / n_paths)
            )
        # the cost of an order scales with the elements when their weights are
        # contracted into U first, and with the paths when each atom's weights
        # are selected first
        self.by_element = [num_elements < self._U(nu).size(-1)
                           for nu in range(1, correlation + 1)]
        # precompute the axis permutation (TorchScript cannot build it). U_nu
        # has the axes (m, i_1, ..., i_nu, k): non-scalar outputs carry the
        # spatial m axis, scalar outputs have it squeezed away. The highest order puts (k, i_nu) first, so its path and
        # last coupling axes contract in one matrix product; the lower orders
        # use U as a transposed (k, ...) view.
        m_axis = 1 if self.lmax_out > 0 else 0
        rank = correlation + m_axis + 1
        self.perm_main = [rank - 1, rank - 2] + list(range(rank - 2))

    def exact_constants(self) -> bool:
        """Rebuild the float64 ``U`` bases exactly from the irreps.

        ``U`` is a function of the irreps alone but a buffer, so a model built
        in float32 and cast, or loaded from a float32 checkpoint, carries it
        float32-rounded. A basis that differs by more than rounding (a
        foundation checkpoint's own) is kept. See
        :func:`~xnn.common.models.constants.exact_float64_constants`.

        Returns
        -------
        bool
            Whether any value changed.
        """
        irrep_out = self.__dict__.get("_irrep_out")
        changed = False
        if irrep_out is None:
            return changed
        for nu in range(1, self.correlation + 1):
            U = self._U(nu)
            if U.dtype == torch.float64:
                # a checkpoint's own basis (foundation models) is kept: see restore_exact
                changed |= restore_exact(U, _exact_U(str(self.coupling_irreps), irrep_out, nu))
        return changed

    def _U(self, nu: int) -> Tensor:
        """Return the registered coupling basis buffer for correlation order ``nu``.

        Parameters
        ----------
        nu : int
            Correlation order (1-based).

        Returns
        -------
        torch.Tensor
            The ``U_matrix_{nu}`` buffer.
        """
        return getattr(self, f"U_matrix_{nu}")

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Evaluate the symmetric contraction for one output irrep.

        Parameters
        ----------
        x : torch.Tensor
            Node features of shape ``(B, num_features, coupling_dim)`` where
            ``coupling_dim`` is the dimension of the coupling irreps.
        y : torch.Tensor
            Per-node one-hot element attributes of shape ``(B, num_elements)``,
            selecting the element-dependent weights.

        Returns
        -------
        torch.Tensor
            Contracted features of shape ``(B, num_features * irrep_out.dim)``.
        """
        # x: (B, num_features, coupling_dim); y: (B, num_elements)
        path_weights: List[Tensor] = []
        for w in self.weights:
            path_weights.append(w)
        bases = [self.U_matrix_1, self.U_matrix_2, self.U_matrix_3, self.U_matrix_4]
        corr = self.correlation
        n_atoms, n_feat, dim = x.shape[0], x.shape[1], x.shape[2]
        n_el = y.shape[1]
        # channel-major (c, B, ...) throughout, so the highest order is one
        # product per channel and the final transpose touches only the output
        xt = x.transpose(0, 1).contiguous()
        # Horner evaluation: start at the highest order and repeatedly fold in
        # the next-lower weighted basis before contracting one power of x away.
        U = bases[corr - 1]
        n_paths = U.shape[-1]
        lead: List[int] = list(U.shape[:-2])
        if self.by_element[corr - 1]:
            # each element's weights into U: (c e, k) @ (k, (..., i)) with U as a
            # transposed view (its weight gradient then takes U as stored), the
            # small result reordered to (c, (e, i), ...); then the outer product
            # of the attributes with x (c, B, e, i) meets it over (e, i)
            uw = torch.mm(path_weights[corr - 1].permute(2, 0, 1).reshape(n_feat * n_el, n_paths),
                          U.reshape(-1, n_paths).t())
            uw = uw.reshape(n_feat, n_el, -1, dim).transpose(2, 3).reshape(n_feat, n_el * dim, -1)
            outer = y.reshape(1, n_atoms, n_el, 1) * xt.unsqueeze(2)
            acc = torch.bmm(outer.reshape(n_feat, n_atoms, n_el * dim), uw)
        else:
            # each atom's weights (B, k, c), their outer product with x
            # (c, B, k, i), then one product with U over (k, i)
            u_main = U.permute(self.perm_main).reshape(n_paths * dim, -1)  # ((k, i), ...)
            w_atom = torch.matmul(y, path_weights[corr - 1].reshape(n_el, -1))
            outer = w_atom.reshape(n_atoms, n_paths, n_feat).permute(2, 0, 1).unsqueeze(3) * xt.unsqueeze(2)
            acc = torch.matmul(outer.reshape(n_feat * n_atoms, n_paths * dim), u_main)
        acc = acc.reshape([n_feat, n_atoms] + lead)
        for order in range(corr - 1, 0, -1):
            U = bases[order - 1]
            n_paths = U.shape[-1]
            lead_w: List[int] = list(U.shape[:-1])
            # a transposed view, not a copy: cuBLAS takes it as a transposed
            # operand, whose kernels are the faster ones for these short paths
            u_w = U.reshape(-1, n_paths).t()  # (k, ...)
            w = path_weights[order - 1]
            if self.by_element[order - 1]:
                # (e, c, k) @ (k, ...), then the attributes select per atom
                uw = torch.matmul(w.transpose(1, 2), u_w).reshape(n_el, -1)
                weighted = torch.matmul(y, uw)
            else:
                w_atom = torch.matmul(y, w.reshape(n_el, -1)).reshape(n_atoms, n_paths, n_feat)
                # one explicit (B c, k) matrix: matmul would batch the strided
                # operand over atoms instead
                weighted = torch.mm(w_atom.transpose(1, 2).reshape(n_atoms * n_feat, n_paths), u_w)
            weighted = weighted.reshape([n_atoms, n_feat] + lead_w).transpose(0, 1)
            # acc first: the sum takes its channel-major layout. Then one power
            # of x away over the coupling axis, as (rows, i) @ (i, 1) products per
            # channel and atom; in float32 on GPUs of compute capability 8.0 and
            # newer as a product and a sum, where the backward of those products
            # (forces always take it) runs cuBLAS's slow small-matrix kernels
            acc = acc + weighted
            product_sum = False
            if not torch.jit.is_scripting():
                product_sum = _product_sum_contraction(acc)
            if product_sum:
                x_view = [n_feat, n_atoms] + [1] * (acc.dim() - 3) + [dim]
                acc = (acc * xt.reshape(x_view)).sum(-1)
            else:
                lead_f: List[int] = list(acc.shape[:-1])
                acc = torch.matmul(acc.reshape(n_feat * n_atoms, -1, dim),
                                   xt.reshape(n_feat * n_atoms, dim, 1)).reshape(lead_f)
        return acc.reshape(n_feat, n_atoms, -1).transpose(0, 1).reshape(n_atoms, -1)


class SymmetricContraction(nn.Module, FastPathModule):
    """Per-element symmetric contraction over all output irreps (the MACE product basis).

    The learned, higher-body-order product basis of MACE (Batatia et al. 2022,
    Eq. 10-11). It holds one :class:`_Contraction` per output irrep and
    concatenates their results, reproducing ``mace-torch`` to ~1e-16 given the
    same weights.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Input node-feature irreps fed to every per-irrep contraction.
    irreps_out : e3nn.o3.Irreps
        Target output irreps; one :class:`_Contraction` is created per entry.
    correlation : int
        Maximum correlation order (body order minus one).
    num_elements : int
        Number of chemical elements (weights are element-dependent).

    Attributes
    ----------
    contractions : torch.nn.ModuleList
        One :class:`_Contraction` per output irrep.
    """

    def __init__(self, irreps_in: o3.Irreps, irreps_out: o3.Irreps, correlation: int,
                 num_elements: int):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.contractions = nn.ModuleList([
            _Contraction(self.irreps_in, o3.Irreps(str(mul_ir.ir)), correlation, num_elements)
            for mul_ir in self.irreps_out
        ])
        self.fast_active = False
        self.fast_eligible = _fast_sc.eligible(self)
        # cuEquivariance kernels, built on first use per (device, dtype); kept
        # out of the state_dict
        self.__dict__["_fast_kernels"] = {}

    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Whether the cuEquivariance kernel can evaluate this contraction there."""
        return self.fast_eligible and _cueq.supported(device, dtype)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Run every per-irrep contraction and concatenate the results.

        Parameters
        ----------
        x : torch.Tensor
            Node features of shape ``(B, num_features, coupling_dim)``.
        y : torch.Tensor
            Per-node one-hot element attributes of shape ``(B, num_elements)``.

        Returns
        -------
        torch.Tensor
            The concatenated contracted features spanning all output irreps.
        """
        if self.fast_active:
            return self._forward_fast(x, y)
        outs: List[Tensor] = []
        for c in self.contractions:
            outs.append(c(x, y))
        return torch.cat(outs, dim=-1)

    @torch.jit.unused
    def _forward_fast(self, x: Tensor, y: Tensor) -> Tensor:
        """The contraction as one cuEquivariance kernel (same weights)."""
        key = f"{x.device}|{x.dtype}"
        kernels = self.__dict__["_fast_kernels"]
        if key not in kernels:
            try:
                kernels[key] = _fast_sc.SymmetricContractionKernel(self, x.device, x.dtype)
            except Exception as exc:  # an irreps layout the kernel does not cover
                self.fast_eligible = False
                self.fast_active = False
                _cueq.warn_fallback(type(self).__name__, exc)
                return self.forward(x, y)
        return kernels[key](x, y, _fast_sc.reference_weights(self))


# Irreps helpers + equivariant blocks
# (the shared uvu path helper `tp_out_irreps_with_instructions` lives in
#  .blocks; MACE uses its default sorted-instruction convention)
class _ReshapeIrreps(nn.Module):
    """Flat ``(N, irreps.dim)`` -> ``(N, mul, sum_ir_dim)`` (uniform mul assumed).

    Reshapes a flat irreps tensor into a channel-first layout, separating the
    multiplicity axis from the per-irrep dimension. A uniform multiplicity
    across irreps is assumed.

    Parameters
    ----------
    irreps : e3nn.o3.Irreps
        The irreps describing the flat input layout.

    Attributes
    ----------
    widths : list of int
        The flat width ``mul * ir.dim`` of each irrep entry (the split sizes).
    shapes : list of list of int
        The target ``[mul, ir.dim]`` shape of each entry.
    """

    widths: List[int]
    shapes: List[List[int]]

    def __init__(self, irreps: o3.Irreps):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.widths = [mul * ir.dim for mul, ir in self.irreps]
        self.shapes = [[mul, ir.dim] for mul, ir in self.irreps]

    def forward(self, tensor: Tensor) -> Tensor:
        """Reshape flat irreps features to a channel-first layout.

        Parameters
        ----------
        tensor : torch.Tensor
            Flat features of shape ``(N, irreps.dim)``.

        Returns
        -------
        torch.Tensor
            Reshaped features of shape ``(N, mul, sum_ir_dim)``.
        """
        pieces = torch.split(tensor, self.widths, dim=-1)
        unflattened: List[Tensor] = []
        for pos, piece in enumerate(pieces):
            unflattened.append(piece.unflatten(-1, self.shapes[pos]))
        return torch.cat(unflattened, dim=-1)


class _EquivariantProductBasis(nn.Module):
    """Raise body order via the symmetric contraction, with optional residual (sc).

    Wraps a :class:`SymmetricContraction` followed by an equivariant
    :class:`e3nn.o3.Linear`, optionally adding the interaction block's
    self-connection ``sc`` as a residual. This is the MACE product-basis stage
    that increases body order.

    Parameters
    ----------
    node_feats_irreps : e3nn.o3.Irreps
        Irreps of the incoming node features fed to the contraction.
    target_irreps : e3nn.o3.Irreps
        Output irreps of the contraction and the following linear map.
    correlation : int
        Maximum correlation order (body order minus one).
    num_elements : int
        Number of chemical elements (element-dependent weights).
    use_sc : bool, optional
        If ``True`` (default), add the self-connection residual ``sc`` when it
        is provided.
    """

    def __init__(self, node_feats_irreps: o3.Irreps, target_irreps: o3.Irreps,
                 correlation: int, num_elements: int, use_sc: bool = True):
        super().__init__()
        self.use_sc = use_sc
        self.symmetric_contractions = SymmetricContraction(
            node_feats_irreps, target_irreps, correlation, num_elements
        )
        self.linear = EquivariantLinear(target_irreps, target_irreps,
                                        internal_weights=True, shared_weights=True)

    def forward(self, node_feats: Tensor, sc: Optional[Tensor], node_attrs: Tensor) -> Tensor:
        """Apply the symmetric contraction, linear map, and optional residual.

        Parameters
        ----------
        node_feats : torch.Tensor
            Reshaped node features from the interaction block.
        sc : torch.Tensor or None
            The self-connection tensor to add as a residual, or ``None``.
        node_attrs : torch.Tensor
            Per-node one-hot element attributes selecting the element-dependent
            contraction weights.

        Returns
        -------
        torch.Tensor
            The higher-body-order node features (with residual added when
            ``use_sc`` is set and ``sc`` is not ``None``).
        """
        node_feats = self.symmetric_contractions(node_feats, node_attrs)
        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)


#: Headroom over the memory of the unblocked message passes from an interaction on (per edge, the
#: weights and radial layers each keeps for the backward, and the largest weight gradient): the
#: "auto" pass runs unblocked when all edges, times this, fit in the free GPU memory.
MESSAGE_BLOCK_MARGIN = 1.15
#: Otherwise the pass of one interaction still runs unblocked when its per-edge weights of all
#: edges, times this, fit in the free memory (the weights, their gradient and the radial layers).
MESSAGE_BLOCK_HEADROOM = 4
#: Else a block's weights take at most this fraction (1 / share) of the free memory: the free memory
#: is partly cached fragments, and the backward of a block needs more than its weights.
MESSAGE_BLOCK_SHARE = 16
#: Edges from which MACE's eager evaluation makes the radial weights once per bond (the two
#: directions of a bond share them), below which the pairing costs more than it saves.
EDGE_PAIRS_MIN_EDGES = 1 << 17
#: Numbers per edge and weight kept free on top of the one-pass need before the edges read their
#: weights by bond (the bonds' weight gradient and the kernel's indexed backward).
PAIR_GRADIENT = 0.5
#: Bytes per edge kept free on the device outside PyTorch's memory pool, where the fast kernel
#: allocates the index buffers of weights read by bond.
PAIR_INDEX_BYTES = 64
#: Bytes per edge that the fast kernel's one-pass message pass allocates outside PyTorch's memory pool
#: (its workspace); a one-pass decision keeps them free on top of the PyTorch memory it needs.
KERNEL_WORKSPACE_BYTES = 448
#: The smallest block, in edges.
MIN_MESSAGE_BLOCK = 1 << 16


def set_message_blocks(model: nn.Module, block="auto") -> nn.Module:
    """Choose how the MACE interactions of ``model`` run their message pass.

    In blocks of edges, the per-edge weights of the radial network exist for one
    block at a time, and each block is evaluated again in the backward pass: the
    largest structure that fits on a GPU grows by the size of those weights,
    at the cost of a second forward pass over the edges. The results equal the
    single pass up to the order of the node sums.

    Parameters
    ----------
    model : torch.nn.Module
        Any model; every MACE interaction in it is set.
    block : int or str
        ``"auto"`` (default): in evaluation on a GPU, blocks only when the message
        passes of all edges would not fit in the free memory; ``"off"``: never; an
        integer: blocks of that many edges.

    Returns
    -------
    torch.nn.Module
        ``model``.
    """
    value = str(block) if block in ("auto", "off") else str(int(block))
    for module in model.modules():
        if isinstance(module, _InteractionBase):
            module.message_block = value
    return model


def _plan_message_memory(interactions) -> None:
    """Set on each interaction the numbers per edge that the unblocked message passes from it on
    take: the weights and radial layers each keeps for the backward, and the largest weight gradient."""
    later, largest = 0, 0
    for block in reversed(list(interactions)):
        later += block.conv_tp.weight_numel + sum(block.radial_MLP)
        largest = max(largest, block.conv_tp.weight_numel)
        block.message_need = later + largest


class _InteractionBase(nn.Module):
    """Shared machinery for the MACE message-passing interaction blocks.

    Sets up the common convolution path used by both the residual and
    non-residual variants: an equivariant ``linear_up`` on the input features, a
    radial-MLP-weighted ``uvu`` :class:`e3nn.o3.TensorProduct` between node
    features and edge spherical-harmonic attributes, a ``linear`` back to the
    target irreps, and a :class:`_ReshapeIrreps`. Subclasses implement
    ``_setup`` (the skip/self connection) and ``forward``.

    Parameters
    ----------
    node_attrs_irreps : e3nn.o3.Irreps
        Irreps of the per-node one-hot element attributes.
    node_feats_irreps : e3nn.o3.Irreps
        Irreps of the incoming node features.
    edge_attrs_irreps : e3nn.o3.Irreps
        Irreps of the edge spherical-harmonic attributes.
    edge_feats_irreps : e3nn.o3.Irreps
        Irreps of the (scalar) radial edge features feeding the radial MLP.
    target_irreps : e3nn.o3.Irreps
        Target irreps of the message (the block output irreps).
    hidden_irreps : e3nn.o3.Irreps
        Hidden irreps used by the residual variant's self-connection.
    avg_num_neighbors : float
        Average neighbour count used to normalise the aggregated message.
    radial_MLP : list of int
        Hidden layer widths of the radial MLP that produces the tensor-product
        weights.
    """

    avg_num_neighbors: float
    message_block: str
    message_need: int

    def __init__(self, node_attrs_irreps, node_feats_irreps, edge_attrs_irreps,
                 edge_feats_irreps, target_irreps, hidden_irreps, avg_num_neighbors,
                 radial_MLP):
        super().__init__()
        self.node_attrs_irreps = node_attrs_irreps
        self.node_feats_irreps = node_feats_irreps
        self.edge_attrs_irreps = edge_attrs_irreps
        self.edge_feats_irreps = edge_feats_irreps
        self.target_irreps = target_irreps
        self.hidden_irreps = hidden_irreps
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.radial_MLP = list(radial_MLP)
        self._common_setup()
        self._setup()

    def _common_setup(self):
        """Build the convolution path shared by all interaction variants.

        Constructs ``linear_up``, the ``uvu`` convolution tensor product
        ``conv_tp`` with its radial-MLP weight generator ``conv_tp_weights``,
        the output ``linear`` map, and the ``reshape`` module. Sets
        ``irreps_out`` to ``target_irreps``.
        """
        self.linear_up = EquivariantLinear(self.node_feats_irreps, self.node_feats_irreps,
                                           internal_weights=True, shared_weights=True)
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.node_feats_irreps, self.edge_attrs_irreps, self.target_irreps
        )
        self.conv_tp = ConvTensorProduct(
            self.node_feats_irreps, self.edge_attrs_irreps, irreps_mid,
            instructions=instructions, shared_weights=False, internal_weights=False,
        )
        self.conv_tp_weights = RadialNet(
            [self.edge_feats_irreps.num_irreps] + self.radial_MLP + [self.conv_tp.weight_numel],
            F.silu,
        )
        self.irreps_out = self.target_irreps
        self.linear = EquivariantLinear(irreps_mid, self.irreps_out,
                                        internal_weights=True, shared_weights=True)
        self.reshape = _ReshapeIrreps(self.irreps_out)
        self.message_block = "auto"
        # numbers per edge of the unblocked message passes from this interaction on (_plan_message_memory)
        self.message_need = 2 * self.conv_tp.weight_numel + sum(self.radial_MLP)

    def _messages(self, feats: Tensor, edge_attrs: Tensor, edge_feats: Tensor, edge_index: Tensor,
                  n_atoms: int) -> Tensor:
        """The convolution's node sums, with the per-edge weights of the radial network (on the
        fast path in the kernel's column order); in blocks of edges where
        :func:`set_message_blocks` or the free memory asks for it, and once per bond where the
        model paired the edges."""
        if not torch.jit.is_scripting():
            return self._messages_eager(feats, edge_attrs, edge_feats, edge_index, n_atoms)
        w_index, w_scale = self.conv_tp.weight_map(edge_feats)
        radial_w = self.conv_tp_weights(edge_feats, w_index, w_scale)
        return self.conv_tp.conv(feats, edge_attrs, radial_w, edge_index, n_atoms,
                                 weights_mapped=w_scale is not None)

    @torch.jit.unused
    def _output_fast(self, pooled: Tensor, scale: float, divisor: Optional[Tensor],
                     node_attrs: Optional[Tensor]) -> Optional[Tensor]:
        """The block's reshaped output from the fast linear maps, ``None`` when they are off: the
        linear map (``scale`` folded into it, then ``divisor``) and, given ``node_attrs``, the
        self-connection, both written component-major, so that the ``(N, mul, dim)`` output is a
        view of the layout the symmetric contraction's kernel reads."""
        if not (isinstance(self.linear, EquivariantLinear) and self.linear.fast_active
                and len({mul for mul, _ in self.irreps_out}) == 1
                and (node_attrs is None or self.skip_tp.fast_active)):
            return None
        out = self.linear.scaled_ir_mul(pooled, scale)
        if divisor is not None:
            out = out / divisor
        if node_attrs is not None:
            out = self.skip_tp.ir_mul(out, node_attrs)
        return out.view(out.shape[0], -1, self.irreps_out[0].mul).transpose(1, 2)

    @torch.jit.unused
    def _messages_eager(self, feats: Tensor, edge_attrs: Tensor, edge_feats: Tensor, edge_index: Tensor,
                        n_atoms: int) -> Tensor:
        pairs = self.__dict__.get("_edge_pairs")
        if pairs is not None and not self._pairs_fit(edge_feats):
            pairs = None
        block = 0 if pairs is not None else self._message_block_size(edge_feats)
        if block > 0:
            return self._messages_blocked(feats, edge_attrs, edge_feats, edge_index, n_atoms, block)
        weight_index: Optional[Tensor] = None
        if pairs is not None:
            # the two directions of a bond have the same radial features: the radial network runs once
            # per bond, and the kernel reads each edge's weights from its bond's row
            rows, weight_index = pairs
            edge_feats = edge_feats.index_select(0, rows)
        w_index, w_scale = self.conv_tp.weight_map(edge_feats)
        radial_w = self.conv_tp_weights(edge_feats, w_index, w_scale)
        return self.conv_tp.conv(feats, edge_attrs, radial_w, edge_index, n_atoms,
                                 weights_mapped=w_scale is not None, weight_index=weight_index)

    @torch.jit.unused
    def _pairs_fit(self, edge_feats: Tensor) -> bool:
        """Whether the edges read their weights by bond: inside the fast kernel, in one pass, and with
        the kernel's index buffers (outside PyTorch's memory pool) in the device's free memory."""
        if not self.conv_tp.indexes_weights(edge_feats):
            return False
        if self._message_block_size(edge_feats, PAIR_GRADIENT * self.conv_tp.weight_numel):
            return False
        return (not edge_feats.is_cuda
                or torch.cuda.mem_get_info(edge_feats.device)[0] >= int(edge_feats.shape[0]) * PAIR_INDEX_BYTES)

    @torch.jit.unused
    def _message_block_size(self, edge_feats: Tensor, extra: float = 0.0) -> int:
        """Edges per block of the message pass, ``0`` for one pass over all edges; ``extra`` numbers
        per edge come on top of the message passes' own."""
        setting = self.message_block
        n_edges = int(edge_feats.shape[0])
        if setting == "off":
            return 0
        if setting != "auto":
            size = int(setting)
            return size if size < n_edges else 0
        if self.training or not edge_feats.is_cuda:
            return 0
        size = edge_feats.element_size()
        weights = n_edges * self.conv_tp.weight_numel * size
        workspace = n_edges * KERNEL_WORKSPACE_BYTES
        device = edge_feats.device
        # the workspace comes from the device's memory outside the pool, which the pool's cache cannot serve
        unpooled = torch.cuda.mem_get_info(device)[0]
        free = unpooled + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if workspace <= unpooled and (
                n_edges * (self.message_need + extra) * size * MESSAGE_BLOCK_MARGIN + workspace <= free
                or weights * MESSAGE_BLOCK_HEADROOM + workspace <= free):
            return 0
        return max(MIN_MESSAGE_BLOCK, int(free / (MESSAGE_BLOCK_SHARE * self.conv_tp.weight_numel * size)))

    @torch.jit.unused
    def _messages_blocked(self, feats: Tensor, edge_attrs: Tensor, edge_feats: Tensor,
                          edge_index: Tensor, n_atoms: int, block: int) -> Tensor:
        """The message pass in blocks of edges, each block's weights recomputed in the backward,
        so that the weights of all edges are never held at once. In training mode the blocks keep
        their weights: a recomputed block does not survive the second backward of a force loss."""
        w_index, w_scale = self.conv_tp.weight_map(edge_feats)

        def weights(e: Tensor) -> Tensor:
            return self.conv_tp_weights(e, w_index, w_scale)

        return self.conv_tp.conv_blocks(feats, edge_attrs, edge_feats, edge_index, n_atoms, block, weights,
                                        weights_mapped=w_scale is not None,
                                        recompute=torch.is_grad_enabled() and not self.training)


class RealAgnosticInteractionBlock(_InteractionBase):
    """Non-residual interaction: the skip connection is applied to the message.

    A :class:`_InteractionBase` whose ``skip_tp`` mixes the aggregated,
    normalised message with the node element attributes (so the self-connection
    acts on the *message* rather than the input features). Returns ``None`` in
    place of a separate self-connection.
    """

    def _setup(self):
        """Build the skip tensor product acting on the output message."""
        self.skip_tp = SpeciesTensorProduct(
            self.irreps_out, self.node_attrs_irreps, self.irreps_out
        )

    def forward(self, node_attrs: Tensor, node_feats: Tensor, edge_attrs: Tensor,
                edge_feats: Tensor, edge_index: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute one message-passing update (non-residual variant).

        Parameters
        ----------
        node_attrs : torch.Tensor
            Per-node one-hot element attributes.
        node_feats : torch.Tensor
            Incoming node features, shape ``(num_nodes, node_feats_irreps.dim)``.
        edge_attrs : torch.Tensor
            Edge spherical-harmonic attributes.
        edge_feats : torch.Tensor
            Scalar radial edge features feeding the radial MLP.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)`` (``[senders, receivers]``).

        Returns
        -------
        tuple of (torch.Tensor, None)
            The reshaped message features and ``None`` (no separate
            self-connection for the non-residual block).
        """
        n_atoms = node_feats.shape[0]
        feats = self.linear_up(node_feats)
        pooled = self._messages(feats, edge_attrs, edge_feats, edge_index, n_atoms)
        if not torch.jit.is_scripting():
            fused = self._output_fast(pooled, 1.0 / self.avg_num_neighbors, None, node_attrs)
            if fused is not None:
                return fused, None
        pooled = self.linear(pooled) / self.avg_num_neighbors
        # the self-connection acts on the aggregated message here, not the input
        pooled = self.skip_tp(pooled, node_attrs)
        return self.reshape(pooled), None


class RealAgnosticResidualInteractionBlock(_InteractionBase):
    """Residual interaction: self-connection computed from the *input* features.

    A :class:`_InteractionBase` whose ``skip_tp`` builds a self-connection from
    the *input* node features and element attributes. That self-connection is
    returned alongside the message so the downstream product basis can add it as
    a residual.
    """

    def _setup(self):
        """Build the skip tensor product acting on the input node features."""
        self.skip_tp = SpeciesTensorProduct(
            self.node_feats_irreps, self.node_attrs_irreps, self.hidden_irreps
        )

    def forward(self, node_attrs: Tensor, node_feats: Tensor, edge_attrs: Tensor,
                edge_feats: Tensor, edge_index: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute one message-passing update (residual variant).

        Parameters
        ----------
        node_attrs : torch.Tensor
            Per-node one-hot element attributes.
        node_feats : torch.Tensor
            Incoming node features, shape ``(num_nodes, node_feats_irreps.dim)``.
        edge_attrs : torch.Tensor
            Edge spherical-harmonic attributes.
        edge_feats : torch.Tensor
            Scalar radial edge features feeding the radial MLP.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)`` (``[senders, receivers]``).

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The reshaped message features and the self-connection ``sc``
            computed from the input features (to be added as a residual).
        """
        n_atoms = node_feats.shape[0]
        # self-connection from the raw input features, returned for the
        # product basis to add downstream
        residual = self.skip_tp(node_feats, node_attrs)
        feats = self.linear_up(node_feats)
        pooled = self._messages(feats, edge_attrs, edge_feats, edge_index, n_atoms)
        if not torch.jit.is_scripting():
            fused = self._output_fast(pooled, 1.0 / self.avg_num_neighbors, None, None)
            if fused is not None:
                return fused, residual
        pooled = self.linear(pooled) / self.avg_num_neighbors
        return self.reshape(pooled), residual


class RealAgnosticDensityInteractionBlock(RealAgnosticInteractionBlock):
    """Non-residual interaction with learned density normalization.

    Identical to :class:`RealAgnosticInteractionBlock` except that the
    aggregated message is divided by ``1 + rho_i`` -- a learned, per-node
    neighbor density ``rho_i = sum_j tanh(d(e_ij)^2)`` built from the radial
    edge features -- instead of the global ``avg_num_neighbors`` constant.
    This is the interaction of the MACE-MP "density" foundation generation
    (0b2 / 0b3 / MPA-0 / OMAT-0 / MATPES).
    """

    def _setup(self):
        """Add the per-edge density network to the non-residual setup."""
        super()._setup()
        self.density_fn = e3nn_nn.FullyConnectedNet(
            [self.edge_feats_irreps.num_irreps, 1], F.silu)

    def forward(self, node_attrs: Tensor, node_feats: Tensor, edge_attrs: Tensor,
                edge_feats: Tensor, edge_index: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute one density-normalized update (non-residual variant).

        Parameters
        ----------
        node_attrs : torch.Tensor
            Per-node one-hot element attributes.
        node_feats : torch.Tensor
            Incoming node features, shape ``(num_nodes, node_feats_irreps.dim)``.
        edge_attrs : torch.Tensor
            Edge spherical-harmonic attributes.
        edge_feats : torch.Tensor
            Scalar radial edge features feeding the radial MLP.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)`` (``[senders, receivers]``).

        Returns
        -------
        tuple of (torch.Tensor, None)
            The reshaped message features and ``None`` (no separate
            self-connection for the non-residual block).
        """
        n_atoms = node_feats.shape[0]
        feats = self.linear_up(node_feats)
        density = scatter_sum(torch.tanh(self.density_fn(edge_feats) ** 2),
                              edge_index[1], n_atoms)
        pooled = self._messages(feats, edge_attrs, edge_feats, edge_index, n_atoms)
        if not torch.jit.is_scripting():
            fused = self._output_fast(pooled, 1.0, density + 1.0, node_attrs)
            if fused is not None:
                return fused, None
        pooled = self.linear(pooled) / (density + 1.0)
        # the self-connection acts on the aggregated message here, not the input
        pooled = self.skip_tp(pooled, node_attrs)
        return self.reshape(pooled), None


class RealAgnosticDensityResidualInteractionBlock(RealAgnosticResidualInteractionBlock):
    """Residual interaction with learned density normalization.

    Identical to :class:`RealAgnosticResidualInteractionBlock` except for the
    ``1 + rho_i`` message normalization of
    :class:`RealAgnosticDensityInteractionBlock`.
    """

    def _setup(self):
        """Add the per-edge density network to the residual setup."""
        super()._setup()
        self.density_fn = e3nn_nn.FullyConnectedNet(
            [self.edge_feats_irreps.num_irreps, 1], F.silu)

    def forward(self, node_attrs: Tensor, node_feats: Tensor, edge_attrs: Tensor,
                edge_feats: Tensor, edge_index: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute one density-normalized update (residual variant).

        Parameters
        ----------
        node_attrs : torch.Tensor
            Per-node one-hot element attributes.
        node_feats : torch.Tensor
            Incoming node features, shape ``(num_nodes, node_feats_irreps.dim)``.
        edge_attrs : torch.Tensor
            Edge spherical-harmonic attributes.
        edge_feats : torch.Tensor
            Scalar radial edge features feeding the radial MLP.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)`` (``[senders, receivers]``).

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The reshaped message features and the self-connection ``sc``
            computed from the input features (to be added as a residual).
        """
        n_atoms = node_feats.shape[0]
        residual = self.skip_tp(node_feats, node_attrs)
        feats = self.linear_up(node_feats)
        density = scatter_sum(torch.tanh(self.density_fn(edge_feats) ** 2),
                              edge_index[1], n_atoms)
        pooled = self._messages(feats, edge_attrs, edge_feats, edge_index, n_atoms)
        if not torch.jit.is_scripting():
            fused = self._output_fast(pooled, 1.0, density + 1.0, None)
            if fused is not None:
                return fused, residual
        pooled = self.linear(pooled) / (density + 1.0)
        return self.reshape(pooled), residual


class _ScaleShift(nn.Module):
    """Affine rescaling of the per-atom interaction energy.

    Implements the upstream ``ScaleShiftMACE`` convention: the *interaction*
    energy (readouts plus pair repulsion, everything except the per-element
    reference ``atom_ref``) is mapped through ``scale * x + shift``, where
    ``scale`` is typically the force RMS of the training set and ``shift``
    the mean interaction energy per atom. Both are registered buffers (named
    as upstream, so checkpoint values carry over); the defaults ``(1, 0)``
    are the identity, which recovers the plain MACE energy expression.

    Parameters
    ----------
    scale, shift : float, optional
        The affine constants, by default 1.0 and 0.0.
    """

    def __init__(self, scale: float = 1.0, shift: float = 0.0):
        super().__init__()
        register_constant(self, "scale", float(scale))
        register_constant(self, "shift", float(shift))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints written before this block existed carry no
        # ``scale``/``shift``; they were trained with the identity, so a
        # missing pair loads as the values the module was built with
        # instead of failing a strict load
        missing = [n for n in ("scale", "shift") if prefix + n not in state_dict]
        for name in missing:
            state_dict[prefix + name] = getattr(self, name).detach().clone()
        if missing:
            logging.getLogger(__name__).info(
                "checkpoint has no %s%s: keeping scale=%g, shift=%g", prefix,
                "/".join(missing), float(self.scale), float(self.shift))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``scale * x + shift`` elementwise.

        Parameters
        ----------
        x : torch.Tensor
            Per-atom interaction energies.

        Returns
        -------
        torch.Tensor
            The rescaled energies.
        """
        return self.scale * x + self.shift


class _LinearReadout(nn.Module):
    """Linear equivariant readout mapping node features to a scalar output.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Irreps of the input node features.
    irrep_out : e3nn.o3.Irreps, optional
        Output irreps, by default a single scalar ``"1x0e"`` (per-node energy).
    """

    def __init__(self, irreps_in: o3.Irreps, irrep_out: o3.Irreps = o3.Irreps("1x0e")):
        super().__init__()
        self.linear = o3.Linear(irreps_in, irrep_out)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the linear readout.

        Parameters
        ----------
        x : torch.Tensor
            Input node features.

        Returns
        -------
        torch.Tensor
            The linear projection onto ``irrep_out``.
        """
        return self.linear(x)


class _NonLinearReadout(nn.Module):
    """Gated non-linear equivariant readout (linear -> gate -> linear).

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Irreps of the input node features.
    MLP_irreps : e3nn.o3.Irreps
        Hidden irreps of the readout MLP.
    gate : callable
        Scalar activation applied (second-moment normalized, exactly as
        :class:`e3nn.nn.Activation` would) between the two linear layers.
    irrep_out : e3nn.o3.Irreps, optional
        Output irreps, by default a single scalar ``"1x0e"`` (per-node energy).
    """

    def __init__(self, irreps_in: o3.Irreps, MLP_irreps: o3.Irreps, gate,
                 irrep_out: o3.Irreps = o3.Irreps("1x0e")):
        super().__init__()
        self.linear_1 = o3.Linear(irreps_in, MLP_irreps)
        self.non_linearity = _ScalarActivation(MLP_irreps, gate)
        self.linear_2 = o3.Linear(MLP_irreps, irrep_out)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the gated non-linear readout.

        Parameters
        ----------
        x : torch.Tensor
            Input node features.

        Returns
        -------
        torch.Tensor
            The projection onto ``irrep_out`` after the gated non-linearity.
        """
        return self.linear_2(self.non_linearity(self.linear_1(x)))


class _ZBLPairRepulsion(nn.Module):
    """Ziegler-Biersack-Littmark short-range repulsion with a polynomial cutoff.

    A screened-Coulomb pairwise repulsion between atoms, summed per receiving
    node and multiplied by a smooth polynomial envelope that goes to zero at the
    covalent-radii sum. Requires ``ase`` for element data.

    Parameters
    ----------
    p : int, optional
        Degree of the polynomial cutoff envelope, by default 6.

    Attributes
    ----------
    c : torch.Tensor
        The four ZBL universal screening coefficients.
    p : torch.Tensor
        The polynomial cutoff degree (integer buffer).
    covalent_radii : torch.Tensor
        Per-element covalent radii (from :mod:`ase.data`) used for the cutoff.

    Raises
    ------
    ImportError
        If ``ase`` is not installed.
    """

    def __init__(self, p: int = 6):
        super().__init__()
        try:
            import ase.data
        except ModuleNotFoundError as e:  # pragma: no cover
            raise ImportError('pair_repulsion needs ase: pip install "xnn[ase]"') from e
        register_constant(self, "c", [0.1818, 0.5099, 0.2802, 0.02817])
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        register_constant(self, "covalent_radii", ase.data.covalent_radii)
        # the universal screening-length constants, as buffers (upstream
        # layout) so trained checkpoint values carry over
        register_constant(self, "a_exp", 0.300)
        register_constant(self, "a_prefactor", 0.4543)

    @staticmethod
    def _envelope(x: Tensor, r_max: Tensor, p: Tensor) -> Tensor:
        """Smooth polynomial cutoff envelope, zero for ``x >= r_max``.

        Parameters
        ----------
        x : torch.Tensor
            Pairwise distances.
        r_max : torch.Tensor
            Per-pair cutoff radius (the covalent-radii sum).
        p : torch.Tensor
            Polynomial degree.

        Returns
        -------
        torch.Tensor
            The envelope value, masked to zero where ``x >= r_max``.
        """
        s = x / r_max
        a0 = (p + 1.0) * (p + 2.0) / 2.0
        a1 = p * (p + 2.0)
        a2 = p * (p + 1.0) / 2.0
        smooth = 1.0 - a0 * s**p + a1 * s ** (p + 1) - a2 * s ** (p + 2)
        return smooth * (x < r_max)

    def forward(self, lengths: Tensor, atomic_numbers: Tensor, edge_index: Tensor,
                num_nodes: int) -> Tensor:
        """Compute the per-node ZBL pair-repulsion energy.

        Parameters
        ----------
        lengths : torch.Tensor
            Edge lengths of shape ``(E, 1)``.
        atomic_numbers : torch.Tensor
            Per-node atomic numbers ``Z``.
        edge_index : torch.Tensor
            Edge index of shape ``(2, E)`` (``[senders, receivers]``).
        num_nodes : int
            Number of nodes to scatter the pair energies onto.

        Returns
        -------
        torch.Tensor
            Per-node repulsion energy of shape ``(num_nodes,)``.
        """
        r = lengths  # (E, 1)
        z_src = atomic_numbers[edge_index[0]].to(torch.int64).unsqueeze(-1)
        z_dst = atomic_numbers[edge_index[1]].to(torch.int64).unsqueeze(-1)
        # ZBL universal screening length (angstrom) and screening function
        screen_len = self.a_prefactor * 0.529 / (
            torch.pow(z_src, self.a_exp) + torch.pow(z_dst, self.a_exp))
        d = r / screen_len
        screening = (self.c[0] * torch.exp(-3.2 * d) + self.c[1] * torch.exp(-0.9423 * d)
                     + self.c[2] * torch.exp(-0.4028 * d) + self.c[3] * torch.exp(-0.2016 * d))
        pair_energy = (14.3996 * z_src * z_dst) / r * screening
        r_cut = self.covalent_radii[z_src] + self.covalent_radii[z_dst]
        # halve the double-counted pair sum and taper it to zero at r_cut
        pair_energy = 0.5 * pair_energy * self._envelope(r, r_cut, self.p)
        return scatter_sum(pair_energy, edge_index[1], num_nodes).squeeze(-1)


INTERACTIONS = {
    "RealAgnosticInteractionBlock": RealAgnosticInteractionBlock,
    "RealAgnosticResidualInteractionBlock": RealAgnosticResidualInteractionBlock,
    "RealAgnosticDensityInteractionBlock": RealAgnosticDensityInteractionBlock,
    "RealAgnosticDensityResidualInteractionBlock":
        RealAgnosticDensityResidualInteractionBlock,
}
# GATES is the shared SCALAR_ACTIVATIONS registry (imported above): the gate
# options by their upstream spellings (silu/tanh/abs/ssp/None).


# The MACE model
@register_model("mace")
class MACE(EquivariantGNN):
    """Faithful MACE with a flexible number of interaction layers (T = 0..N).

    Subclasses :class:`~xnn.gnn.models.base.EquivariantGNN`, inheriting species
    bookkeeping, the per-element reference energy ``atom_ref``, and the
    :class:`~xnn.gnn.featurizers.SphericalHarmonicEdgeEmbedding` edge
    featurizer, and adds the MACE-specific interaction blocks and the learned
    symmetric-contraction product basis. The number of message-passing layers
    ``T = num_interactions`` is fully flexible (``T = 0`` gives a pure
    ``atom_ref``/pair-repulsion baseline).

    Parameters
    ----------
    species : list of int
        Atomic numbers of the elements the model supports.
    cutoff : float, optional
        Radial cutoff distance ``r_max`` in angstrom, by default 4.0.
    max_ell : int, optional
        Maximum degree ``l`` of the spherical-harmonic edge attributes, by
        default 3.
    max_L : int, optional
        Maximum output irrep order ``L`` of the hidden node features, by
        default 0 (invariant features only).
    num_channels : int, optional
        Number of feature channels (multiplicity) in the hidden irreps, by
        default 32.
    n_rbf : int, optional
        Number of radial basis functions, by default 8.
    num_interactions : int, optional
        Number of message-passing layers ``T``, by default 2. Must be ``>= 0``.
    correlation : int or list of int, optional
        Correlation order (body order minus one) of the symmetric contraction,
        by default 3. An int is broadcast across all interactions.
    MLP_irreps : str, optional
        Hidden irreps of the final non-linear readout MLP, by default
        ``"16x0e"``.
    radial_MLP : list of int or None, optional
        Hidden layer widths of the radial MLP producing tensor-product weights.
        ``None`` defaults to ``[64, 64, 64]``.
    interaction : str, optional
        Interaction-block class name for layers after the first, by default
        ``"RealAgnosticResidualInteractionBlock"``.
    interaction_first : str, optional
        Interaction-block class name for the first layer, by default
        ``"RealAgnosticResidualInteractionBlock"``.
    gate : str or None, optional
        Name of the scalar gate activation for the non-linear readout, by
        default ``"silu"``.
    avg_num_neighbors : float, optional
        Average neighbour count used to normalise messages, by default 1.0.
    hidden_irreps : str or None, optional
        Explicit hidden irreps. ``None`` derives them from ``num_channels`` and
        ``max_L``.
    num_cutoff_basis : int, optional
        Polynomial cutoff degree ``p`` for the edge envelope (and ZBL), by
        default 5.
    radial_type : str, optional
        Radial basis type (``"bessel"`` or ``"gaussian"``), by default
        ``"bessel"``.
    distance_transform : str, optional
        Chemistry-aware warp of the distance fed to the radial basis (the
        cutoff envelope always sees the raw distance): ``"None"`` (default),
        ``"Agnesi"`` or ``"Soft"`` (see
        :mod:`xnn.gnn.featurizers.radial`; ``"Agnesi"`` is what the
        MACE-MP-0b and later foundation models use).
    pair_repulsion : bool, optional
        If ``True``, add a :class:`_ZBLPairRepulsion` short-range term, by
        default ``False``.
    atomic_energies : torch.Tensor or None, optional
        Per-element reference energies (``E0s``) used to initialise
        ``atom_ref``.
    scale, shift : float, optional
        Affine rescaling of the per-atom *interaction* energy (readouts plus
        pair repulsion), ``E_i = E0_i + scale * E_int,i + shift`` -- the
        upstream ``ScaleShiftMACE`` convention. The defaults (1, 0) recover
        the plain MACE energy expression, so one class covers both upstream
        variants.
    rbf_prefactor : float or None, optional
        Normalization of the Bessel radial basis. ``None`` (default) uses the
        MACE value ``sqrt(2 / cutoff)``. A converted foundation checkpoint
        passes its stored value, which a float32 checkpoint has quantized,
        so a model rebuilt from its config reproduces the conversion
        exactly.

    Raises
    ------
    ValueError
        If ``num_interactions`` is negative.
    NotImplementedError
        If ``distance_transform`` is not one of the supported options.
    """

    # one readout head = the per-layer readouts, the reference energies and
    # the interaction-energy scale/shift (see MultiHead)
    head_modules = ("readouts", "atom_ref", "scale_shift")
    refreshes_ghosts = True

    pair_repulsion: Final[bool]

    def __init__(
        self,
        species: List[int],
        cutoff: float = 4.0,
        max_ell: int = 3,
        max_L: int = 0,
        num_channels: int = 32,
        n_rbf: int = 8,
        num_interactions: int = 2,
        correlation: Union[int, List[int]] = 3,
        MLP_irreps: str = "16x0e",
        radial_MLP: Optional[List[int]] = None,
        interaction: str = "RealAgnosticResidualInteractionBlock",
        interaction_first: str = "RealAgnosticResidualInteractionBlock",
        gate: Optional[str] = "silu",
        avg_num_neighbors: float = 1.0,
        hidden_irreps: Optional[str] = None,
        num_cutoff_basis: int = 5,
        radial_type: str = "bessel",
        distance_transform: str = "None",
        pair_repulsion: bool = False,
        atomic_energies: Optional[Tensor] = None,
        scale: float = 1.0,
        shift: float = 0.0,
        rbf_prefactor: Optional[float] = None,
    ):
        if num_interactions < 0:
            raise ValueError("num_interactions (T) must be >= 0")
        if distance_transform not in DISTANCE_TRANSFORMS:
            raise NotImplementedError(
                f"distance_transform={distance_transform!r} is not supported; "
                f"options: {[k for k in DISTANCE_TRANSFORMS if k]}"
            )
        # EquivariantGNN gives species/z_to_index/node_attr/atom_ref/edge_feat/
        # irreps_sh; the featurizer uses MACE's cutoff degree + radial type.
        super().__init__(species, cutoff, l_max=max_ell, n_rbf=n_rbf,
                         p=num_cutoff_basis, radial_type=radial_type)
        if atomic_energies is not None:  # per-element reference energy (E0s)
            self.set_atomic_energies(atomic_energies)
        self.distance_transform = DISTANCE_TRANSFORMS[distance_transform]()
        # the eager evaluation makes the radial weights once per bond (edge_pairs)
        self.pair_edges = True
        self.scale_shift = _ScaleShift(scale, shift)
        if rbf_prefactor is not None and radial_type == "bessel":
            self.edge_feat.rbf.norm = float(rbf_prefactor)

        num_elements = len(self.species)
        hid = (o3.Irreps(hidden_irreps) if hidden_irreps is not None
               else _hidden_irreps(num_channels, max_L))
        MLP_irreps = o3.Irreps(MLP_irreps)
        radial_MLP = list(radial_MLP) if radial_MLP is not None else [64, 64, 64]
        if isinstance(correlation, int):
            correlation = [correlation] * max(num_interactions, 1)
        gate_fn = GATES[gate]
        inter_cls = INTERACTIONS[interaction]
        inter_cls_first = INTERACTIONS[interaction_first]

        num_features = hid.count(o3.Irrep(0, 1))
        node_feats_irreps = o3.Irreps([(num_features, (0, 1))])
        # invariant (l=0) channels per layer, concatenated across layers (for
        # e.g. LES latent charges); with T=0 the species embedding itself
        self._n_scalar_features = num_features
        self.node_feature_dim = num_features * max(1, num_interactions)
        sh_irreps = self.irreps_sh                                  # spherical_harmonics(max_ell)
        interaction_irreps = _hidden_irreps(num_features, max_ell)  # C copies of SH(max_ell)
        edge_feats_irreps = o3.Irreps(f"{n_rbf}x0e")

        self.node_embedding = o3.Linear(self.node_attr_irreps, node_feats_irreps)
        self.pair_repulsion = bool(pair_repulsion)
        if pair_repulsion:
            self.pair_repulsion_fn = _ZBLPairRepulsion(p=num_cutoff_basis)

        self.interactions = nn.ModuleList()
        self.products = nn.ModuleList()
        self.readouts = nn.ModuleList()

        if num_interactions >= 1:
            hidden_out = o3.Irreps(str(hid[0])) if num_interactions == 1 else hid
            self.interactions.append(inter_cls_first(
                self.node_attr_irreps, node_feats_irreps, sh_irreps, edge_feats_irreps,
                interaction_irreps, hidden_out, avg_num_neighbors, radial_MLP,
            ))
            self.products.append(_EquivariantProductBasis(
                interaction_irreps, hidden_out, correlation[0], num_elements,
                use_sc="Residual" in interaction_first,
            ))
            self.readouts.append(_LinearReadout(hidden_out))

            for i in range(num_interactions - 1):
                last = i == num_interactions - 2
                hidden_out = o3.Irreps(str(hid[0])) if last else hid
                self.interactions.append(inter_cls(
                    self.node_attr_irreps, hid, sh_irreps, edge_feats_irreps,
                    interaction_irreps, hidden_out, avg_num_neighbors, radial_MLP,
                ))
                self.products.append(_EquivariantProductBasis(
                    interaction_irreps, hidden_out, correlation[i + 1], num_elements, use_sc=True,
                ))
                self.readouts.append(
                    _NonLinearReadout(hidden_out, MLP_irreps, gate_fn) if last
                    else _LinearReadout(hid)
                )
        _plan_message_memory(self.interactions)

    @torch.jit.export
    def node_features_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                             edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible core: tensors in, features + energies out.

        The single implementation reused by :meth:`node_energy` (the deploy
        entry point) and :meth:`forward`, so it must avoid the
        :class:`~xnn.common.data.AtomicGraph` dataclass and any Python-only
        constructs. Accumulates the *interaction* energy -- the optional ZBL
        pair-repulsion term plus one readout per round of interaction +
        product basis -- maps it through ``scale_shift`` (identity unless
        constructed with ``scale``/``shift``, the ``ScaleShiftMACE``
        convention) and adds the per-element reference energy. The radial
        basis sees the (optionally ``distance_transform``-warped) distance
        while the cutoff envelope always sees the raw one. The invariant
        (``l = 0``) channels of every layer's node features are collected
        alongside (what :class:`~xnn.common.models.les.LatentEwald`
        consumes).

        Parameters
        ----------
        atomic_numbers : torch.Tensor
            Per-atom atomic numbers, shape ``(N,)``.
        edge_index : torch.Tensor
            Edge index of shape ``(2, E)``; row 0 is the source (neighbour) and
            row 1 the destination (centre) node of each edge.
        edge_vec : torch.Tensor
            Edge displacement vectors, shape ``(E, 3)`` (already accounting for
            any periodic cell shifts).

        Returns
        -------
        tuple of torch.Tensor
            The concatenated invariant node features
            ``(N, node_feature_dim)`` and the per-atom energy ``(N,)``.
        """
        if not torch.jit.is_scripting():
            self._select_fast(int(edge_index.shape[1]), edge_vec)
        node_attrs = self.node_attr(atomic_numbers)
        e0 = self.atom_ref(atomic_numbers).squeeze(-1)
        num_nodes = atomic_numbers.shape[0]
        # the cutoff envelope acts on the raw distance; the radial basis on
        # the (optionally chemistry-warped) one -- the upstream convention
        lengths = torch.linalg.norm(edge_vec, dim=-1)
        edge_sh = self.edge_feat.sph(edge_vec)
        r_basis = self.distance_transform(lengths, atomic_numbers, edge_index)
        edge_radial = self.edge_feat.rbf(r_basis) \
            * self.edge_feat.envelope(lengths)[:, None]

        inter_energy = self._network_like.new_zeros(num_nodes)
        if self.pair_repulsion:
            inter_energy = inter_energy + self.pair_repulsion_fn(
                lengths[:, None], atomic_numbers, edge_index, num_nodes,
            )

        node_feats = self.node_embedding(node_attrs)
        if not torch.jit.is_scripting():
            self._pair_edges(edge_index, edge_vec, edge_radial)
        feats_list: List[Tensor] = []
        first = True
        for interaction, product, readout in zip(
            self.interactions, self.products, self.readouts
        ):
            if not first:
                node_feats = refresh_ghosts(node_feats)
            first = False
            node_feats, sc = interaction(
                node_attrs, node_feats, edge_sh, edge_radial, edge_index
            )
            node_feats = product(node_feats, sc, node_attrs)
            inter_energy = inter_energy + readout(node_feats).squeeze(-1)
            # scalar (l=0) channels come first in the e3nn irreps layout
            feats_list.append(node_feats[:, :self._n_scalar_features])
        if len(feats_list) == 0:
            feats_list.append(node_feats)
        features = torch.cat(feats_list, dim=-1)

        node_energy = add_energies(self.scale_shift(inter_energy), e0)
        if not torch.jit.is_scripting():
            self._pair_edges(None, None, None)
        return features, node_energy

    @torch.jit.unused
    def _pair_edges(self, edge_index: Optional[Tensor], edge_vec: Optional[Tensor],
                    edge_radial: Optional[Tensor]) -> None:
        """Hand the interactions the bonds of these edges (:func:`~xnn.gnn.fast.conv.edge_pairs`)
        in evaluation, when there are enough edges, every edge has its reverse, a message pass reads
        its weights by bond (``_pairs_fit``), and no CUDA graph is being prepared (the pairing reads
        its check on the host); with ``None``, take them back."""
        pairs = None
        if (edge_index is not None and edge_vec is not None and edge_radial is not None
                and self.pair_edges and not self.training and len(self.interactions) > 0
                and int(edge_index.shape[1]) >= EDGE_PAIRS_MIN_EDGES and not preparing_capture()
                and not (edge_vec.is_cuda and torch.cuda.is_current_stream_capturing())
                and any(block._pairs_fit(edge_radial) for block in self.interactions)):
            pairs = edge_pairs(edge_index, edge_vec)
        for block in self.interactions:
            block.__dict__["_edge_pairs"] = pairs

    @torch.jit.export
    def node_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                    edge_vec: Tensor) -> Tensor:
        """Per-atom energy, shape ``(N,)`` (thin wrapper over
        :meth:`node_features_energy`; the deploy wrappers call this)."""
        out = self.node_features_energy(atomic_numbers, edge_index, edge_vec)
        return out[1]

    def index_planner(self):
        """The planner of a captured evaluation or training step: MACE needs nothing beyond its
        edges (:class:`~xnn.common.train.graphed.NoIndexPlanner`)."""
        from xnn.common.train.graphed import NoIndexPlanner
        return NoIndexPlanner()

    def receptive_field(self) -> float:
        """The distance (Angstrom) beyond which atoms no longer change an atom's
        energy: one cutoff per interaction."""
        return len(self.interactions) * float(self.cutoff)

    @torch.jit.ignore
    def forward(self, data: AtomicGraph) -> dict[str, Tensor]:
        """Predict per-node and total energy for an atomic graph.

        Thin wrapper over :meth:`node_energy` (the scriptable tensor core):
        builds the edge displacement vectors from the graph and aggregates the
        per-node energies to a per-structure total.

        Parameters
        ----------
        data : xnn.common.data.AtomicGraph
            The input atomic graph (atomic numbers, edge index, positions, ...).

        Returns
        -------
        dict of str to torch.Tensor
            ``"node_energy"`` (per-node energies) and ``"energy"`` (per-structure
            total energy).
        """
        edge_vec = data.edge_vectors()
        features, node_energy = self.node_features_energy(
            data.atomic_numbers, data.edge_index, edge_vec)
        energy = self.aggregate_energy(node_energy, data)
        return {"node_energy": node_energy, "energy": energy,
                "node_features": features}

    @classmethod
    def from_config(cls, cfg) -> "MACE":
        """Construct a :class:`MACE` from a core model config.

        Reads the MACE-specific hyper-parameters from ``cfg.extra`` (falling
        back to defaults) and the shared fields from ``cfg`` directly. Only the
        xnn canonical key names are read here; upstream MACE-CLI spellings
        (``r_max``, ``num_radial_basis``, ``atomic_numbers``, ``E0s``, ...) are
        translated to these names at config-load time by
        :mod:`xnn.common.config.translate`. Values copied from an upstream
        yaml are coerced: ``species`` accepts a ``"[1, 6, 8]"`` string,
        ``radial_MLP`` a ``"[64, 64, 64]"`` string, and ``atomic_energies``
        (MACE ``E0s``) a list aligned with ``species``, a ``{Z: E0}`` dict, or
        the string form of either.

        Alternatively, ``extra["foundation"]`` names (or points to) a
        pretrained MACE foundation checkpoint: the model is then built by
        :meth:`from_foundation` (optionally with ``extra["head"]`` and
        ``extra["dtype"]``) and every architecture key is taken from the
        checkpoint instead of the config.

        Parameters
        ----------
        cfg : xnn.common.config.schema.ModelConfig
            The core model config, whose ``extra`` dict carries the MACE
            architecture options.

        Returns
        -------
        MACE
            The instantiated model.
        """
        import ast

        from xnn.common.config.coerce import coerce_per_species, coerce_species
        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        foundation = extra.get("foundation")
        if foundation is not None:
            model = cls.from_foundation(foundation, head=extra.get("head"),
                                        dtype=extra.get("dtype"))
            # the neighbor-list cutoff is wired through cfg.cutoff (the data
            # pipeline follows it), so it must equal the checkpoint's r_max
            if abs(float(cfg.cutoff) - float(model.cutoff)) > 1e-9:
                raise ValueError(
                    f"model.cutoff={cfg.cutoff} does not match the "
                    f"foundation checkpoint's r_max={model.cutoff}; set "
                    f"cutoff: {model.cutoff} in the config")
            return model
        species = coerce_species(extra.get("species"), default=[1, 6, 8])
        atomic_energies = coerce_per_species(
            extra.get("atomic_energies"), species, "atomic_energies (MACE E0s)")

        radial_MLP = extra.get("radial_MLP")
        if isinstance(radial_MLP, str):
            radial_MLP = ast.literal_eval(radial_MLP)
        return cls(
            species=species,
            cutoff=cfg.cutoff,
            max_ell=extra.get("max_ell", 3),
            max_L=extra.get("max_L", 0),
            num_channels=cfg.n_features,
            n_rbf=cfg.n_rbf,
            num_interactions=cfg.n_interactions,
            correlation=extra.get("correlation", 3),
            MLP_irreps=extra.get("MLP_irreps", "16x0e"),
            radial_MLP=radial_MLP,
            interaction=extra.get("interaction", "RealAgnosticResidualInteractionBlock"),
            interaction_first=extra.get(
                "interaction_first", "RealAgnosticResidualInteractionBlock"
            ),
            gate=extra.get("gate", "silu"),
            avg_num_neighbors=extra.get("avg_num_neighbors", 1.0),
            hidden_irreps=extra.get("hidden_irreps"),
            num_cutoff_basis=extra.get("num_polynomial_cutoff", 5),
            radial_type=extra.get("radial_type", "bessel"),
            distance_transform=extra.get("distance_transform", "None"),
            pair_repulsion=extra.get("pair_repulsion", False),
            atomic_energies=atomic_energies,
            scale=float(extra.get("scale", 1.0)),
            shift=float(extra.get("shift", 0.0)),
            rbf_prefactor=extra.get("rbf_prefactor"),
        )

    @classmethod
    def from_foundation(cls, source, head=None, dtype=None, cache_dir=None) -> "MACE":
        """Load a pretrained MACE foundation model into an xnn :class:`MACE`.

        Downloads (and caches) the requested checkpoint if needed, unpickles
        it with the ``mace-torch`` package, and converts it weight-for-weight
        into this implementation -- covering the ``ScaleShiftMACE`` energy
        expression, the Agnesi distance transform, ZBL pair repulsion, the
        density-normalized interaction generation, and multi-head
        checkpoints (sliced to one head). See
        :mod:`xnn.gnn.models.mace_foundation` for the alias registry and the
        conversion details.

        Parameters
        ----------
        source : str or Path or torch.nn.Module
            A registered alias (e.g. ``"mace-mp-0-medium"``,
            ``"mace-off23-small"``; see
            :data:`~xnn.gnn.models.mace_foundation.FOUNDATION_MODELS`), a
            checkpoint URL or local path, or an already-loaded ``mace-torch``
            model instance.
        head : str, optional
            Which head of a multi-head checkpoint to keep. Defaults to the
            checkpoint's only head; required (with the options listed in the
            error) when there are several.
        dtype : torch.dtype or str, optional
            Final dtype of the converted model; ``None`` keeps the
            checkpoint's (float64 for most foundation models).
        cache_dir : str or Path, optional
            Model hub cache directory. A registered alias, URL or DOI is
            converted once and cached there as a portable xnn model (see
            :func:`xnn.common.models.from_pretrained`), so later loads need
            neither the network nor ``mace-torch``.

        Returns
        -------
        MACE
            The converted model, ready for evaluation or fine-tuning.
        """
        from .mace_foundation import foundation_to_xnn
        return foundation_to_xnn(source, head=head, dtype=dtype, cache_dir=cache_dir)
