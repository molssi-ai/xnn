"""Allegro (Musaelian et al. 2023): strictly local equivariant potential.

A faithful, self-contained re-implementation of the original
mir-group/allegro (v0.3.0, the e3nn-era reference of the paper) on the xnn
equivariant-GNN abstractions: it subclasses
:class:`~xnn.gnn.models.base.EquivariantGNN` (species bookkeeping, per-species
energy shift ``atom_ref``, shared edge featurizer) and adds the genuinely
Allegro-specific pieces -- the two-body scalar embedding, the per-edge scalar /
tensor latent tracks, and the iterated weighted-environment tensor products
(paper eqs 7-16). Given the same weights it reproduces the original package to
machine precision (``tests/gnn/test_allegro.py`` and the block-by-block notebook),
needing only ``e3nn`` -- no ``nequip``/``allegro``/``opt_einsum_fx``.

Upstream conventions preserved (defaults of the reference ``uuulin`` mode):

* Bessel basis is *trainable* with the Allegro prefactor ``r_max / pi``
  (the "normalized sinc" ``AllegroBesselBasis``);
* spherical harmonics on ``r_j - r_i`` (flipped from the xnn edge vector);
* the environment sum is normalized by ``1/sqrt(avg_num_neighbors - 1)``
  (the current edge is subtracted out of its own environment) and the
  edgewise energy sum by ``1/sqrt(avg_num_neighbors)``;
* per-channel ("uuu") weightless tensor products whose Wigner-3j blocks are
  scaled by ``sqrt(2 l_out + 1)``, followed by a strided linear mix with
  ``1/sqrt(mul * n_paths)`` normalization;
* variance-preserving scalar MLPs (:class:`~xnn.gnn.models.blocks.RadialNet`, an
  :class:`e3nn.nn.FullyConnectedNet` transplant-identical to upstream's
  ``ScalarMLPFunction``, each layer one matrix product with its normalization
  as the product's scalar factor);
* the cumulative-softmax latent resnet coefficients;
* per-species scale/shift ``E_i = sigma_Z eps_i + mu_Z`` of the deployed
  upstream model (``atom_ref`` shift + ``atom_scale`` buffer, as in the xnn
  NequIP).

The tensor-only :meth:`Allegro.node_energy` core compiles under
``torch.jit.script`` for the LAMMPS/TorchScript exporters in
:mod:`xnn.common.deploy` (the ``pair_allegro`` deployment path).
"""
# NOTE: no `from __future__ import annotations` -- TorchScript needs resolvable
# class-level annotations.
import math
from typing import Final, List, Optional, Tuple

import torch
from e3nn import o3
from torch import Tensor, nn
from torch.nn import functional as F

from xnn.common.data import AtomicGraph
from xnn.common.models.constants import register_constant, restore_exact
from xnn.common.models.fast import FastPathModule
from xnn.common.models.ops import add_energies, gather_rows, scatter_sum
from xnn.common.models.registry import register_model

from .base import EquivariantGNN
from .blocks import RadialNet, tp_path_exists


class _ChannelWeighter(nn.Module):
    """Weight single-multiplicity irreps into ``mul_out`` channels.

    Numerically identical to allegro's ``MakeWeightedChannels``: every output
    channel ``u`` carries one learned weight per irrep entry ``r``, and that
    weight (times the constant ``alpha``) multiplies all ``2l + 1`` components
    of irrep ``r``. Here the broadcast is done with a per-component Long
    lookup buffer that records which irrep entry each flattened component
    belongs to; the flat weights are gathered through it to full feature
    width and then scaled by ``alpha``.

    Parameters
    ----------
    irreps : e3nn.o3.Irreps
        Input irreps, one multiplicity each.
    mul_out : int
        Number of output channels (``num_tensor_features``).
    alpha : float, optional
        Constant folded into the weights (the env-sum normalization), a
        floating buffer that follows the module dtype (exact in float64, see
        :func:`~xnn.common.models.constants.register_constant`).
    """

    weight_numel: Final[int]
    mul_out: Final[int]
    _num_irreps: Final[int]

    def __init__(self, irreps: o3.Irreps, mul_out: int, alpha: float = 1.0):
        super().__init__()
        irreps = o3.Irreps(irreps)
        self._num_irreps = len(irreps)
        self.mul_out = mul_out
        self.weight_numel = len(irreps) * mul_out
        # Component j of the flattened feature vector belongs to irrep entry
        # _which_irrep[j] (entry index repeated over its 2l + 1 components).
        which = torch.arange(self._num_irreps).repeat_interleave(
            torch.tensor([mul_ir.ir.dim for mul_ir in irreps])
        )
        self.register_buffer("_which_irrep", which, persistent=False)
        register_constant(self, "_alpha", alpha, persistent=False)
        self._alpha_value = float(alpha)
        self._scaled = alpha != 1.0

    def forward(self, edge_attr: Tensor, weights: Tensor, prescaled: bool = False) -> Tensor:
        """Apply per-irrep channel weights.

        Parameters
        ----------
        edge_attr : torch.Tensor
            Edge attributes of shape ``(E, irreps.dim)``.
        weights : torch.Tensor
            Flat weights of shape ``(E, weight_numel)`` (channel-major).

        Returns
        -------
        torch.Tensor
            Weighted channels of shape ``(E, mul_out, irreps.dim)``.
        """
        w = weights.reshape(-1, self.mul_out, self._num_irreps)
        # a gather over an expanded index: on CUDA faster than index_select along
        # the last axis, with a scatter-add backward (index_add with few indices)
        index = self._which_irrep.expand(w.shape[0], w.shape[1], self._which_irrep.shape[0])
        w = w.gather(-1, index)
        if self._scaled and not prescaled:
            w = w * self._alpha
        return edge_attr.unsqueeze(-2) * w


class _Contracter(FastPathModule, nn.Module):
    """Per-channel ("uuu") weightless tensor product (allegro's ``Contracter``).

    Contracts the strided features ``x1[z,u,i]`` with ``x2[z,u,j]`` through a
    block Wigner-3j tensor -- one output block per instruction, each scaled by
    ``sqrt(2 l_out + 1)`` (component normalization; every output block has a
    single path, exactly as in the upstream strided codegen). With
    :attr:`fast_active` (see :meth:`Allegro.set_use_fast`) the sparse kernels of
    :mod:`xnn.gnn.fast.allegro` sum the nonzero couplings without the outer product.

    Parameters
    ----------
    irs_in1, irs_in2 : list of e3nn.o3.Irrep
        Per-entry irreps of the two (strided) operands.
    instructions : list of (int, int, e3nn.o3.Irrep)
        ``(i_in1, i_in2, ir_out)`` per output block, in output order.
    """

    _diagonal: Final[bool]
    fast_active: bool

    def __init__(self, irs_in1: List[o3.Irrep], irs_in2: List[o3.Irrep],
                 instructions: List[Tuple[int, int, o3.Irrep]]):
        super().__init__()
        dim1 = sum(ir.dim for ir in irs_in1)
        dim2 = sum(ir.dim for ir in irs_in2)
        off1 = [0]
        for ir in irs_in1:
            off1.append(off1[-1] + ir.dim)
        off2 = [0]
        for ir in irs_in2:
            off2.append(off2[-1] + ir.dim)
        self.dim_out = sum(ir.dim for _, _, ir in instructions)
        # (row, l_out, l1, l2, column offsets) per block: what exact_constants
        # rebuilds the tensor from (python-only, outside TorchScript)
        blocks = []
        k = 0
        for i1, i2, ir_out in instructions:
            blocks.append((k, ir_out.l, irs_in1[i1].l, irs_in2[i2].l, off1[i1], off2[i2]))
            k += ir_out.dim
        self.__dict__["_blocks"] = (blocks, dim1, dim2)
        self.register_buffer("_w3j", self._block_w3j(torch.get_default_dtype()))
        # a coupling with nonzero entries only at i == j (a layer that keeps only
        # scalars) is an inner product: the inputs multiply elementwise, no outer
        self._diagonal = False
        w3j64 = self._block_w3j(torch.float64)
        # the nonzero entries (k, i, j) and the shape: the pattern of the fast kernels
        self.__dict__["_pattern"] = (tuple(tuple(t) for t in w3j64.nonzero().tolist()),
                                     (self.dim_out, dim1, dim2))
        self.fast_active = False
        if dim1 == dim2:
            off_diagonal = w3j64 - torch.diag_embed(torch.diagonal(w3j64, dim1=1, dim2=2))
            self._diagonal = bool((off_diagonal == 0).all())

    def _block_w3j(self, dtype: torch.dtype) -> Tensor:
        """The block Wigner-3j tensor ``(dim_out, dim1, dim2)`` in ``dtype``."""
        blocks, dim1, dim2 = self.__dict__["_blocks"]
        w3j = torch.zeros(self.dim_out, dim1, dim2, dtype=dtype)
        for k, l_out, l1, l2, o1, o2 in blocks:
            block = o3.wigner_3j(l_out, l1, l2, dtype=dtype)  # (k, i, j)
            block = block * math.sqrt(2 * l_out + 1)
            w3j[k:k + 2 * l_out + 1, o1:o1 + 2 * l1 + 1, o2:o2 + 2 * l2 + 1] = block
        return w3j

    def exact_constants(self) -> bool:
        """Rebuild a float64 block tensor exactly from the irreps (see
        :func:`~xnn.common.models.constants.exact_float64_constants`); whether it changed."""
        if self._w3j.dtype != torch.float64 or "_blocks" not in self.__dict__:
            return False
        return restore_exact(self._w3j, self._block_w3j(torch.float64))

    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        from xnn.gnn.fast.allegro import supported
        return supported(device, dtype)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Contract ``(E, mul, dim1) x (E, mul, dim2) -> (E, mul, dim_out)``.

        The outer product of the two inputs per edge and channel, then one
        matrix product with the coupling block over both input axes.
        """
        if self.fast_active and not torch.jit.is_scripting():
            return self._forward_fast(x1, x2)
        z, u, d1 = x1.shape[0], x1.shape[1], x1.shape[2]
        d2 = x2.shape[2]
        if self._diagonal:
            out = torch.mm((x1 * x2).reshape(z * u, d1), torch.diagonal(self._w3j, dim1=1, dim2=2).t())
            return out.reshape(z, u, -1)
        outer = (x1.unsqueeze(3) * x2.unsqueeze(2)).reshape(z * u, d1 * d2)
        out = torch.mm(outer, self._w3j.reshape(self._w3j.shape[0], d1 * d2).t())
        return out.reshape(z, u, -1)

    @torch.jit.unused
    def _forward_fast(self, x1: Tensor, x2: Tensor) -> Tensor:
        from xnn.gnn.fast.allegro_kernels import contract
        pattern = self.__dict__["_pattern"]
        w3j = self._w3j
        # the coefficients of the nonzero entries, gathered again only when the tensor changes
        key = (w3j.data_ptr(), w3j.dtype, w3j._version)
        cached = self.__dict__.get("_coefficients")
        if cached is None or cached[0] != key:
            k, i, j = torch.tensor(pattern[0], device=w3j.device).unbind(1)
            cached = (key, w3j[k, i, j].contiguous())
            self.__dict__["_coefficients"] = cached
        z, u = x1.shape[0], x1.shape[1]
        out = contract(x1.reshape(z * u, -1), x2.reshape(z * u, -1), cached[1], pattern)
        return out.view(z, u, -1)


class _StridedLinear(nn.Module):
    """Equivariant linear mix in the strided layout (allegro's strided ``Linear``).

    Mixes, per channel block, the consecutive same-irrep entries of the
    tensor-product output into each output irrep with a
    ``1/sqrt(mul * n_paths)`` normalization. The internal weight vector uses
    the *upstream flat layout* (output-entry order, each group ``[v, u, n]``)
    so state dicts transplant directly.

    Parameters
    ----------
    irs_in : list of e3nn.o3.Irrep
        Per-entry irreps of the (strided) input, in order.
    irs_out : list of e3nn.o3.Irrep
        Output irreps (distinct entries).
    mul : int
        Channel multiplicity shared by input and output.
    """

    _starts: Final[List[int]]
    _stops: Final[List[int]]
    _ns: Final[List[int]]
    _dims: Final[List[int]]
    _norms: Final[List[float]]
    _wnums: Final[List[int]]
    _split_sizes: Final[List[int]]
    _sections: Final[List[int]]
    mul: Final[int]

    def __init__(self, irs_in: List[o3.Irrep], irs_out: List[o3.Irrep], mul: int):
        super().__init__()
        self.mul = mul
        off = [0]
        for ir in irs_in:
            off.append(off[-1] + ir.dim)
        starts: List[int] = []
        stops: List[int] = []
        ns: List[int] = []
        dims: List[int] = []
        norms: List[float] = []
        wnums: List[int] = []
        for ir_out in irs_out:
            idx = [i for i, ir in enumerate(irs_in) if ir == ir_out]
            assert idx == list(range(idx[0], idx[-1] + 1)), \
                "inputs per output must be consecutive"
            starts.append(off[idx[0]])
            stops.append(off[idx[-1] + 1])
            ns.append(len(idx))
            dims.append(ir_out.dim)
            norms.append(1.0 / math.sqrt(mul * len(idx)))
            wnums.append(mul * len(idx) * mul)
        self._starts, self._stops, self._ns = starts, stops, ns
        self._dims, self._norms, self._wnums = dims, norms, wnums
        # one split of the input into sections (the outputs' ranges and any gaps
        # between them): its backward is one concatenation, where a slice per
        # output would fill and add a full-size gradient each
        bounds = sorted(set([0, off[-1]] + starts + stops))
        self._split_sizes = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
        self._sections = [bounds.index(start) for start in starts]
        self.w = nn.Parameter(
            torch.empty(sum(wnums)).uniform_(-math.sqrt(3), math.sqrt(3)))

    def forward(self, x: Tensor) -> Tensor:
        """Mix ``(E, mul, dim_in) -> (E, mul, dim_out)``."""
        # per irrep, one matrix product over (u, n) for every edge and component:
        # the rows (edge, component), the normalization folded into the weight
        outs: List[Tensor] = []
        w_index = 0
        n_edges = x.shape[0]
        parts = torch.split(x, self._split_sizes, dim=-1)
        for i in range(len(self._starts)):
            n, d = self._ns[i], self._dims[i]
            piece = parts[self._sections[i]].reshape(n_edges, self.mul * n, d)
            wg = self.w[w_index:w_index + self._wnums[i]].reshape(self.mul, self.mul * n) * self._norms[i]
            w_index += self._wnums[i]
            rows = piece.transpose(1, 2).reshape(n_edges * d, self.mul * n)
            outs.append(torch.mm(rows, wg.t()).reshape(n_edges, d, self.mul).transpose(1, 2))
        return torch.cat(outs, dim=-1)


@register_model("allegro")
class Allegro(EquivariantGNN):
    """Faithful Allegro (Musaelian et al. 2023): strictly local pair energies.

    The energy is decomposed into pair energies,
    ``E = sum_i [ sigma_Z_i (sum_j E_ij / sqrt(lambda)) + mu_Z_i ]``
    (paper eqs 5-6). Each ordered pair ``ij`` carries an invariant scalar
    latent and an equivariant tensor latent that interact at every layer: the
    scalar latent generates the weights embedding atom ``i``'s environment, a
    per-channel tensor product couples the pair tensors with that embedded
    environment (eqs 11-14), its scalar outputs feed back into the scalar
    latent (eq 15), and a linear layer mixes the tensor channels (eq 16).
    There is **no message passing** -- every pair energy is a function of the
    fixed local environment, which is what makes Allegro scalable.

    All architecture options are read from ``ModelConfig.extra`` (see
    :meth:`from_config`); upstream allegro yaml spellings are translated to
    the xnn names at config-load time by
    :mod:`xnn.common.config.translate`.

    Parameters
    ----------
    species : list of int
        Atomic numbers of the supported elements, in channel order.
    cutoff : float, optional
        Radial cutoff ``r_max``, by default 6.0.
    l_max : int, optional
        Maximum rotation order of the tensor track, by default 1.
    parity : str, optional
        ``"o3_full"`` (default; all irreps up to ``l_max``),
        ``"o3_restricted"`` (only SH irreps) or ``"so3"`` (no parity).
    n_rbf : int, optional
        Bessel basis size, by default 8.
    num_layers : int, optional
        Number of tensor-product layers (>= 1), by default 2.
    num_tensor_features : int, optional
        Channel multiplicity of the tensor track, by default 32.
    two_body_latent : list of int, optional
        Hidden+output widths of the two-body scalar MLP (upstream
        ``two_body_latent_mlp_latent_dimensions``), default ``[32, 64, 128]``.
    latent : list of int, optional
        Hidden+output widths of the later latent MLPs (upstream
        ``latent_mlp_latent_dimensions``), default ``[128]``. The final width
        must match ``two_body_latent[-1]`` when ``latent_resnet`` is on.
    env_embed : list of int, optional
        Hidden widths of the environment-embedding MLPs (upstream
        ``env_embed_mlp_latent_dimensions``), default ``[]`` (linear).
    edge_eng : list of int, optional
        Hidden widths of the final edge-energy MLP (upstream
        ``edge_eng_mlp_latent_dimensions``), default ``[32]``.
    initial_scalar_embedding_dim : int or None, optional
        Width of the two-body radial-chemical product embedding; ``None``
        (default) uses ``two_body_latent[0]`` (upstream default). Must be even.
    avg_num_neighbors : float or None, optional
        Environment/energy-sum normalization; ``None`` (default) disables it.
    latent_resnet : bool, optional
        Cumulative-softmax residual updates of the scalar latent, default True.
    num_polynomial_cutoff : int, optional
        Polynomial cutoff degree ``p``, by default 6.
    trainable_rbf : bool, optional
        Learnable Bessel frequencies (upstream default), by default True.
    atomic_energies, atomic_scales : array-like or None, optional
        Per-species energy shifts / scales (as in the xnn NequIP).
    """

    num_layers: Final[int]
    latent_resnet: Final[bool]
    _n_scalar_outs: Final[List[int]]
    _edge_w_numel: Final[int]
    _env_w_numel: Final[int]
    _energy_factor: Final[float]

    # one readout head = the edge-energy MLP, the reference energies and the
    # per-species scale (see MultiHead)
    head_modules = ("edge_eng", "atom_ref", "atom_scale")

    def __init__(
        self,
        species: List[int],
        cutoff: float = 6.0,
        l_max: int = 1,
        parity: str = "o3_full",
        n_rbf: int = 8,
        num_layers: int = 2,
        num_tensor_features: int = 32,
        two_body_latent: Optional[List[int]] = None,
        latent: Optional[List[int]] = None,
        env_embed: Optional[List[int]] = None,
        edge_eng: Optional[List[int]] = None,
        initial_scalar_embedding_dim: Optional[int] = None,
        avg_num_neighbors: Optional[float] = None,
        latent_resnet: bool = True,
        num_polynomial_cutoff: int = 6,
        trainable_rbf: bool = True,
        atomic_energies=None,
        atomic_scales=None,
    ):
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if parity not in ("o3_full", "o3_restricted", "so3"):
            raise ValueError(f"unknown parity setting {parity!r}")
        # EquivariantGNN gives species/z_to_index/node_attr/atom_ref/edge_feat;
        # the featurizer uses Allegro's radial conventions (trainable
        # "normalized sinc" Bessel with prefactor r_max/pi, degree-p envelope).
        super().__init__(species, cutoff, l_max, n_rbf,
                         p=num_polynomial_cutoff, trainable_rbf=trainable_rbf,
                         rbf_prefactor=cutoff / math.pi)
        self.irreps_sh = o3.Irreps.spherical_harmonics(
            l_max, p=1 if parity == "so3" else -1)
        two_body_latent = list(two_body_latent or [32, 64, 128])
        latent = list(latent or [128])
        env_embed = list(env_embed or [])
        edge_eng = list(edge_eng or [32])
        self.num_layers = num_layers
        self.latent_resnet = latent_resnet
        self.avg_num_neighbors = avg_num_neighbors

        # the two-body radial x chemical product embedding (ProductTypeEmbedding)
        embed_dim = initial_scalar_embedding_dim or two_body_latent[0]
        if embed_dim % 2 != 0:
            raise ValueError("initial_scalar_embedding_dim must be even")
        self.type_embeddings = nn.Parameter(
            torch.randn(2, len(self.species), embed_dim // 2))
        self.basis_embed = RadialNet([n_rbf, embed_dim], None)

        # the irreps of the tensor track: forward growth and backward pruning of
        # unreachable or unneeded paths, as upstream
        env_irs: List[o3.Irrep] = [ir for _, ir in self.irreps_sh]
        if parity == "o3_full":
            allowed = [o3.Irrep(l, p) for l in range(l_max + 1) for p in (1, -1)]
        else:
            allowed = list(env_irs)
        tps_irreps: List[List[o3.Irrep]] = [list(env_irs)]
        for layer in range(num_layers):
            want = [o3.Irrep(0, 1)] if layer == num_layers - 1 else allowed
            arg_now = o3.Irreps([(1, i) for i in tps_irreps[-1]])
            tps_irreps.append(
                [ir for ir in want
                 if tp_path_exists(arg_now, self.irreps_sh, ir)])
        out_irs = tps_irreps[-1]
        pruned = [out_irs]
        for arg in reversed(tps_irreps[:-1]):
            keep = [a for a in arg
                    if any(any(o in out_irs for o in a * e) for e in env_irs)]
            pruned.append(keep)
            out_irs = keep
        tps_irreps = list(reversed(pruned))

        # the weighters, tensor products, linears and MLPs
        self._edge_weighter = _ChannelWeighter(self.irreps_sh, num_tensor_features)
        env_alpha = 1.0
        if avg_num_neighbors is not None:
            # the edge itself is subtracted from its own environment sum
            env_alpha = 1.0 / math.sqrt(avg_num_neighbors - 1)
        self._env_weighter = _ChannelWeighter(self.irreps_sh, num_tensor_features,
                                              alpha=env_alpha)
        self._energy_factor = (1.0 / math.sqrt(avg_num_neighbors)
                               if avg_num_neighbors is not None else 1.0)

        self.tps = nn.ModuleList()
        self.linears = nn.ModuleList()
        self.latents = nn.ModuleList()
        self.env_embed_mlps = nn.ModuleList()
        n_scalar_outs: List[int] = []
        for layer, (arg_irs, out_irs) in enumerate(zip(tps_irreps[:-1], tps_irreps[1:])):
            instr: List[Tuple[int, int, o3.Irrep]] = []
            full_out: List[o3.Irrep] = []
            n_scalar = 0
            for ir_out in out_irs:
                for i1, ir1 in enumerate(arg_irs):
                    for i2, ir2 in enumerate(env_irs):
                        if ir_out in ir1 * ir2:
                            if ir_out == o3.Irrep(0, 1):
                                n_scalar += 1
                            instr.append((i1, i2, ir_out))
                            full_out.append(ir_out)
            n_scalar_outs.append(n_scalar)
            self.tps.append(_Contracter(arg_irs, env_irs, instr))
            self.linears.append(_StridedLinear(full_out, out_irs, num_tensor_features))
            if layer == 0:
                self.latents.append(RadialNet(
                    [embed_dim] + two_body_latent, F.silu))
            else:
                self.latents.append(RadialNet(
                    [self.latents[-1].hs[-1]
                     + num_tensor_features * n_scalar_outs[-2]] + latent, F.silu))
            n_w = self._env_weighter.weight_numel
            if layer == 0:
                n_w += self._edge_weighter.weight_numel
            self.env_embed_mlps.append(RadialNet(
                [self.latents[-1].hs[-1]] + env_embed + [n_w],
                F.silu if env_embed else None))
        self._n_scalar_outs = n_scalar_outs
        self._edge_w_numel = self._edge_weighter.weight_numel
        self._env_w_numel = self._env_weighter.weight_numel
        # the weighters' and the edge energy's constant factors, applied to the
        # MLPs' last matrices (once) instead of every edge
        register_constant(self, "_env_out_scale",
                          [self._edge_weighter._alpha_value] * self._edge_w_numel
                          + [self._env_weighter._alpha_value] * self._env_w_numel, persistent=False)
        register_constant(self, "_energy_out_scale", [self._energy_factor], persistent=False)

        self.final_latent = RadialNet(
            [self.latents[-1].hs[-1] + num_tensor_features * n_scalar_outs[-1]]
            + latent, F.silu)
        self.edge_eng = RadialNet(
            [self.final_latent.hs[-1]] + edge_eng + [1], F.silu)
        # invariant per-atom features (for e.g. LES): the final per-edge
        # scalar latents summed onto their centre atoms
        self.node_feature_dim = self.final_latent.hs[-1]

        # cumulative-softmax resnet coefficients (default zeros -> equal weights)
        self.register_buffer("_resnet_params", torch.zeros(num_layers + 1))

        # per-species scale/shift (deployed upstream PerSpeciesRescale)
        self.register_buffer("atom_scale", torch.ones(200))
        if atomic_scales is not None:
            sc = torch.as_tensor(atomic_scales, dtype=self.atom_scale.dtype)
            if sc.numel() != len(self.species):
                raise ValueError(
                    f"got {sc.numel()} atomic scales for {len(self.species)} species")
            self.atom_scale[torch.tensor(self.species)] = sc
        if atomic_energies is not None:
            self.set_atomic_energies(atomic_energies)
        # the sparse tensor-product kernels (see set_use_fast); "auto" takes them where measured faster
        self.use_fast = "auto"

    def set_use_fast(self, use_fast) -> "Allegro":
        """Choose the implementation of the tensor products.

        Parameters
        ----------
        use_fast : bool or str
            ``"auto"`` (the default): the sparse GPU kernels of
            :mod:`xnn.gnn.fast.allegro` where they are available and faster for
            the input (a CUDA device, Triton, a graph above the size crossover
            measured for evaluation, ``AUTO_POLICY``, or for training,
            ``AUTO_POLICY_TRAINING``); ``True``: wherever they are available;
            ``False``: always the reference implementation. The kernels are
            differentiable at any order, so force training takes them as well.

        Returns
        -------
        Allegro
            ``self``.
        """
        from xnn.common.models.fast import resolve_use_fast
        self.use_fast = resolve_use_fast(use_fast)
        return self

    @torch.jit.unused
    def _select_fast(self, num_edges: int) -> None:
        """Switch the sparse tensor-product kernels on or off for one evaluation."""
        from xnn.common.models.fast import fast_modules, select
        from xnn.gnn.fast.allegro import AUTO_POLICY, AUTO_POLICY_TRAINING
        blocks = self.__dict__.get("_fast_blocks")
        if blocks is None:
            blocks = fast_modules(self)
            self.__dict__["_fast_blocks"] = blocks
        like = self.tps[0]._w3j
        policy = AUTO_POLICY_TRAINING if self.training else AUTO_POLICY
        select(blocks, self.use_fast, policy, like.device, like.dtype, num_edges)

    @torch.jit.export
    def node_features_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                             edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible core: tensors in, features + energies out.

        Parameters
        ----------
        atomic_numbers : torch.Tensor
            Per-atom atomic numbers, shape ``(N,)``.
        edge_index : torch.Tensor
            Edge index ``(2, E)``; row 0 is the neighbour, row 1 the centre.
        edge_vec : torch.Tensor
            Edge vectors ``pos[dst] - pos[src]``, shape ``(E, 3)``.

        Returns
        -------
        tuple of torch.Tensor
            The invariant node features ``(N, node_feature_dim)`` -- the
            final per-edge scalar latents summed onto their centre atoms
            (what :class:`~xnn.common.models.les.LatentEwald` consumes) --
            and the per-atom energy ``(N,)``.
        """
        num_atoms = atomic_numbers.shape[0]
        center = edge_index[1]                     # xnn dst == allegro centre
        # Allegro/NequIP orientation: Y_l on r_j - r_i (neighbour - centre)
        _, edge_sh, edge_radial = self.edge_feat.embed(-edge_vec)

        # two-body scalar embedding: (center type || neighbor type) * radial
        types = self.z_to_index[atomic_numbers].clamp(min=0)
        center_embed = gather_rows(self.type_embeddings[0], types[edge_index[1]])
        neighbor_embed = gather_rows(self.type_embeddings[1], types[edge_index[0]])
        edge_invariants = (torch.cat((center_embed, neighbor_embed), dim=-1)
                           * self.basis_embed(edge_radial))

        # resnet coefficients: cumulative softmax over the layer parameters
        coeff = (self._resnet_params - self._resnet_params.max()).exp()
        cumsum = coeff.cumsum(dim=0) + 1e-12
        # the factors of every layer at once: of the running latents and of the new ones
        keep = (cumsum[:-1] / cumsum[1:]).sqrt()
        mix = (coeff[1:] / cumsum[1:]).sqrt()

        latents = torch.zeros(1, device=edge_vec.device, dtype=edge_vec.dtype)
        latent_in = edge_invariants
        features = edge_sh
        layer: int = 0
        for latent_mlp, env_mlp, tp, linear in zip(
                self.latents, self.env_embed_mlps, self.tps, self.linears):
            new_latents = latent_mlp(latent_in)
            if self.latent_resnet and layer > 0:
                latents = torch.addcmul(keep[layer - 1] * latents, mix[layer - 1], new_latents)
            else:
                latents = new_latents
            # the weighters' normalization rides on the MLP's last matrix
            if layer == 0:
                weights = env_mlp(latents, None, self._env_out_scale)
            else:
                weights = env_mlp(latents, None, self._env_out_scale.narrow(0, self._edge_w_numel,
                                                                              self._env_w_numel))
            w_index: int = 0
            if layer == 0:
                edge_w = weights.narrow(-1, 0, self._edge_w_numel)
                w_index += self._edge_w_numel
                features = self._edge_weighter(features, edge_w, True)
            env_w = weights.narrow(-1, w_index, self._env_w_numel)
            env_edges = self._env_weighter(edge_sh, env_w, True)
            local_env = gather_rows(scatter_sum(env_edges, center, num_atoms), center)
            local_env = local_env - env_edges   # env of all *other* neighbours
            features = tp(features, local_env)
            scalars = features[:, :, :self._n_scalar_outs[layer]].reshape(
                features.shape[0], -1)
            features = linear(features)
            latent_in = torch.cat((latents, scalars), dim=-1)
            layer += 1

        new_latents = self.final_latent(latent_in)
        if self.latent_resnet:
            latents = torch.addcmul(keep[layer - 1] * latents, mix[layer - 1], new_latents)
        else:
            latents = new_latents

        edge_energy = self.edge_eng(latents, None, self._energy_out_scale).squeeze(-1)
        eps = scatter_sum(edge_energy, center, num_atoms)
        features = scatter_sum(latents, center, num_atoms)
        return features, add_energies(self.atom_scale[atomic_numbers] * eps,
                                      self.atom_ref(atomic_numbers).squeeze(-1))

    @torch.jit.export
    def node_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                    edge_vec: Tensor) -> Tensor:
        """Per-atom energy, shape ``(N,)`` (thin wrapper over
        :meth:`node_features_energy`; the deploy wrappers call this)."""
        out = self.node_features_energy(atomic_numbers, edge_index, edge_vec)
        return out[1]

    @torch.jit.ignore
    def forward(self, data: AtomicGraph) -> dict[str, Tensor]:
        """Predict per-node and total energy for an atomic graph.

        Parameters
        ----------
        data : xnn.common.data.AtomicGraph
            The input atomic graph.

        Returns
        -------
        dict of str to torch.Tensor
            ``"node_energy"`` (per-atom energies) and ``"energy"``
            (per-structure totals).
        """
        self._select_fast(int(data.edge_index.shape[1]))
        features, node_energy = self.node_features_energy(
            data.atomic_numbers, data.edge_index, data.edge_vectors())
        return {"node_energy": node_energy,
                "energy": self.aggregate_energy(node_energy, data),
                "node_features": features}

    @classmethod
    def from_config(cls, cfg) -> "Allegro":
        """Construct an :class:`Allegro` from a core model config.

        Reads the Allegro hyper-parameters from ``cfg.extra``; upstream yaml
        spellings are translated by :mod:`xnn.common.config.translate` and
        value forms coerced by :mod:`xnn.common.config.coerce`.

        Parameters
        ----------
        cfg : xnn.common.config.schema.ModelConfig
            The core model config.

        Returns
        -------
        Allegro
            The instantiated model.
        """
        from xnn.common.config.coerce import coerce_per_species, coerce_species
        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        species = coerce_species(extra.get("species"), default=[1, 6, 8])
        avg = extra.get("avg_num_neighbors")
        if isinstance(avg, str):
            try:
                avg = float(avg)
            except ValueError:
                raise ValueError(
                    f"avg_num_neighbors = {avg!r}: pass the training-set "
                    "average as a number ('auto' needs the dataset)") from None
        return cls(
            species=species,
            cutoff=cfg.cutoff,
            l_max=extra.get("l_max", 1),
            parity=extra.get("parity", "o3_full"),
            n_rbf=cfg.n_rbf,
            num_layers=cfg.n_interactions,
            num_tensor_features=cfg.n_features,
            two_body_latent=extra.get("two_body_latent"),
            latent=extra.get("latent"),
            env_embed=extra.get("env_embed"),
            edge_eng=extra.get("edge_eng"),
            initial_scalar_embedding_dim=extra.get("initial_scalar_embedding_dim"),
            avg_num_neighbors=avg,
            latent_resnet=extra.get("latent_resnet", True),
            num_polynomial_cutoff=extra.get("num_polynomial_cutoff", 6),
            trainable_rbf=extra.get("trainable_rbf", True),
            atomic_energies=coerce_per_species(
                extra.get("atomic_energies"), species, "atomic_energies"),
            atomic_scales=coerce_per_species(
                extra.get("atomic_scales"), species, "atomic_scales"),
        )
