"""UMA, the universal model for atoms: an eSEN network with mixtures of linear experts (Wood et al., 2025).

An implementation of

* B. M. Wood et al., "UMA: A Family of Universal Models for Atoms",
  arXiv:2506.23971 (2025), on the backbone of
* X. Fu et al., "Learning Smooth and Expressive Interatomic Potentials for
  Physical Property Prediction" (eSEN), arXiv:2502.12147 (2025),

written from the papers and consistent with the conventions of the reference code
(fairchem-core 2.x: feature layout, normalizations, initialization) without
copying it.

Every atom carries ``C`` channels of a spherical-harmonic expansion up to degree
``L``. A block is an edgewise and a nodewise update, each after a normalization
and with a residual connection:

* edgewise: the features of both atoms of an edge are rotated into the edge frame,
  pass two SO(2) convolutions with a gated activation between them (the first
  weighted by a radial function of the distance and the two elements), are
  multiplied by a polynomial envelope, rotated back and summed over the neighbors;
* nodewise: two linear maps per degree with a gated activation (``"spectral"``),
  or an MLP on sphere samples (``"grid"``).

The energy is an MLP of the final scalars summed over the atoms; forces and stress
are its derivatives. UMA adds to eSEN (sections 2.2.1 and 2.3):

* one model for several levels of theory: the total charge, the spin multiplicity
  and the task (the training set whose DFT settings are asked for) are embedded,
  mixed into one vector per structure and added to the scalars of every layer;
* mixtures of linear experts in the SO(2) convolutions: every weight matrix is a
  sum of ``K`` expert matrices, whose coefficients come from the composition,
  charge, spin and task. They do not depend on the positions, so
  :meth:`UMA.merge_experts` sums the experts once for a given system.

Conventions worth knowing:

* the task of a structure is :attr:`AtomicGraph.head`, the index into ``tasks``
  (:attr:`UMA.task` for structures without one). The training loss can weigh the
  heads, and so the tasks, separately;
* the spin multiplicity enters for the tasks in ``spin_tasks`` (missing = 1); the
  other tasks see the null spin 0;
* the reference adds 0.005 to every softmax coefficient of the experts
  (``expert_offset``; the paper's equation has 0);
* the edge frames are the minimal rotations, differentiable in the positions. The
  model with gated activations does not depend on the roll about the edge.
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies
# the annotations that TorchScript needs to resolve.
import copy
import math
from typing import Dict, Final, List, Optional, Tuple

import torch
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.featurizers import GaussianRBF, PolynomialCutoff
from xnn.common.models.base import InteratomicPotential
from xnn.common.models.constants import ExactFloat64Constants
from xnn.common.models.escn import (
    NORMS,
    EdgeFrames,
    EdgeRotations,
    GateActivation,
    RadialMLP,
    S2Grid,
    SeparableS2Activation,
    SO2Convolution,
    SO3Linear,
    make_norm,
)
from xnn.common.models.fast import FastPathModule
from xnn.common.models.mole import MoLELinear, make_linear
from xnn.common.models.ops import add_energies, gather_rows, scatter_sum
from xnn.common.models.recompute import recompute
from xnn.common.models.registry import register_model

TASKS = ("oc20", "omol", "omat", "odac", "omc")
_ACTIVATIONS = ("gate", "s2")
_FEED_FORWARD = ("spectral", "grid")
_EMBEDDINGS = ("table", "fourier")
#: Memory that a plain evaluation with forces keeps, in values per edge, coefficient, channel and block.
KEPT_PER_VALUE = 14
#: The same with the fused edge sums.
KEPT_PER_VALUE_FAST = 8
#: ``recompute="auto"`` never runs the edge sums in blocks below this estimate of the kept memory (bytes).
RECOMPUTE_MIN_BYTES = 1 << 30
#: Coefficients times channels times edges of one recompute block.
BLOCK_VALUES = 1 << 26
_MAX_CHARGE = 100
_MAX_SPIN = 100


class _IntegerEmbedding(nn.Module):
    """Embedding of an integer label of a structure (total charge or spin multiplicity).

    ``"table"`` looks the integer up; ``"fourier"`` maps it to ``(sin, cos)(2 pi w x)``
    with random frequencies ``w``. With ``null_zero`` the Fourier features of 0 are zero.
    """

    def __init__(self, kind: str, channels: int, low: int, high: int, null_zero: bool, trainable: bool):
        super().__init__()
        self.kind, self.low, self.high, self.null_zero = kind, low, high, null_zero
        shape = (high - low + 1, channels) if kind == "table" else (channels // 2,)
        self.weight = nn.Parameter(torch.randn(shape), requires_grad=trainable)

    def forward(self, x: Tensor) -> Tensor:
        if self.kind == "table":
            return self.weight[x - self.low]
        phase = x.to(self.weight.dtype).unsqueeze(1) * self.weight * (2.0 * math.pi)
        out = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
        return out.masked_fill((x == 0).unsqueeze(1), 0.0) if self.null_zero else out


class _ExpertRouting(nn.Module):
    """The coefficients ``(B, K)`` of the linear experts from global information (section 2.3)."""

    def __init__(self, channels: int, num_experts: int, n_elements: int, use_composition: bool,
                 dropout: float, composition_dropout: float, offset: float, extra_atoms: int = 0):
        super().__init__()
        self.offset, self.composition_dropout = float(offset), float(composition_dropout)
        self.extra_atoms = int(extra_atoms)
        self.composition_embedding = nn.Embedding(n_elements, channels) if use_composition else None
        hidden = 2 * num_experts
        self.mlp = nn.Sequential(
            nn.Linear((2 if use_composition else 1) * channels, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, num_experts), nn.SiLU())
        self.dropout = nn.Dropout(dropout)

    def forward(self, atomic_numbers: Tensor, batch: Tensor, system: Tensor) -> Tensor:
        parts = [system]
        if self.composition_embedding is not None:
            if self.training and self.composition_dropout > 0.0:
                keep = torch.rand(atomic_numbers.shape, device=batch.device) > self.composition_dropout
                atomic_numbers, batch = atomic_numbers[keep], batch[keep]
            n = system.shape[0]
            total = scatter_sum(self.composition_embedding(atomic_numbers), batch, n)
            count = torch.bincount(batch, minlength=n).add(self.extra_atoms).clamp(min=1).to(total.dtype)
            parts.insert(0, total / count.unsqueeze(1))
        logits = self.dropout(self.mlp(torch.cat(parts, dim=1)))
        return torch.softmax(logits, dim=1) + self.offset


class _EdgeInputs(nn.Module):
    """What the edges give every layer: invariant features, rotations into the edge frames, and back.

    The features are the Gaussians of the distance and an embedding of either element. The
    rotations back carry the envelope.
    """

    def __init__(self, n_rbf: int, cutoff: float, n_elements: int, edge_channels: int, lmax: int, mmax: int):
        super().__init__()
        # centers on [0, cutoff], width twice the spacing
        spacing = cutoff / (n_rbf - 1) if n_rbf > 1 else 1.0
        self.distance_expansion = GaussianRBF(n_rbf, cutoff, gamma=0.5 / (2.0 * spacing) ** 2)
        self.envelope = PolynomialCutoff(cutoff, p=5, factored=True)
        self.source_embedding = nn.Embedding(n_elements, edge_channels)
        self.target_embedding = nn.Embedding(n_elements, edge_channels)
        for table in (self.source_embedding, self.target_embedding):
            nn.init.uniform_(table.weight, -0.001, 0.001)
        self.frames = EdgeFrames(lmax)
        self.rotations = EdgeRotations(lmax, mmax, rescale=False)

    def forward(self, z_src: Tensor, z_dst: Tensor, edge_vec: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        vec = -edge_vec
        r = torch.linalg.norm(vec, dim=-1)
        rot, rot_inv = self.rotations.matrices(self.frames(vec))
        x_edge = torch.cat([self.distance_expansion(r), self.source_embedding(z_src), self.target_embedding(z_dst)],
                           dim=1)
        return x_edge, rot, rot_inv * self.envelope(r)[:, None, None]


class _EdgeSum(FastPathModule, nn.Module):
    """A sum over edges with fused kernels (see :meth:`UMA.set_use_fast`)."""

    def __init__(self):
        super().__init__()
        self.fast_active = False

    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Triton kernels on a CUDA device."""
        from xnn.gnn.fast.uma import supported
        return supported(device, dtype)


class _DegreeEmbedding(_EdgeSum):
    """The sum over the neighbors of radial ``m = 0`` coefficients, rotated back from the edge frames."""

    def __init__(self, radial: List[int], channels: int, lmax: int, scale: float):
        super().__init__()
        self.lmax, self.channels, self.scale = lmax, channels, float(scale)
        self.rad_func = RadialMLP(radial + [(lmax + 1) * channels])

    def forward(self, x_edge: Tensor, src: Tensor, dst: Tensor, rot_inv: Tensor, n: int) -> Tensor:
        coef = self.rad_func(x_edge).reshape(-1, self.lmax + 1, self.channels)
        if self.fast_active and not torch.jit.is_scripting():
            return self._sum_fast(coef, src, dst, rot_inv, n)
        # the m = 0 coefficients come first in the edge frames
        return scatter_sum(torch.bmm(rot_inv.narrow(2, 0, self.lmax + 1), coef), dst, n) / self.scale

    @torch.jit.unused
    def _sum_fast(self, coef: Tensor, src: Tensor, dst: Tensor, rot_inv: Tensor, n: int) -> Tensor:
        from xnn.gnn.fast.uma_kernels import rotate_back
        return rotate_back(coef, rot_inv.transpose(1, 2), src, dst, n, self.lmax, 0) / self.scale


class _Edgewise(_EdgeSum):
    """The message: two SO(2) convolutions in the edge frame, enveloped, rotated back and summed."""

    def __init__(self, channels: int, hidden_channels: int, lmax: int, mmax: int, radial: List[int],
                 activation: str, resolution: Optional[int], num_experts: int):
        super().__init__()
        gated = activation == "gate"
        self.lmax, self.mmax, self.gated = lmax, mmax, gated
        self.rotations = EdgeRotations(lmax, mmax, rescale=False)
        self.so2_conv_1 = SO2Convolution(
            2 * channels, hidden_channels, lmax, mmax, radial,
            extra_m0=(lmax if gated else 1) * hidden_channels, m_order_in=True, m_order_out=gated,
            num_experts=num_experts)
        self.act = (GateActivation(lmax, mmax, hidden_channels, m_order=True) if gated else
                    SeparableS2Activation(S2Grid(lmax, mmax, resolution, "integral")))
        self.so2_conv_2 = SO2Convolution(hidden_channels, channels, lmax, mmax, m_order_in=gated,
                                         m_order_out=True, num_experts=num_experts)

    def forward(self, x: Tensor, x_edge: Tensor, src: Tensor, dst: Tensor, rot: Tensor, rot_inv: Tensor,
                routing: Optional[Tuple[Tensor, List[int]]]) -> Tensor:
        if self.fast_active and not torch.jit.is_scripting():
            return self._forward_fast(x, x_edge, src, dst, rot, rot_inv, routing)
        msg = self.rotations.rotate(torch.cat([gather_rows(x, src), gather_rows(x, dst)], dim=2), rot)
        msg, extra = self.so2_conv_1(msg, x_edge, False, routing)
        msg = self.act(extra, msg)
        msg, _ = self.so2_conv_2(msg, x_edge, False, routing)
        return scatter_sum(self.rotations.rotate_inv(msg, rot_inv), dst, x.shape[0])

    @torch.jit.unused
    def _forward_fast(self, x: Tensor, x_edge: Tensor, src: Tensor, dst: Tensor, rot: Tensor, rot_inv: Tensor,
                      routing: Optional[Tuple[Tensor, List[int]]]) -> Tensor:
        """The message with its rotations, radial weights and sums in fused kernels."""
        from xnn.gnn.fast.uma_kernels import gate, gather_rotate, linear_maps, rotate_back
        e = src.shape[0]
        msg = gather_rotate(x, rot, self.so2_conv_1.rad_func(x_edge), src, dst, self.lmax, self.mmax)
        if self.gated:
            rows = msg.shape[1]
            msg = linear_maps(self.so2_conv_1, msg.view(e, rows * msg.shape[2]), routing)
            msg = linear_maps(self.so2_conv_2, gate(msg, self.so2_conv_1.out_channels, self.lmax, self.mmax), routing)
            msg = msg.view(e, rows, x.shape[2])
        else:
            msg, extra = self.so2_conv_1(msg, x_edge, True, routing)
            msg, _ = self.so2_conv_2(self.act(extra, msg), x_edge, False, routing)
        return rotate_back(msg, rot_inv.transpose(1, 2), src, dst, x.shape[0], self.lmax, self.mmax)


class _SpectralFeedForward(nn.Module):
    """Nodewise update: linear maps per degree around a gated activation."""

    def __init__(self, channels: int, hidden_channels: int, lmax: int):
        super().__init__()
        self.scalar_mlp = nn.Sequential(nn.Linear(channels, lmax * hidden_channels), nn.SiLU())
        self.so3_linear_1 = SO3Linear(channels, hidden_channels, lmax)
        self.act = GateActivation(lmax, lmax, hidden_channels)
        self.so3_linear_2 = SO3Linear(hidden_channels, channels, lmax)

    def forward(self, x: Tensor) -> Tensor:
        gates = self.scalar_mlp(x.select(1, 0))
        return self.so3_linear_2(self.act(gates, self.so3_linear_1(x)))


class _GridFeedForward(nn.Module):
    """Nodewise update: a three-layer MLP on sphere samples."""

    def __init__(self, channels: int, hidden_channels: int, lmax: int, resolution: Optional[int]):
        super().__init__()
        self.grid = S2Grid(lmax, lmax, resolution, "integral")
        self.grid_mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=False), nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels, bias=False), nn.SiLU(),
            nn.Linear(hidden_channels, channels, bias=False))

    def forward(self, x: Tensor) -> Tensor:
        return self.grid.from_grid(self.grid_mlp(self.grid.to_grid(x)))


class UMABlock(nn.Module):
    """Edgewise and nodewise updates, each after a normalization and with a residual connection."""

    def __init__(self, channels: int, hidden_channels: int, lmax: int, mmax: int, radial: List[int],
                 norm_type: str, activation: str, feed_forward: str, resolution: Optional[int],
                 num_experts: int):
        super().__init__()
        self.norm_1 = make_norm(norm_type, lmax, channels)
        self.edge_wise = _Edgewise(channels, hidden_channels, lmax, mmax, radial, activation, resolution,
                                   num_experts)
        self.norm_2 = make_norm(norm_type, lmax, channels)
        self.atom_wise = (_SpectralFeedForward(channels, hidden_channels, lmax) if feed_forward == "spectral"
                          else _GridFeedForward(channels, hidden_channels, lmax, resolution))

    def prepare(self, x: Tensor, system: Tensor) -> Tensor:
        """The normalized features ``(N, (L + 1)^2, C)`` with the structure embedding on degree 0."""
        h = self.norm_1(x)
        return torch.cat([h.narrow(1, 0, 1) + system.unsqueeze(1), h.narrow(1, 1, h.shape[1] - 1)], dim=1)

    def update(self, x: Tensor, message: Tensor) -> Tensor:
        """The features after the message of :attr:`edge_wise` and the nodewise update."""
        x = x + message
        return x + self.atom_wise(self.norm_2(x))


@register_model("uma")
class UMA(ExactFloat64Constants, InteratomicPotential):
    """UMA: an eSEN network with charge, spin and task inputs and mixtures of linear experts.

    See the module docstring for the architecture. The defaults are UMA-S (Table 6 of
    the paper and the released training configuration): four blocks of 128 channels up to
    degree 2 and 32 experts. UMA-M has ``n_interactions=10, l_max=4, n_rbf=128``; UMA-L
    has ``n_interactions=16, l_max=6, n_features=256, hidden_channels=256,
    edge_channels=256, n_rbf=256, num_experts=0``. With ``num_experts=0`` and one task
    the model is eSEN with charge and spin inputs.

    Parameters
    ----------
    n_features : int, optional
        Channels per coefficient ``C``, even, by default 128.
    n_interactions : int, optional
        Number of blocks, by default 4.
    cutoff : float, optional
        Neighbor-list radius (Angstrom), by default 6.0.
    n_rbf : int, optional
        Number of Gaussians of the distance basis, by default 64.
    l_max, m_max : int, optional
        Highest degree, and highest order kept in the edge frames, by default 2 and 2.
    hidden_channels : int, optional
        Hidden channels of the convolutions, feed-forward networks and energy MLP, by default 128.
    edge_channels : int, optional
        Width of the element embeddings of the edges and of the radial functions, by default 128.
    num_experts : int, optional
        Linear experts per SO(2) map, 0 for a dense model, by default 32.
    expert_dropout, composition_dropout : float, optional
        Dropout of the routing logits (default 0.05) and of the atoms in the composition (default 0).
    composition_extra_atoms : int, optional
        Empty atoms counted in the average of the composition, by default 0. With 1, as in the UMA 1.0 and
        UMA-S-1.2 checkpoints, the expert coefficients depend weakly on the size of the structure, so the
        energy is not exactly extensive.
    expert_offset : float, optional
        Added to every expert coefficient, by default 0.005 (0 in the paper).
    use_composition : bool, optional
        Route the experts by the composition too, by default True.
    tasks : list of str, optional
        The tasks (levels of theory), by default the five training sets of the paper.
    task : str, optional
        The task of structures that name none, by default the first of ``tasks``.
    spin_tasks : list of str, optional
        The tasks that read the spin multiplicity, by default ``("omol",)``, those of them in ``tasks``.
    charge_spin_embedding : str, optional
        ``"table"`` (default) or ``"fourier"``.
    train_charge_spin_embedding, train_task_embedding : bool, optional
        Whether these embeddings are trained (default True) or stay random (default False).
    norm_type : str, optional
        ``"rms_norm_sh"`` (default), ``"layer_norm_sh"`` or ``"layer_norm"``.
    activation : str, optional
        Activation of the edge features: ``"gate"`` (default) or ``"s2"``.
    feed_forward : str, optional
        ``"spectral"`` (default) or ``"grid"``.
    grid_resolution : int, optional
        Sphere samples per angle of ``"s2"`` and ``"grid"``; by default the smallest exact grid.
    degree_scale : float, optional
        Divides the neighbor sum of the initial embedding, by default 5.0.
    charge_channels, spin_channels : int, optional
        Leading scalar channels (the spin ones after the charge ones) shifted after every
        block to sum to the total charge and to the number of unpaired electrons, by default 0.
    direct_forces : bool, optional
        Predict the forces with a linear head (the pre-training stage; not conservative), by default False.
    task_heads : bool, optional
        Give every task its own weight matrices in the energy MLP, with shared biases, as in the
        UMA-S-1.2.1 checkpoint. By default False: one MLP for all tasks.
    n_elements : int, optional
        Size of the element embeddings, indexed by ``Z``, by default 100.
    energy_shift, energy_scale : float, optional
        Per-atom energy standardization, by default 0 and 1.
    species : list of int, optional
        Only used to interpret ``atomic_energies``.
    atomic_energies : array-like, optional
        Reference energies per species, for every task (see :meth:`set_atomic_energies`).

    Attributes
    ----------
    atom_ref : torch.nn.Embedding
        Reference energies, row ``n_elements * task + Z``, initialized to zero. In float64 also in a
        float32 model, unless it has ``pure_float32``.
    task : str
        The task of structures without a ``head`` index (see :meth:`set_task`).
    recompute : str
        ``"auto"`` (default): in evaluation mode on a GPU, the edge sums run in blocks of edges
        when the intermediates of the plain pass would not fit in the free memory. The blocks keep
        only their inputs and are evaluated again in the backward pass (the same values, more
        time). ``"on"``: always; ``"off"``: never. Set with
        :func:`~xnn.gnn.models.set_recompute_radial`.
    """

    recompute: str
    #: recomputes its edge sums on request (see set_recompute_radial)
    radial_recompute = True
    lmax: Final[int]
    n_features: Final[int]
    n_elements: Final[int]
    direct_forces: Final[bool]
    balanced: Final[bool]

    def __init__(self, n_features: int = 128, n_interactions: int = 4, cutoff: float = 6.0, n_rbf: int = 64,
                 l_max: int = 2, m_max: int = 2, hidden_channels: int = 128, edge_channels: int = 128,
                 num_experts: int = 32, expert_dropout: float = 0.05, composition_dropout: float = 0.0,
                 composition_extra_atoms: int = 0,
                 expert_offset: float = 0.005, use_composition: bool = True, tasks=TASKS,
                 task: Optional[str] = None, spin_tasks=None,
                 charge_spin_embedding: str = "table", train_charge_spin_embedding: bool = True,
                 train_task_embedding: bool = False, norm_type: str = "rms_norm_sh", activation: str = "gate",
                 feed_forward: str = "spectral", grid_resolution: Optional[int] = None,
                 degree_scale: float = 5.0, charge_channels: int = 0, spin_channels: int = 0,
                 direct_forces: bool = False, task_heads: bool = False, n_elements: int = 100,
                 energy_shift: float = 0.0,
                 energy_scale: float = 1.0, species=None, atomic_energies=None):
        super().__init__()
        if not 1 <= m_max <= l_max:
            raise ValueError(f"need 1 <= m_max <= l_max, got m_max={m_max}, l_max={l_max}")
        for name, value, allowed in (("norm_type", norm_type, NORMS), ("activation", activation, _ACTIVATIONS),
                                     ("feed_forward", feed_forward, _FEED_FORWARD),
                                     ("charge_spin_embedding", charge_spin_embedding, _EMBEDDINGS)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if n_features % 2:
            raise ValueError(f"n_features must be even, got {n_features}")
        if charge_channels + spin_channels > n_features:
            raise ValueError("charge_channels + spin_channels must not exceed n_features")
        self.tasks = [str(t) for t in tasks]
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError(f"tasks must be distinct names, got {self.tasks}")
        spin_tasks = [t for t in ("omol",) if t in self.tasks] if spin_tasks is None else list(spin_tasks)
        if not set(spin_tasks) <= set(self.tasks):
            raise ValueError(f"spin_tasks {spin_tasks} are not all in tasks {self.tasks}")
        self.task = self.tasks[0] if task is None else str(task)
        self._task_index(self.task)
        self.register_buffer("reads_spin", torch.tensor([t in spin_tasks for t in self.tasks]), persistent=False)
        self.cutoff = float(cutoff)
        if species is not None:
            self.species = [int(z) for z in species]
        self.n_features = n_features
        self.node_feature_dim = n_features
        self.n_elements = n_elements
        self.lmax, self.mmax = l_max, m_max
        self.num_experts = num_experts
        self.charge_channels, self.spin_channels = charge_channels, spin_channels
        self.balanced = charge_channels + spin_channels > 0
        self.direct_forces = bool(direct_forces)

        # the inputs of a structure: charge, spin and task, mixed into one vector
        self.charge_embedding = _IntegerEmbedding(charge_spin_embedding, n_features, -_MAX_CHARGE, _MAX_CHARGE,
                                                  False, train_charge_spin_embedding)
        self.spin_embedding = _IntegerEmbedding(charge_spin_embedding, n_features, 0, _MAX_SPIN, True,
                                                train_charge_spin_embedding)
        self.task_embedding = nn.Embedding(len(self.tasks), n_features)
        self.task_embedding.weight.requires_grad_(bool(train_task_embedding))
        self.mix_system = nn.Linear(3 * n_features, n_features)
        self.routing = (_ExpertRouting(n_features, num_experts, n_elements, use_composition, expert_dropout,
                                       composition_dropout, expert_offset, composition_extra_atoms)
                        if num_experts > 0 else None)

        self.sphere_embedding = nn.Embedding(n_elements, n_features)
        self.edges = _EdgeInputs(n_rbf, cutoff, n_elements, edge_channels, l_max, m_max)
        radial = [n_rbf + 2 * edge_channels, edge_channels, edge_channels]
        self.degree_embedding = _DegreeEmbedding(radial, n_features, l_max, degree_scale)
        self.blocks = nn.ModuleList([
            UMABlock(n_features, hidden_channels, l_max, m_max, radial, norm_type, activation, feed_forward,
                     grid_resolution, num_experts)
            for _ in range(n_interactions)])
        self.norm = make_norm(norm_type, l_max, n_features)
        self.task_heads = bool(task_heads)
        heads = len(self.tasks) if self.task_heads else 0  # one expert per task, picked by the task alone
        self.energy_block = nn.Sequential(
            make_linear(n_features, hidden_channels, True, heads), nn.SiLU(),
            make_linear(hidden_channels, hidden_channels, True, heads), nn.SiLU(),
            make_linear(hidden_channels, 1, True, heads))
        self.force_block = SO3Linear(n_features, 1, 1) if self.direct_forces else None
        self._register_reference("energy_shift", float(energy_shift))
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))
        self.atom_ref = self._reference_embedding(n_elements * len(self.tasks))
        if atomic_energies is not None:
            if species is None:
                raise ValueError("species is required to map atomic_energies")
            self.set_atomic_energies(species, atomic_energies)

        # filled by merge_experts: the system the experts are summed for
        self.merged = False
        self.recompute = "auto"
        # the fused edge sums (see set_use_fast); "auto" takes them where measured faster
        self.use_fast = "auto"
        self.register_buffer("merged_system", torch.zeros(1, n_features), persistent=False)
        self.register_buffer("merged_composition", torch.zeros(n_elements), persistent=False)
        self.register_buffer("merged_targets", torch.zeros(1, charge_channels + spin_channels), persistent=False)
        self.merged_atoms = 0  # the number of atoms, where the experts depend on it
        self.merged_task = 0
        self.merged_charge = 0
        self.merged_spin = 0

    @torch.jit.unused
    @torch.jit.unused
    def set_use_fast(self, use_fast) -> "UMA":
        """Choose the implementation of the edge sums.

        Parameters
        ----------
        use_fast : bool or str
            ``"auto"`` (the default): the fused GPU kernels of :mod:`xnn.gnn.fast.uma` where
            they are available and faster for the input (a CUDA device, Triton, a graph above
            the size crossover measured for evaluation, ``AUTO_POLICY``, or for training,
            ``AUTO_POLICY_TRAINING``); ``True``: wherever they are available; ``False``: always
            the reference implementation. The kernels are twice differentiable, so force
            training takes them as well.

        Returns
        -------
        UMA
            ``self``.
        """
        from xnn.common.models.fast import resolve_use_fast
        self.use_fast = resolve_use_fast(use_fast)
        return self

    @torch.jit.unused
    def _select_fast(self, num_edges: int) -> None:
        """Switch the fused edge sums on or off for one evaluation."""
        from xnn.common.models.fast import fast_modules, select
        from xnn.gnn.fast.uma import AUTO_POLICY, AUTO_POLICY_TRAINING
        like = self.mix_system.weight
        select(fast_modules(self), self.use_fast, AUTO_POLICY_TRAINING if self.training else AUTO_POLICY,
               like.device, like.dtype, num_edges)

    @torch.jit.ignore
    def set_atomic_energies(self, species, values, task: Optional[str] = None) -> None:
        """Initialize the reference energies ``atom_ref`` of one task, or of all of them.

        Parameters
        ----------
        species : list of int
            Atomic numbers the values refer to, in order.
        values : array-like
            One reference energy per entry of ``species``.
        task : str, optional
            The task; ``None`` (default) for every task.

        Raises
        ------
        ValueError
            If the number of values does not match the number of species.
        """
        species = [int(z) for z in species]
        energies = torch.as_tensor(values, dtype=self.atom_ref.weight.dtype, device=self.atom_ref.weight.device)
        if energies.numel() != len(species):
            raise ValueError(f"got {energies.numel()} atomic energies for {len(species)} species")
        tasks = range(len(self.tasks)) if task is None else [self._task_index(task)]
        with torch.no_grad():
            for t in tasks:
                self.atom_ref.weight[torch.tensor(species) + t * self.n_elements, 0] = energies

    @torch.jit.ignore
    def reference_rows(self) -> Tensor:
        """The rows ``(n_elements, 1)`` of :attr:`atom_ref` that belong to :attr:`task` (a view)."""
        start = self._task_index(self.task) * self.n_elements
        return self.atom_ref.weight[start:start + self.n_elements]

    @torch.jit.ignore
    def _task_index(self, task: str) -> int:
        if task not in self.tasks:
            raise ValueError(f"unknown task {task!r}, the model has {self.tasks}")
        return self.tasks.index(task)

    @torch.jit.ignore
    def set_task(self, task: str) -> "UMA":
        """Choose the task of structures without a ``head`` index.

        Parameters
        ----------
        task : str
            One of ``tasks``.

        Returns
        -------
        UMA
            ``self``.
        """
        self._task_index(task)
        if self.merged and task != self.task:
            raise ValueError(f"the experts are merged for task {self.task!r}; merge the original model again")
        self.task = task
        return self

    @torch.jit.ignore
    def _labels(self, data: AtomicGraph) -> Tuple[Tensor, Tensor, Tensor]:
        """Integer charge, spin token and task index ``(B,)`` of every structure."""
        n, device = data.num_graphs, data.pos.device
        task = data.head if data.head is not None else torch.full((n,), self._task_index(self.task), device=device)
        task = task.long()
        charge = (torch.zeros(n, dtype=torch.long, device=device) if data.total_charge is None
                  else torch.round(data.total_charge).long())
        spin = (torch.ones(n, dtype=torch.long, device=device) if data.spin_multiplicity is None
                else torch.round(data.spin_multiplicity).long())
        ok = ((task >= 0) & (task < len(self.tasks)) & (charge.abs() <= _MAX_CHARGE)
              & (spin >= 0) & (spin <= _MAX_SPIN)).all()
        if not bool(ok):
            raise ValueError(f"UMA needs head indices below {len(self.tasks)}, charges within +-{_MAX_CHARGE} "
                             f"and spin multiplicities from 0 to {_MAX_SPIN}")
        return charge, torch.where(self.reads_spin[task], spin, torch.zeros_like(spin)), task

    @torch.jit.ignore
    def _system_embedding(self, charge: Tensor, spin: Tensor, task: Tensor) -> Tensor:
        """The mixed embedding ``(B, C)`` of charge, spin and task."""
        return nn.functional.silu(self.mix_system(torch.cat([
            self.charge_embedding(charge), self.spin_embedding(spin), self.task_embedding(task)], dim=1)))

    @torch.jit.ignore
    def _targets(self, charge: Tensor, spin: Tensor, dtype: torch.dtype) -> Tensor:
        """The sums ``(B, n)`` of the balanced channels: the charge and the number of unpaired electrons."""
        charge, unpaired = charge.to(dtype).unsqueeze(1), (spin - 1).to(dtype).unsqueeze(1)
        return torch.cat([charge.expand(-1, self.charge_channels), unpaired.expand(-1, self.spin_channels)], dim=1)

    def _balance(self, x: Tensor, targets: Optional[Tensor], batch: Tensor) -> Tensor:
        """Shift the leading scalar channels so that they sum to ``targets`` ``(B, n)`` over each structure."""
        assert targets is not None
        b, k = targets.shape
        q = x[:, 0, :k]
        count = torch.bincount(batch, minlength=b).to(x.dtype).unsqueeze(1)
        q = q - gather_rows((scatter_sum(q, batch, b) - targets) / count, batch)
        return torch.cat([torch.cat([q, x[:, 0, k:]], dim=1).unsqueeze(1), x[:, 1:]], dim=1)

    def _embed(self, atomic_numbers: Tensor, system: Tensor, neighbors: Tensor) -> Tensor:
        """The initial features: the neighbor sums plus the element and structure embeddings on degree 0."""
        x0 = neighbors.narrow(1, 0, 1) + (self.sphere_embedding(atomic_numbers) + system).unsqueeze(1)
        return torch.cat([x0, neighbors.narrow(1, 1, neighbors.shape[1] - 1)], dim=1)

    def _representation(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor, system: Tensor,
                        batch: Tensor, routing: Optional[Tuple[Tensor, List[int]]],
                        targets: Optional[Tensor]) -> Tensor:
        """The features ``(N, (L + 1)^2, C)`` after the last block."""
        src, dst = edge_index[0], edge_index[1]
        x_edge, rot, rot_inv = self.edges(atomic_numbers.index_select(0, src), atomic_numbers.index_select(0, dst),
                                          edge_vec)
        x = self._embed(atomic_numbers, system,
                        self.degree_embedding(x_edge, src, dst, rot_inv, atomic_numbers.shape[0]))
        for block in self.blocks:
            x = block.update(x, block.edge_wise(block.prepare(x, system), x_edge, src, dst, rot, rot_inv, routing))
            if self.balanced:
                x = self._balance(x, targets, batch)
        return x

    @torch.jit.unused
    def _use_blocks(self, edge_vec: Tensor) -> bool:
        """Whether the edge sums run in recompute blocks."""
        if self.recompute == "off":
            return False
        if self.recompute == "on":
            return True
        if (self.training and torch.is_grad_enabled()) or edge_vec.device.type != "cuda":
            return False
        values = edge_vec.shape[0] * (self.lmax + 1) ** 2 * self.n_features * len(self.blocks)
        fast = self.degree_embedding.fast_active
        needed = (KEPT_PER_VALUE_FAST if fast else KEPT_PER_VALUE) * values * edge_vec.element_size()
        if needed < RECOMPUTE_MIN_BYTES:
            return False
        free = (torch.cuda.mem_get_info(edge_vec.device)[0] + torch.cuda.memory_reserved(edge_vec.device)
                - torch.cuda.memory_allocated(edge_vec.device))
        return needed > 0.8 * free

    @torch.jit.unused
    def _representation_blocks(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor, system: Tensor,
                               batch: Tensor, routing: Optional[Tuple[Tensor, List[int]]],
                               targets: Optional[Tensor]) -> Tensor:
        """:meth:`_representation` with the edge sums in blocks of edges that keep only their inputs (the
        parameters among them, so that their gradients flow) and are evaluated again in the backward passes.
        The features and rotations of the edges are formed once."""
        n, e = atomic_numbers.shape[0], edge_vec.shape[0]
        size = max(BLOCK_VALUES // ((self.lmax + 1) ** 2 * self.n_features), 1)
        starts = range(0, max(e, 1), size)
        edges = self.edges(atomic_numbers[edge_index[0]], atomic_numbers[edge_index[1]], edge_vec)
        # cut once: every slice taken anew would fill a gradient of all edges
        parts = list(zip(*(torch.split(t, size) for t in edges)))
        coefficients = None if routing is None else routing[0]
        ends = [] if routing is None else torch.tensor([0] + routing[1]).cumsum(0).tolist()

        def edge_sum(layer, evaluate, *x: Tensor) -> Tensor:
            own = dict(layer.named_parameters())
            names, tensors = list(own), list(own.values())
            if coefficients is not None:
                tensors.append(coefficients)
            total = None
            for a, edge in zip(starts, parts):
                b = min(a + size, e)
                src, dst = edge_index[0, a:b], edge_index[1, a:b]
                sizes = [max(min(hi, b) - max(lo, a), 0) for lo, hi in zip(ends, ends[1:])]

                def block(x_edge, rot, rot_inv, *args, src=src, dst=dst, sizes=sizes):
                    inputs, params = args[:len(x)], args[len(x):]
                    route = None if coefficients is None else (params[-1], sizes)
                    return torch.func.functional_call(layer, dict(zip(names, params)), evaluate(
                        inputs, (x_edge, rot, rot_inv), src, dst, route))

                part = recompute(block, *edge, *x, *tensors)
                total = part if total is None else total + part
            return total

        def degree(inputs, edge, src, dst, route):
            return edge[0], src, dst, edge[2], n

        def messages(inputs, edge, src, dst, route):
            return inputs[0], edge[0], src, dst, edge[1], edge[2], route

        x = self._embed(atomic_numbers, system, edge_sum(self.degree_embedding, degree))
        for block in self.blocks:
            x = block.update(x, edge_sum(block.edge_wise, messages, block.prepare(x, system)))
            if self.balanced:
                x = self._balance(x, targets, batch)
        return x

    @torch.jit.unused
    def _task_energies(self, x: Tensor, task: Tensor) -> Tensor:
        """The energy MLP ``(N, 1)`` with the weights of the task ``(N,)`` of every atom."""
        present = torch.unique(task).tolist()
        rows, parts = [], []
        for t in present:
            rows.append(torch.nonzero(task == t).squeeze(1))
            h = x if len(present) == 1 else x[rows[-1]]
            for layer in self.energy_block:
                h = nn.functional.linear(h, layer.weight[t], layer.bias) if isinstance(layer, MoLELinear) else layer(h)
            parts.append(h)
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts)[torch.argsort(torch.cat(rows))]

    def _evaluate(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor, system: Tensor,
                  batch: Tensor, routing: Optional[Tuple[Tensor, List[int]]],
                  targets: Optional[Tensor], task: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """The final features ``(N, (L + 1)^2, C)`` and the scaled per-atom energies without references.

        ``task`` ``(N,)`` is the task of every atom, ``None`` where one energy MLP serves them all."""
        if not torch.jit.is_scripting() and self._use_blocks(edge_vec):
            x = self._representation_blocks(atomic_numbers, edge_index, edge_vec, system, batch, routing, targets)
        else:
            x = self._representation(atomic_numbers, edge_index, edge_vec, system, batch, routing, targets)
        x = self.norm(x)
        scalars = x.select(1, 0)
        out = self._task_energies(scalars, task) if task is not None else self.energy_block(scalars)
        energy = self.energy_scale * out.squeeze(-1)
        return x, energy

    @torch.jit.ignore
    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """Energies (and, with ``direct_forces``, forces) of a batched graph.

        Parameters
        ----------
        data : AtomicGraph
            Batched atomic graph. Reads ``total_charge`` (missing = 0), ``spin_multiplicity``
            (missing = 1) and ``head``, the task index (missing = :attr:`task`).

        Returns
        -------
        dict of str to Tensor
            ``"node_energy"`` ``(N,)``, ``"energy"`` ``(B,)``, ``"node_features"`` (the
            degree-0 channels of the final features) and, with ``direct_forces``,
            ``"forces"`` ``(N, 3)``.
        """
        z, batch, n = data.atomic_numbers, data.batch, data.num_graphs
        charge, spin, task = self._labels(data)
        self._select_fast(int(data.edge_index.shape[1]))
        edge_index, edge_vec = data.edge_index, data.edge_vectors()
        routing: Optional[Tuple[Tensor, List[int]]] = None
        if self.merged:
            self._check_merged(z, batch, charge, spin, task)
            system = self.merged_system.expand(n, -1)
        else:
            system = self._system_embedding(charge, spin, task)
            if self.routing is not None:
                coefficients = self.routing(z, batch, system)
                sizes = [int(edge_index.shape[1])]
                if n > 1:
                    # the experts act on the edges structure by structure
                    owner = batch[edge_index[1]]
                    if bool((owner[1:] < owner[:-1]).any()):
                        order = torch.argsort(owner, stable=True)
                        edge_index, edge_vec = edge_index[:, order], edge_vec[order]
                    sizes = torch.bincount(owner, minlength=n).tolist()
                routing = (coefficients, sizes)
        targets = self._targets(charge, spin, system.dtype) if self.balanced else None
        x, energy = self._evaluate(z, edge_index, edge_vec, system[batch], batch, routing, targets,
                                   task[batch] if self.task_heads and not self.merged else None)
        reference = self.energy_shift + self.atom_ref(z + self.n_elements * task[batch]).squeeze(-1)
        # references of up to 1e5 eV are summed on their own, so they do not round the learned part
        out = {"node_energy": add_energies(energy, reference),
               "energy": self.aggregate_energy(energy, data) + self.aggregate_energy(reference, data),
               "node_features": x.select(1, 0)}
        if self.force_block is not None:
            vectors = self.force_block(x.narrow(1, 0, 4))[:, 1:4, 0]
            out["forces"] = (self.energy_scale * (vectors @ self.edges.frames.basis)).to(data.pos.dtype)
        return out

    @torch.jit.export
    def node_features_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                             edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible core of a merged model: degree-0 features and per-atom energies.

        With ``charge_channels`` or ``spin_channels`` the atoms must be those of the whole system.

        Parameters
        ----------
        atomic_numbers : Tensor
            Per-atom atomic numbers ``(N,)``.
        edge_index : Tensor
            Edge index ``(2, E)``; row 0 the neighbor ``j``, row 1 the center ``i``.
        edge_vec : Tensor
            Edge vectors ``r_i - r_j`` (with any periodic image shift), ``(E, 3)``.

        Returns
        -------
        tuple of Tensor
            The degree-0 channels of the final features ``(N, C)`` and the per-atom
            energies ``(N,)``.

        Raises
        ------
        RuntimeError
            Before :meth:`merge_experts` (the experts and the charge, spin and task depend on
            the whole structure), and with ``direct_forces``.
        """
        if self.direct_forces:
            raise RuntimeError("a UMA with direct_forces has no energy-only core (its forces are not the "
                               "gradient of the energy)")
        if not self.merged:
            raise RuntimeError("merge the model for one composition, charge, spin and task first: "
                               "model.merge_experts(atomic_numbers, charge, spin_multiplicity, task)")
        system = self.merged_system.expand(atomic_numbers.shape[0], -1)
        targets: Optional[Tensor] = None
        if self.balanced:
            targets = self.merged_targets
        x, energy = self._evaluate(atomic_numbers, edge_index, edge_vec, system, torch.zeros_like(atomic_numbers),
                                   None, targets, None)
        reference = self.energy_shift + self.atom_ref(atomic_numbers + self.n_elements * self.merged_task).squeeze(-1)
        return x.select(1, 0), add_energies(energy, reference)

    @torch.jit.export
    def node_energy(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor) -> Tensor:
        """Per-atom energy ``(N,)`` of a merged model (the LAMMPS / TorchScript entry point)."""
        return self.node_features_energy(atomic_numbers, edge_index, edge_vec)[1]

    @torch.jit.ignore
    def _composition(self, atomic_numbers: Tensor, batch: Tensor, n: int) -> Tensor:
        """Element fractions ``(B, n_elements)`` of every structure."""
        counts = torch.bincount(batch * self.n_elements + atomic_numbers, minlength=n * self.n_elements)
        counts = counts.view(n, self.n_elements).to(self.merged_composition.dtype)
        return counts / counts.sum(dim=1, keepdim=True).clamp(min=1.0)

    @torch.jit.ignore
    def _check_merged(self, atomic_numbers: Tensor, batch: Tensor, charge: Tensor, spin: Tensor,
                      task: Tensor) -> None:
        """Refuse a structure other than the ones the experts are merged for."""
        n = charge.shape[0]
        same = ((charge == self.merged_charge) & (spin == self.merged_spin) & (task == self.merged_task)).all()
        if self.num_experts > 0:
            fractions = self._composition(atomic_numbers, batch, n)
            same = same & ((fractions - self.merged_composition).abs() < 1e-5).all()
        if self.merged_atoms > 0:
            same = same & (torch.bincount(batch, minlength=n) == self.merged_atoms).all()
        if not bool(same):
            raise ValueError("the experts of this model are merged for another composition, charge, spin or task; "
                             "call merge_experts on the original model for this system")

    @torch.jit.ignore
    @torch.no_grad()
    def merge_experts(self, atomic_numbers, charge: int = 0, spin_multiplicity: int = 1,
                      task: Optional[str] = None) -> "UMA":
        """The model with its experts summed for one system (section 2.3, eq. 2).

        The merged model has the speed and memory of a dense model. It is meant for
        simulations: it takes only structures with the same element fractions, charge, spin
        and task, and is the form that is exported to TorchScript and LAMMPS.

        Parameters
        ----------
        atomic_numbers : array-like of int
            Atomic numbers of the system (only the element fractions matter).
        charge : int, optional
            Total charge, by default 0.
        spin_multiplicity : int, optional
            Spin multiplicity ``2S + 1``, by default 1.
        task : str, optional
            One of ``tasks``, by default :attr:`task`.

        Returns
        -------
        UMA
            A merged copy in evaluation mode; this model is unchanged.
        """
        if self.merged:
            raise ValueError("the model is merged already; merge the original model again")
        out = copy.deepcopy(self).eval()
        out.task = self.task if task is None else task
        device = self.atom_ref.weight.device
        z = torch.as_tensor(atomic_numbers, dtype=torch.long, device=device).reshape(-1)
        batch = torch.zeros_like(z)
        index = torch.tensor([out._task_index(out.task)], device=device)
        q = torch.tensor([int(charge)], device=device)
        s = torch.tensor([int(spin_multiplicity) if bool(self.reads_spin[index]) else 0], device=device)
        if abs(int(charge)) > _MAX_CHARGE or not 0 <= int(s) <= _MAX_SPIN:
            raise ValueError(f"the charge must be within +-{_MAX_CHARGE} and the spin multiplicity from 0 to "
                             f"{_MAX_SPIN}")
        system = out._system_embedding(q, s, index)
        out.merged_system.copy_(system)
        out.merged_composition.copy_(self._composition(z, batch, 1)[0])
        out.merged_task, out.merged_charge, out.merged_spin = int(index), int(q), int(s)
        out.merged_targets.copy_(self._targets(q, s, system.dtype))
        if out.routing is not None:
            if out.routing.extra_atoms > 0:
                out.merged_atoms = int(z.shape[0])
            coefficients = out.routing(z, batch, system)
            for conv in [m for m in out.modules() if isinstance(m, SO2Convolution)]:
                conv.fc_m0 = conv.fc_m0.merged(coefficients)
                for part in conv.so2_m_conv:
                    part.fc = part.fc.merged(coefficients)
                conv.mixed = False
            out.routing = None
        if out.task_heads:
            chosen = nn.functional.one_hot(index, len(out.tasks)).to(system.dtype)
            out.energy_block = nn.Sequential(*[
                layer.merged(chosen) if isinstance(layer, MoLELinear) else layer for layer in out.energy_block])
        assert not any(isinstance(m, MoLELinear) for m in out.modules())
        out.merged = True
        return out

    @classmethod
    def from_config(cls, cfg) -> "UMA":
        """Build a :class:`UMA` from a configuration object.

        Core fields: ``cfg.n_features`` (``C``), ``cfg.n_interactions``, ``cfg.n_rbf``,
        ``cfg.cutoff``. Everything else is a keyword argument of the class read from
        ``cfg.extra``; ``atomic_energies`` can also be a mapping ``{Z: E}`` for every
        task or ``{task: {Z: E}}``.

        Parameters
        ----------
        cfg : xnn.common.config.schema.ModelConfig
            The core model config.

        Returns
        -------
        UMA
            Instantiated model.
        """
        from xnn.common.config.coerce import coerce_per_species, coerce_species
        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        species = coerce_species(extra.get("species")) if extra.get("species") is not None else None
        kwargs = {}
        for key, kind in (("l_max", int), ("m_max", int), ("hidden_channels", int), ("edge_channels", int),
                          ("num_experts", int), ("expert_dropout", float), ("composition_dropout", float),
                          ("composition_extra_atoms", int),
                          ("expert_offset", float), ("use_composition", bool), ("tasks", list), ("task", str),
                          ("spin_tasks", list), ("charge_spin_embedding", str),
                          ("train_charge_spin_embedding", bool), ("train_task_embedding", bool),
                          ("norm_type", str), ("activation", str), ("feed_forward", str),
                          ("grid_resolution", int), ("degree_scale", float), ("charge_channels", int),
                          ("spin_channels", int), ("direct_forces", bool), ("task_heads", bool), ("n_elements", int),
                          ("energy_shift", float), ("energy_scale", float)):
            if key in extra and extra[key] is not None:
                kwargs[key] = kind(extra[key])
        energies = extra.get("atomic_energies")
        per_task = {}
        if isinstance(energies, dict):
            # {task: {Z: E}}, or {Z: E} for every task
            named = {k: v for k, v in energies.items() if k in kwargs.get("tasks", TASKS)}
            per_task, energies = (named if len(named) == len(energies) else {None: energies}), None
        model = cls(n_features=cfg.n_features, n_interactions=cfg.n_interactions, cutoff=cfg.cutoff,
                    n_rbf=cfg.n_rbf, species=species,
                    atomic_energies=coerce_per_species(energies, species or [], "atomic_energies"), **kwargs)
        for task, table in per_task.items():
            model.set_atomic_energies(coerce_species(list(table)), [float(v) for v in table.values()], task)
        return model
