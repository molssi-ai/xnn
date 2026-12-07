"""The contract every model obeys.

A model is an ``nn.Module`` that maps an :class:`AtomicGraph` to a dict with at
least:

    {"node_energy": (N,), "energy": (B,)}

Models do **not** compute forces/stress themselves -- that is added uniformly by
:class:`xnn.common.models.outputs.ForceStressOutput` via autograd, so every model gets
correct, conservative forces for free and the code lives in exactly one place.
"""
from __future__ import annotations

from abc import abstractmethod
from typing import Optional

import torch
from torch import nn

from ..data import AtomicGraph
from .ops import structure_sum


class InteratomicPotential(nn.Module):
    """Abstract base class every interatomic-potential model must subclass.

    A model is an :class:`torch.nn.Module` that maps an :class:`AtomicGraph`
    to a dict of tensors with at least the keys ``"node_energy"`` (shape
    ``(N,)``, per-atom energies) and ``"energy"`` (shape ``(B,)``, per-structure
    energies). Models do **not** compute forces or stress themselves; those are
    added uniformly by
    :class:`xnn.common.models.outputs.ForceStressOutput` via autograd, so every
    model gets correct conservative forces for free.

    Notes
    -----
    The radial cutoff (in Angstrom, used to build neighbor lists) is set as the
    instance attribute ``cutoff`` in each subclass ``__init__``. It is
    intentionally not declared as a bare class annotation here, so subclasses
    remain compatible with :func:`torch.jit.script`.

    ``head_modules`` names the attributes that form one readout head (the
    readout layers, the per-element reference energies and any energy
    scale/shift), so that :class:`~xnn.common.finetune.MultiHead` can give the
    model several heads over one shared trunk. A model that leaves it empty
    (the classical force fields) cannot be given several heads.
    """

    # `cutoff` (radial cutoff in Angstrom, used to build neighbor lists) is set
    # as an instance attribute in each subclass __init__. It is intentionally
    # not a bare class annotation here, so subclasses stay torch.jit.script-able.

    # The attributes that make up one readout head (readout layers, per-element
    # reference energies, energy scale/shift): what
    # :class:`~xnn.common.finetune.MultiHead` copies per head. A plain class
    # attribute (no annotation), again for TorchScript. Empty = no head support.
    head_modules = ()

    #: Whether a float32 model computes every step in float32, its structure
    #: energies included (see :func:`set_pure_float32`). ``False`` (default)
    #: keeps the float64 sums and sub-steps that hold float32 results at the
    #: round-off of the float64 ones.
    pure_float32 = False

    # Whether the model calls :func:`~xnn.common.models.ops.refresh_ghosts` on its
    # node features before every layer that reads its neighbors' features, so that
    # :class:`~xnn.common.deploy.DomainParallel` can give each process one cutoff of
    # ghost atoms (``halo="layer"``) instead of the whole receptive field.
    refreshes_ghosts = False

    @abstractmethod
    def forward(self, data: AtomicGraph) -> dict[str, torch.Tensor]:
        """Compute per-atom and per-structure energies for a graph.

        Parameters
        ----------
        data : AtomicGraph
            The batched atomic graph to evaluate.

        Returns
        -------
        dict of str to torch.Tensor
            A mapping containing at least ``"node_energy"`` of shape ``(N,)``
            (per-atom energies) and ``"energy"`` of shape ``(B,)`` (per-structure
            energies), where ``N`` is the number of atoms and ``B`` the number of
            structures in the batch.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a concrete subclass.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_config(cls, cfg) -> "InteratomicPotential":
        """Construct a model instance from a configuration dataclass.

        Parameters
        ----------
        cfg : ModelConfig
            The model configuration dataclass describing hyperparameters.

        Returns
        -------
        InteratomicPotential
            A newly constructed model instance.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a concrete subclass.
        """
        raise NotImplementedError

    @classmethod
    def from_pretrained(cls, source, **kwargs) -> "InteratomicPotential":
        """Load a pre-trained model of this class.

        A thin front of :func:`xnn.common.models.hub.from_pretrained` that
        returns the bare potential (no force wrapper) and checks its class,
        e.g. ``MACE.from_pretrained("mace-off23-small")``. Dispersion and
        long-range wrappers built from the config are kept around it.

        Parameters
        ----------
        source : str or pathlib.Path
            Registry name, local checkpoint or model directory, URL or
            Zenodo DOI.
        **kwargs
            Options of :func:`~xnn.common.models.hub.load_pretrained`.

        Returns
        -------
        InteratomicPotential
            The model, in eval mode.

        Raises
        ------
        TypeError
            If the loaded model is not an instance of this class.
        """
        from .hub import from_pretrained
        from .hub.checkpoint import core_model
        model = from_pretrained(source, wrap=False, **kwargs)
        if not isinstance(model, cls) and not isinstance(core_model(model), cls):
            raise TypeError(f"{source!r} holds a {type(core_model(model)).__name__}, "
                            f"not a {cls.__name__}")
        return model

    def receptive_field(self) -> Optional[float]:
        """The distance beyond which atoms no longer change an atom's energy.

        Read by :class:`~xnn.common.deploy.DomainParallel` to size the shell of
        neighbor copies every process evaluates. Models whose energy has terms
        without such a bound (long-range electrostatics, all-pair sums) return
        ``None``.

        Returns
        -------
        float or None
            The radius in Angstrom, or ``None`` when unknown or unbounded.
        """
        return None

    def aggregate_energy(self, node_energy: torch.Tensor,
                         data: AtomicGraph) -> torch.Tensor:
        """Sum per-atom energies into per-structure energies (locality).

        Parameters
        ----------
        node_energy : torch.Tensor
            Per-atom energies of shape ``(N,)``.
        data : AtomicGraph
            The batched graph, providing ``num_graphs`` and the ``batch`` vector
            that maps each atom to its structure index.

        Returns
        -------
        torch.Tensor
            Per-structure total energies of shape ``(B,)``, where
            ``B == data.num_graphs``, in float64 (see
            :func:`~xnn.common.models.ops.structure_sum`), or in the dtype of
            ``node_energy`` with ``pure_float32``.
        """
        if not torch.jit.is_scripting() and self._keeps_dtype():
            return structure_sum(node_energy, data.batch, data.num_graphs, keep_dtype=True)
        return structure_sum(node_energy, data.batch, data.num_graphs)

    @torch.jit.unused
    def _keeps_dtype(self) -> bool:
        return bool(self.pure_float32)


def set_pure_float32(model: nn.Module, value: bool = True) -> nn.Module:
    """Turn ``pure_float32`` on or off in every module of ``model`` that has it.

    With it on, a float32 model computes every step in float32: its structure
    energies, sums, charge solves, lattice sums and kernels, where the default
    keeps some of them in float64. A float64 model is unchanged. The config
    key ``pure_float32`` sets it at build time.

    Parameters
    ----------
    model : torch.nn.Module
        The model (any wrapper of it).
    value : bool, optional
        On (default) or off.

    Returns
    -------
    torch.nn.Module
        ``model``.
    """
    for m in model.modules():
        if hasattr(m, "pure_float32"):
            m.pure_float32 = bool(value)
    return model


def is_pure_float32(model: nn.Module) -> bool:
    """Whether any module of ``model`` has ``pure_float32`` on."""
    return any(bool(getattr(m, "pure_float32", False)) for m in model.modules())
