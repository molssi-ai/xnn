"""Differentiate energy to get conservative forces and the stress tensor.

Wrap *any* registered model::

    model = ForceStressOutput(build_model(cfg.model), compute_stress=True)
    out = model(graph)   # out has energy, forces, (stress)

Forces: ``F = -dE/dr`` (autograd w.r.t. positions).

Stress: symmetric-strain trick -- introduce eps (B,3,3)=0, displace positions
and cell by eps, then sigma = (1/V) dE/deps. This matches the NequIP/MACE
convention and is what ASE/LAMMPS expect.
"""
from __future__ import annotations

import copy
from typing import Any, Optional

import torch
from torch import Tensor, nn

from ..data import AtomicGraph
from .base import is_reference_table
from .fast import force_graph, forces_only
from .ops import cell_volume


def dtype_source(model: nn.Module) -> Optional[tuple]:
    """The tensor that gives a model's floating dtype, as ``(owner, name, tensor)``.

    It is the first floating parameter (``owner`` and ``name`` are ``None``),
    or without one the first floating buffer of ``owner`` under ``name``.
    Submodules that compute in float64 whatever the model's dtype (a
    ``computes_in_float64`` attribute, such as PM6 inside PM6-ML) are passed
    over while another module holds a floating tensor, and so are reference
    energies, which stay in float64. Returns ``None`` for a
    model without floating tensors.
    """
    fixed = tuple(name + "." for name, m in model.named_modules()
                  if name and getattr(m, "computes_in_float64", False))
    for skip in ((fixed, ()) if fixed else ((),)):
        for path, t in model.named_parameters():
            if t.is_floating_point() and not path.startswith(skip) and not is_reference_table(path):
                return None, None, t
        for path, owner in model.named_modules():
            if (path + ".").startswith(skip):
                continue
            for name, t in owner._buffers.items():
                if t is not None and t.is_floating_point() and not is_reference_table(name):
                    return owner, name, t
    return None


class ForceStressOutput(nn.Module):
    """Wrap a model to add conservative forces and the stress tensor.

    Wrapping any registered model augments its output dict with autograd-derived
    quantities, so forces and stress are computed uniformly in one place rather
    than in each model.

    Forces are the negative gradient of the energy with respect to positions,
    ``F = -dE/dr``. The stress is obtained with the symmetric-strain trick:
    a strain tensor ``eps`` of shape ``(B, 3, 3)`` initialised to zero is
    introduced, positions and cell are displaced by ``eps``, and the stress is
    ``sigma = (1/V) dE/deps``. This matches the NequIP/MACE convention expected
    by ASE and LAMMPS.

    Parameters
    ----------
    model : torch.nn.Module
        The wrapped model whose energy output is differentiated. Its ``cutoff``
        attribute, if present, is exposed as ``self.cutoff``.
    compute_forces : bool, optional
        Whether to compute forces (default ``True``).
    compute_stress : bool, optional
        Whether to compute the stress tensor (default ``False``). Stress is only
        computed for periodic structures (those with a non-``None`` cell).

    Attributes
    ----------
    model : torch.nn.Module
        The wrapped model.
    compute_forces : bool
        Whether forces are computed.
    compute_stress : bool
        Whether stress is computed.
    cutoff : float or None
        The wrapped model's radial cutoff, or ``None`` if it has none.

    Examples
    --------
    >>> model = ForceStressOutput(build_model(cfg.model), compute_stress=True)
    >>> out = model(graph)   # out has energy, forces, (stress)
    """

    def __init__(self, model: nn.Module, compute_forces: bool = True,
                 compute_stress: bool = False):
        super().__init__()
        self.model = model
        self.compute_forces = compute_forces
        self.compute_stress = compute_stress
        self.cutoff = getattr(model, "cutoff", None)

    def _model_dtype(self):
        """The floating dtype of the wrapped model (see :func:`dtype_source`), found once (a
        parameter keeps its identity under ``.to()``, a buffer is checked against its module;
        walking the modules every call costs a fraction of a millisecond)."""
        cached = self.__dict__.get("_dtype_source")
        if cached is not None and cached[0] is self.model:
            owner, name, t = cached[1], cached[2], cached[3]
            if owner is None or owner._buffers.get(name) is t:
                return t.dtype
        found = dtype_source(self.model)
        if found is None:
            return None
        self.__dict__["_dtype_source"] = (self.model, *found)
        return found[2].dtype

    def forward(self, data: AtomicGraph, plan: Optional[Any] = None) -> dict[str, Tensor]:
        """Run the wrapped model and add forces and stress via autograd.

        Parameters
        ----------
        data : AtomicGraph
            The batched atomic graph to evaluate; it is left as it is.
        plan : optional
            A step plan of the wrapped model (see
            :class:`~xnn.ffnn.models.StepPlan`), passed on to its forward.

        Returns
        -------
        dict of str to torch.Tensor
            The wrapped model's output dict, augmented with:

            ``energy``
                Per-structure energies of shape ``(B,)`` (from the model).
            ``forces``
                Present when ``compute_forces`` is set; per-atom forces of shape
                ``(N, 3)`` computed as ``F = -dE/dr`` (autograd with respect to
                positions), or the model's own when it predicts them directly.
            ``stress``
                Present when ``compute_stress`` is set and the batch has a cell;
                the symmetric stress tensor of shape ``(B, 3, 3)`` computed as
                ``sigma = (1/V) dE/deps`` via the symmetric-strain trick, using
                the NequIP/MACE convention. Zero for the molecular structures
                of a batch that mixes molecules and cells.

        Notes
        -----
        If the model's energy is independent of positions or strain (e.g. a
        ``T = 0`` MACE whose energy is only a per-atom reference), the
        corresponding gradient is unused and the associated forces/stress default
        to zeros instead of raising.
        """
        # the strained geometry, the positions that need gradients and the dtype go on a shallow copy, which blocks
        # recomputed in a later backward pass still read
        data = copy.copy(data)
        scope = getattr(self.model, "evaluation_scope", None)
        # without a force loss the graph is freed with the forces, unless the model predicts them itself
        freed = not self.training and not getattr(self.model, "direct_forces", False) and (
            self.compute_forces or (self.compute_stress and data.cell is not None))
        with force_graph(self.training), forces_only(freed):
            if callable(scope):
                # the model's context for the whole evaluation, autograd's force pass included
                with scope(data):
                    return self._outputs(data, plan)
            return self._outputs(data, plan)

    def _outputs(self, data: AtomicGraph, plan: Optional[Any] = None) -> dict[str, Tensor]:
        create_graph = self.training  # needed for force-loss backprop

        # a model that forms its forces and strain derivative itself in evaluation (a standalone
        # dispersion term on its CPU kernels): no autograd pass
        forms_forces = getattr(self.model, "forms_forces", None)
        if (callable(forms_forces) and not self.training and self.compute_forces and plan is None
                and forms_forces(data)):
            out = self.model.forward_direct(data)
            virial = out.pop("virial")
            if self.compute_stress and data.cell is not None:
                out["stress"] = _stress(virial, data)
            return out

        # a geometry kept in float64 for a float32 model (the deploy paths): the
        # model sees its own dtype through edge_vectors(); forces and stress
        # are derivatives with respect to the float64 leaves
        if data.compute_dtype is None:
            dtype = self._model_dtype()
            if dtype is not None and dtype != data.pos.dtype:
                data.compute_dtype = dtype

        # a model that forms the forces and strain derivative of an evaluation on a step plan itself
        # (the inner steps of AMOEBA and HIPPO on their valence kernels): no autograd pass
        forms_plan_forces = getattr(self.model, "forms_plan_forces", None)
        if (plan is not None and callable(forms_plan_forces) and not self.training and self.compute_forces
                and forms_plan_forces(data, plan)):
            out = self.model.forward_plan_direct(data, plan)
            virial = out.pop("virial", None)
            if not (self.compute_stress and data.cell is not None):
                out.pop("stress", None)
            elif "stress" not in out:
                out["stress"] = _stress(virial, data)
            return out

        strain = None
        if self.compute_stress and data.cell is not None:
            strain = torch.zeros((data.num_graphs, 3, 3), dtype=data.pos.dtype,
                                 device=data.pos.device, requires_grad=True)
            sym = 0.5 * (strain + strain.transpose(-1, -2))
            # displace positions and cell by the strain of their structure; one structure needs
            # no gather, and a batch gathers with index_select (an advanced-index gather sorts
            # every atom's index in its backward and adds them all into the same entries). The
            # products are broadcast sums: the backward of a matrix product over the atoms is a
            # split-K product whose library workspace a recorded CUDA graph does not keep
            if data.num_graphs == 1:
                data.pos = data.pos + (data.pos[:, :, None] * sym[0]).sum(1)
            else:
                data.pos = data.pos + (data.pos[:, :, None] * sym.index_select(0, data.batch)).sum(1)
            data.cell = data.cell + (data.cell[:, :, :, None] * sym[:, None]).sum(2)

        if self.compute_forces and not data.pos.requires_grad:
            data.pos = data.pos.detach().requires_grad_(True)

        out = self.model(data) if plan is None else self.model(data, plan)
        if "energy" not in out:
            # a property model (MEGNet) predicts no energy: there are no forces or stress to form
            return out
        energy = out["energy"]
        # a model that predicts forces directly (GemNet-dT/dQ) returns them itself
        direct = "forces" in out
        if direct and "energy_sr" in out:
            raise ValueError("a model with direct force prediction cannot be combined with "
                             "add-on energy terms (long-range, dispersion)")

        grad_outputs = torch.ones_like(energy)
        inputs, need = [], []
        if self.compute_forces and not direct:
            inputs.append(data.pos); need.append("pos")
        if strain is not None:
            inputs.append(strain); need.append("strain")

        # A model whose energy is independent of positions/strain (e.g. a T=0
        # MACE whose energy is only the per-atom reference) yields a None
        # (unused) gradient or an energy that needs no grad at all -- in both
        # cases forces/stress are zero, so default to zeros instead of failing.
        g = {k: None for k in need}
        if inputs and energy.requires_grad:
            # the graph is kept only when a force loss will backpropagate through
            # it: retaining it in evaluation holds every saved activation until the
            # outputs are released (11-28% of the peak memory of a MACE MD step)
            grads = torch.autograd.grad(
                [energy], inputs, grad_outputs=[grad_outputs],
                create_graph=create_graph, retain_graph=create_graph, allow_unused=True,
            )
            g = dict(zip(need, grads))
        if self.compute_forces and not direct:
            out["forces"] = -g["pos"] if g.get("pos") is not None else torch.zeros_like(data.pos)
        if strain is not None:
            if g.get("strain") is not None:
                out["stress"] = _stress(g["strain"], data)
            else:
                out["stress"] = torch.zeros_like(strain)
        return out


def _stress(strain_gradient: Tensor, data: AtomicGraph) -> Tensor:
    """The stress ``dE / d(strain) / V`` per structure, zero for the molecules of a batch."""
    # a batch mixing molecules and cells gives each molecule a zero cell: its stress
    # is zero (dividing its virial by a clamped zero volume would give ~1e8 times the
    # virial)
    volume = cell_volume(data.cell)                       # (B,)
    periodic = volume > 1e-8
    if data.pbc is not None:
        # graphs built on a GPU keep pbc on the CPU (structure_to_graph)
        periodic = periodic & data.pbc.any(-1).to(periodic.device)
    safe = torch.where(periodic, volume, torch.ones_like(volume))
    return torch.where(periodic[:, None, None], strain_gradient / safe[:, None, None],
                       torch.zeros_like(strain_gradient))
