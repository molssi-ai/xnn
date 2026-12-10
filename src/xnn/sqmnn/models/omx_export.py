"""The scriptable core of an exported OM2, OM3, ODM2 or ODM3 model (see
:func:`~xnn.common.deploy.export_torchscript_potential`).

:class:`OMxExport` holds what the integrals need per element of the parameter set (made once from the model), the
constants of the Coulomb integrals and the settings of the SCF, and evaluates one molecule with the functions the
eager model calls: the plan, the pair integrals and matrices, the electron counts, the SCF from the model's starts,
the energies, the dispersion term and the Mulliken charges. All atom pairs enter, so the exported model needs the
whole molecule on one rank; periodic cells are refused.
"""
import copy
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

from ..common import elements as el
from . import omx
from .angular import dipole_factors
from .core import charges_and_dipole, electron_counts, energy_outputs, initial_guess, make_plan
from .nddo import _hybrid_mask
from .omx import BOHR, _basis, omx_constants, omx_element_terms, omx_pair_matrices, sp_dipole_length
from .scf import pack_one_center, pack_pairs, scf_with_starts


class OMxExport(nn.Module):
    """The TorchScript core of an OMx model: ``node_features_energy_charges`` of one molecule (energies in eV,
    the Mulliken charges), the interface of the exported potentials' charge-predicting cores. Its tables are in
    the dtype the model computes in (float64, or float32 for a float32 model with ``pure_float32``)."""

    second_order: bool
    one_group: int
    bohr: float
    unrestricted: bool
    max_iter: int
    tol_density: float
    tol_energy: float
    restart_gap: float
    search: int
    stability: bool

    def __init__(self, model):
        super().__init__()
        dtype = model.work_dtype()
        device = model.element_table.device
        # the working precision the exported potential reads from the parameters (the tables are attributes)
        self.precision = nn.Parameter(torch.zeros(0, dtype=dtype, device=device), requires_grad=False)
        uz = sorted(int(v) for v in model.supported)
        with torch.no_grad():
            q = model._element_quantities(uz)
            self.terms: Dict[str, Tensor] = {k: v.detach().to(device, dtype) for k, v in omx_element_terms(q).items()}
            alpha, cs, cp, _, _ = _basis(q)
            self.d_sp = sp_dipole_length(alpha, cs, cp).detach().to(device, dtype)
            self.tore = q["tore"].detach().to(device, dtype)
            self.n_orb_el = q["n_orb"].to(device)
            self.occ_ref = torch.stack([q["tore"] / q["n_orb"], torch.where(q["is_h"], 0.0, q["tore"] / 4.0),
                                        torch.zeros_like(q["tore"])], -1).detach().to(device, dtype)
        self.c: Dict[str, Tensor] = omx_constants(device, dtype)
        lookup = torch.full((el.MAX_Z + 1,), -1, dtype=torch.long, device=device)
        lookup[torch.tensor(uz, device=device)] = torch.arange(len(uz), device=device)
        self.lookup = lookup
        self.shells = torch.tensor([0, 1, 1, 1], device=device)
        self.mass = torch.tensor([el.ATOMIC_MASS[v] if v < len(el.ATOMIC_MASS) else 0.0
                                  for v in range(el.MAX_Z + 1)], dtype=dtype, device=device)
        self.dfac = torch.as_tensor(dipole_factors(), dtype=dtype, device=device)
        self.sp_mask = torch.as_tensor(_hybrid_mask("sp"), dtype=dtype, device=device)
        self.pd_mask = torch.as_tensor(_hybrid_mask("pd"), dtype=dtype, device=device)
        self.one_group, self.bohr = int(omx._ONE_GROUP_PAIRS), float(BOHR)
        self.second_order = bool(model.second_order or any(name in model.params for name in ("f2", "g2")))
        self.unrestricted = bool(model.unrestricted)
        self.max_iter, self.tol_density, self.tol_energy = int(model.max_iter), float(model.tol_density), \
            float(model.tol_energy)
        self.starts: List[Tuple[float, int]] = [(float(kt), int(n)) for kt, n in model.scf_starts]
        self.restart_gap = float(model.restart_gap)
        self.search = int(model.search_starts)
        self.stability = bool(model.scf_stability)
        d3 = model.d3
        if d3 is not None:
            # the scriptable paths of the dispersion term, as the exported dispersion heads pin them
            d3 = copy.deepcopy(d3).to(dtype)
            for name, value in (("regime", "dense"), ("checkpoint_triplets", False), ("recompute_pairs", False)):
                if hasattr(d3, name):
                    setattr(d3, name, value)
        self.d3 = d3

    def node_features_energy_charges(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor,
                                     pos: Tensor, cell: Tensor, pbc: Tensor, total_charge: float,
                                     spin_multiplicity: float) -> Tuple[Tensor, Tensor, Tensor]:
        """No features ``(N, 0)``, the energies per atom (eV) and the Mulliken charges of one molecule; the
        neighbor list is not used (every atom pair enters). A ``spin_multiplicity`` of zero takes the lowest
        multiplicity of the electron count."""
        if bool(pbc.any()) and bool((cell.abs() > 0).any()):
            raise ValueError("an OMx model evaluates molecules: periodic cells are not supported")
        dtype, device = pos.dtype, pos.device
        z = atomic_numbers.long()
        n = z.shape[0]
        batch = torch.zeros(n, dtype=torch.long, device=device)
        if bool((self.lookup[z] < 0).any()):
            raise ValueError("the parameter set has no parameters for an element of the structure")
        ea, n_orb, k, pa, pb, layout, has, valid = make_plan(z, batch, 1, self.lookup, self.n_orb_el, -1)
        H, W1, W2, e_core_pair = omx_pair_matrices(self.terms, self.c, layout, pos / self.bohr, ea, has, valid, k,
                                                   self.second_order, self.one_group)
        tore = self.tore[ea]
        charge = torch.full((1,), total_charge, dtype=dtype, device=device)
        # a multiplicity of zero or below: the lowest one of the electron count
        mult: Optional[Tensor] = None
        if spin_multiplicity > 0.0:
            mult = torch.full((1,), spin_multiplicity, dtype=dtype, device=device)
        n_e, n_alpha, n_beta, uhf = electron_counts(tore, batch, 1, charge, mult, self.unrestricted)
        guess = initial_guess(self.occ_ref, ea, self.shells[:k], has, batch, 1, n_e, layout, pa.shape[0], k)
        min_basis = 48 if pos.is_cuda else 110                         # PSEUDO_MIN_BASIS
        rotate = 0.5 if pos.is_cuda else 0.05                          # PSEUDO_THRESHOLD
        with torch.no_grad():
            result = scf_with_starts(layout, H.detach(), pack_one_center(W1.detach()), pack_pairs(layout, W2.detach()),
                                     n_alpha, n_beta, uhf, guess, self.max_iter, self.tol_density, self.tol_energy,
                                     self.starts, self.restart_gap, rotate, min_basis, self.search, None, False,
                                     self.stability)
        zeros = torch.zeros(n, dtype=dtype, device=device)
        out = energy_outputs(layout, H, W1, W2, result.densities, uhf, e_core_pair, pa, pb, batch, 1, zeros, zeros,
                             zeros)
        node_energy = out["node_energy"]
        d3 = self.d3
        if d3 is not None:
            same = batch.unsqueeze(0) == batch.unsqueeze(1)
            same.fill_diagonal_(False)
            pairs = same.nonzero()
            src, dst = pairs[:, 0], pairs[:, 1]
            node_energy = node_energy + d3.evaluate(z, pos, torch.stack([src, dst]), pos[dst] - pos[src], batch, 1,
                                                    torch.zeros((1, 3, 3), dtype=dtype, device=device),
                                                    torch.zeros((1, 3), dtype=torch.bool, device=device),
                                                    charge)["node_energy"]
        charges, _ = charges_and_dipole(layout, result.densities, uhf, tore, k, self.dfac, self.sp_mask, self.pd_mask,
                                        self.d_sp[ea], zeros, n_orb, self.mass[z], batch, 1, charge, pos)
        return torch.zeros((n, 0), dtype=dtype, device=device), node_energy, charges
