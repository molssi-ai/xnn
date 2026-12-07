"""The ``pure_float32`` option of the shared long-range terms: D3, D4, LES, Coulomb sums and charge solves.

Accuracy criterion of the model tests: a pure float32 energy lies within 1e-5 of the summed
magnitudes of the atomic energies of the float64 model, and forces and stress within 2e-5 of
their largest entry (about 170 and 340 float32 rounding units, what the some hundred pair and
triple terms of these structures accumulate; the default float32 path sits at the same level).
"""
import copy
import math

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common.config import from_dict
from xnn.common.data import structure_to_graph
from xnn.common.deploy import TorchScriptPotential
from xnn.common.models import D3Dispersion, D4Dispersion, ForceStressOutput, LatentEwald, build_model, fast
from xnn.common.models import electrostatics as es
from xnn.common.models.base import set_pure_float32
from xnn.common.models.charge_solve import solve_charges
from xnn.common.models.eeq import (
    EEQSystem,
    eeq_charges_large,
    ewald_alpha,
    lu_solve_implicit,
    lu_solve_refined,
    reciprocal_vectors,
)
from xnn.common.models.les import EwaldSummation
from xnn.common.models.reciprocal import PhaseColumns

SCHNET = {"name": "schnet", "cutoff": 4.0, "n_interactions": 1, "n_rbf": 6, "n_features": 8}
OPTIONS = dict(cutoff_pair=9.0, cutoff_triple=6.0, cutoff_cn=8.0, s9=1.0)
# not a multiple of a cutoff: no periodic image sits on a cutoff sphere
CELL = 7.3
ENERGY_TOL, FORCE_TOL = 1e-5, 2e-5


def _structure(periodic, dtype=torch.float32, n=8, seed=1):
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], dtype=float) * 1.4
    pos = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.2, 0.2, (n, 3))
    s = {"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": [(8, 1, 1, 6, 7, 1, 6, 8)[i % 8] for i in range(n)]}
    if periodic:
        s["cell"] = torch.eye(3, dtype=dtype) * CELL
        s["pbc"] = [True, True, True]
    return s


def _evaluate(model, periodic, dtype=torch.float32, train=False, use_fast=False, guard=False):
    """Energy, forces (and stress) of the test structure; in training mode with the backward pass of a
    force loss, and with ``guard`` failing on any float64 operation of the evaluation."""
    wrapped = ForceStressOutput(model, compute_stress=periodic).train(train)
    fast.set_use_fast(wrapped, use_fast)
    graph = structure_to_graph(_structure(periodic, dtype), model.cutoff)

    def run():
        out = wrapped(graph)
        if train:
            (out["energy"].sum() + out["forces"].square().sum()).backward()
        return out

    return assert_no_float64(run) if guard else run()


def _schnet():
    torch.manual_seed(0)
    return build_model(from_dict({"model": SCHNET}).model)


def _dispersion(method, model=None, **extra):
    cls = D4Dispersion if method == "d4" else D3Dispersion
    return cls(model, **{**OPTIONS, **extra})


def _close(out, ref, periodic):
    """Whether ``out`` meets the accuracy criterion of the module docstring against ``ref``."""
    scale = float(ref["node_energy"].abs().sum())
    assert abs(float(out["energy"].sum()) - float(ref["energy"].sum())) <= ENERGY_TOL * scale
    for key in ("forces",) + (("stress",) if periodic else ()):
        diff = (out[key].detach().double() - ref[key].detach()).abs().max()
        assert float(diff) <= FORCE_TOL * float(ref[key].abs().max()), key


def _check_accuracy(model, periodic):
    """The pure and the default float32 evaluations of ``model`` against its float64 cast."""
    ref = _evaluate(copy.deepcopy(model).double(), periodic, torch.float64)
    assert ref["energy"].dtype == torch.float64
    _close(_evaluate(model, periodic), ref, periodic)
    pure = _evaluate(set_pure_float32(copy.deepcopy(model)), periodic)
    assert pure["energy"].dtype == torch.float32
    _close(pure, ref, periodic)


def _cpu_compiles():
    from xnn.common.models.dispersion_fast.atm_cpu import available
    return available()


@pytest.mark.parametrize("periodic", [False, True])
def test_coulomb_sums_keep_the_dtype(periodic):
    """Every Coulomb sum is float64 by default and float32 throughout, to float32 rounding, with keep_dtype."""
    g = structure_to_graph(_structure(periodic), 6.0)
    rng = torch.Generator().manual_seed(2)
    q = torch.randn(g.num_nodes, generator=rng) * 0.3
    r = torch.linalg.norm(g.edge_vectors(), dim=-1)
    alpha, k_cutoff = es.ewald_parameters(6.0, 1e-6)
    calls = {
        "direct": lambda keep: es.coulomb_direct(q, g.pos, g.batch, keep_dtype=keep),
        "single": lambda keep: es.coulomb_direct(q, g.pos, g.batch, num_graphs=1, keep_dtype=keep),
        "damped": lambda keep: es.coulomb_direct(q, g.pos, g.batch, damping_midpoint=2.2,
                                                 damping_steepness=8.5, keep_dtype=keep),
        "dense": lambda keep: es.coulomb_direct(q, g.pos, g.batch, damping_midpoint=2.2,
                                                damping_steepness=8.5, dense=True, keep_dtype=keep),
        "dsf": lambda keep: es.coulomb_dsf(q, g.edge_index, r, 0.2, 6.0, keep_dtype=keep),
        "real": lambda keep: es.ewald_real(q, g.edge_index, r, alpha, 6.0, keep),
    }
    if periodic:
        cell = g.cell[0]
        calls.update({
            "corrections": lambda keep: es.ewald_corrections(q, alpha, torch.linalg.det(cell).abs(), keep),
            "reciprocal": lambda keep: es.ewald_reciprocal(q, g.pos, cell, alpha, k_cutoff, keep_dtype=keep),
            "ewald": lambda keep: es.coulomb_ewald(q, g.pos, cell, g.edge_index, r, alpha, 6.0, k_cutoff,
                                                   keep_dtype=keep),
            "pme": lambda keep: es.coulomb_pme(q, g.pos, cell, g.edge_index, r, alpha, 6.0, 1e-6, 4,
                                               keep_dtype=keep),
        })
    for name, call in calls.items():
        ref = call(False)
        assert ref.dtype == torch.float64, name
        kept = assert_no_float64(call, True)
        assert kept.dtype == torch.float32, name
        assert float((kept.double() - ref).abs().max()) <= 2e-5 * float(ref.abs().max()), name


def test_phase_angles_keep_the_dtype():
    """The phase angles of the factorized reciprocal sums are float64 by default and float32 with keep_dtype."""
    pos = torch.tensor(_structure(True)["pos"])
    cell = torch.eye(3) * CELL
    ref = PhaseColumns.phases(pos, cell)
    assert ref.dtype == torch.float64
    kept = assert_no_float64(PhaseColumns.phases, pos, cell, True)
    assert kept.dtype == torch.float32 and torch.allclose(kept.double(), ref, atol=1e-5)


def test_ewald_fast_reciprocal_sum_is_pure():
    """The factorized reciprocal sum of LES forms float32 phase factors when its module is pure."""
    ewald = EwaldSummation(dl=1.5, sigma=1.0)
    pos = torch.tensor(_structure(True)["pos"]).requires_grad_(True)
    q = torch.randn(pos.shape[0], 2, generator=torch.Generator().manual_seed(3))
    cell = torch.eye(3) * CELL
    ref = ewald.reciprocal(pos.double(), q.double(), cell.double())
    ewald.pure_float32 = True

    def run():
        energy = ewald.reciprocal_fast(pos, q, cell)
        return energy, torch.autograd.grad(energy, pos)[0]

    energy, grad = assert_no_float64(run)
    assert energy.dtype == torch.float32 and grad.dtype == torch.float32
    assert float(energy) == pytest.approx(float(ref), rel=1e-5)


@pytest.mark.parametrize("rounds", [0, 1])
def test_lu_refinement_keeps_the_dtype(rounds):
    """The refined and the differentiable LU solves stay float32 with keep_dtype, through second derivatives."""
    gen = torch.Generator().manual_seed(4)
    a = torch.randn(6, 6, generator=gen)
    full = (a @ a.t() + 6.0 * torch.eye(6)).requires_grad_(True)
    rhs = torch.randn(6, 1, generator=gen).requires_grad_(True)
    lu, pivots = torch.linalg.lu_factor(full.detach())
    exact = torch.linalg.solve(full.detach().double(), rhs.detach().double())

    refined = assert_no_float64(lu_solve_refined, lu, pivots, full.detach(), rhs.detach(), rounds, True)
    assert refined.dtype == torch.float32 and torch.allclose(refined.double(), exact, atol=1e-5)

    def implicit():
        x = lu_solve_implicit(lu, pivots, full, rhs, rounds, True)
        grad = torch.autograd.grad(x.square().sum(), rhs, create_graph=True)[0]
        return x, torch.autograd.grad(grad.square().sum(), full)[0]

    x, second = assert_no_float64(implicit)
    assert torch.allclose(x.double(), exact, atol=1e-5) and second.dtype == torch.float32


@pytest.mark.parametrize("fragments", [False, True])
def test_charge_solve_keeps_the_dtype(fragments):
    """solve_charges without its float64 refinement round gives the float64 charges to float32 rounding."""
    gen = torch.Generator().manual_seed(5)
    n = 7
    a = torch.randn(n, n, generator=gen)
    gamma = (a @ a.t() / n + torch.eye(n)).requires_grad_(True)
    chi = torch.randn(n, generator=gen).requires_grad_(True)
    hardness = torch.rand(n, generator=gen) + 1.0
    frag = torch.tensor([0, 0, 0, 1, 1, 2, 2]) if fragments else None
    target = torch.tensor([0.0, 1.0, -1.0]) if fragments else torch.tensor(1.0)
    ref = solve_charges(chi.detach().double(), hardness.double(), gamma.detach().double(), target.double(), frag)[0]

    def run():
        q = solve_charges(chi, hardness, gamma, target, frag, True)[0]
        grad = torch.autograd.grad(q.square().sum(), chi, create_graph=True)[0]
        return q, torch.autograd.grad(grad.square().sum(), gamma)[0]

    q, second = assert_no_float64(run)
    assert q.dtype == torch.float32 and second.dtype == torch.float32
    assert torch.allclose(q.double(), ref, atol=2e-5 * float(ref.abs().max()))


def _eeq_system(cls, periodic, dtype, keep_dtype, solver):
    """An EEQ system of the test structure with its live tensors, in atomic units."""
    from xnn.common.models.d4 import DFTD4
    d4 = DFTD4(regime="large").to(dtype)
    s = _structure(periodic, dtype, n=12)
    z = torch.tensor(s["atomic_numbers"])
    pos = s["pos"] / d4.bohr
    rad = d4.eeq_rad[z]
    diag = d4.eeq_eta[z] + math.sqrt(2.0 / math.pi) / rad
    x = -d4.eeq_chi[z]
    if not periodic:
        return cls(diag, rad, pos, solver=solver, keep_dtype=keep_dtype), (pos, None, rad, diag, x), None
    cell = s["cell"] / d4.bohr
    g = structure_to_graph(s, d4.cutoff_eeq)
    vec = g.edge_vectors() / d4.bohr
    alpha = ewald_alpha(d4.cutoff_eeq / d4.bohr)
    grid, gvec, gfac = reciprocal_vectors(cell, alpha)
    diag = diag - 2.0 * alpha / math.sqrt(math.pi)
    own = {} if cls is EEQSystem else {"cell": cell}
    system = cls(diag, rad, pos, g.edge_index, vec, alpha, gvec, gfac, grid, solver=solver,
                 keep_dtype=keep_dtype, **own)
    return system, (pos, vec, rad, diag, x), cell


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("solver", ["lu", "cg"])
@pytest.mark.parametrize("kind", ["reference", "fast"])
def test_eeq_systems_keep_the_dtype(kind, solver, periodic):
    """The large-regime EEQ charges and their position gradient stay float32 with keep_dtype (LU and CG)."""
    from xnn.common.models.dispersion_fast.eeq import FastEEQSystem
    cls = FastEEQSystem if kind == "fast" else EEQSystem

    def charges(dtype, keep_dtype, guard):
        system, (pos, vec, rad, diag, x), cell = _eeq_system(cls, periodic, dtype, keep_dtype, solver)
        pos = pos.requires_grad_(True)
        total = torch.zeros((), dtype=dtype)

        def run():
            if kind == "fast":
                system.precondition(x)
            q = eeq_charges_large(system, pos, vec, rad, diag, x, total, cell)
            return q, torch.autograd.grad(q.square().sum(), pos)[0]

        return assert_no_float64(run) if guard else run()

    ref, ref_grad = charges(torch.float64, False, False)
    q, grad = charges(torch.float32, True, True)
    assert q.dtype == torch.float32 and grad.dtype == torch.float32
    # the conjugate gradient stops at a relative residual of 1.2e-5 (reference) or 1e-6 (fast) in float32
    assert float((q.double() - ref).abs().max()) <= 1e-4 * float(ref.abs().max())
    assert float((grad.double() - ref_grad).abs().max()) <= 1e-3 * float(ref_grad.abs().max())


@pytest.mark.parametrize("path,periodic", [("reference", False), ("reference", True), ("direct", False),
                                           ("direct", True), ("tiles", False), ("autograd", False),
                                           ("autograd", True)])
@pytest.mark.parametrize("method", ["d3", "d4"])
def test_dispersion_runs_in_float32(method, path, periodic, monkeypatch):
    """A pure D3 or D4 term makes no float64 tensor on the reference path or on the CPU fast paths."""
    from xnn.common.models.dispersion_fast import d3_direct, d4_direct
    if path != "reference" and not _cpu_compiles():
        pytest.skip("torch.compile produces no CPU code here")
    model = set_pure_float32(_dispersion(method))
    if path == "tiles":
        monkeypatch.setattr(d3_direct, "DENSE_ATOMS", 0)
        monkeypatch.setattr(d4_direct, "DENSE_ATOMS", 0)
    if path == "autograd":
        monkeypatch.setattr(type(model.term), "direct_applies", lambda self, data, use_fast: False)
    ref = _evaluate(model, periodic)
    out = _evaluate(model, periodic, use_fast=path != "reference", guard=True)
    assert model.term.fast_active == (path != "reference")
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-5)
    assert torch.allclose(out["forces"], ref["forces"], atol=2e-5 * float(ref["forces"].abs().max()))


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("method,extra", [("d3", {}), ("d3", {"s9": 0.0}), ("d4", {}), ("d4", {"trainable": True})])
def test_dispersion_training_step_runs_in_float32(method, extra, periodic):
    """The double backward of a force loss through a pure D3 or D4 term stays float32."""
    model = set_pure_float32(_dispersion(method, **extra))
    out = _evaluate(model, periodic, train=True, guard=True)
    assert out["energy"].dtype == torch.float32


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("solver", ["lu", "cg"])
def test_d4_large_regime_runs_in_float32(solver, periodic):
    """The large EEQ regime of a pure D4 term solves in float32 (LU without float64 residuals, or CG)."""
    model = set_pure_float32(_dispersion("d4", regime="large", eeq_solver=solver))
    out = _evaluate(model, periodic, guard=True)
    assert out["energy"].dtype == torch.float32
    _evaluate(model, periodic, train=True, guard=True)
    if _cpu_compiles():
        # the written-out forces of the CPU fast path solve the same charges
        direct = _evaluate(model, periodic, use_fast=True, guard=True)
        assert model.term.fast_active
        assert float(direct["energy"]) == pytest.approx(float(out["energy"]), rel=1e-5)
    _check_accuracy(_dispersion("d4", regime="large", eeq_solver=solver), periodic)


def test_d4_charge_reuse_runs_in_float32():
    """The EEQ solve carried from one step to the next stays float32 in a pure D4 term."""
    model = set_pure_float32(_dispersion("d4", regime="large", eeq_solver="cg"))
    model.term.enable_eeq_reuse(True)
    first = _evaluate(model, True, guard=True)
    again = _evaluate(model, True, guard=True)
    assert float(again["energy"]) == pytest.approx(float(first["energy"]), rel=1e-5)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("method,extra", [("d3", {}), ("d3", {"s9": 0.0}), ("d4", {}), ("d4", {"s9": 0.0})])
def test_dispersion_pure_accuracy(method, extra, periodic):
    """Pure float32 D3 and D4 energies, forces and stress meet the float32 criterion against float64."""
    _check_accuracy(_dispersion(method, **extra), periodic)


def test_pure_terms_leave_the_float64_kernels_out(monkeypatch):
    """The C++ kernels compute in float64: a pure float32 term declines them, the others keep them."""
    from xnn.common.models import cpu_extension
    from xnn.common.models.dispersion_fast import cpu
    monkeypatch.setattr(cpu_extension, "enabled", lambda: True)
    monkeypatch.setattr(cpu, "available", lambda: True)
    for method in ("d3", "d4"):
        term = _dispersion(method).term
        assert term.cpu_kernels_apply(8)
        term.pure_float32 = True
        assert not term.cpu_kernels_apply(8)
        assert term.double().cpu_kernels_apply(8)


@pytest.mark.parametrize("method", ["d3", "d4"])
def test_reference_tables_are_exact_after_a_cast(method):
    """A term built in float32 and cast to float64 carries the tables and constants of a float64 build."""
    cast = _dispersion(method).term.double()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        exact = _dispersion(method).term
    finally:
        torch.set_default_dtype(default)
    buffers = dict(exact.named_buffers())
    assert len(buffers) > 5
    for name, buf in cast.named_buffers():
        assert buf.dtype == buffers[name].dtype and torch.equal(buf, buffers[name]), name


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("method", ["d3", "d4"])
def test_dispersion_export_runs_in_float32(method, periodic):
    """The TorchScript export of a model with a pure dispersion term makes no float64 tensor."""
    model = set_pure_float32(_dispersion(method, _schnet())).eval()
    eager = TorchScriptPotential(model, model.cutoff).eval()
    s = _structure(periodic)
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
    ref = _evaluate(model, periodic)
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-5)
    assert torch.allclose(out["forces"], ref["forces"], atol=2e-5 * float(ref["forces"].abs().max()))


LES_OPTIONS = {
    "ewald": {},
    "pme": {"method": "pme"},
    "solve": {"charge_solve": True, "fragments": True},
    "constrained": {"constrain_charge": True},
}


def _les(kind):
    return LatentEwald(_schnet(), n_channels=2, **LES_OPTIONS[kind])


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("kind", list(LES_OPTIONS))
def test_les_runs_in_float32(kind, periodic):
    """A pure LES model makes no float64 tensor in its energy, forces, stress or training step."""
    model = set_pure_float32(_les(kind))
    out = _evaluate(model, periodic, guard=True)
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    _evaluate(model, periodic, train=True, guard=True)
    assert all(p.grad is None or p.grad.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("kind", list(LES_OPTIONS))
def test_les_pure_accuracy(kind, periodic):
    """Pure float32 LES energies, forces and stress meet the float32 criterion against float64."""
    _check_accuracy(_les(kind), periodic)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("kind", ["ewald", "pme", "solve"])
def test_les_export_runs_in_float32(kind, periodic):
    """The TorchScript export of a pure LES model makes no float64 tensor."""
    options = {k: v for k, v in LES_OPTIONS[kind].items() if k != "fragments"}
    model = set_pure_float32(LatentEwald(_schnet(), n_channels=2, **options)).eval()
    eager = TorchScriptPotential(model, model.cutoff).eval()
    s = _structure(periodic)
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
    ref = _evaluate(model, periodic)
    assert out["energy"].dtype == torch.float32
    assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-5)
    assert torch.allclose(out["forces"], ref["forces"], atol=2e-5 * float(ref["forces"].abs().max()))


def test_les_mass_table_follows_the_build_and_stays_exact():
    """The LES mass table is made in the dtype of the build and is exact again after a cast to float64."""
    from xnn.common.models.ops import ATOMIC_MASSES
    model = _les("ewald")
    assert model.masses.dtype == torch.float32
    assert torch.equal(model.double().masses, torch.tensor(ATOMIC_MASSES, dtype=torch.float64))
