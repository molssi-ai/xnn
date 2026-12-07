"""The ``pure_float32`` option of ByteFF and ByteFF-Pol: every step of a float32 model in float32.

A molecule, a cluster with an ion and small periodic cells are run under the float64 guard (reference path, the
classical kernels on the CPU, the pair kernels under Triton's interpreter, a training double backward, steps on
a plan and the TorchScript exports) and compared with the float64 model and with the default float32 one.
"""
import copy
import os
import types

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit")
from float64_guard import assert_no_float64  # noqa: E402
from test_byteff import SMALL_POL, _byteff, _coords, _mol, _pol_box, _z  # noqa: E402
from xnn.common import cpu_kernels  # noqa: E402
from xnn.common.data import collate, structure_to_graph  # noqa: E402
from xnn.common.models import ForceStressOutput  # noqa: E402
from xnn.common.models.base import set_pure_float32  # noqa: E402
from xnn.ffnn.models.amoeba import PURE_FLOAT32_POLAR_EPS  # noqa: E402
from xnn.hybnn.models import ByteFFPol  # noqa: E402

EPS = float(torch.finfo(torch.float32).eps)


@pytest.fixture(autouse=True)
def _f64():
    """A float64 default dtype: a tensor made without a dtype then shows up under the guard."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _molecule(**kw):
    """ByteFF on phenol."""
    mol = _mol("c1ccccc1O")
    return _byteff(mol, **kw), _coords(mol)[0], _z([mol]), None


def _waters(**kw):
    """ByteFF with a cutoff on two waters in a cubic cell of 12 Angstrom."""
    mols = [_mol("O"), _mol("O")]
    pos = np.concatenate([_coords(mols[0])[0], _coords(mols[1])[0] + 3.0])
    return _byteff(mols, cutoff=6.0, switch_width=1.0, **kw), pos, _z(mols), 12.0


def _cluster(**kw):
    """ByteFF-Pol on dimethyl carbonate with a lithium ion."""
    mols = [_mol("COC(=O)OC"), _mol("[Li+]")]
    torch.manual_seed(1)
    pos = np.concatenate([_coords(mols[0])[0], np.array([[0.0, 0.0, 3.0]])])
    return ByteFFPol(mols, **SMALL_POL, **kw), pos, _z(mols), None


def _box(**kw):
    """ByteFF-Pol with a cutoff on six waters and two ions in a cubic cell of 9 Angstrom."""
    return _pol_box(**{**dict(polar_eps=1e-8, max_iter=100), **kw})


SYSTEMS = {"byteff_molecule": _molecule, "byteff_cell": _waters, "byteff_pol_cluster": _cluster,
           "byteff_pol_cell": _box}


def _graph(model, pos, z, cell, dtype=torch.float32):
    s = {"pos": torch.as_tensor(pos, dtype=dtype), "atomic_numbers": torch.as_tensor(z)}
    if cell is not None:
        s.update(cell=torch.eye(3, dtype=dtype) * cell, pbc=[True] * 3)
    return collate([structure_to_graph(s, cutoff=model.cutoff)])


def _evaluate(system, dtype=torch.float32, pure=True, guard=False, **kw):
    model, pos, z, cell = SYSTEMS[system](**kw)
    model = ForceStressOutput(set_pure_float32(model.to(dtype), pure), compute_stress=cell is not None).eval()
    graph = _graph(model.model, pos, z, cell, dtype)
    out = assert_no_float64(model, graph) if guard else model(graph)
    return {k: out[k].detach() for k in ("energy", "forces", "node_energy") + (("stress",) if cell else ())}


def _compare(pure, default, exact, periodic):
    """Float32 round-off of the summed per-atom energies and of the largest force, and no worse than a few
    times the default float32 model, which sums its energies in float64."""
    assert all(v.dtype == torch.float32 for v in pure.values())
    scales = {"energy": float(exact["node_energy"].abs().sum()), "forces": float(exact["forces"].abs().max())}
    for key, scale in scales.items():
        error = float((pure[key].double() - exact[key]).abs().max())
        yardstick = float((default[key].double() - exact[key]).abs().max())
        assert error <= 3.0 * yardstick + 4.0 * EPS * scale, (key, error, yardstick)
    if periodic:
        error = float((pure["stress"].double() - exact["stress"]).abs().max())
        assert error <= 64.0 * EPS * float(exact["stress"].abs().max())


@pytest.mark.parametrize("system", list(SYSTEMS))
def test_pure_float32_makes_no_float64_and_matches_float64(system):
    """On the reference path, energy, forces and stress come from float32 steps and agree with float64."""
    kw = dict(use_fast=False)
    pure = _evaluate(system, guard=True, **kw)
    _compare(pure, _evaluate(system, pure=False, **kw), _evaluate(system, torch.float64, pure=False, **kw),
             "stress" in pure)


@pytest.mark.skipif(not cpu_kernels.available(), reason="the CPU kernels need a C++ compiler")
def test_classical_kernels_of_a_pure_model_make_no_float64(monkeypatch):
    """ByteFF's fused kernels in a cell sum in float32 for a pure float32 model and agree with float64."""
    import xnn.ffnn.models.classical_fast as cf
    monkeypatch.setattr(cf, "fast_supported", lambda device, dtype: dtype in (torch.float32, torch.float64))
    pure = _evaluate("byteff_cell", guard=True, use_fast=True)
    _compare(pure, _evaluate("byteff_cell", pure=False, use_fast=True),
             _evaluate("byteff_cell", torch.float64, pure=False, use_fast=False), True)


def test_pure_float32_leaves_a_float64_model_alone():
    """With the option on, a float64 model gives the numbers of the default float64 model."""
    on = _evaluate("byteff_pol_cell", torch.float64, pure=True)
    off = _evaluate("byteff_pol_cell", torch.float64, pure=False)
    assert all(torch.equal(on[key], off[key]) for key in on)


def _force_loss(model, graph):
    model.zero_grad()
    out = ForceStressOutput(model).train()(graph)
    (out["energy"].pow(2).sum() * 1e-2 + out["forces"].pow(2).sum()).backward()
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


@pytest.mark.parametrize("system", ["byteff_molecule", "byteff_pol_cluster", "byteff_pol_cell"])
def test_training_double_backward_stays_in_float32(system):
    """A loss on the energy and the forces reaches the weights through float32 steps alone."""
    found = {}
    for name, dtype, pure in (("exact", torch.float64, False), ("default", torch.float32, False),
                              ("pure", torch.float32, True)):
        model, pos, z, cell = SYSTEMS[system](use_fast=False)
        model = set_pure_float32(model.to(dtype), pure).train()
        graph = _graph(model, pos, z, cell, dtype)
        found[name] = assert_no_float64(_force_loss, model, graph) if pure else _force_loss(model, graph)
    assert len(found["pure"]) == len(found["exact"]) > 0
    # float32 second derivatives: no worse than a few times the default float32 model's, weight by weight
    for got, default, want in zip(found["pure"], found["default"], found["exact"]):
        assert got.dtype == torch.float32
        error, yardstick = float((got.double() - want).abs().max()), float((default.double() - want).abs().max())
        assert error <= 3.0 * yardstick + 64.0 * EPS * float(want.abs().max())


def test_steps_on_a_plan_solve_in_float32():
    """A plan of a pure float32 ByteFF-Pol model keeps its solves, their counts and its checks in float32."""
    model, pos, z, cell = _box()
    model = set_pure_float32(model.float()).eval()
    graph = _graph(model, pos, z, cell)
    plan = assert_no_float64(model.plan_step, graph, 0.3)
    assert plan.needed.dtype == torch.float32

    def step(fixed):
        plan.solve_iterations = fixed
        graph.pos = graph.pos.detach().requires_grad_(True)
        out = model(graph, plan)
        forces = -torch.autograd.grad(out["energy"].sum(), graph.pos)[0]
        return out["energy"].detach(), forces, plan.checks(graph.pos, graph.pos.detach().clone())

    tested = assert_no_float64(step, None)
    fixed = assert_no_float64(step, {"forward": 60})
    assert bool(plan.converged) and fixed[2].dtype == torch.float32
    assert torch.allclose(fixed[0], tested[0], rtol=64.0 * EPS)
    assert torch.allclose(fixed[1], tested[1], rtol=0.0, atol=64.0 * EPS * float(tested[1].abs().max()))


def test_pure_solve_stops_at_the_float32_tolerance():
    """A pure float32 model solves its dipoles to 1e-6 Debye when asked for less; other models keep ``polar_eps``."""
    model = set_pure_float32(_box(polar_eps=1e-11)[0].float())
    assert model._solve_tolerance(torch.float32) == PURE_FLOAT32_POLAR_EPS
    assert model._solve_tolerance(torch.float64) == 1e-11
    assert set_pure_float32(model, False)._solve_tolerance(torch.float32) == 1e-11
    assert set_pure_float32(_box(polar_eps=1e-4)[0].float())._solve_tolerance(torch.float32) == 1e-4


@pytest.mark.parametrize("system", ["byteff_pol_cluster", "byteff_pol_cell"])
def test_torchscript_export_of_a_pure_model_makes_no_float64(tmp_path, system):
    """The scripted export of a pure float32 model runs in float32 and gives the float64 model's numbers."""
    from xnn.common.deploy import export_torchscript_potential
    kw = dict(polar_eps=1e-11) if system == "byteff_pol_cell" else {}
    model, pos, z, cell = SYSTEMS[system](**kw)
    exact = ForceStressOutput(copy.deepcopy(model), compute_stress=cell is not None).eval()(
        _graph(model, pos, z, cell, torch.float64))
    exact = {key: exact[key].detach() for key in ("energy", "forces", "node_energy")}
    model = set_pure_float32(model.float()).eval()
    if cell is not None:
        assert model.export_core().polar_eps == PURE_FLOAT32_POLAR_EPS
    scripted = torch.jit.load(export_torchscript_potential(model, max(model.cutoff, 6.0), str(tmp_path / "pol.pt")))
    args = [torch.as_tensor(pos, dtype=torch.float32), torch.as_tensor(z)]
    if cell is not None:
        args += [torch.eye(3, dtype=torch.float32) * cell, torch.ones(3, dtype=torch.bool)]
    got = {key: value.detach() for key, value in assert_no_float64(scripted, *args).items()}
    assert got["energy"].dtype == got["forces"].dtype == torch.float32
    # float32 round-off of the summed per-atom energies and of the largest force
    scale = float(exact["node_energy"].abs().sum())
    assert float((got["energy"].double() - exact["energy"]).abs().max()) <= 8.0 * EPS * scale
    assert float((got["forces"].double() - exact["forces"]).abs().max()) <= 2e-5 * float(exact["forces"].abs().max())
    if cell is not None:
        # the same core before scripting
        g = _graph(model, pos, z, cell)
        src, dst = g.edge_index
        vec = g.pos.index_select(0, dst) - g.pos.index_select(0, src) + g.cell_shifts.to(args[2].dtype) @ args[2]
        node = assert_no_float64(model.export_core().node_features_energy_charges, args[1], g.edge_index, vec, g.pos,
                                 args[2], args[3], 0.0, 1.0)[1]
        assert node.dtype == torch.float32
        assert float((node.sum().double() - exact["energy"]).abs().max()) <= 8.0 * EPS * scale


def test_pair_kernels_take_float32_scalars(monkeypatch):
    """With ``keep_dtype`` the fused pair kernels read float32 scalars and give the reference pair block."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    import triton.language as tl

    from xnn.ffnn.models.amoeba_kernels import pair_rows
    from xnn.hybnn.models import byteff_kernels
    from xnn.hybnn.models.byteff import _pol_real_space
    monkeypatch.setattr(byteff_kernels, "libdevice", types.SimpleNamespace(
        sqrt=lambda x: tl.sqrt(x), exp=lambda x: tl.exp(x), erfc=lambda x: 1.0 - tl.erf(x),
        pow=lambda x, y: tl.exp(y * tl.log(x))))
    model, pos, z, cell = _box()
    model = set_pure_float32(model.float()).eval()
    graph = _graph(model, pos, z, cell)
    plan = model.plan_step(graph, 0.3, capacity=None)
    src, dst, shift = plan.pairs
    r = (graph.pos[dst] - graph.pos[src] + shift.to(graph.pos.dtype) @ graph.cell[0]).detach()
    rows = pair_rows(src, dst, graph.num_nodes, int(plan.count), sorted_i=True)
    R = model._rows(model._parameters_cached(), 1, r.dtype)
    atoms = torch.stack([R["charge"], R["damp"]] + [R["atom_" + k] for k in ("eps", "lam", "r0", "c6", "ct_eps",
                                                                             "ct_lam")], 1).detach()
    consts = (model.cutoff ** 2, plan.ewald["alpha"], model.thole, model.coulomb_constant, model.repulsion_prefactor,
              model.wall, model.dispersion_damping)
    ref = _pol_real_space(r, plan.valid, plan.scales, src, dst, atoms, graph.num_nodes, *consts)
    got = assert_no_float64(byteff_kernels.pol_real_space, r, src, dst, plan.scales, atoms, rows, plan.count, *consts,
                            keep_dtype=True)
    assert all(t.dtype == torch.float32 for t in got)
    for a, b in zip(got, ref):
        assert torch.allclose(a, b, rtol=2e-5, atol=2e-6 * float(b.abs().max()))
