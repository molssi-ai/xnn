"""The ``pure_float32`` option of GFN-FF: every step of an evaluation and of its second derivatives in float32
(charge equilibration, Ewald sum, dispersion, the hydrogen- and halogen-bond lists of each conformation), on the
eager terms, on the fused kernels and in the TorchScript export, for molecules and periodic cells, with the
results of the float64 model to single-precision round-off."""
import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from test_gfnff import PERIODIC, PERIODIC_FULL, REFERENCE, _crossing
from xnn.common import cpu_kernels
from xnn.common.data import collate, structure_to_graph
from xnn.common.deploy.torchscript import TorchScriptPotential
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.ffnn.models import GFNFF, gfnff_kernels, gfnfflib

EPS = float(torch.finfo(torch.float32).eps)
_NEEDS_KERNELS = pytest.mark.skipif(not cpu_kernels.available(), reason="the CPU kernels need a C++ compiler")
#: the eager terms, the fused kernels (charge equations in a kernel) and the kernels with the LAPACK solve and the
#: C6 coefficients from matrix products
PATHS = ["eager", pytest.param("kernels", marks=_NEEDS_KERNELS), pytest.param("lapack", marks=_NEEDS_KERNELS)]
SYSTEMS = ["water_dimer", "formamide", "water_dimer_across_cell", "rock_salt"]


@pytest.fixture(autouse=True)
def _parameter_file():
    try:
        gfnfflib.parameters()
    except FileNotFoundError:
        pytest.skip("the GFN-FF parameter file is not cached and XNN_OFFLINE is set")


def _record(name):
    return REFERENCE.get(name) or PERIODIC_FULL.get(name) or PERIODIC[name]


def _model(name, path, monkeypatch):
    """A float64 model of the system ``name`` on the path ``path`` and its moved positions and cell."""
    r = _record(name)
    if path == "lapack":
        monkeypatch.setattr(gfnff_kernels, "DENSE_FROM", 0)
        monkeypatch.setattr(gfnff_kernels, "SMALL_SOLVE", 0)
    kwargs = {"cell": r["cell"]} if "cell" in r else {}
    model = GFNFF(r["numbers"], r["positions"], r.get("charge", 0), use_fast=path != "eager", **kwargs)
    pos = np.asarray(r["positions"]) + 0.02 * np.random.default_rng(0).standard_normal((len(r["numbers"]), 3))
    return model, pos, r["numbers"], r.get("cell")


def _graph(pos, numbers, cell, dtype):
    s = {"pos": torch.as_tensor(pos, dtype=dtype), "atomic_numbers": torch.as_tensor(numbers)}
    if cell is not None:
        s.update(cell=torch.as_tensor(cell, dtype=dtype), pbc=torch.ones(3, dtype=torch.bool))
    return collate([structure_to_graph(s, cutoff=1.0)])


def _terms(out):
    return sum(float(v.abs().sum()) for k, v in out.items() if k.startswith("e_"))


def _check(out, ref, stress):
    """Energy, forces (and stress) of a float32 evaluation against the float64 ones."""
    out, ref = ({k: v.detach() for k, v in d.items()} for d in (out, ref))
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    # round-off of each term of the sum, amplified by the condition number of the charge equations: units in the
    # last place of the sum of the terms' magnitudes (the eager float32 terms reach 4, the kernels' own solve 13)
    scale = EPS * _terms(ref)
    assert float((out["energy"].double() - ref["energy"]).abs().max()) <= 32 * scale
    # the forces sum the derivatives of the same terms over lengths of about an Angstrom (both reach 4)
    assert float((out["forces"].double() - ref["forces"]).abs().max()) <= 16 * scale
    if stress:
        assert float((out["stress"].double() - ref["stress"]).abs().max()) <= 5e-5 * float(ref["stress"].abs().max())


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", SYSTEMS)
def test_an_evaluation_has_no_float64_step_and_matches_float64(name, path, monkeypatch):
    """Energy, forces and stress of a pure float32 model come without a float64 operation (the launches of the
    kernels made under the guard as well) and equal the float64 model's to single-precision round-off."""
    model, pos, numbers, cell = _model(name, path, monkeypatch)
    stress = cell is not None
    ref = ForceStressOutput(model.eval(), compute_stress=stress).eval()(_graph(pos, numbers, cell, torch.float64))
    single = set_pure_float32(_model(name, path, monkeypatch)[0].float().eval())
    wrapper = ForceStressOutput(single, compute_stress=stress).eval()
    out = assert_no_float64(wrapper, _graph(pos, numbers, cell, torch.float32))
    assert (single._plan is not None) == (path != "eager")
    _check(out, ref, stress)


def _hvp(model, graph, u):
    """Forces and the Hessian times ``u`` through the model's forward."""
    x = graph.pos.detach().clone().requires_grad_(True)
    graph.pos = x
    (g,) = torch.autograd.grad(model(graph)["energy"].sum(), x, create_graph=True)
    (h,) = torch.autograd.grad((g * u).sum(), x)
    return g.detach(), h


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", SYSTEMS)
def test_second_derivatives_have_no_float64_step_and_match_float64(name, path, monkeypatch):
    """The Hessian-vector product of a force loss (the tangent kernels in training mode) of a pure float32 model
    comes without a float64 operation, finite, and equals the float64 model's to single-precision round-off."""
    model, pos, numbers, cell = _model(name, path, monkeypatch)
    u = torch.randn(pos.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    _, ref = _hvp(model.train(), _graph(pos, numbers, cell, torch.float64), u)
    single = set_pure_float32(_model(name, path, monkeypatch)[0].float().train())
    _, got = assert_no_float64(_hvp, single, _graph(pos, numbers, cell, torch.float32), u.float())
    assert got.dtype == torch.float32 and bool(torch.isfinite(got).all())
    # second derivatives of the damped pair terms cancel: two digits above the precision
    assert float((got.double() - ref).abs().max()) <= 2e-5 * float(ref.abs().max())


@pytest.mark.parametrize("path", PATHS[:2])
def test_the_lists_follow_the_conformation_without_a_float64_step(path):
    """A pure float32 model regenerates its hydrogen- and halogen-bond rows along a path without a float64
    operation and gives the energies of float64 models built at each conformation."""
    z, conformations = _crossing("halogen")
    single = set_pure_float32(GFNFF(z, conformations[0], use_fast=path != "eager").float().eval())
    wrapper = ForceStressOutput(single).eval()
    rows = set()
    for pos in conformations:
        fresh = ForceStressOutput(GFNFF(z, pos, use_fast=False).eval()).eval()
        ref = fresh(_graph(pos, z, None, torch.float64))
        out = assert_no_float64(wrapper, _graph(pos, z, None, torch.float32))
        rows.add(int(single.h_bb.shape[0] + single.h_bl.shape[0] + single.x_idx.shape[0]))
        _check(out, ref, False)
    assert len(rows) > 1 and single.x_p.dtype == torch.float32


@pytest.mark.parametrize("name", ["water_dimer", "water_dimer_across_cell"])
def test_the_torchscript_export_has_no_float64_step_and_matches_float64(name):
    """A model exported with the option on computes every step in float32 once scripted (tables, translation
    list, Ewald splitting, unwrapping) and gives the float64 model's energy, forces and stress."""
    r = _record(name)
    kwargs = {"cell": r["cell"]} if "cell" in r else {}
    model = GFNFF(r["numbers"], r["positions"], r.get("charge", 0), use_fast=False, **kwargs)
    pos = np.asarray(r["positions"]) + 0.02 * np.random.default_rng(0).standard_normal((len(r["numbers"]), 3))
    periodic = "cell" in r
    ref = ForceStressOutput(model.eval(), compute_stress=periodic).eval()(
        _graph(pos, r["numbers"], r.get("cell"), torch.float64))
    eager = TorchScriptPotential(set_pure_float32(model.float()), 1.0).eval()
    assert eager.pure_float32 and eager.core.core.pure_float32
    scripted = torch.jit.script(eager)
    args = [torch.tensor(pos, dtype=torch.float32), torch.tensor(r["numbers"])]
    if periodic:
        args += [torch.tensor(r["cell"], dtype=torch.float32), torch.ones(3, dtype=torch.bool)]
    for module in (eager, scripted):
        out = assert_no_float64(module, *args)
        assert out["stress"].dtype == torch.float32
        _check({**out, "stress": out["stress"][None]}, ref, periodic)


@pytest.mark.parametrize("path", PATHS[1:])
@pytest.mark.parametrize("name", ["water_dimer", "water_dimer_across_cell"])
def test_the_option_changes_nothing_by_default_or_in_float64(name, path, monkeypatch):
    """Without the option a float32 model's kernels compute in float64; with it a float64 model gives the same
    bits (on one thread, where the order of the sums is fixed), and a model switched on later makes its launches
    again in float32."""
    model, pos, numbers, cell = _model(name, path, monkeypatch)
    assert model.pure_float32 is False
    wrapper = ForceStressOutput(model.eval(), compute_stress=cell is not None).eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = wrapper(_graph(pos, numbers, cell, torch.float64))
        set_pure_float32(model)
        got = wrapper(_graph(pos, numbers, cell, torch.float64))
    finally:
        torch.set_num_threads(threads)
    for key in ref:
        assert torch.equal(ref[key], got[key]), key
    single = set_pure_float32(model.float(), False)
    out = ForceStressOutput(single).eval()(_graph(pos, numbers, cell, torch.float32))
    assert out["energy"].dtype == torch.float64 and single._plan.dtype == torch.float64
    # the model's own forward hands its float32 positions to the float64 launches
    energy = single(_graph(pos, numbers, cell, torch.float32))["energy"]
    assert float((energy.double() - out["energy"]).abs().max()) <= 32 * EPS * _terms(out)
    set_pure_float32(single)
    out = ForceStressOutput(single).eval()(_graph(pos, numbers, cell, torch.float32))
    assert out["energy"].dtype == torch.float32 and single._plan.dtype == torch.float32


def test_a_float32_cell_evaluates_under_a_float64_default_dtype(monkeypatch):
    """A float32 periodic model on the eager terms gives its forces and stress while the default dtype is float64."""
    model, pos, numbers, cell = _model("rock_salt", "eager", monkeypatch)
    ref = ForceStressOutput(model.eval(), compute_stress=True).eval()(_graph(pos, numbers, cell, torch.float64))
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        single = _model("rock_salt", "eager", monkeypatch)[0].float().eval()
        out = ForceStressOutput(single, compute_stress=True).eval()(_graph(pos, numbers, cell, torch.float32))
    finally:
        torch.set_default_dtype(previous)
    assert bool(torch.isfinite(out["stress"]).all())
    assert float((out["forces"].double() - ref["forces"].detach()).abs().max()) <= 1e-3
