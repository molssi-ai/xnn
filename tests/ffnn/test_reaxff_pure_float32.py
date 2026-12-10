"""The ``pure_float32`` option of ReaxFF: every step of an evaluation, of a training step and of an MD step in
float32 (bond orders, charge equilibration by the dense solve and by conjugate gradients, every energy term), on
the eager terms and on the CPU kernels, with the results of the float64 model to single-precision round-off."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common import cpu_kernels
from xnn.common.data import structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fx = _load("test_reaxff_fast")
CASES = fx.CASES
EPS = float(torch.finfo(torch.float32).eps)
_NEEDS_KERNELS = pytest.mark.skipif(not cpu_kernels.available(), reason="no C++ compiler or Triton")
PATHS = ["eager", pytest.param("kernels", marks=_NEEDS_KERNELS)]


def _system(case, periodic, n_side=2):
    """A float64 model of ``case`` and a structure of copies of its molecule (a cell or a cluster)."""
    name, build, mol = case
    pos, z, L = fx._box(mol, n_side, 6.5)
    s = {"pos": torch.tensor(pos % L if periodic else pos), "atomic_numbers": torch.tensor(z)}
    if periodic:
        s.update(cell=torch.eye(3, dtype=torch.float64) * L, pbc=torch.ones(3, dtype=torch.bool))
    return build().double(), s


def _single(s):
    return {k: v.float() if v.is_floating_point() else v for k, v in s.items()}


def _kernels(monkeypatch, path):
    """Send the fast path of a CPU evaluation to the kernels as C++ loops (``path`` "kernels") or leave it off."""
    import xnn.ffnn.models.classical_fast as cf
    on = path == "kernels"
    monkeypatch.setattr(cf, "fast_supported", lambda device, dtype: on)
    return on


def _terms(out):
    return sum(float(v.abs().sum()) for k, v in out.items() if k.startswith("e_"))


def _check(out, ref, stress):
    """Energy, forces, charges (and stress) of a float32 evaluation against the float64 ones."""
    out, ref = ({k: v.detach() for k, v in d.items()} for d in (out, ref))
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    # round-off of each term of the sum: a few units in the last place of the sum of the terms' magnitudes
    assert float((out["energy"].double() - ref["energy"]).abs().max()) <= 8 * EPS * _terms(ref)
    # the bond-order corrections and the pair forces on an atom cancel: two to three digits above the precision
    assert float((out["forces"].double() - ref["forces"]).abs().max()) <= 5e-5 * float(ref["forces"].abs().max())
    # the float32 charge solve: the precision times the condition number of the equilibration matrix
    assert float((out["charges"].double() - ref["charges"]).abs().max()) <= 5e-5
    if stress:
        assert float((out["stress"].double() - ref["stress"]).abs().max()) <= 2e-4 * float(ref["stress"].abs().max())


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("periodic", [True, False], ids=["cell", "cluster"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_an_evaluation_has_no_float64_step_and_matches_float64(case, periodic, path, monkeypatch):
    """Energy, forces, stress and charges of a pure float32 model come without a float64 operation and equal the
    float64 model's to single-precision round-off."""
    model, s = _system(case, periodic)
    model.use_fast = _kernels(monkeypatch, path)
    ref = ForceStressOutput(model.eval(), compute_stress=periodic).eval()(structure_to_graph(s, model.cutoff))
    single = set_pure_float32(model.float())
    graph = structure_to_graph(_single(s), single.cutoff)
    out = assert_no_float64(ForceStressOutput(single, compute_stress=periodic).eval(), graph)
    _check(out, ref, periodic)


@pytest.mark.parametrize("path", PATHS)
def test_conjugate_gradient_charges_have_no_float64_step(path, monkeypatch):
    """The charges by conjugate gradients stop at a relative residual of 1e-6 in float32, with no float64
    operation, and give the energy and forces of the float64 model to single-precision round-off."""
    import xnn.ffnn.models.reaxff as rx
    assert rx.EEM_CG_TOL[torch.float32] == 1.0e-6
    monkeypatch.setattr(rx, "EEM_DENSE_MAX", 0)
    model, s = _system(CASES[2], True)
    model.use_fast = _kernels(monkeypatch, path)
    ref = ForceStressOutput(model.eval(), compute_stress=True).eval()(structure_to_graph(s, model.cutoff))
    single = set_pure_float32(model.float())
    graph = structure_to_graph(_single(s), single.cutoff)
    out = assert_no_float64(ForceStressOutput(single, compute_stress=True).eval(), graph)
    _check(out, ref, True)


def _gradients(model, graph):
    """The gradients of an energy and force loss in the positions and every trained parameter."""
    pos = graph.pos.detach().clone().requires_grad_(True)
    graph.pos = pos
    energy = model(graph)["energy"].sum()
    (forces,) = torch.autograd.grad(-energy, pos, create_graph=True)
    loss = 1e-3 * energy * energy + (forces * forces).sum()
    params = [v for v in model.parameters() if v.requires_grad]
    return torch.autograd.grad(loss, [pos] + params, allow_unused=True)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_a_training_step_has_no_float64_step_and_matches_float64(case, path, monkeypatch):
    """The gradients of an energy and force loss (second derivatives of the energy) of a pure float32 model come
    without a float64 operation and equal the float64 model's to single-precision round-off."""
    model, s = _system(case, True)
    for p in model.params.values():
        p.requires_grad_(p.is_floating_point() and p.dim() > 0)
    model.params["vdw1"].requires_grad_(False)
    model.use_fast = _kernels(monkeypatch, path)
    ref = _gradients(model.train(), structure_to_graph(s, model.cutoff))
    single = set_pure_float32(model.float())
    got = assert_no_float64(_gradients, single, structure_to_graph(_single(s), single.cutoff))
    # second derivatives through the cancelling law of cosines of the dihedrals lose digits; the gradients of all
    # parameters are compared on the scale of the largest one of their kind (positions, parameters)
    for group in (slice(0, 1), slice(1, None)):
        pairs = [(a, b) for a, b in zip(ref[group], got[group]) if a is not None and b is not None]
        scale = max(float(a.abs().max()) for a, _ in pairs)
        assert all(b.dtype == torch.float32 for _, b in pairs)
        assert max(float((a - b.double()).abs().max()) for a, b in pairs) <= 1e-4 * scale


@_NEEDS_KERNELS
@pytest.mark.parametrize("periodic", [True, False], ids=["cell", "cluster"])
def test_the_stepper_has_no_float64_step_and_matches_float64(periodic):
    """MD steps of a pure float32 model on float32 positions (list rebuilds and warm-started charges included)
    come without a float64 operation and follow the float64 model."""
    from xnn.ffnn.models import ReaxFFStepper
    model, s0 = _system(CASES[3], periodic, n_side=3)
    model = model.eval()
    model.use_fast = False
    reference = ForceStressOutput(model).eval()
    single = set_pure_float32(CASES[3][1]().float().eval())
    stepper = ReaxFFStepper(single)
    assert stepper.tol == 1.0e-6
    rng = np.random.default_rng(1)
    step = rng.normal(size=tuple(s0["pos"].shape))
    step *= 0.04 / np.linalg.norm(step, axis=1, keepdims=True)
    for t in range(6):
        s = dict(s0, pos=s0["pos"] + t * torch.tensor(step))
        want = reference(structure_to_graph(s, model.cutoff))
        # the candidate lists come from the shared neighbor search (it casts the positions)
        got = assert_no_float64(stepper, _single(s), allow=("aten._to_copy",))
        _check(got, want, False)
    assert stepper.rebuilds > 1


@_NEEDS_KERNELS
def test_the_option_changes_nothing_by_default_or_in_float64(monkeypatch):
    """Without the option a float32 model's kernels sum in float64; with it a float64 model gives the same bits
    (on one thread, where the order of the sums is fixed)."""
    _kernels(monkeypatch, "kernels")
    model, s = _system(CASES[2], True)
    model.use_fast = True
    assert model.pure_float32 is False
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = ForceStressOutput(model.eval(), compute_stress=True).eval()(structure_to_graph(s, model.cutoff))
        got = ForceStressOutput(set_pure_float32(model), compute_stress=True).eval()(
            structure_to_graph(s, model.cutoff))
    finally:
        torch.set_num_threads(threads)
    for key in ("energy", "forces", "stress", "charges"):
        assert torch.equal(ref[key], got[key])
    single = set_pure_float32(model.float(), False)
    out = ForceStressOutput(single).eval()(structure_to_graph(_single(s), single.cutoff))
    assert out["energy"].dtype == torch.float64
