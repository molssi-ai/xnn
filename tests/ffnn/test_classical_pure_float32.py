"""The ``pure_float32`` option of the classical force fields (OPLS, AMBER, CHARMM, DREIDING): every step of an
evaluation, of a training step and of an MD step in float32, on the eager terms and on the CPU kernels, with the
results of the float64 model to single-precision round-off."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common import cpu_kernels
from xnn.common.data import structure_to_graph
from xnn.common.finetune import set_atomic_energies
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fx = _load("test_classical_fast")
SYSTEMS = fx.SYSTEMS
EPS = float(torch.finfo(torch.float32).eps)
PATHS = ["eager", pytest.param("kernels", marks=pytest.mark.skipif(not cpu_kernels.available(),
                                                                  reason="no C++ compiler or Triton"))]
CUTOFF = 8.0


def _system(case, periodic, **extra):
    """A float64 model of eight copies of the molecule of ``case`` and their structure (a cell or a cluster)."""
    name, cls, lib, top1, z1, pos1, kw = case
    kw = dict(kw)
    if "charges" in kw:
        kw["charges"] = list(kw["charges"]) * 8
    model = cls(lib, fx._replicate(top1, 8, len(z1)), cutoff=CUTOFF, **kw, **extra).double()
    pos, L = fx._box(pos1, 2, 9.0, unwrap=not periodic)
    s = {"pos": torch.tensor(pos), "atomic_numbers": torch.tensor(list(z1) * 8)}
    if periodic:
        s.update(cell=torch.eye(3, dtype=torch.float64) * L, pbc=torch.ones(3, dtype=torch.bool))
    return model, s


def _single(s):
    return {k: v.float() if v.is_floating_point() else v for k, v in s.items()}


def _kernels(monkeypatch, path):
    """Send the fast path of a CPU evaluation to the kernels as C++ loops (``path`` "kernels") or leave it off."""
    import xnn.ffnn.models.classical_fast as cf
    on = path == "kernels"
    monkeypatch.setattr(cf, "fast_supported", lambda device, dtype: on)
    return on


def _losses(model, graph, w):
    """Forces, the gradients of an energy and of a force loss in the parameters, and the Hessian times ``w``."""
    pos = graph.pos.detach().clone().requires_grad_(True)
    graph.pos = pos
    energy = model(graph)["energy"].sum()
    params = [p for p in model.parameters() if p.requires_grad]
    (forces,) = torch.autograd.grad(-energy, pos, create_graph=True)
    e_grads = torch.autograd.grad(energy, params, retain_graph=True, allow_unused=True)
    f_grads = torch.autograd.grad((forces * w).sum(), params + [pos], allow_unused=True)
    return [forces.detach(), *e_grads, *f_grads]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("periodic", [True, False], ids=["cell", "cluster"])
@pytest.mark.parametrize("case", SYSTEMS, ids=[c[0] for c in SYSTEMS])
def test_an_evaluation_has_no_float64_step_and_matches_float64(case, periodic, path, monkeypatch):
    """Energy, forces and stress of a pure float32 model come without a float64 operation and equal the float64
    model's to single-precision round-off."""
    model, s = _system(case, periodic, switch_width=1.5)
    model.use_fast = _kernels(monkeypatch, path)
    ref = ForceStressOutput(model.eval(), compute_stress=periodic).eval()(structure_to_graph(s, CUTOFF))
    ref = {k: v.detach().clone() for k, v in ref.items()}
    single = set_pure_float32(model.float())
    graph = structure_to_graph(_single(s), CUTOFF)
    out = assert_no_float64(ForceStressOutput(single, compute_stress=periodic).eval(), graph)
    out = {k: v.detach() for k, v in out.items()}
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
    # round-off of each term of the sum: a few units in the last place of the sum of the terms' magnitudes
    terms = sum(float(v.abs().sum()) for k, v in ref.items() if k.startswith("e_"))
    assert float((out["energy"].double() - ref["energy"]).abs().max()) <= 16 * EPS * terms
    # the pair forces on an atom and the pair terms of the stress cancel: two to three digits above the precision
    assert float((out["forces"].double() - ref["forces"]).abs().max()) <= 3e-5 * float(ref["forces"].abs().max())
    if periodic:
        assert float((out["stress"].double() - ref["stress"]).abs().max()) <= 1e-4 * float(ref["stress"].abs().max())


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("case", SYSTEMS, ids=[c[0] for c in SYSTEMS])
def test_a_training_step_has_no_float64_step_and_matches_float64(case, path, monkeypatch):
    """The second derivatives of a force loss (parameter gradients and the Hessian-vector product) of a pure
    float32 model come without a float64 operation and equal the float64 model's to single-precision round-off."""
    model, s = _system(case, True, trainable="all")
    model.use_fast = _kernels(monkeypatch, path)
    w = torch.tensor(np.random.default_rng(2).normal(size=tuple(s["pos"].shape)))
    ref = _losses(model.train(), structure_to_graph(s, CUTOFF), w)
    single = set_pure_float32(model.float())
    got = assert_no_float64(_losses, single, structure_to_graph(_single(s), CUTOFF), w.float())
    for a, b in zip(ref, got):
        if a is None or b is None or float(a.abs().max()) == 0.0:
            continue
        assert b.dtype == torch.float32
        # second derivatives lose digits to the cancellation of the pair terms: the criterion of the float32
        # kernels against the float32 eager terms, twice
        assert float((a - b.double()).abs().max()) <= 4e-4 * float(a.abs().max())


@pytest.mark.skipif(not cpu_kernels.available(), reason="no C++ compiler or Triton")
@pytest.mark.parametrize("layout", ["cell", "cluster"])
def test_the_stepper_has_no_float64_step_and_matches_float64(layout):
    """MD steps of a pure float32 model on float32 positions (a list rebuild included) come without a float64
    operation after the first list and follow the float64 model, hydrogen bonds and exclusions included."""
    from xnn.ffnn.models import ClassicalStepper, Dreiding
    dreiding = _load("test_dreiding")
    pos1, z1, top1 = dreiding._water_dimer(2.9)
    n_side = 3 if layout == "cell" else 2
    pos, L = fx._box(pos1, n_side, 9.0, unwrap=True)
    n_mol = n_side ** 3
    model = Dreiding("dreiding", fx._replicate(top1, n_mol, len(z1)), cutoff=CUTOFF,
                     charges=[-0.8, 0.4, 0.4, -0.8, 0.4, 0.4] * n_mol).double().eval()
    reference = ForceStressOutput(model).eval()
    single = set_pure_float32(Dreiding("dreiding", model.topology, cutoff=CUTOFF,
                                       charges=[-0.8, 0.4, 0.4, -0.8, 0.4, 0.4] * n_mol).float().eval())
    stepper = ClassicalStepper(single, skin=1.0)
    rng = np.random.default_rng(1)
    for step in range(5):
        moved = pos + rng.normal(scale=0.02 if step != 3 else 0.25, size=pos.shape)
        s = {"pos": torch.tensor(moved), "atomic_numbers": torch.tensor(list(z1) * n_mol)}
        if layout == "cell":
            s.update(cell=torch.eye(3, dtype=torch.float64) * L, pbc=torch.ones(3, dtype=torch.bool))
        want = {k: v.detach() for k, v in reference(structure_to_graph(s, CUTOFF)).items()}
        # the first list, and every list of a cluster, comes from the shared neighbor search (it casts the positions)
        allow = ("aten._to_copy",) if layout == "cluster" else ()
        got = stepper(_single(s)) if step == 0 else assert_no_float64(stepper, _single(s), allow=allow)
        assert got["energy"].dtype == torch.float32
        terms = sum(float(v.abs().sum()) for k, v in want.items() if k.startswith("e_"))
        scale = float(want["forces"].abs().max())
        assert float((got["energy"].double() - want["energy"]).abs().max()) <= 16 * EPS * terms, step
        assert float((got["forces"].double() - want["forces"]).abs().max()) <= 3e-5 * scale, step
        if layout == "cluster":
            # the autograd evaluation of a step, the one a GPU records
            e, f = assert_no_float64(stepper._run)
            assert e.dtype == torch.float32
            assert float((f.double() - want["forces"]).abs().max()) <= 3e-5 * scale, step
    assert stepper.rebuilds >= 2


@pytest.mark.skipif(not cpu_kernels.available(), reason="no C++ compiler or Triton")
def test_the_option_changes_nothing_by_default_or_in_float64(monkeypatch):
    """Without the option a float32 model's kernels sum in float64; with it a float64 model gives the same bits
    (on one thread, where the order of the sums is fixed)."""
    _kernels(monkeypatch, "kernels")
    model, s = _system(SYSTEMS[0], True)
    model.use_fast = True
    assert model.pure_float32 is False
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = ForceStressOutput(model.eval(), compute_stress=True).eval()(structure_to_graph(s, CUTOFF))
        got = ForceStressOutput(set_pure_float32(model), compute_stress=True).eval()(structure_to_graph(s, CUTOFF))
    finally:
        torch.set_num_threads(threads)
    for key in ("energy", "forces", "stress"):
        assert torch.equal(ref[key], got[key])
    single = set_pure_float32(model.float(), False)
    out = ForceStressOutput(single).eval()(structure_to_graph(_single(s), CUTOFF))
    assert out["energy"].dtype == torch.float64


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("case", SYSTEMS, ids=[c[0] for c in SYSTEMS])
def test_reference_energies_cost_a_float32_model_no_accuracy(case, path, monkeypatch):
    """What large reference energies add to a default float32 model is exact, and a pure one adds them in float32."""
    model, s = _system(case, True)
    if not hasattr(model, "atom_ref"):
        pytest.skip("no reference energies")
    model.use_fast = _kernels(monkeypatch, path)
    graph = structure_to_graph(_single(s), CUTOFF)
    bare = model.float().eval()(graph)["energy"].double()
    values = {int(z): -1000.123456 - 37.7 * int(z) for z in s["atomic_numbers"].unique()}
    set_atomic_energies(model, values)
    total = model(graph)["energy"]
    expected = sum(values[int(z)] for z in s["atomic_numbers"])
    assert total.dtype == torch.float64
    assert float(total - bare) == pytest.approx(expected, rel=0, abs=1e-5)
    out = assert_no_float64(set_pure_float32(model), graph)
    assert out["energy"].dtype == torch.float32
    assert float(out["energy"]) == pytest.approx(float(total), rel=1e-6)
