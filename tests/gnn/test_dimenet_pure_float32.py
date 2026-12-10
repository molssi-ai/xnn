"""The ``pure_float32`` option of DimeNet and DimeNet++ and the single-precision spherical basis.

Accuracy criteria. Spherical Bessel functions: values, first and second derivatives within
``l + 5`` float32 round-offs of the local amplitude ``sqrt(j_l^2 + j_{l+1}^2)`` (of the order the
derivative is dominated by), the level of an ``l``-step recurrence in float32. Models: a pure
float32 energy within 5e-7 of the summed magnitudes of the atomic energies of the float64 model
(four round-offs of the terms it sums) and forces and stress within 1e-5 of their largest entry
(the default float32 path, with its float64 basis, sits at the same level).
"""
import copy
import os

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common.data import structure_to_graph
from xnn.common.deploy import TorchScriptPotential
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.gnn.featurizers import (
    SphericalBesselBasis,
    real_spherical_harmonics,
    spherical_bessel_jn,
    spherical_bessel_rows,
    zonal_harmonics,
)
from xnn.gnn.models.dimenet import DimeNet, DimeNetPP

EPS = float(torch.finfo(torch.float32).eps)
ENERGY_TOL, FORCE_TOL = 5e-7, 1e-5
# not a multiple of the cutoff: no periodic image sits on the cutoff sphere
CELL = 5.3


def _oracle(l_max, x):
    """Float64 ``j_l``, ``j_l'``, ``j_l''`` (orders 0 to ``l_max``) of float32 arguments and the
    amplitudes ``sqrt(j_l^2 + j_{l+1}^2)`` that scale their errors."""
    x64 = x.double()[:, None]
    j = spherical_bessel_jn(l_max + 2, x64[:, 0])
    order = torch.arange(l_max + 2, dtype=torch.float64)
    below = torch.cat([torch.zeros_like(j[:, :1]), j[:, :-2]], dim=-1)
    d1 = (order * below - (order + 1.0) * j[:, 1:]) / (2.0 * order + 1.0)
    d2 = order * (order - 1.0) / x64 ** 2 * j[:, :-1] + 2.0 / x64 * j[:, 1:] - j[:, :-1]
    amp = torch.sqrt(j[:, :-1] ** 2 + j[:, 1:] ** 2)
    n = l_max + 1
    # j_l' is of the size of j_{l-1} (j_1 for l = 0), j_l'' of the size of j_{l-2} (j_l for l < 2)
    amp1 = torch.cat([amp[:, 1:2], amp[:, :n - 1]], dim=-1)
    amp2 = torch.cat([amp[:, :2], amp[:, :n - 2]], dim=-1)
    return (j[:, :n], d1[:, :n], d2[:, :n]), (amp[:, :n], amp1, amp2)


def _worst(value, ref, amp):
    """Largest error per order in float32 round-offs of the amplitude."""
    return ((value.detach().double() - ref).abs() / amp).max(dim=0).values / EPS


@pytest.mark.parametrize("l_max", [6, 12])
def test_single_precision_bessel_values_and_derivatives(l_max):
    """The float32 evaluation and its first and second derivatives agree with the float64 series to round-off."""
    # from 0.5 on: below, the highest orders are denormal float32 numbers
    x = torch.linspace(0.5, 45.0, 30001, dtype=torch.float32)
    refs, amps = _oracle(l_max, x)
    rows = x[:, None, None].expand(-1, l_max + 1, 1).clone().requires_grad_(True)
    value = assert_no_float64(spherical_bessel_rows, rows, keep_dtype=True)
    (d1,) = assert_no_float64(torch.autograd.grad, value.sum(), rows, create_graph=True)
    (d2,) = assert_no_float64(torch.autograd.grad, d1.sum(), rows)
    bound = torch.arange(l_max + 1, dtype=torch.float64) + 5.0
    for got, ref, amp in zip((value, d1, d2), refs, amps):
        assert got.dtype == torch.float32
        assert bool((_worst(got[:, :, 0], ref, amp) <= bound).all())
    # without a gradient: the same values from the orders of the rows alone
    assert torch.equal(spherical_bessel_rows(rows.detach(), keep_dtype=True), value.detach())


def test_single_precision_bessel_all_orders():
    """spherical_bessel_jn with keep_dtype gives the row values and their derivatives in float32."""
    l_max = 9
    x = torch.linspace(0.5, 30.0, 4001, dtype=torch.float32, requires_grad=True)
    refs, amps = _oracle(l_max, x.detach())
    value = assert_no_float64(spherical_bessel_jn, l_max, x, keep_dtype=True)
    rows = x.detach()[:, None, None].expand(-1, l_max + 1, 1)
    assert torch.equal(value.detach(), spherical_bessel_rows(rows, keep_dtype=True)[:, :, 0])
    assert torch.equal(value.detach(), spherical_bessel_jn(l_max, x.detach(), keep_dtype=True))
    bound = torch.arange(l_max + 1, dtype=torch.float64) + 5.0
    for l in (0, 4, 9):
        (d1,) = assert_no_float64(torch.autograd.grad, value[:, l].sum(), x, create_graph=True)
        (d2,) = assert_no_float64(torch.autograd.grad, d1.sum(), x, retain_graph=True)
        assert float(_worst(d1[:, None], refs[1][:, l:l + 1], amps[1][:, l:l + 1])) <= float(bound[l])
        assert float(_worst(d2[:, None], refs[2][:, l:l + 1], amps[2][:, l:l + 1])) <= float(bound[l]) + 2.0


def test_single_precision_bessel_third_derivative():
    """The stable second derivative of the float32 rows stays differentiable."""
    x = torch.linspace(2.0, 20.0, 501, dtype=torch.float32)
    derivs = {}
    for dtype, keep in ((torch.float64, False), (torch.float32, True)):
        rows = x.to(dtype)[:, None, None].expand(-1, 5, 1).clone().requires_grad_(True)
        d = spherical_bessel_rows(rows, keep_dtype=keep)
        for _ in range(3):
            (d,) = torch.autograd.grad(d.sum(), rows, create_graph=True)
        derivs[keep] = d.detach().double()
    assert derivs[True].dtype == torch.float64 and derivs[False].abs().max() > 0.1
    assert torch.allclose(derivs[True], derivs[False], rtol=0, atol=1e-5)


def test_single_precision_bessel_order_limit():
    """Beyond order 27 the float32 evaluation refuses (its double factorial overflows)."""
    x = torch.ones(3, dtype=torch.float32)
    assert spherical_bessel_jn(27, x, keep_dtype=True).shape == (3, 28)
    with pytest.raises(ValueError, match="order 27"):
        spherical_bessel_jn(28, x, keep_dtype=True)


def test_keep_dtype_leaves_float64_and_the_default_unchanged():
    """With float64 inputs keep_dtype changes nothing; the default of float32 inputs is the rounded float64 value."""
    x = torch.linspace(0.1, 30.0, 301, dtype=torch.float64)
    assert torch.equal(spherical_bessel_jn(6, x, keep_dtype=True), spherical_bessel_jn(6, x))
    rows = x[:, None, None].expand(-1, 7, 2)
    assert torch.equal(spherical_bessel_rows(rows, keep_dtype=True), spherical_bessel_rows(rows))
    derivatives = {}
    for keep in (False, True):
        y = rows.clone().requires_grad_(True)
        first = torch.autograd.grad(spherical_bessel_rows(y, keep_dtype=keep).sum(), y, create_graph=True)[0]
        derivatives[keep] = (first.detach(), torch.autograd.grad(first.sum(), y)[0])
    assert all(torch.equal(a, b) for a, b in zip(derivatives[True], derivatives[False]))
    assert torch.equal(spherical_bessel_jn(6, x.float()), spherical_bessel_jn(6, x.float().double()).float())
    c = torch.linspace(-1.0, 1.0, 101, dtype=torch.float64)
    assert torch.equal(zonal_harmonics(6, c, keep_dtype=True), zonal_harmonics(6, c))
    assert torch.equal(zonal_harmonics(6, c.float()), zonal_harmonics(6, c.float().double()).float())
    v = torch.randn(50, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    v = torch.nn.functional.normalize(v, dim=-1)
    assert torch.equal(real_spherical_harmonics(4, v[:, 0], v[:, 1], v[:, 2], keep_dtype=True),
                       real_spherical_harmonics(4, v[:, 0], v[:, 1], v[:, 2]))


def test_single_precision_harmonics():
    """Zonal and real spherical harmonics with keep_dtype run in float32 within the round-off of their recurrences."""
    l_max = 6
    c = torch.linspace(-1.0, 1.0, 4001, dtype=torch.float32)
    zonal = assert_no_float64(zonal_harmonics, l_max, c, keep_dtype=True)
    assert zonal.dtype == torch.float32
    # three-term recurrences: two round-offs per degree of values of order one
    assert float((zonal.double() - zonal_harmonics(l_max, c.double())).abs().max()) <= 2.0 * (l_max + 1) * EPS
    v = torch.nn.functional.normalize(torch.randn(4000, 3, generator=torch.Generator().manual_seed(1)), dim=-1)
    real = assert_no_float64(real_spherical_harmonics, l_max, v[:, 0], v[:, 1], v[:, 2], keep_dtype=True)
    ref = real_spherical_harmonics(l_max, v[:, 0].double(), v[:, 1].double(), v[:, 2].double())
    assert real.dtype == torch.float32
    assert float((real.double() - ref).abs().max()) <= 2.0 * (l_max + 1) * EPS


def test_basis_module_follows_the_option():
    """SphericalBesselBasis computes in float64 by default and in the input dtype with pure_float32."""
    basis = SphericalBesselBasis(4, 3, 5.0).float()
    r = torch.linspace(0.6, 4.9, 40, dtype=torch.float32)
    cos = torch.linspace(-1.0, 1.0, 40, dtype=torch.float32)
    default = basis(r, cos)
    assert basis.pure_float32 is False and set_pure_float32(basis).pure_float32 is True
    pure = assert_no_float64(basis, r, cos)
    assert pure.dtype == default.dtype == torch.float32
    assert torch.allclose(pure, default, rtol=0, atol=10 * EPS * float(default.abs().max()))
    # in a float64 basis the option changes nothing
    assert torch.equal(basis.double()(r.double(), cos.double()),
                       set_pure_float32(basis, False)(r.double(), cos.double()))


def _structure(periodic, dtype=torch.float32, n=8, seed=1):
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], dtype=float) * 1.3
    pos = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.2, 0.2, (n, 3))
    s = {"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": [(8, 1, 1, 6, 7, 1, 6, 8)[i % 8] for i in range(n)]}
    if periodic:
        s["cell"] = torch.eye(3, dtype=dtype) * CELL
        s["pbc"] = [True, True, True]
    return s


def _model(name, n_spherical=7, n_rbf=6, n_features=16, n_interactions=2):
    """A small model with the paper's basis sizes and reference energies of some hundred eV."""
    torch.manual_seed(0)
    common = dict(n_features=n_features, n_interactions=n_interactions, n_rbf=n_rbf, n_spherical=n_spherical,
                  cutoff=4.0)
    if name == "dimenet++":
        model = DimeNetPP(n_triplet_features=8, n_basis_features=4, n_output_features=12, **common)
    else:
        model = DimeNet(n_bilinear=4, radial_gate="ji" if name == "dimenet_ji" else "kj",
                        reference_basis=name == "dimenet_reference", **common)
    with torch.no_grad():
        model.atom_ref.weight.normal_(0.0, 100.0)
    return model.float()


MODELS = ["dimenet", "dimenet_ji", "dimenet_reference", "dimenet++"]
CASES = [(name, periodic) for name in MODELS for periodic in (False, True)]


def _evaluate(model, periodic, dtype=torch.float32, train=False, use_fast=False, guard=False):
    """Energy, forces (and stress) of the test structure; in training mode with the backward pass of a
    force loss, and with ``guard`` failing on any float64 operation of the evaluation."""
    model.set_use_fast(use_fast)
    wrapped = ForceStressOutput(model, compute_stress=periodic).train(train)
    graph = structure_to_graph(_structure(periodic, dtype), model.cutoff)

    def run():
        out = wrapped(graph)
        if train:
            (out["energy"].sum() + out["forces"].square().sum()).backward()
        return out

    return assert_no_float64(run) if guard else run()


def _close(out, ref, periodic):
    """Whether ``out`` meets the accuracy criterion of the module docstring against ``ref``."""
    scale = float(ref["node_energy"].detach().abs().sum())
    assert abs(float(out["energy"].detach().sum()) - float(ref["energy"].detach().sum())) <= ENERGY_TOL * scale
    for key in ("forces",) + (("stress",) if periodic else ()):
        diff = (out[key].detach().double() - ref[key].detach()).abs().max()
        assert float(diff) <= FORCE_TOL * float(ref[key].detach().abs().max()), key


@pytest.mark.parametrize("name,periodic", CASES)
def test_models_run_in_float32(name, periodic):
    """A pure model makes no float64 tensor in its basis, energies, forces and stress."""
    model = set_pure_float32(_model(name))
    assert model.sbf.pure_float32 is True
    out = _evaluate(model, periodic, guard=True)
    for key in ("energy", "node_energy", "forces") + (("stress",) if periodic else ()):
        assert out[key].dtype == torch.float32, key


@pytest.mark.parametrize("name,periodic", CASES)
def test_training_step_runs_in_float32(name, periodic):
    """The double backward of a force loss through a pure model stays float32."""
    model = set_pure_float32(_model(name))
    _evaluate(model, periodic, train=True, guard=True)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 and bool(torch.isfinite(g).all()) for g in grads)


@pytest.mark.parametrize("name,periodic", CASES)
def test_pure_accuracy(name, periodic):
    """Pure float32 energies, forces and stress meet the float32 criterion against the float64 model."""
    model = _model(name)
    ref = _evaluate(copy.deepcopy(model).double(), periodic, torch.float64)
    assert ref["energy"].dtype == torch.float64
    _close(_evaluate(model, periodic), ref, periodic)
    pure = _evaluate(set_pure_float32(copy.deepcopy(model)), periodic)
    assert pure["energy"].dtype == torch.float32
    _close(pure, ref, periodic)


def test_pure_training_gradients_match_float64():
    """The weight gradients of a force loss through a pure model agree with the float64 model."""
    model = _model("dimenet++")
    grads = {}
    for pure in (False, True):
        m = set_pure_float32(copy.deepcopy(model)) if pure else copy.deepcopy(model).double()
        _evaluate(m, False, torch.float32 if pure else torch.float64, train=True)
        grads[pure] = {k: p.grad.double() for k, p in m.named_parameters() if p.grad is not None}
    assert grads[True].keys() == grads[False].keys()
    for key, ref in grads[False].items():
        # second derivatives through every layer: some hundred round-offs of the largest entry
        assert float((grads[True][key] - ref).abs().max()) <= 2e-5 * float(ref.abs().max()) + 1e-9, key


@pytest.mark.parametrize("name,periodic", [("dimenet", False), ("dimenet", True), ("dimenet++", True)])
def test_export_runs_in_float32(name, periodic):
    """The TorchScript export of a pure model makes no float64 tensor and gives the eager energy and forces."""
    model = set_pure_float32(_model(name)).eval()
    eager = TorchScriptPotential(model, model.cutoff).eval()
    s = _structure(periodic)
    ref = _evaluate(model, periodic)
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
        assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
        scale = float(ref["node_energy"].detach().abs().sum())
        assert abs(float(out["energy"]) - float(ref["energy"].detach())) <= ENERGY_TOL * scale
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


@pytest.mark.parametrize("name", ["dimenet", "dimenet_ji", "dimenet++"])
def test_fused_kernels_run_in_float32(name, monkeypatch):
    """The triplet-sum kernels (Triton's interpreter on a CPU) keep a pure evaluation and training step in float32."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    import xnn.gnn.fast.dimenet as kernels
    monkeypatch.setattr(kernels, "supported", lambda device, dtype: True)
    model = set_pure_float32(_model(name, n_spherical=3, n_rbf=4, n_features=8, n_interactions=1))
    ref = _evaluate(model, False)
    for train in (False, True):
        out = _evaluate(model, False, train=train, use_fast=True, guard=True)
        assert all(block.fast_active for block in model.interactions)
        assert float(out["energy"].detach()) == pytest.approx(float(ref["energy"].detach()), rel=1e-6)
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))
