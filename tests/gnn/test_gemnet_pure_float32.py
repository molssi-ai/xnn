"""The ``pure_float32`` option of GemNet (GemNet-Q, GemNet-T and the direct-force variants).

Accuracy criterion: a pure float32 energy within 5e-7 of the summed magnitudes of the atomic
energies of the float64 model (four round-offs of the terms it sums) and forces and stress within
1e-5 of their largest entry (the default float32 path, with its float64 bases, sits at the same
level). The accuracy of the single-precision bases themselves is checked with DimeNet's.
"""
import copy
import os

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common.data import collate, structure_to_graph
from xnn.common.deploy import TorchScriptPotential
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.gnn.models.gemnet import GemNet

ENERGY_TOL, FORCE_TOL = 5e-7, 1e-5
# not a multiple of a cutoff: no periodic image sits on a cutoff sphere
CELL = 5.3
VARIANTS = {"Q": dict(quadruplets=True), "T": dict(quadruplets=False),
            "dQ": dict(quadruplets=True, direct_forces=True),
            "dT": dict(quadruplets=False, direct_forces=True, forces_coupled=True)}


def _structure(periodic, dtype=torch.float32, n=8, seed=1):
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], dtype=float) * 1.3
    pos = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.2, 0.2, (n, 3))
    s = {"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": [(8, 1, 1, 6, 7, 1, 6, 8)[i % 8] for i in range(n)]}
    if periodic:
        s["cell"] = torch.eye(3, dtype=dtype) * CELL
        s["pbc"] = [True, True, True]
    return s


def _model(variant, n_spherical=7, n_rbf=6, n_interactions=1):
    """A small model with the paper's basis sizes, scaling factors away from one and reference
    energies of some hundred eV."""
    torch.manual_seed(0)
    model = GemNet(n_features=16, n_edge_features=16, n_interactions=n_interactions, n_rbf=n_rbf,
                   n_spherical=n_spherical, cutoff=3.0, int_cutoff=3.5, n_triplet_features=8,
                   n_quadruplet_features=8, n_rbf_features=4, n_cbf_features=4, n_sbf_features=8,
                   n_bilinear_triplet=8, n_bilinear_quadruplet=4, n_atom_residual=1, **VARIANTS[variant])
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.atom_ref.weight.normal_(0.0, 100.0)
        for factor in model.scale_factors().values():
            factor.scale_factor.fill_(float(0.5 + 1.5 * torch.rand(1, generator=gen)))
    return model


CASES = [(variant, periodic) for variant in VARIANTS for periodic in (False, True)]


def _evaluate(model, periodic, dtype=torch.float32, train=False, use_fast=False, guard=False):
    """Energy, forces (and, for the energy-conserving variants, stress) of the test structure; in
    training mode with the backward pass of a force loss, and with ``guard`` failing on any float64
    operation of the evaluation."""
    model.set_use_fast(use_fast)
    wrapped = ForceStressOutput(model, compute_stress=periodic and not model.direct_forces).train(train)
    graph = structure_to_graph(_structure(periodic, dtype), model.cutoff)

    def run():
        out = wrapped(graph)
        if train:
            (out["energy"].sum() + out["forces"].square().sum()).backward()
        return out

    return assert_no_float64(run) if guard else run()


def _close(out, ref):
    """Whether ``out`` meets the accuracy criterion of the module docstring against ``ref``."""
    scale = float(ref["node_energy"].detach().abs().sum())
    assert abs(float(out["energy"].detach().sum()) - float(ref["energy"].detach().sum())) <= ENERGY_TOL * scale
    for key in ("forces",) + (("stress",) if "stress" in ref else ()):
        diff = (out[key].detach().double() - ref[key].detach()).abs().max()
        assert float(diff) <= FORCE_TOL * float(ref[key].detach().abs().max()), key


@pytest.mark.parametrize("variant,periodic", CASES)
def test_models_run_in_float32(variant, periodic):
    """A pure model makes no float64 tensor in its bases, energies, forces and stress."""
    model = set_pure_float32(_model(variant))
    assert model.cbf.pure_float32 is True and model.cbf_int.pure_float32 is True
    out = _evaluate(model, periodic, guard=True)
    for key in ("energy", "node_energy", "forces") + (("stress",) if "stress" in out else ()):
        assert out[key].dtype == torch.float32, key


@pytest.mark.parametrize("variant,periodic", CASES)
def test_training_step_runs_in_float32(variant, periodic):
    """The backward pass of a force loss through a pure model stays float32."""
    model = set_pure_float32(_model(variant))
    _evaluate(model, periodic, train=True, guard=True)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 and bool(torch.isfinite(g).all()) for g in grads)


@pytest.mark.parametrize("variant,periodic", CASES)
def test_pure_accuracy(variant, periodic):
    """Pure float32 energies, forces and stress meet the float32 criterion against the float64 model."""
    model = _model(variant)
    ref = _evaluate(copy.deepcopy(model).double(), periodic, torch.float64)
    assert ref["energy"].dtype == torch.float64
    _close(_evaluate(model, periodic), ref)
    pure = _evaluate(set_pure_float32(copy.deepcopy(model)), periodic)
    assert pure["energy"].dtype == torch.float32
    _close(pure, ref)


@pytest.mark.parametrize("variant", ["Q", "T"])
def test_pure_training_gradients_match_float64(variant):
    """The weight gradients of a force loss through a pure model agree with the float64 model."""
    model = _model(variant)
    grads = {}
    for pure in (False, True):
        m = set_pure_float32(copy.deepcopy(model)) if pure else copy.deepcopy(model).double()
        _evaluate(m, False, torch.float32 if pure else torch.float64, train=True)
        grads[pure] = {k: p.grad.double() for k, p in m.named_parameters() if p.grad is not None}
    assert grads[True].keys() == grads[False].keys()
    for key, ref in grads[False].items():
        # second derivatives through every layer: some hundred round-offs of the largest entry
        assert float((grads[True][key] - ref).abs().max()) <= 2e-5 * float(ref.abs().max()) + 1e-9, key


@pytest.mark.parametrize("variant,periodic", [("Q", False), ("T", True)])
def test_export_runs_in_float32(variant, periodic):
    """The TorchScript export of a pure model makes no float64 tensor and gives the eager energy and forces."""
    model = set_pure_float32(_model(variant)).eval()
    eager = TorchScriptPotential(model, model.cutoff).eval()
    s = _structure(periodic)
    ref = _evaluate(model, periodic)
    scale = float(ref["node_energy"].detach().abs().sum())
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
        assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
        assert abs(float(out["energy"]) - float(ref["energy"].detach())) <= ENERGY_TOL * scale
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


@pytest.mark.parametrize("variant", ["Q", "T"])
def test_fused_kernels_run_in_float32(variant, monkeypatch):
    """The fused bilinear layers (Triton's interpreter on a CPU) keep a pure evaluation and training step in float32."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    import xnn.gnn.fast.gemnet as kernels
    monkeypatch.setattr(kernels, "supported", lambda device, dtype: True)
    model = set_pure_float32(_model(variant, n_spherical=3, n_rbf=3))
    ref = _evaluate(model, False)
    for train in (False, True):
        out = _evaluate(model, False, train=train, use_fast=True, guard=True)
        block = model.interactions[0]
        assert block.trip.fast_active and (block.quad is None or block.quad.fast_active)
        assert float(out["energy"].detach()) == pytest.approx(float(ref["energy"].detach()), rel=1e-6)
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


def test_scaling_factor_fit_follows_the_option():
    """The fit of the scaling factors accumulates in float64 by default and in float32 in a pure model, with the
    same factors."""
    def batches(model):
        return [collate([structure_to_graph(_structure(False, n=6, seed=10 * b + i), model.cutoff)
                         for i in range(3)]) for b in range(2)]

    fitted = {}
    for pure in (False, True):
        model = _model("Q", n_spherical=3, n_rbf=3)
        factor = model.interactions[0].trip.scale_rbf
        assert factor.stats.dtype == torch.float64 and factor.pure_float32 is False
        if pure:
            set_pure_float32(model)
            fitted[pure] = assert_no_float64(model.fit_scaling_factors, batches(model))
        else:
            fitted[pure] = model.fit_scaling_factors(batches(model))
        assert factor.stats.dtype == (torch.float32 if pure else torch.float64)
        assert bool(model.scaling_fitted)
    assert fitted[True].keys() == fitted[False].keys()
    for name, value in fitted[False].items():
        # ratios of variances summed over a few batches: some round-offs each
        assert fitted[True][name] == pytest.approx(value, rel=1e-5), name
