"""The ``pure_float32`` option of the hybnn models with physical long-range terms: SpookyNet and BAMBOO.

Accuracy criterion: a pure float32 energy lies within 1e-5 of the summed magnitudes of the atomic
energies of the float64 model, and forces and stress within 2e-5 of their largest entry (about 170
and 340 float32 rounding units, what the repulsion, Coulomb and dispersion pair sums of these
structures accumulate; the default float32 path sits at the same level).
"""
import copy
import math
import os

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from xnn.common.config import from_dict
from xnn.common.data import structure_to_graph
from xnn.common.deploy import TorchScriptPotential
from xnn.common.models import ForceStressOutput, build_model, fast
from xnn.common.models.base import set_pure_float32
from xnn.hybnn.models.dispersion import D3CSODispersion
from xnn.hybnn.models.spookynet import SpookyNet

# not a multiple of a cutoff: no periodic image sits on a cutoff sphere
CELL = 7.3
ENERGY_TOL, FORCE_TOL = 1e-5, 2e-5


def _structure(periodic, dtype=torch.float32, n=8, seed=1, charge=None):
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], dtype=float) * 1.4
    pos = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.2, 0.2, (n, 3))
    s = {"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": [(8, 1, 1, 6, 7, 1, 6, 8)[i % 8] for i in range(n)]}
    if periodic:
        s["cell"] = torch.eye(3, dtype=dtype) * CELL
        s["pbc"] = [True, True, True]
    if charge is not None:
        s["total_charge"] = charge
    return s


def _spookynet(**extra):
    model = SpookyNet(n_features=8, n_interactions=2, n_rbf=6, cutoff=4.0, seed=0, **extra)
    # many parameters start at zero: random values exercise the charges and every long-range term
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("repulsion.", "dispersion.")) or name.endswith("gamma_raw"):
                continue
            noise = torch.randn(p.shape, generator=gen, dtype=p.dtype)
            if name.endswith(".alpha"):
                p.copy_(1.0 + 0.1 * noise)
            elif name.endswith(".beta"):
                p.copy_(1.702 + 0.1 * noise)
            elif p.dim() == 2 and "embedding.element" not in name and "_ref" not in name:
                p.copy_(noise / math.sqrt(p.shape[1]))
            else:
                p.copy_(0.3 * noise)
    return model


def _bamboo(n_features=32, num_heads=8, **extra):
    model = build_model(from_dict({"model": {
        "name": "bamboo", "cutoff": 5.0, "n_features": n_features, "n_rbf": 16, "n_interactions": 2,
        "extra": {"num_heads": num_heads, **extra}}}).model)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.add_(0.05 * torch.randn_like(p))
    return model


BUILDERS = {
    "spookynet": _spookynet,
    "spookynet_lr": lambda: _spookynet(lr_cutoff=6.0),
    "spookynet_ewald": lambda: _spookynet(lr_cutoff=6.0, ewald=True),
    "spookynet_exact": lambda: _spookynet(lr_cutoff=6.0, attention="exact"),
    "bamboo": _bamboo,
    "bamboo_d3": lambda: _bamboo(use_dispersion=True),
}
# without a long-range cutoff SpookyNet sums every pair of a molecule
CASES = [(name, periodic) for name in BUILDERS for periodic in (False, True)
         if not (periodic and name == "spookynet")]


def _evaluate(model, periodic, dtype=torch.float32, train=False, use_fast=False, guard=False):
    """Energy, forces (and stress) of the charged test structure; in training mode with the backward pass
    of a force loss, and with ``guard`` failing on any float64 operation of the evaluation."""
    wrapped = ForceStressOutput(model, compute_stress=periodic).train(train)
    fast.set_use_fast(wrapped, use_fast)
    graph = structure_to_graph(_structure(periodic, dtype, charge=None if periodic else 1.0), model.cutoff)

    def run():
        out = wrapped(graph)
        if train:
            (out["energy"].sum() + out["forces"].square().sum()).backward()
        return out

    return assert_no_float64(run) if guard else run()


def _close(out, ref, periodic):
    """Whether ``out`` meets the accuracy criterion of the module docstring against ``ref``."""
    scale = float(ref["node_energy"].abs().sum())
    assert abs(float(out["energy"].sum()) - float(ref["energy"].sum())) <= ENERGY_TOL * scale
    for key in ("forces",) + (("stress",) if periodic else ()):
        diff = (out[key].detach().double() - ref[key].detach()).abs().max()
        assert float(diff) <= FORCE_TOL * float(ref[key].abs().max()), key


@pytest.mark.parametrize("name,periodic", CASES)
def test_models_run_in_float32(name, periodic):
    """A pure model makes no float64 tensor in its energy terms, charges, forces and stress."""
    model = set_pure_float32(BUILDERS[name]())
    out = _evaluate(model, periodic, guard=True)
    assert all(out[key].dtype == torch.float32 for key in ("energy", "node_energy", "forces", "charges"))
    if name.startswith("spookynet"):
        terms = [out[f"energy_{term}"] for term in ("repulsion", "electrostatics", "dispersion")]
        assert all(t.dtype == torch.float32 for t in terms) and all(float(t.abs()) > 0 for t in terms)


@pytest.mark.parametrize("name,periodic", CASES)
def test_training_step_runs_in_float32(name, periodic):
    """The double backward of a force loss through a pure model stays float32, weight gradients included."""
    model = set_pure_float32(BUILDERS[name]())
    _evaluate(model, periodic, train=True, guard=True)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 for g in grads)


@pytest.mark.parametrize("name,periodic", CASES)
def test_pure_accuracy(name, periodic):
    """Pure float32 energies, forces and stress meet the float32 criterion against the float64 model."""
    model = BUILDERS[name]()
    ref = _evaluate(copy.deepcopy(model).double(), periodic, torch.float64)
    assert ref["energy"].dtype == torch.float64
    _close(_evaluate(model, periodic), ref, periodic)
    pure = _evaluate(set_pure_float32(copy.deepcopy(model)), periodic)
    assert pure["energy"].dtype == torch.float32
    _close(pure, ref, periodic)


@pytest.mark.parametrize("name,periodic", CASES)
def test_export_runs_in_float32(name, periodic):
    """The TorchScript export of a pure model makes no float64 tensor and gives the eager energy and forces."""
    model = set_pure_float32(BUILDERS[name]()).eval()
    charge = 0.0 if periodic else 1.0
    eager = TorchScriptPotential(model, model.cutoff, total_charge=charge).eval()
    s = _structure(periodic)
    ref = _evaluate(model, periodic)
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
        assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
        assert abs(float(out["energy"]) - float(ref["energy"])) <= ENERGY_TOL * float(ref["node_energy"].abs().sum())
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


def test_ewald_sum_follows_the_option():
    """SpookyNet's Ewald sum of a periodic cell differs from the truncated kernel and stays float32 when pure."""
    truncated = _evaluate(set_pure_float32(BUILDERS["spookynet_lr"]()), True)
    ewald = _evaluate(set_pure_float32(BUILDERS["spookynet_ewald"]()), True, guard=True)
    assert ewald["energy_electrostatics"].dtype == torch.float32
    assert abs(float(ewald["energy_electrostatics"]) - float(truncated["energy_electrostatics"])) > 1e-3
    assert _evaluate(BUILDERS["spookynet_ewald"](), True)["energy_electrostatics"].dtype == torch.float64


def test_spookynet_compiled_block_runs_in_float32(monkeypatch):
    """The evaluation fast path of SpookyNet (the compiler replaced by the identity on a CPU) stays float32."""
    import xnn.common.models.compiled as compiled
    monkeypatch.setattr(compiled, "supported", lambda device, dtype: True)
    monkeypatch.setattr(compiled, "_SHARED", {})
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    model = set_pure_float32(BUILDERS["spookynet_lr"]())
    ref = _evaluate(model, False)
    out = _evaluate(model, False, use_fast=True, guard=True)
    assert model.compiled_interactions.fast_active
    assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-6)


@pytest.mark.parametrize("name", ["spookynet", "bamboo"])
def test_fused_kernels_run_in_float32(name, monkeypatch):
    """The fused kernels (Triton's interpreter on a CPU) keep a pure training step in float32."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    if name == "spookynet":
        import xnn.hybnn.fast.spookynet as kernels
        monkeypatch.setattr(kernels, "fused_supported", lambda device, dtype: True)
        model = set_pure_float32(BUILDERS["spookynet_lr"]())
    else:
        import xnn.hybnn.fast.bamboo as kernels
        monkeypatch.setattr(kernels, "supported", lambda device, dtype: True)
        model = set_pure_float32(_bamboo(n_features=16, num_heads=4))
    ref = _evaluate(model, False, train=True)
    out = _evaluate(model, False, train=True, use_fast=True, guard=True)
    assert any(m.fast_active for m in fast.fast_modules(model))
    assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-6)
    assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


def test_d3_cso_tables_are_exact_after_a_cast():
    """A D3(CSO) term built in float32 and cast to float64 carries the tables of a float64 build."""
    cast = D3CSODispersion().double()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        exact = D3CSODispersion()
    finally:
        torch.set_default_dtype(default)
    for name in ("_c6ab", "_rcov", "_r2r4"):
        assert getattr(cast, name).dtype == torch.float64
        assert torch.equal(getattr(cast, name), getattr(exact, name)), name
    assert D3CSODispersion()._rcov.dtype == torch.float32
