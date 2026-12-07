"""The ``pure_float32`` option of the dnn models with charges or long-range terms: HDNNP, QRNN, PhysNet.

Accuracy criterion: a pure float32 energy lies within 1e-5 of the summed magnitudes of the atomic
energies of the float64 model, and forces and stress within 2e-5 of their largest entry (about 170
and 340 float32 rounding units, what the pair sums and the charge solves of these structures
accumulate; the default float32 path sits at the same level).
"""
import copy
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
from xnn.dnn.featurizers import AtomCenteredSymmetryFunctions
from xnn.dnn.models.hdnnp import HDNNP, NNP1G, default_symmetry_functions
from xnn.dnn.models.qrnn import QRNN, chai_head_gordon_dispersion

SPECIES = [1, 6, 7, 8]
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


def _hdnnp(generation, **extra):
    torch.manual_seed(0)
    cutoffs, funcs = default_symmetry_functions(SPECIES, 4.0, n_radial=4)
    acsf = AtomCenteredSymmetryFunctions(SPECIES, cutoffs, funcs)
    return HDNNP(SPECIES, acsf, generation=generation, hidden=(8, 6),
                 activation=["tanh", "softplus", "linear"], **extra)


def _qrnn(**extra):
    torch.manual_seed(0)
    model = QRNN(species=SPECIES, hidden=(8, 6), **extra)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.add_(0.1 * torch.randn_like(p))
    return model


def _physnet(n_features=24):
    model = build_model(from_dict({"model": {
        "name": "physnet", "cutoff": 6.0, "n_features": n_features, "n_rbf": 16, "n_interactions": 2,
        "extra": {"use_electrostatics": True, "use_dispersion": True}}}).model)
    # the output heads are zero at the start: random values exercise the charges and the long-range terms
    torch.manual_seed(0)
    with torch.no_grad():
        for block in model.output_blocks:
            block.dense.weight.normal_(0, 0.1)
        for block in model.interaction_blocks:
            block.interaction.k2f.weight.normal_(0, 0.1)
    return model


BUILDERS = {
    "hdnnp2g": lambda: _hdnnp(2),
    "hdnnp3g": lambda: _hdnnp(3, screening={"kind": "cosine", "r_cut": 3.0, "r_inner": 0.5}),
    "hdnnp4g": lambda: _hdnnp(4),
    "qrnn": _qrnn,
    "qeqnn": lambda: _qrnn(charge_model="qeq"),
    "qeqnn_local": lambda: _qrnn(charge_model="qeq", coulomb=False, dispersion=False),
    "physnet": _physnet,
}
# the all-pairs Coulomb and dispersion terms of QRNN serve molecules only
CASES = [(name, periodic) for name in BUILDERS for periodic in (False, True)
         if not (periodic and name in ("qrnn", "qeqnn")) and not (name == "qeqnn_local" and not periodic)]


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

    if guard and use_fast:
        # the first evaluation of a fast path caches its constants as Python numbers
        run()
    return assert_no_float64(run) if guard else run()


def _close(out, ref, periodic):
    """Whether ``out`` meets the accuracy criterion of the module docstring against ``ref``."""
    scale = float(ref["node_energy"].abs().sum())
    assert abs(float(out["energy"].sum()) - float(ref["energy"].sum())) <= ENERGY_TOL * scale
    for key in ("forces",) + (("stress",) if periodic else ()):
        diff = (out[key].detach().double() - ref[key].detach()).abs().max()
        assert float(diff) <= FORCE_TOL * float(ref[key].abs().max()), key


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("name,periodic", CASES)
def test_models_run_in_float32(name, periodic, use_fast):
    """A pure model makes no float64 tensor in its energy, forces and stress, on the reference and fast paths."""
    model = set_pure_float32(BUILDERS[name]())
    out = _evaluate(model, periodic, use_fast=use_fast, guard=True)
    assert all(out[key].dtype == torch.float32 for key in ("energy", "forces", "node_energy"))
    if "charges" in out:
        assert out["charges"].dtype == torch.float32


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


def test_physnet_fused_messages_run_in_float32():
    """The fused PhysNet messages (Triton's interpreter on a CPU) keep a pure training step in float32."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    model = set_pure_float32(_physnet(16))
    blocks = [block.interaction for block in model.interaction_blocks]
    results = {}
    for on in (False, True):
        # the model selects per evaluation, and no CPU qualifies: pin the selection
        def pinned(num_edges, on=on):
            for block in blocks:
                block.fast_active = on
        model._select_fast = pinned
        results[on] = _evaluate(model, False, train=True, guard=True)
    del model._select_fast
    assert float(results[True]["energy"]) == pytest.approx(float(results[False]["energy"]), rel=1e-5)
    scale = float(results[False]["forces"].abs().max())
    assert torch.allclose(results[True]["forces"], results[False]["forces"], atol=FORCE_TOL * scale)


def test_nnp1g_runs_in_float32():
    """The 1G network sums its energy in float32 when pure and in float64 otherwise."""
    torch.manual_seed(0)
    model = NNP1G([8, 1, 1, 6], cutoff=6.0)
    graph = structure_to_graph(_structure(False, n=4), model.cutoff)
    wrapped = ForceStressOutput(model)
    assert wrapped(graph)["energy"].dtype == torch.float64
    set_pure_float32(model)
    out = assert_no_float64(wrapped, graph)
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32


@pytest.mark.parametrize("dense", [False, True])
def test_qrnn_dispersion_sum_keeps_the_dtype(dense):
    """The pair sum of the QRNN dispersion term is float64 by default and float32 with keep_dtype."""
    s = _structure(False)
    z, pos = torch.tensor(s["atomic_numbers"]), s["pos"]
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    c6, r0 = torch.rand(9) + 1.0, torch.rand(9) + 1.0
    ref = chai_head_gordon_dispersion(z, pos, batch, c6, r0, 1.0, 6.0, 2, dense)
    assert ref.dtype == torch.float64
    kept = assert_no_float64(chai_head_gordon_dispersion, z, pos, batch, c6, r0, 1.0, 6.0, 2, dense, True)
    assert kept.dtype == torch.float32
    assert torch.allclose(kept.double(), ref, rtol=1e-5, atol=1e-6 * float(ref.abs().max()))


def test_physnet_dispersion_tables_are_exact_after_a_cast():
    """A PhysNet built in float32 and cast to float64 carries the D3 tables and constants of a float64 build."""
    cast = _physnet().double()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        exact = _physnet()
    finally:
        torch.set_default_dtype(default)
    for name in ("_d3_c6ab", "_d3_rcov", "_d3_r2r4"):
        assert torch.equal(getattr(cast, name), getattr(exact, name)), name
    fixed = build_model(from_dict({"model": {
        "name": "physnet", "cutoff": 6.0, "n_features": 8, "n_rbf": 4, "n_interactions": 1,
        "extra": {"s6": 1.0, "s8": 0.9171, "a1": 0.3385, "a2": 2.883}}}).model).double()
    assert float(fixed._s8) == 0.9171 and float(fixed._a1) == 0.3385 and float(fixed._a2) == 2.883


def test_physnet_float64_charge_keeps_float32():
    """A float64 total charge in the batch leaves a pure PhysNet's charges and energies in float32."""
    model = set_pure_float32(_physnet())
    graph = structure_to_graph(_structure(False, charge=1.0), model.cutoff)
    graph.total_charge = graph.total_charge.double()
    out = assert_no_float64(ForceStressOutput(model, compute_stress=False), graph)
    assert all(out[key].dtype == torch.float32 for key in ("energy", "forces", "charges", "node_energy"))
    assert abs(float(out["charges"].sum()) - 1.0) < 1e-5
