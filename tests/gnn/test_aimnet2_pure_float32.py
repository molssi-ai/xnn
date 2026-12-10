"""The ``pure_float32`` option of the charge-equilibrating gnn models: AIMNet2 and QET.

Accuracy criterion: a pure float32 energy lies within 1e-5 of the summed magnitudes of the atomic
energies of the float64 model (energy shifts of some thousand eV per atom included, whose float32
rounding alone is 5e-4 eV), and forces and stress within 2e-5 of their largest entry (about 170
and 340 float32 rounding units; the default float32 path, which keeps the shifts and the sums in
float64, is more accurate in the energy and sits at the same level in the forces).
"""
import copy
import os

import numpy as np
import pytest
import torch

pytest.importorskip("e3nn")   # the gnn family registers with e3nn

from float64_guard import assert_no_float64  # noqa: E402
from xnn.common.data import structure_to_graph  # noqa: E402
from xnn.common.deploy import TorchScriptPotential  # noqa: E402
from xnn.common.models import ForceStressOutput, fast  # noqa: E402
from xnn.common.models.base import set_pure_float32  # noqa: E402
from xnn.gnn.models.aimnet2 import AIMNet2  # noqa: E402
from xnn.gnn.models.qet import QET  # noqa: E402

SPECIES = [1, 6, 7, 8]
SHIFTS = [-13.6131, -1029.8632, -1485.3025, -2042.6111]
TINY = dict(n_features=4, hidden=[[16, 12], [16, 12], [16, 12, 12]], aim_size=10, readout_hidden=[8],
            n_vector_combinations=3)
# not a multiple of a cutoff: no periodic image sits on a cutoff sphere
CELL = 7.3
ENERGY_TOL, FORCE_TOL = 1e-5, 2e-5


def _structure(periodic, dtype=torch.float32, n=8, seed=1, charge=None, mult=None):
    rng = np.random.default_rng(seed)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], dtype=float) * 1.4
    pos = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.2, 0.2, (n, 3))
    s = {"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": [(8, 1, 1, 6, 7, 1, 6, 8)[i % 8] for i in range(n)]}
    if periodic:
        s["cell"] = torch.eye(3, dtype=dtype) * CELL
        s["pbc"] = [True, True, True]
    if charge is not None:
        s["total_charge"] = charge
    if mult is not None:
        s["spin_multiplicity"] = mult
    return s


def _aimnet2(n_rbf=6, **extra):
    torch.manual_seed(0)
    model = AIMNet2(SPECIES, cutoff=5.0, lr_cutoff=6.0, n_rbf=n_rbf, **TINY, **extra)
    model.set_atomic_energies(SHIFTS)
    return model


def _qet(n_features=8):
    torch.manual_seed(0)
    model = QET(n_features=n_features, n_interactions=2, n_rbf=6, cutoff=4.5)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or name.startswith("readout_norm"):
                p.add_(0.1 * torch.randn_like(p))
            elif name in ("hardness_readout.weight", "sigma"):
                p.copy_(torch.empty_like(p).uniform_(0.5, 2.0))
    return model


BUILDERS = {
    "simple": _aimnet2,
    "dsf": lambda: _aimnet2(coulomb="dsf"),
    "ewald": lambda: _aimnet2(coulomb="ewald"),
    "pme": lambda: _aimnet2(coulomb="pme"),
    "local": lambda: _aimnet2(coulomb=None),
    "two_channel": lambda: _aimnet2(charge_channels=2),
    "qet": _qet,
}
# the all-pairs sum of coulomb="simple" serves molecules only
CASES = [(name, periodic) for name in BUILDERS for periodic in (False, True)
         if not (periodic and name in ("simple", "two_channel"))]


def _evaluate(model, periodic, dtype=torch.float32, train=False, use_fast=False, guard=False):
    """Energy, forces (and stress) of the charged test structure; in training mode with the backward pass
    of a force loss, and with ``guard`` failing on any float64 operation of the evaluation."""
    wrapped = ForceStressOutput(model, compute_stress=periodic).train(train)
    fast.set_use_fast(wrapped, use_fast)
    charged = dict(charge=1.0, mult=2.0) if getattr(model, "charge_channels", 1) == 2 else dict(charge=-1.0)
    graph = structure_to_graph(_structure(periodic, dtype, **({} if periodic else charged)), model.cutoff)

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
    """A pure model makes no float64 tensor in its energies, charges, forces and stress."""
    model = set_pure_float32(BUILDERS[name]())
    out = _evaluate(model, periodic, guard=True)
    for key in ("energy", "node_energy", "forces", "charges") + (("energy_coulomb",) if name != "qet" else ()):
        assert out[key].dtype == torch.float32, key


@pytest.mark.parametrize("name,periodic", CASES)
def test_training_step_runs_in_float32(name, periodic):
    """The double backward of a force loss through a pure model stays float32, the shifts' gradient included."""
    model = set_pure_float32(BUILDERS[name]())
    _evaluate(model, periodic, train=True, guard=True)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 for g in grads)
    assert model.atom_ref.weight.grad is not None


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
    options = {} if periodic else ({"total_charge": 1.0, "spin_multiplicity": 2.0} if name == "two_channel"
                                   else {"total_charge": -1.0})
    eager = TorchScriptPotential(model, model.cutoff, **options).eval()
    s = _structure(periodic)
    ref = _evaluate(model, periodic)
    for module in (eager, torch.jit.script(eager)):
        out = assert_no_float64(module, s["pos"], torch.tensor(s["atomic_numbers"]), s.get("cell"),
                                torch.tensor([periodic] * 3))
        assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32
        assert abs(float(out["energy"]) - float(ref["energy"])) <= ENERGY_TOL * float(ref["node_energy"].abs().sum())
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


@pytest.mark.parametrize("name", ["aimnet2", "qet"])
def test_fused_kernels_run_in_float32(name, monkeypatch):
    """The fused kernels (Triton's interpreter on a CPU) keep a pure evaluation and training step in float32."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    if name == "aimnet2":
        import xnn.gnn.fast.aimnet2 as kernels
        model = set_pure_float32(_aimnet2(n_rbf=8))
    else:
        import xnn.gnn.fast.tensornet as kernels
        model = set_pure_float32(_qet(n_features=16))
    monkeypatch.setattr(kernels, "supported", lambda device, dtype: True)
    ref = _evaluate(model, False)
    for train in (False, True):
        out = _evaluate(model, False, train=train, use_fast=True, guard=True)
        assert any(m.fast_active for m in fast.fast_modules(model))
        assert float(out["energy"]) == pytest.approx(float(ref["energy"]), rel=1e-6)
        assert torch.allclose(out["forces"], ref["forces"], atol=FORCE_TOL * float(ref["forces"].abs().max()))


def test_shifts_follow_the_option_and_stay_exact():
    """The shifts are float32 only in a pure float32 model, and their exact float64 values come back otherwise."""
    exact = torch.tensor(SHIFTS, dtype=torch.float64)
    model = _aimnet2()
    index = torch.tensor(SPECIES)
    assert model.pure_float32 is False and model.atom_ref.weight.dtype == torch.float64
    set_pure_float32(model)
    assert model.pure_float32 is True and model.atom_ref.weight.dtype == torch.float32
    assert torch.equal(model.atom_ref.weight[index, 0], exact.float())
    set_pure_float32(model, False)
    assert model.atom_ref.weight.dtype == torch.float64 and torch.equal(model.atom_ref.weight[index, 0], exact)

    # casts of a pure model: float32 shifts in float32, the exact ones in float64 and back
    set_pure_float32(model)
    for cast, dtype in ((model.double, torch.float64), (model.float, torch.float32), (model.double, torch.float64)):
        weight = cast().atom_ref.weight
        assert weight.dtype == dtype and torch.equal(weight[index, 0], exact.to(dtype))
    # a float64 model is not affected by the option; without it a float32 model keeps float64 shifts
    assert set_pure_float32(model, False).float().atom_ref.weight.dtype == torch.float64
    assert torch.equal(model.atom_ref.weight[index, 0], exact)
    assert torch.equal(copy.deepcopy(set_pure_float32(model)).double().atom_ref.weight[index, 0], exact)


def test_shifts_of_a_pure_model_through_loads_and_training():
    """A pure model keeps the exact values of float64 shifts it loads, and trained float32 shifts as trained."""
    exact = torch.tensor(SHIFTS, dtype=torch.float64)
    index = torch.tensor(SPECIES)
    source = _aimnet2()
    model = set_pure_float32(_aimnet2())
    with torch.no_grad():
        model.atom_ref.weight.zero_()
    wrapped = ForceStressOutput(model)
    wrapped.load_state_dict(ForceStressOutput(source).state_dict())
    assert model.atom_ref.weight.dtype == torch.float32
    assert torch.equal(model.atom_ref.weight[index, 0], exact.float())
    assert torch.equal(copy.deepcopy(model).double().atom_ref.weight[index, 0], exact)

    with torch.no_grad():
        model.atom_ref.weight[index] += 0.25
    trained = model.atom_ref.weight[index, 0].clone()
    assert torch.equal(set_pure_float32(model, False).atom_ref.weight[index, 0], trained.double())
