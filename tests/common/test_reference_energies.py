"""Reference energies stay in float64 in a default float32 model, and the pure routes hold one precision."""
import copy

import pytest
import torch

pytest.importorskip("e3nn")

from float64_guard import assert_no_float32, assert_no_float64  # noqa: E402
from xnn.common.config import ModelConfig  # noqa: E402
from xnn.common.data import collate, structure_to_graph  # noqa: E402
from xnn.common.deploy.torchscript import TorchScriptPotential  # noqa: E402
from xnn.common.finetune import MultiHead, get_atomic_energies, set_atomic_energies  # noqa: E402
from xnn.common.models import ForceStressOutput  # noqa: E402
from xnn.common.models.base import is_reference_table, set_pure_float32  # noqa: E402
from xnn.common.models.hub.checkpoint import float_dtype  # noqa: E402
from xnn.common.models.outputs import dtype_source  # noqa: E402
from xnn.common.models.registry import build_model  # noqa: E402

# total energies of the free atoms, eV
REFERENCES = {1: -13.587318, 6: -1029.488914, 7: -1484.871023, 8: -2041.839617}
SPECIES = {"species": [1, 6, 7, 8]}
MODELS = {
    "mace": {**SPECIES, "max_ell": 2, "correlation": 2}, "nequip": SPECIES, "allegro": SPECIES, "cace": SPECIES,
    "schnet": {}, "painn": {}, "dimenet": {}, "dimenet++": {}, "gemnet": {},
    "cormorant": SPECIES, "newtonnet": {}, "tensornet": {}, "qet": {}, "aimnet2": SPECIES,
    "et": {"num_heads": 4}, "equiformer": {}, "equiformer_v2": {}, "spookynet": {},
    "cnn3d": SPECIES, "se3cnn": SPECIES, "s2cnn": SPECIES,
    "hdnnp": SPECIES, "ani": SPECIES, "qrnn": SPECIES, "physnet": {},
}


def _model(name):
    torch.manual_seed(0)
    extra = dict(MODELS[name])
    # AIMNet2 fixes its widths together; the other widths only have to be small and divisible
    sizes = {} if name in ("aimnet2", "equiformer", "equiformer_v2") else {"n_features": 16}
    model = build_model(ModelConfig(name=name, cutoff=4.0, n_interactions=2, n_rbf=8, extra=extra, **sizes))
    if hasattr(model, "use_fast"):
        model.use_fast = False
    return model.eval()


def _core(model):
    """The module that holds the reference energies (inside a dispersion wrapper, say)."""
    return next(m for m in model.modules() if getattr(m, "_references", dict)())


def _graph(dtype):
    generator = torch.Generator().manual_seed(2)
    grid = 1.3 * torch.cartesian_prod(*[torch.arange(2.0, dtype=torch.float64)] * 3)
    items = []
    for numbers in ([8, 1, 1, 6, 7, 1], [6, 1, 8, 1, 6, 1, 7]):
        n = len(numbers)
        pos = grid[:n] + 0.2 * torch.rand(n, 3, generator=generator, dtype=torch.float64)
        items.append(structure_to_graph({"pos": pos.float().to(dtype), "atomic_numbers": numbers}, 4.0))
    return collate(items)


def _set(model, values=REFERENCES):
    set_atomic_energies(_core(model), values)
    return model


@pytest.mark.parametrize("name", MODELS)
def test_float32_energy_keeps_the_references(name):
    model = _set(_model(name).double())
    exact = get_atomic_energies(_core(model), list(REFERENCES))
    single = copy.deepcopy(model).float()
    assert get_atomic_energies(_core(single), list(REFERENCES)) == exact == REFERENCES
    with torch.no_grad():
        total = single(_graph(torch.float32))["energy"].double()
        zero = _set(copy.deepcopy(model), dict.fromkeys(REFERENCES, 0.0)).float()
        bare = zero(_graph(torch.float32))["energy"].double()
    numbers = _graph(torch.float32)
    expected = torch.zeros(2, dtype=torch.float64).index_add(
        0, numbers.batch, torch.tensor([REFERENCES[int(z)] for z in numbers.atomic_numbers], dtype=torch.float64))
    # what the references add is exact to the rounding of the network's own energy
    assert torch.allclose(total - bare, expected, rtol=0, atol=2e-6 * (1 + float(bare.abs().max())))


@pytest.mark.parametrize("name", MODELS)
def test_pure_routes_hold_one_precision(name):
    model = _set(_model(name))
    pure = set_pure_float32(copy.deepcopy(model).float())
    core = _core(pure)
    assert all(t.dtype == torch.float32 for t in core._references().values())
    data = _graph(torch.float32)
    out = assert_no_float64(ForceStressOutput(pure, compute_stress=False), data)
    assert out["energy"].dtype == torch.float32
    double = copy.deepcopy(model).double()
    data = _graph(torch.float64)
    out = assert_no_float32(ForceStressOutput(double, compute_stress=False), data)
    assert out["energy"].dtype == torch.float64


@pytest.mark.parametrize("pure", [False, True], ids=["default", "pure"])
@pytest.mark.parametrize("name", [m for m in MODELS if m not in ("cnn3d", "se3cnn", "s2cnn")])
def test_float32_export_gives_the_forces_of_the_model(name, pure):
    model = _set(_model(name))
    if pure:
        set_pure_float32(model)
    numbers = torch.tensor([8, 1, 1, 6, 7, 1])
    pos = _graph(torch.float32).pos[:6]
    out = ForceStressOutput(model, compute_stress=False)(
        structure_to_graph({"pos": pos, "atomic_numbers": numbers}, model.cutoff))
    exported = torch.jit.script(TorchScriptPotential(model, model.cutoff).eval())
    for _ in range(3):                                     # TorchScript optimizes the later calls
        got = exported(pos, numbers)
    scale = 1 + float(out["forces"].abs().max())
    assert got["forces"].dtype == torch.float32
    assert torch.allclose(got["forces"], out["forces"].float(), rtol=0, atol=3e-5 * scale)
    assert float(got["energy"]) == pytest.approx(float(out["energy"]), rel=3e-7 if pure else 0, abs=2e-5 * scale)


@pytest.mark.parametrize("name", ["mace", "schnet", "hdnnp", "physnet", "cnn3d"])
def test_exact_values_survive_casts_and_loads(name):
    model = _set(_model(name))
    core = _core(model)
    exact = {k: v.detach().clone() for k, v in core._references().items()}

    def same(dtype):
        now = core._references()
        return all(now[k].dtype == dtype and torch.equal(now[k], v.to(dtype)) for k, v in exact.items())

    assert same(torch.float64)
    model.half().float()
    assert same(torch.float64)
    set_pure_float32(model)
    assert same(torch.float32)
    model.double()
    assert same(torch.float64)
    model.float()
    assert same(torch.float32)
    set_pure_float32(model, False)
    assert same(torch.float64)
    # float64 values loaded into a pure float32 model come back exactly
    state = copy.deepcopy(model.state_dict())
    other = set_pure_float32(_model(name))
    other.load_state_dict(state)
    core = _core(other)
    assert same(torch.float32)
    set_pure_float32(other, False)
    assert same(torch.float64)


def test_gradients_follow_the_dtype():
    model = _set(_model("schnet"))
    model(_graph(torch.float32))["energy"].sum().backward()
    weight = model.atom_ref.weight
    assert weight.grad.dtype == torch.float64 and float(weight.grad[1, 0]) == 6.0
    set_pure_float32(model)
    assert weight.dtype == weight.grad.dtype == torch.float32
    model.zero_grad()
    with torch.no_grad():
        weight[6] += 0.5                                   # a value changed in float32 replaces the exact one
    changed = weight[6].clone()
    set_pure_float32(model, False)
    assert torch.equal(weight[6], changed.double()) and float(weight[1, 0].detach()) == REFERENCES[1]


@pytest.mark.parametrize("name", ["schnet", "tensornet", "et", "cnn3d", "s2cnn"])
def test_mean_energy_shift_is_exact(name):
    model = _model(name)
    with torch.no_grad():
        bare = model(_graph(torch.float32))["energy"]
        model.set_energy_scale_shift(1.0, -1029.488914)
        assert model.energy_shift.dtype == torch.float64
        total = model(_graph(torch.float32))["energy"]
    assert torch.allclose(total - bare, -1029.488914 * torch.tensor([6.0, 7.0], dtype=torch.float64), rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", ["mace", "schnet", "hdnnp"])
def test_model_dtype_is_the_network_dtype(name):
    model = _model(name).float()
    assert dtype_source(model)[2].dtype == torch.float32
    assert float_dtype(model) == float_dtype(model.state_dict()) == torch.float32
    assert is_reference_table("model.atom_ref.weight") and not is_reference_table("embedding.weight")


@pytest.mark.parametrize("name", ["mace", "schnet", "hdnnp"])
def test_heads_keep_their_references(name):
    model = MultiHead(_set(_model(name)), ["a", "b"])
    other = {z: e - 0.123456789 for z, e in REFERENCES.items()}
    model.set_atomic_energies("b", other)
    model.half().float()
    assert model.atomic_energies("a") == REFERENCES and model.atomic_energies("b") == other
    set_pure_float32(model)
    data = _graph(torch.float32)
    data.head = torch.tensor([0, 1])
    assert_no_float64(model, data)
    set_pure_float32(model, False)
    assert model.atomic_energies("b") == other
