"""UMA: fidelity, paper parameter counts, symmetries, expert merging, derivatives, precision, export."""
import copy
import importlib.util
import os
import subprocess
import sys

import pytest
import torch
from torch.overrides import TorchFunctionMode

pytest.importorskip("e3nn")

from float64_guard import assert_no_float32, assert_no_float64  # noqa: E402
from uma_fidelity import SMALL, graphs, random_structure, small_uma  # noqa: E402
from xnn.common.config import from_dict  # noqa: E402
from xnn.common.config.schema import ModelConfig  # noqa: E402
from xnn.common.data import collate, structure_to_graph  # noqa: E402
from xnn.common.models import ForceStressOutput, build_model  # noqa: E402
from xnn.common.models.mole import MoLELinear  # noqa: E402
from xnn.gnn.models.uma import UMA  # noqa: E402

F64 = torch.float64


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(old)


def _graph(structures, cutoff=4.0, charge=None, spin=None, head=None, dtype=F64):
    graph = collate([structure_to_graph(s, cutoff) for s in structures])
    graph.pos = graph.pos.to(dtype)
    if graph.cell is not None:
        graph.cell = graph.cell.to(dtype)
    graph.total_charge = None if charge is None else torch.tensor(charge, dtype=dtype)
    graph.spin_multiplicity = None if spin is None else torch.tensor(spin, dtype=dtype)
    graph.head = None if head is None else torch.tensor(head)
    return graph


@pytest.mark.skipif(importlib.util.find_spec("fairchem") is None, reason="needs fairchem-core 2.x")
@pytest.mark.parametrize("dtype,tol", [("float64", 1e-13), ("float32", 1e-5)])
def test_fidelity_vs_fairchem(dtype, tol):
    """Energies, forces and stress equal the reference's to round-off."""
    pytest.importorskip("fairchem.core.models.uma.escn_moe")
    script = os.path.join(os.path.dirname(__file__), "uma_fidelity.py")
    done = subprocess.run([sys.executable, script, dtype], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert float(done.stdout.strip().splitlines()[-1]) < tol, done.stdout


class _ParametersWithoutData(TorchFunctionMode):
    """Create the parameters on the meta device; tables computed in the constructors stay real."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        # the weights only: the small tensors e3nn makes and keeps for its own constants need their values
        if func in (torch.empty, torch.randn) and torch.Size(args[0] if len(args) == 1 and not isinstance(
                args[0], int) else args).numel() >= 1000:
            kwargs["device"] = "meta"
        return func(*args, **kwargs)


@pytest.mark.parametrize("options,total,active", [
    ({}, 150e6, 6e6),
    (dict(n_interactions=10, l_max=4, n_rbf=128), 1.4e9, 50e6),
    (dict(n_interactions=16, l_max=6, n_features=256, hidden_channels=256, edge_channels=256, n_rbf=256,
          num_experts=0), 700e6, 700e6)])
def test_paper_parameter_counts(options, total, active):
    """UMA-S, UMA-M and UMA-L have the total and active parameters of the paper."""
    with _ParametersWithoutData():
        model = UMA(**options)
    count = sum(p.numel() for p in model.parameters())
    experts = sum(m.weight.numel() for m in model.modules() if isinstance(m, MoLELinear))
    assert count == pytest.approx(total, rel=0.12)
    merged = count - experts + experts // max(model.num_experts, 1)
    assert merged == pytest.approx(active, rel=0.15)


@pytest.mark.parametrize("options", [{}, dict(l_max=3, m_max=1, feed_forward="grid"), dict(charge_channels=2,
                                                                                            spin_channels=2)])
def test_rotation_and_permutation(options):
    """The energy is invariant, the forces rotate with the structure."""
    from e3nn import o3
    model = small_uma(options)
    s = random_structure(8, 3)
    rot = o3.rand_matrix(dtype=F64)
    perm = torch.randperm(8)
    turned = {"pos": (torch.as_tensor(s["pos"]) @ rot.T)[perm].numpy(), "atomic_numbers": s["atomic_numbers"][perm]}
    out = [ForceStressOutput(model)(_graph([t], charge=[1], spin=[2], head=[1])) for t in (s, turned)]
    tol = 1e-3 if options.get("feed_forward") == "grid" else 1e-10
    torch.testing.assert_close(out[0]["energy"], out[1]["energy"], rtol=tol, atol=tol)
    torch.testing.assert_close((out[0]["forces"] @ rot.T)[perm], out[1]["forces"], rtol=tol, atol=tol)


def test_direct_forces_rotate():
    """The direct force head is equivariant."""
    from e3nn import o3
    model = small_uma(dict(direct_forces=True))
    s = random_structure(8, 3)
    rot = o3.rand_matrix(dtype=F64)
    turned = dict(s, pos=(torch.as_tensor(s["pos"]) @ rot.T).numpy())
    a, b = (model(_graph([t]))["forces"] for t in (s, turned))
    torch.testing.assert_close(a @ rot.T, b, rtol=1e-10, atol=1e-10)
    with pytest.raises(RuntimeError, match="direct_forces"):
        model.node_energy(torch.tensor([1, 1]), torch.tensor([[0, 1], [1, 0]]), torch.tensor([[1.0, 0, 0],
                                                                                              [-1.0, 0, 0]]))


def test_charge_spin_and_task_matter():
    """The charge and the task change the energy; the spin only for the tasks that read it."""
    model = small_uma({})
    s = random_structure(7, 2)

    def energy(charge, spin, head):
        return model(_graph([s], charge=[charge], spin=[spin], head=[head]))["energy"].item()

    assert abs(energy(0, 1, 1) - energy(1, 1, 1)) > 1e-6
    assert abs(energy(0, 1, 1) - energy(0, 3, 1)) > 1e-6
    assert abs(energy(0, 1, 1) - energy(0, 1, 2)) > 1e-6
    assert energy(0, 1, 2) == energy(0, 3, 2)
    assert model.set_task("omat")(_graph([s]))["energy"].item() == energy(0, 1, 2)
    assert small_uma(dict(task="omat"))(_graph([s]))["energy"].item() == energy(0, 1, 2)
    with pytest.raises(ValueError, match="head indices"):
        energy(0, 1, 7)
    with pytest.raises(ValueError, match="unknown task"):
        model.set_task("nothing")


@pytest.mark.parametrize("tilt", [0.0, 1e-9, 1e-3])
def test_stress_of_edges_along_the_axes(tilt):
    """In a cubic cell the images of an atom lie on the axes: forces and stress turn with the crystal there too."""
    from e3nn import o3
    model = small_uma(dict(cutoff=4.0))
    cell = torch.eye(3) * 3.6
    cell[1, 0] = 3.6 * tilt
    pos = torch.rand(4, 3, generator=torch.Generator().manual_seed(1)) @ cell
    turn = o3.angles_to_matrix(*torch.tensor([0.3, 1.1, -0.7]))

    def run(m, rot, dtype=F64):
        crystal = {"pos": (pos @ rot.T).numpy(), "cell": (cell @ rot.T).numpy(), "pbc": [True] * 3,
                   "atomic_numbers": [8, 6, 1, 7]}
        out = ForceStressOutput(m, compute_stress=True).eval()(_graph([crystal], head=[2], dtype=dtype))
        return out["forces"].detach().double(), out["stress"][0].detach().double()

    forces, stress = run(model, torch.eye(3))
    turned = run(model, turn)
    assert (turned[0] @ turn - forces).abs().max() < 1e-11 * forces.abs().max()
    assert (turn.T @ turned[1] @ turn - stress).abs().max() < 1e-11 * stress.abs().max()
    single = run(copy.deepcopy(model).float(), torch.eye(3), torch.float32)
    assert (single[1] - stress).abs().max() < 1e-5 * stress.abs().max()


def test_batch_equals_single_and_edge_order():
    """A batch of different tasks gives the energies of its structures, in any edge order."""
    model = small_uma({})
    parts = [random_structure(5, 1), random_structure(8, 2), {"pos": [[0.0, 0, 0]], "atomic_numbers": [6]}]
    batch = _graph(parts, charge=[0, 1, 0], spin=[1, 2, 3], head=[0, 1, 1])
    single = [model(_graph([p], charge=[q], spin=[s], head=[h]))["energy"]
              for p, q, s, h in zip(parts, [0, 1, 0], [1, 2, 3], [0, 1, 1])]
    energy = model(batch)["energy"]
    torch.testing.assert_close(energy, torch.cat(single), rtol=1e-12, atol=1e-12)
    order = torch.randperm(batch.num_edges)
    batch.edge_index = batch.edge_index[:, order]
    if batch.cell_shifts is not None:
        batch.cell_shifts = batch.cell_shifts[order]
    torch.testing.assert_close(model(batch)["energy"], energy, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("options", [{}, dict(num_experts=0), dict(charge_channels=2, spin_channels=1),
                                     dict(charge_spin_embedding="fourier", use_composition=False)])
def test_merge_experts(options):
    """The merged model gives the same energy and forces, and refuses another system."""
    model = small_uma(options)
    s = random_structure(8, 3)
    graph = _graph([s], charge=[-1], spin=[2], head=[1])
    merged = model.merge_experts(s["atomic_numbers"], charge=-1, spin_multiplicity=2, task="omol")
    a, b = ForceStressOutput(model)(graph), ForceStressOutput(merged)(graph)
    torch.testing.assert_close(a["energy"], b["energy"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a["forces"], b["forces"], rtol=1e-10, atol=1e-12)
    assert not any(isinstance(m, MoLELinear) for m in merged.modules())
    with pytest.raises(ValueError, match="merged for another"):
        merged(_graph([s], charge=[0], spin=[2], head=[1]))
    if model.num_experts:
        with pytest.raises(ValueError, match="merged for another"):
            merged(_graph([dict(s, atomic_numbers=[8] * 8)], charge=[-1], spin=[2], head=[1]))
    with pytest.raises(ValueError, match="merged"):
        merged.merge_experts(s["atomic_numbers"])
    with pytest.raises(ValueError, match="merged"):
        merged.set_task("oc20")
    with pytest.raises(ValueError, match="charge"):
        model.merge_experts([1], charge=1000)


def test_task_heads():
    """Every task has its own energy weights: in a batch, merged, in the export, and in the gradients."""
    options = dict(task_heads=True, tasks=["oc20", "omol", "omat"])
    model = small_uma(options)
    parts = [random_structure(5, 1), random_structure(8, 2), random_structure(4, 3)]
    single = [model(_graph([s], head=[h]))["energy"] for s, h in zip(parts, (2, 0, 2), strict=True)]
    batch = _graph(parts, head=[2, 0, 2])
    torch.testing.assert_close(model(batch)["energy"], torch.cat(single), rtol=1e-12, atol=1e-12)
    model(batch)["energy"].sum().backward()
    for layer in model.energy_block[::2]:
        used = layer.weight.grad.abs().amax((1, 2)) > 0
        assert used.tolist() == [True, False, True]
    with torch.no_grad():
        model.energy_block[4].weight[1] += 1.0
    graph = _graph([parts[1]], head=[0])
    torch.testing.assert_close(model(graph)["energy"], single[1])  # another task's weights do not matter
    graph.head = torch.tensor([1])
    merged = model.merge_experts(parts[1]["atomic_numbers"], task="omol")
    a, b = ForceStressOutput(model)(graph), ForceStressOutput(merged)(graph)
    torch.testing.assert_close(a["energy"], b["energy"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a["forces"], b["forces"], rtol=1e-10, atol=1e-12)
    core = torch.jit.script(merged)
    energy = core.node_energy(graph.atomic_numbers, graph.edge_index, graph.edge_vectors())
    torch.testing.assert_close(energy, model(graph)["node_energy"], rtol=1e-12, atol=1e-12)
    dense = small_uma(dict(options, num_experts=0)).merge_experts([1], task="omat")
    assert not any(isinstance(m, MoLELinear) for m in dense.modules())


def test_balanced_channels_sum_to_charge_and_spin():
    """The balanced channels sum to the total charge and to the number of unpaired electrons."""
    model = small_uma(dict(charge_channels=2, spin_channels=1))
    seen = []
    model.norm.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model(_graph([random_structure(5, 1), random_structure(6, 2)], charge=[2, -1], spin=[1, 4], head=[1, 1]))
    q = seen[0][:, 0]
    sums = torch.stack([q[:5].sum(0), q[5:].sum(0)])
    torch.testing.assert_close(sums[:, :3], torch.tensor([[2.0, 2.0, 0.0], [-1.0, -1.0, 3.0]]))


@pytest.mark.parametrize("options", [{}, dict(activation="s2", l_max=3, feed_forward="grid")])
def test_forces_stress_and_training_gradient(options):
    """Forces and stress match finite differences, and so does the gradient of a force loss."""
    model = small_uma(options)
    graph = list(graphs(model.cutoff, F64))[2][1]
    wrapped = ForceStressOutput(model, compute_stress=True)
    out = wrapped(graph)
    pos, cell, h = graph.pos.detach().clone(), graph.cell.detach().clone(), 1e-5

    def energy(p, c):
        g = copy.copy(graph)
        g.pos, g.cell = p, c
        return model(g)["energy"].item()

    step = torch.zeros_like(pos)
    step[2, 1] = h
    fd = -(energy(pos + step, cell) - energy(pos - step, cell)) / (2 * h)
    assert out["forces"][2, 1].item() == pytest.approx(fd, rel=1e-6, abs=1e-8)
    strain = torch.zeros(3, 3)
    strain[0, 1] = strain[1, 0] = h / 2
    plus, minus = torch.eye(3) + strain, torch.eye(3) - strain
    fd = (energy(pos @ plus, cell @ plus) - energy(pos @ minus, cell @ minus)) / (2 * h * torch.linalg.det(cell[0]))
    assert out["stress"][0, 0, 1].item() == pytest.approx(fd.item(), rel=1e-6, abs=1e-9)

    wrapped.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    weight = model.blocks[0].edge_wise.so2_conv_1.fc_m0.weight

    def loss():
        g = copy.copy(graph)
        g.pos, g.cell = pos.clone(), cell.clone()
        return wrapped(g)["forces"].pow(2).sum()

    grad = torch.autograd.grad(loss(), weight)[0]
    direction = torch.randn_like(weight)
    with torch.no_grad():
        weight.add_(h * direction)
    up = loss().item()
    with torch.no_grad():
        weight.sub_(2 * h * direction)
    down = loss().item()
    assert (grad * direction).sum().item() == pytest.approx((up - down) / (2 * h), rel=1e-5)


@pytest.mark.parametrize("options", [{}, dict(l_max=3, num_experts=0), dict(activation="s2", charge_channels=2)])
@pytest.mark.parametrize("training", [False, True])
def test_recomputed_edge_blocks(options, training, monkeypatch):
    """The edge sums in recompute blocks give the plain pass's energies, forces and parameter gradients."""
    import xnn.gnn.models.uma as uma
    from xnn.gnn.models import set_recompute_radial
    monkeypatch.setattr(uma, "BLOCK_VALUES", 16 * 16 * 25)
    model = small_uma(options)
    wrapped = ForceStressOutput(model, compute_stress=True).train(training)
    results = []
    for mode in (False, True):
        set_recompute_radial(model, mode)
        graph = _graph([random_structure(5, 1), random_structure(9, 2)], charge=[0, 1], spin=[1, 2], head=[1, 1])
        out = wrapped(graph)
        results.append([out["energy"], out["forces"]])
        if training:
            loss = out["energy"].pow(2).sum() + out["forces"].pow(2).sum()
            results[-1] += torch.autograd.grad(loss, [p for p in model.parameters() if p.requires_grad],
                                               allow_unused=True)
    for a, b in zip(*results):
        if a is None or b is None:
            assert all(t is None or not t.any() for t in (a, b))
        else:
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)


def test_recompute_auto_follows_the_free_memory(monkeypatch):
    """``recompute="auto"`` takes the blocks in evaluation on a GPU whose free memory is too small."""
    import types

    import xnn.gnn.models.uma as uma
    model = small_uma({})
    vec = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"), shape=(1000, 3), element_size=lambda: 8)
    needed = uma.KEPT_PER_VALUE * 1000 * 9 * 16 * 2 * 8
    free = [needed]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[0], 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    assert not model._use_blocks(vec)
    monkeypatch.setattr(uma, "RECOMPUTE_MIN_BYTES", 0)
    assert model._use_blocks(vec)
    assert not model.train()._use_blocks(vec)
    free[0] = 2 * needed
    assert not model.eval()._use_blocks(vec)


def test_training_dropouts():
    """The routing dropouts act in training mode only."""
    model = small_uma(dict(expert_dropout=0.5, composition_dropout=0.5))
    graph = _graph([random_structure(8, 3)])
    assert torch.equal(model(graph)["energy"], model(graph)["energy"])
    model.train()
    assert not torch.equal(model(graph)["energy"], model(graph)["energy"])


@pytest.mark.parametrize("p", [1, 3, 5, 6])
def test_factored_envelope(p):
    """The factored envelope is the same polynomial, and keeps its digits in float32 near the cutoff."""
    from torch.autograd import grad

    from xnn.common.featurizers import PolynomialCutoff
    plain, factored = PolynomialCutoff(6.0, p), PolynomialCutoff(6.0, p, factored=True)
    r = torch.linspace(0.0, 6.5, 40, requires_grad=True)
    torch.testing.assert_close(factored(r), plain(r), rtol=0, atol=1e-13)
    torch.testing.assert_close(grad(factored(r).sum(), r)[0], grad(plain(r).sum(), r)[0], rtol=0, atol=1e-12)
    near = torch.linspace(5.0, 5.9, 50, dtype=torch.float32)
    exact = factored(near.double())
    assert ((factored(near) - exact).abs() / exact).max() < 1e-5


def test_reference_energies_stay_float64():
    """A float32 model adds its reference energies in float64, unless it is a pure float32 model."""
    from xnn.common.models.base import set_pure_float32
    exact = -2041.8396277138045
    graph = _graph([random_structure(8, 3)])
    model = small_uma({})
    learned = model(graph)["energy"]
    model.set_atomic_energies(range(100), [exact] * 100)
    single = copy.deepcopy(model).float()
    graph.pos = graph.pos.float()
    energy = single(graph)["energy"]
    assert next(single.parameters()).dtype == torch.float32 and single.atom_ref.weight.dtype == F64
    assert abs(energy - learned - 8 * exact).item() < 1e-5
    set_pure_float32(single)
    assert single.atom_ref.weight.dtype == single(graph)["energy"].dtype == torch.float32
    assert torch.equal(set_pure_float32(single, False).atom_ref.weight, model.atom_ref.weight)
    core = torch.jit.script(single.merge_experts(graph.atomic_numbers, task="omol"))
    assert core.node_energy(graph.atomic_numbers, graph.edge_index, graph.edge_vectors()).dtype == F64


def test_pure_precisions():
    """A float64 model stays in float64 and a pure float32 model in float32."""
    model = small_uma({})
    graph = list(graphs(model.cutoff, F64))[2][1]
    wrapped = ForceStressOutput(model, compute_stress=True)
    assert_no_float32(wrapped, graph)
    merged = model.merge_experts(graph.atomic_numbers, task="omat")
    assert_no_float32(ForceStressOutput(merged, compute_stress=True), graph)
    torch.set_default_dtype(torch.float32)
    extra = {k: v for k, v in SMALL.items() if k not in ("n_features", "n_interactions", "cutoff", "n_rbf")}
    cfg = ModelConfig(name="uma", cutoff=4.0, n_features=16, n_interactions=2, n_rbf=12,
                      extra=dict(extra, pure_float32=True))
    single = build_model(cfg).eval()
    graph = list(graphs(4.0, torch.float32))[2][1]
    assert_no_float64(ForceStressOutput(single, compute_stress=True), graph)
    merged = single.merge_experts(graph.atomic_numbers, task="omat")
    assert_no_float64(ForceStressOutput(merged, compute_stress=True), graph)


def test_export_of_a_merged_model():
    """The TorchScript core of a merged model gives the energies of the model."""
    model = small_uma({})
    model.set_atomic_energies([1, 6, 7, 8], [-0.5, -38.0, -54.0, -75.0], task="omat")
    graph = list(graphs(model.cutoff, F64))[2][1]
    args = (graph.atomic_numbers, graph.edge_index, graph.edge_vectors())
    with pytest.raises(RuntimeError, match="merge_experts"):
        model.node_energy(*args)
    merged = model.merge_experts(graph.atomic_numbers, task="omat")
    expected = model(graph)["node_energy"]
    torch.testing.assert_close(merged.node_energy(*args), expected, rtol=1e-12, atol=1e-12)
    scripted = torch.jit.script(merged)
    torch.testing.assert_close(scripted.node_energy(*args), expected, rtol=1e-12, atol=1e-12)


def test_export_with_balanced_channels(tmp_path):
    """The charge and spin channels of the exported model sum to the merged charge and spin of the whole system."""
    from xnn.common.deploy import export_to_lammps
    model = small_uma(dict(charge_channels=2, spin_channels=1))
    graph = list(graphs(model.cutoff, F64))[2][1]
    graph.total_charge, graph.spin_multiplicity = torch.tensor([1.0]), torch.tensor([2.0])
    graph.head = torch.tensor([1])
    merged = model.merge_experts(graph.atomic_numbers, charge=1, spin_multiplicity=2, task=model.tasks[1])
    expected = ForceStressOutput(model)(graph)
    path = str(tmp_path / "uma.pt")
    export_to_lammps(merged, 4.0, path)
    out = torch.jit.load(path)(graph.pos, graph.edge_index, graph.cell_shifts, graph.atomic_numbers, graph.cell[0])
    assert out["total_energy"].item() == pytest.approx(expected["energy"].item(), abs=1e-9)
    torch.testing.assert_close(out["forces"], expected["forces"], rtol=1e-9, atol=1e-10)
    neutral = model.merge_experts(graph.atomic_numbers, spin_multiplicity=2, task=model.tasks[1])
    args = (graph.atomic_numbers, graph.edge_index, graph.edge_vectors())
    assert abs(neutral.node_energy(*args).sum() - merged.node_energy(*args).sum()) > 1e-6


def test_composition_with_an_empty_atom():
    """An empty atom in the composition makes the merged model specific to the number of atoms."""
    model = small_uma(dict(composition_extra_atoms=1))
    one, two = random_structure(4, 1), random_structure(8, 2)
    one["atomic_numbers"], two["atomic_numbers"] = [6, 1, 6, 1], [6, 1, 6, 1] * 2
    merged = model.merge_experts(one["atomic_numbers"], task=model.tasks[2])
    a, b = (_graph([s], head=[2]) for s in (one, two))
    torch.testing.assert_close(merged(a)["energy"], model(a)["energy"], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="merge_experts"):
        merged(b)


def test_lammps_export(tmp_path):
    """The exported file of a merged model gives the energy and forces of the model."""
    from xnn.common.deploy import export_to_lammps
    model = small_uma({})
    graph = list(graphs(model.cutoff, F64))[2][1]
    path = str(tmp_path / "uma.pt")
    export_to_lammps(model.merge_experts(graph.atomic_numbers, task="omat"), 4.0, path)
    out = torch.jit.load(path)(graph.pos, graph.edge_index, graph.cell_shifts, graph.atomic_numbers, graph.cell[0])
    expected = ForceStressOutput(model)(graph)
    assert out["total_energy"].item() == pytest.approx(expected["energy"].item(), abs=1e-9)
    torch.testing.assert_close(out["forces"], expected["forces"], rtol=1e-9, atol=1e-10)


def test_tasks_replace_readout_heads():
    """Multi-head readouts are refused: their index is the task index of the model."""
    from xnn.common.finetune import MultiHead
    with pytest.raises(TypeError, match="head"):
        MultiHead(small_uma({}), ["a", "b"])


def test_config_and_references():
    """The config and its translated spellings build the model; references are kept per task."""
    cfg = from_dict({"model": dict(
        name="uma", cutoff=4.0, sphere_channels=16, num_layers=1, num_distance_basis=8, lmax=3, mmax=1,
        hidden_channels=8, edge_channels=8, num_experts=2, dataset_list=["a", "b"], spin_tasks=["b"],
        moe_dropout=0.0, species=[1, 8], atomic_energies=[-1.0, -2.0])}).model
    model = build_model(cfg)
    assert (model.lmax, model.mmax, model.tasks) == (3, 1, ["a", "b"])
    assert (model.n_features, len(model.blocks)) == (16, 1)
    assert model.reads_spin.tolist() == [False, True]
    assert model.atom_ref.weight[[1, 8, 101, 108], 0].tolist() == [-1.0, -2.0, -1.0, -2.0]
    model.set_atomic_energies([1], [-3.0], task="b")
    assert model.atom_ref.weight[[1, 101], 0].tolist() == [-1.0, -3.0]
    with pytest.raises(ValueError, match="atomic energies"):
        model.set_atomic_energies([1, 8], [0.0])


@pytest.mark.parametrize("marker", ["average", "estimated"])
def test_reference_energies_per_task_and_training(marker, tmp_path):
    """The trainer fits one reference table per task, trains both tasks, and the checkpoint keeps them."""
    from xnn.common.data import AtomicDataset
    from xnn.common.finetune import get_atomic_energies
    from xnn.common.models import from_pretrained
    from xnn.common.train import Trainer
    offsets = [{1: -1.0, 6: -5.0, 8: -9.0}, {1: 2.0, 6: 4.0, 8: 7.0}]
    data = []
    for k in range(12):
        s = random_structure(5, k, elements=(1, 6, 8))
        head = k % 2
        data.append(dict(s, head=head, forces=torch.zeros(5, 3).numpy(),
                         energy=sum(offsets[head][int(z)] for z in s["atomic_numbers"])))
    cfg = from_dict({
        "model": dict(name="uma", cutoff=4.0, n_features=8, n_interactions=1, n_rbf=8, hidden_channels=8,
                      edge_channels=8, num_experts=2, tasks=["a", "b"], atomic_energies=marker),
        "data": {"cutoff": 4.0, "batch_size": 4}, "device": "cpu", "output_dir": str(tmp_path),
        "optim": {"epochs": 1, "lr": 1e-4}, "trainer": {"loggers": []}})
    trainer = Trainer(cfg, AtomicDataset(data, 4.0), AtomicDataset(data[:4], 4.0))
    table = trainer.cfg.model.extra["atomic_energies"]
    if marker == "average":
        assert table["a"][6] == pytest.approx(-5.0) and table["b"][6] == pytest.approx(4.0)
    trainer.fit()
    model = from_pretrained(str(tmp_path / "last.pt"), wrap=False)
    for task in ("a", "b"):
        rows = get_atomic_energies(model.set_task(task))
        assert rows[8] == pytest.approx(table[task][8], abs=1e-2)


def test_reference_mappings():
    """References as one mapping for every task, or one per task."""
    base = dict(name="uma", cutoff=4.0, n_features=8, n_interactions=1, n_rbf=8, hidden_channels=8,
                edge_channels=8, num_experts=0, tasks=["a", "b"])
    model = build_model(from_dict({"model": dict(base, atomic_energies={"O": -2.0})}).model)
    assert model.atom_ref.weight[[8, 108], 0].tolist() == [-2.0, -2.0]
    model = build_model(from_dict({"model": dict(base, atomic_energies={"b": {8: -3.0}})}).model)
    assert model.atom_ref.weight[[8, 108], 0].tolist() == [0.0, -3.0]


@pytest.mark.parametrize("options,match", [
    (dict(m_max=3), "m_max"), (dict(activation="x"), "activation"), (dict(n_features=15), "even"),
    (dict(charge_channels=17), "exceed"), (dict(tasks=[]), "tasks"), (dict(spin_tasks=["x"]), "spin_tasks"),
    (dict(atomic_energies=[1.0]), "species")])
def test_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        UMA(**{**SMALL, **options})


def _needs_interpreter():
    """Skip unless Triton's interpreter is on (no CUDA device) and recent enough."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    triton = pytest.importorskip("triton")
    if tuple(int(v) for v in triton.__version__.split(".")[:2]) < (3, 2):
        pytest.skip("Triton's interpreter before 3.2 mis-evaluates these kernels")


def _check_kernels(device, lmax, mmax):
    """Values of the fused edge sums against plain products, and their first and second derivatives."""
    from torch.autograd import gradcheck, gradgradcheck

    from xnn.common.models.escn import EdgeFrames, EdgeRotations, SO2Convolution
    from xnn.gnn.fast.uma_kernels import gather_rotate, rotate_back
    gen = torch.Generator().manual_seed(0)
    n, c, e = 4, 3, 5

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=F64).to(device).requires_grad_()

    # atom 3 has no neighbors
    src, dst = (torch.randint(0, 3, (e,), generator=gen).to(device) for _ in range(2))
    frames, rotations = EdgeFrames(lmax).to(device, F64), EdgeRotations(lmax, mmax, rescale=False).to(device)
    rot = rotations.matrices(frames(rand(e, 3)))[0].detach()
    conv = SO2Convolution(2 * c, 1, lmax, mmax, [1])
    rows = rot.shape[1]
    x, w, msg = rand(n, (lmax + 1) ** 2, c), rand(e, sum(conv.w_sizes)), rand(e, rows, c)
    spread = w[:, conv.rad_expand.to(device)].reshape(e, rows, 2 * c)
    expect = torch.bmm(rot, torch.cat([x[src], x[dst]], dim=2)) * spread
    torch.testing.assert_close(gather_rotate(x, rot, w, src, dst, lmax, mmax), expect, rtol=0, atol=1e-13)
    expect = torch.zeros_like(x).index_add(0, dst, torch.bmm(rot.transpose(1, 2), msg))
    torch.testing.assert_close(rotate_back(msg, rot, src, dst, n, lmax, mmax), expect, rtol=0, atol=1e-13)
    # perturbations of the rotations keep to their degree blocks
    mask, r = (rot != 0).to(F64), rot.clone().requires_grad_()
    for fn, inputs in (
            (lambda x, r, w: gather_rotate(x, r * mask, w, src, dst, lmax, mmax), (x, r, w)),
            (lambda m, r: rotate_back(m, r * mask, src, dst, n, lmax, mmax), (msg, r)),
            (lambda m, r: rotate_back(m, r * mask, src, dst, n, lmax, 0),
             (rand(e, lmax + 1, c), r))):
        assert gradcheck(fn, inputs, fast_mode=True)
        assert gradgradcheck(fn, inputs, fast_mode=True)


def _check_parts(device, monkeypatch):
    """The sums per atom do not depend on the number of programs that share the edges of an atom."""
    import xnn.gnn.fast.uma_kernels as kernels
    gen = torch.Generator().manual_seed(0)
    n, e = 2, 17
    src, dst = (torch.randint(0, n, (e,), generator=gen).to(device) for _ in range(2))
    frames = kernels._Frames(src, dst, n, 1, 1, 2, True)
    x, g, rot, w = (torch.randn(*shape, generator=gen, dtype=F64).to(device)
                    for shape in ((n, 4, 2), (e, frames.rows, 4), (e, frames.rows, 4), (e, 4 * frames.weights)))
    runs = []
    for programs in (1, 4096):
        monkeypatch.setattr(kernels, "PROGRAMS", programs)
        runs.append(frames.back(g, rot, w, x, True, True))
    for one, many in zip(*runs):
        torch.testing.assert_close(one, many, rtol=0, atol=1e-13)


def _check_maps(device, lmax, mmax, experts):
    """The linear maps and the gate of the fast path against the layers of the reference, with derivatives."""
    from torch.autograd import gradcheck, gradgradcheck

    from xnn.common.models.escn import GateActivation, SO2Convolution, m_primary_order
    from xnn.gnn.fast.uma_kernels import gate, linear_maps
    torch.manual_seed(0)
    e, c = 5, 3
    conv = SO2Convolution(2, c, lmax, mmax, extra_m0=lmax * c, m_order_in=True, m_order_out=True,
                          num_experts=experts).to(device, F64)
    act = GateActivation(lmax, mmax, c, m_order=True).to(device)
    rows = len(m_primary_order(lmax, mmax))
    x = torch.randn(e, rows, 2, dtype=F64, device=device, requires_grad=True)
    routing = (torch.randn(3, experts, dtype=F64, device=device, requires_grad=True), [2, 0, 3]) if experts else None
    y, extra = conv(x, x, False, routing)

    def fast(x, *_):
        return linear_maps(conv, x.reshape(e, 2 * rows), routing)

    joined = fast(x)
    torch.testing.assert_close(joined, torch.cat([extra, y.reshape(e, rows * c)], dim=1), rtol=0, atol=1e-13)
    torch.testing.assert_close(gate(joined, c, lmax, mmax).view(e, rows, c), act(extra, y), rtol=0, atol=1e-13)
    leaves = (x, *conv.parameters(), *(routing[:1] if experts else ()))
    joined = joined.detach().requires_grad_()
    for fn, inputs in ((fast, leaves), (lambda y: gate(y, c, lmax, mmax), (joined,))):
        assert gradcheck(fn, inputs, fast_mode=True, nondet_tol=1e-12)
        assert gradgradcheck(fn, inputs, fast_mode=True, nondet_tol=1e-12)


def _fast_run(model, batch, use_fast, train):
    """Energies, forces, stress and, in training mode, the weight gradients of a force loss."""
    model.set_use_fast(use_fast).train(train)
    model.zero_grad(set_to_none=True)
    out = ForceStressOutput(model, compute_stress=batch.cell is not None).train(train)(batch)
    assert all(m.fast_active == use_fast for m in [model.degree_embedding] + [b.edge_wise for b in model.blocks])
    res = {k: out[k].detach().double() for k in ("energy", "forces", "stress") if k in out}
    if train:
        sum(out[k].pow(2).sum() for k in res).backward()
        res.update({name: p.grad.double() for name, p in model.named_parameters() if p.grad is not None})
    return res


def _check_fast(device, dtype, options, train, tol, batches, recompute="auto"):
    from xnn.gnn.models import set_recompute_radial
    model = small_uma(dict(options, expert_dropout=0.0)).to(device, dtype)
    set_recompute_radial(model, recompute == "on")
    for k in range(len(batches(model))):
        # a fresh batch per run: the force wrapper attaches its displacement to the batch
        ref, fast = (_fast_run(model, batches(model)[k].to(device), flag, train) for flag in (False, True))
        assert ref.keys() == fast.keys()
        for key, value in ref.items():
            scale = value.abs().max().clamp_min(1e-30 if key in ("energy", "forces", "stress") else 1e-6)
            assert (fast[key] - value).abs().max() / scale < tol, key


@pytest.mark.parametrize("lmax,mmax", [(2, 2), (3, 1)])
def test_fast_kernels_interpreted(lmax, mmax):
    """The fused edge sums and their derivatives, run by Triton's interpreter."""
    _needs_interpreter()
    _check_kernels("cpu", lmax, mmax)


def test_programs_per_atom_interpreted(monkeypatch):
    _needs_interpreter()
    _check_parts("cpu", monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_programs_per_atom(monkeypatch):
    _check_parts("cuda", monkeypatch)


@pytest.mark.parametrize("lmax,mmax,experts", [(2, 2, 0), (3, 1, 2)])
def test_fast_maps_interpreted(lmax, mmax, experts):
    """The linear maps and gates of the fused message, run by Triton's interpreter."""
    _needs_interpreter()
    _check_maps("cpu", lmax, mmax, experts)


@pytest.mark.parametrize("options,train,recompute", [
    ({}, True, "auto"), (dict(l_max=2, m_max=1, num_experts=0), False, "auto"), ({}, False, "on"),
    (dict(activation="s2"), False, "auto")])
def test_fast_path_parity_interpreted(monkeypatch, options, train, recompute):
    """The fused edge sums give the reference outputs and, in training, its weight gradients."""
    _needs_interpreter()
    import xnn.gnn.fast.uma as fast
    monkeypatch.setattr(fast, "supported", lambda device, dtype: True)
    tiny = dict(l_max=1, m_max=1, n_features=4, hidden_channels=4, n_interactions=1)
    water = {"pos": [[0.0, 0.1, 0.0], [0.9, 0.3, 0.1], [-0.4, 0.9, 0.2]], "atomic_numbers": [8, 1, 1]}
    atom = {"pos": [[0.0, 0.0, 0.0]], "atomic_numbers": [6]}
    _check_fast("cpu", F64, {**tiny, **options}, train, 1e-10,
                lambda model: [_graph([water]), _graph([atom])], recompute)


@pytest.mark.parametrize("direct", [False, True])
def test_an_evaluation_keeps_no_inputs_of_the_maps(direct):
    """Weights are cut from the graph only where the wrapper frees it with the forces: not in training, not for
    direct forces, whose energy a caller may still differentiate."""
    from xnn.common.models.fast import frozen
    seen = []

    class Probe(torch.nn.Module):
        cutoff, direct_forces = 4.0, direct

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, data):
            seen.append(frozen(self.weight).requires_grad)
            return {"energy": data.pos.pow(2).sum()[None] * self.weight}

    wrapped = ForceStressOutput(Probe())
    for train in (False, True):
        wrapped.train(train)(_graph([random_structure(4, 1)]))
    ForceStressOutput(Probe(), compute_forces=False).eval()(_graph([random_structure(4, 1)]))
    assert seen == [direct, True, True] and frozen(wrapped.model.weight).requires_grad


@pytest.mark.parametrize("train", [False, True])
def test_auto_takes_the_kernels_for_large_graphs(monkeypatch, train):
    """``use_fast="auto"`` keeps the reference below the crossover, which float64 reaches earlier."""
    from xnn.gnn.fast.uma import AUTO_POLICY, AUTO_POLICY_TRAINING
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA A100 80GB PCIe")
    policy, cuda = AUTO_POLICY_TRAINING if train else AUTO_POLICY, torch.device("cuda")
    for dtype in (torch.float32, F64):
        edges = policy.threshold(cuda, dtype)
        assert edges > 0 and policy.decide(cuda, dtype, 2 * edges) and not policy.decide(cuda, dtype, edges // 2)
    assert policy.threshold(cuda, F64) < policy.threshold(cuda, torch.float32)


def test_fast_path_needs_cuda():
    from xnn.gnn.fast.uma import supported
    assert not supported(torch.device("cpu"), F64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("lmax,mmax", [(2, 2), (4, 2)])
def test_fast_kernels(lmax, mmax):
    """The fused edge sums and their derivatives on the GPU."""
    pytest.importorskip("triton")
    _check_kernels("cuda", lmax, mmax)
    _check_maps("cuda", lmax, mmax, 0)
    _check_maps("cuda", lmax, mmax, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("options", [{}, dict(l_max=4, m_max=2, num_experts=0)])
def test_fast_path_parity(dtype, train, options):
    """The fused edge sums give the reference energies, forces, stress and weight gradients on the GPU."""
    pytest.importorskip("triton")
    tol = (1e-10 if train else 1e-12) if dtype == F64 else (2e-3 if train else 1e-5)
    _check_fast("cuda", dtype, options, train, tol, lambda model: [g for _, g in graphs(model.cutoff, dtype)])
