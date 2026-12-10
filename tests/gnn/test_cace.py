"""Tests for the faithful CACE (registered as ``cace``).

Covers the Cartesian angular basis, the symmetrized B-feature counts, model
equivariance / force co-rotation, flexible message-passing depth, periodic
stress, upstream constructor-key translation, and -- when the original
``cace`` package is installed -- machine-precision weight-transplant fidelity
against it (float32 round-off in float32).
"""
import copy
import os

import numpy as np
import pytest
import torch

pytest.importorskip("e3nn")  # the xnn.gnn package import chain needs e3nn

from xnn.common.config import from_dict  # noqa: E402
from xnn.common.data import structure_to_graph  # noqa: E402
from xnn.common.models import ForceStressOutput, available_models, build_model  # noqa: E402
from xnn.gnn.featurizers.cartesian import (  # noqa: E402
    CartesianAngularBasis,
    lxlylz_list,
    n_lxlylz,
)
from xnn.gnn.models.cace import _Symmetrizer  # noqa: E402

SPECIES = [1, 8]


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _graph(n=8, cutoff=4.5, periodic=False, R=None, seed=1):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 4, (n, 3))
    if R is not None:
        pos = pos @ R.T
    s = {"pos": pos, "atomic_numbers": ([1, 8] * n)[:n]}
    if periodic:
        s["cell"] = np.eye(3) * 5.0
        s["pbc"] = [True, True, True]
    return structure_to_graph(s, cutoff)


def _build(num_mp=1, max_l=3, max_nu=3, **extra):
    cfg = from_dict({"model": {
        "name": "cace", "cutoff": 4.5, "n_interactions": num_mp, "n_rbf": 6,
        "extra": {"species": SPECIES, "n_atom_basis": 2, "n_radial_basis": 8,
                  "max_l": max_l, "max_nu": max_nu,
                  "avg_num_neighbors": 9.0, **extra},
    }})
    return build_model(cfg.model)


def test_registered():
    assert "cace" in available_models()


def test_angular_basis_is_the_monomials():
    """Each column equals x^lx * y^ly * z^lz of its (lx, ly, lz) triple."""
    basis = CartesianAngularBasis(4)
    vec = torch.randn(16, 3)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    out = basis(vec)
    assert out.shape == (16, n_lxlylz(4))
    for i, (lx, ly, lz) in enumerate(lxlylz_list(4)):
        ref = vec[:, 0] ** lx * vec[:, 1] ** ly * vec[:, 2] ** lz
        assert torch.allclose(out[:, i], ref, atol=1e-12)


@pytest.mark.parametrize("max_l,max_nu,expected", [
    (3, 1, 1),        # nu=1 only: the l=0 channel
    (2, 2, 1 + 2),    # + one nu=2 invariant per l in 1..l_max
    (3, 3, 1 + 3 + 2),   # + nu=3 groups (l1,l2): (1,1), (1,2)
    (3, 4, 1 + 3 + 2 + 1),  # + nu=4 group (l1,l2,dl): (1,2,1)
])
def test_b_feature_count(max_l, max_nu, expected):
    """Number of angular invariants N_L matches the paper (fig 2)."""
    assert _Symmetrizer(max_nu, max_l).n_features == expected


@pytest.mark.parametrize("num_mp", [0, 1, 2])
def test_model_equivariance(num_mp):
    model = ForceStressOutput(_build(num_mp=num_mp))
    rng = np.random.default_rng(3)
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    Rt = torch.tensor(R, dtype=torch.get_default_dtype())
    o0 = model(_graph())
    o1 = model(_graph(R=R))
    assert abs(float(o0["energy"].detach()) - float(o1["energy"].detach())) < 1e-8
    assert torch.allclose(o1["forces"].detach(), o0["forces"].detach() @ Rt.T,
                          atol=1e-7)


def test_flexible_num_layers():
    for t in range(3):
        model = _build(num_mp=t)
        assert len(model.interactions) == t
        out = ForceStressOutput(model)(_graph())
        assert out["forces"].shape == (8, 3)


@pytest.mark.parametrize("types", [["M", "Ar", "Bchi"], ["Bchi"], ["Ar"], ["M"]])
def test_message_types(types):
    model = _build(num_mp=1, message_types=types)
    layer = model.interactions[0]
    assert (layer.memory is not None) == ("M" in types)
    assert (layer.message_ar is not None) == ("Ar" in types)
    assert (layer.message_bchi is not None) == ("Bchi" in types)
    out = ForceStressOutput(model)(_graph())
    assert torch.isfinite(out["energy"]).all()


def test_unknown_message_type_rejected():
    with pytest.raises(ValueError, match="unknown message types"):
        _build(num_mp=1, message_types=["Ar", "bogus"])


def test_periodic_stress():
    model = ForceStressOutput(_build(num_mp=1, max_l=2, max_nu=2),
                              compute_stress=True)
    out = model(_graph(n=6, periodic=True))
    assert out["stress"].shape == (1, 3, 3)


def test_atomic_energies_shift():
    """set_atomic_energies adds exactly sum_i E0_{Z_i} to the total energy."""
    model = ForceStressOutput(_build(num_mp=0))
    g = _graph()
    e_before = float(model(g)["energy"])
    e0 = {1: -13.6, 8: -2000.0}
    model.model.set_atomic_energies([e0[z] for z in SPECIES])
    e_after = float(model(g)["energy"])
    expected = sum(e0[int(z)] for z in g.atomic_numbers)
    assert abs((e_after - e_before) - expected) < 1e-9


def test_upstream_cace_key_translation():
    """Keys spelled as in the upstream Cace(...) constructor map to xnn names."""
    cfg = from_dict({"model": {
        "name": "cace",
        "zs": [1, 8], "cutoff": 5.5, "num_message_passing": 2,
        "n_atom_basis": 3, "n_rbf": 6, "n_radial_basis": 12,
        "max_l": 3, "max_nu": 3, "type_message_passing": ["Bchi"],
        "embed_receiver_nodes": True, "avg_num_neighbors": 12.0,
        "atomic_energies": {1: -0.5, 8: -2.5},
    }})
    assert cfg.model.cutoff == 5.5
    assert cfg.model.n_interactions == 2
    assert cfg.model.n_rbf == 6
    assert cfg.data.cutoff == 5.5
    m = build_model(cfg.model)
    assert m.species == [1, 8]
    assert len(m.interactions) == 2
    assert m.interactions[0].message_ar is None
    assert m.interactions[0].message_bchi is not None
    assert m.n_radial_basis == 12
    assert m.embed_receiver is not m.embed_sender
    assert m.atom_ref.weight[1].item() == -0.5
    assert m.atom_ref.weight[8].item() == -2.5


def _cace_energy_forces(up, readout, g):
    """Energy and forces of an upstream cace model on ``g``, with the default dtype that of ``g.pos``."""
    from float32_fidelity import default_dtype

    dtype = g.pos.dtype
    cell = g.cell[0] if g.cell is not None else torch.zeros(3, 3, dtype=dtype)
    data = {"positions": g.pos.detach().clone().requires_grad_(True),
            "atomic_numbers": g.atomic_numbers,
            "edge_index": g.edge_index,
            "shifts": g.cell_shifts.to(dtype) @ cell,
            "batch": g.batch, "cell": cell.unsqueeze(0)}
    with default_dtype(dtype):  # the upstream one-hot encoding takes the default dtype
        energy = readout(up(data))["energy"].sum()
        forces = -torch.autograd.grad(energy, data["positions"])[0]
    return {"energy": energy.detach(), "forces": forces}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_fidelity_vs_original_cace(dtype):
    """Weight transplant from the original cace gives identical E and F, in float32 to float32 round-off."""
    pytest.importorskip("cace")
    from cace.modules import BesselRBF as UpBessel
    from cace.modules import PolynomialCutoff as UpPoly
    from cace.modules.atomwise import Atomwise
    from cace.representations import Cace as UpCace

    CUT, NRBF, NRB, NAB, LMAX, NU, T, AVG = 4.5, 6, 8, 2, 3, 3, 2, 9.0
    types = ["M", "Ar", "Bchi"]
    torch.manual_seed(7)
    rb = UpBessel(cutoff=CUT, n_rbf=NRBF, trainable=True)
    up = UpCace(zs=SPECIES, n_atom_basis=NAB, cutoff=CUT, radial_basis=rb,
                cutoff_fn=UpPoly(cutoff=CUT, p=6), max_l=LMAX, max_nu=NU,
                num_message_passing=T, type_message_passing=types,
                n_radial_basis=NRB, avg_num_neighbors=AVG,
                embed_receiver_nodes=True)
    readout = Atomwise(n_layers=3, n_hidden=[32, 16], output_key="energy",
                       add_linear_nn=True)

    x = _build(num_mp=T, message_types=types, embed_receiver_nodes=True)

    for periodic in (False, True):
        g = _graph(periodic=periodic, seed=11)
        cell = g.cell[0] if periodic else torch.zeros(3, 3)
        data = {"positions": g.pos.clone().requires_grad_(True),
                "atomic_numbers": g.atomic_numbers,
                "edge_index": g.edge_index,
                "shifts": g.cell_shifts.to(torch.get_default_dtype()) @ cell,
                "batch": g.batch, "cell": cell.unsqueeze(0)}
        out = readout(up(data))  # also lazy-initializes Bchi hnet / Atomwise

        with torch.no_grad():
            x.embed_sender.copy_(up.node_embedding_sender.embedding_weights)
            x.embed_receiver.copy_(up.node_embedding_receiver.embedding_weights)
            x.rbf.freqs.copy_(rb.bessel_weights * CUT)
            x.radial_transform.weight.copy_(
                torch.stack(list(up.radial_transform.weights)))
            for t in range(T):
                memory, ar, bchi = up.message_passing_list[t]
                xi = x.interactions[t]
                xi.memory.memory_coef.copy_(torch.stack(list(memory.memory_coef)))
                xi.message_ar.prefactor.copy_(torch.stack(list(ar.prefactor)))
                xi.message_ar.inv_r0.copy_(torch.stack(list(ar.invr0)))
                xi.message_bchi.h.weight.copy_(bchi.hnet[0].linear.weight)
                xi.message_bchi.h.bias.copy_(bchi.hnet[0].linear.bias)
            for j, dense in enumerate(readout.outnet):
                x.readout_mlp[2 * j].weight.copy_(dense.linear.weight)
                x.readout_mlp[2 * j].bias.copy_(dense.linear.bias)
            x.readout_linear.weight.copy_(readout.linear_nn.linear.weight)
            x.readout_linear.bias.copy_(readout.linear_nn.linear.bias)

        if dtype == "float32":
            from float32_fidelity import float32_scores, rounded_graphs

            wide, narrow = rounded_graphs(g, CUT)
            up32, readout32 = copy.deepcopy(up).float(), copy.deepcopy(readout).float()
            scores = float32_scores(ForceStressOutput(copy.deepcopy(x).float())(narrow),
                                    _cace_energy_forces(up32, readout32, narrow),
                                    _cace_energy_forces(up, readout, wide))
            assert max(scores.values()) <= 1.0, (periodic, scores)
            continue

        e_up = out["energy"].sum()
        f_up = -torch.autograd.grad(e_up, data["positions"])[0]
        ox = ForceStressOutput(x)(g)
        # relative tolerances: the rand-initialized radial couplings are not
        # variance-preserving, so raw feature magnitudes are large
        assert abs(float(ox["energy"]) - float(e_up)) / abs(float(e_up)) < 1e-13
        assert ((ox["forces"].detach() - f_up).abs().max()
                / f_up.abs().max()) < 1e-12


def test_fast_support_needs_cuda():
    from xnn.gnn.fast.cace import supported
    assert not supported(torch.device("cpu"), torch.float64)


def _fast_batch(dtype):
    from xnn.common.data import collate
    batch = collate([_graph(n=9, seed=3), _graph(n=6, seed=4)]).to("cuda")
    batch.pos = batch.pos.to(dtype)
    return batch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("num_mp", [1, 2])
def test_fast_path_parity(dtype, num_mp):
    """The fused edge-basis sums give the reference energies and forces (A basis and Bchi messages)."""
    pytest.importorskip("triton")
    torch.manual_seed(5)
    model = _build(num_mp=num_mp).to("cuda", dtype).eval()
    wrapped = ForceStressOutput(model).eval()
    out = {}
    for use_fast in (False, True):
        model.set_use_fast(use_fast)
        res = wrapped(_fast_batch(dtype))
        assert model.edge_sums.fast_active == use_fast
        out[use_fast] = {k: res[k].detach().double() for k in ("energy", "forces")}
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for key, ref in out[False].items():
        err = (out[True][key] - ref).abs().max() / ref.abs().max().clamp(min=1.0)
        assert err < tol, (key, float(err))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("num_mp", [1, 2])
def test_fast_path_training(dtype, num_mp):
    """Force training through the fused edge-basis sums gives the reference's weight gradients."""
    pytest.importorskip("triton")
    torch.manual_seed(6)
    model = _build(num_mp=num_mp).to("cuda", dtype)
    grads = {}
    for use_fast in (False, True):
        model.set_use_fast(use_fast).train()
        model.zero_grad(set_to_none=True)
        out = ForceStressOutput(model).train()(_fast_batch(dtype))
        assert model.edge_sums.fast_active == use_fast
        (out["energy"].pow(2).sum() + out["forces"].pow(2).sum()).backward()
        grads[use_fast] = {name: p.grad.detach().double().clone() for name, p in model.named_parameters()
                           if p.grad is not None}
    assert grads[False].keys() == grads[True].keys()
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    for name, g in grads[False].items():
        err = (grads[True][name] - g).abs().max() / g.abs().max().clamp_min(1e-30)
        assert err < tol, (name, float(err))


def _check_message_sums(device, fast_mode=False):
    """The fused Ar message sums against the dense sum, and every first and second derivative."""
    from xnn.gnn.fast.cace_kernels import message_sums
    gen = torch.Generator().manual_seed(8)
    n, n_edges, n_l, n_s = 5, 14, 4, 3
    groups = torch.tensor([0, 1, 1, 1], device=device)
    a = torch.randn(n, n_l, n_s, dtype=torch.float64, generator=gen).to(device).requires_grad_(True)
    d = torch.randn(n_edges, 2, n_s, dtype=torch.float64, generator=gen).to(device).requires_grad_(True)
    edge_index = torch.randint(0, n, (2, n_edges), generator=gen).to(device)

    def fn(a, d):
        return message_sums(a, d, groups, edge_index)

    with torch.no_grad():
        expect = torch.zeros(n, n_l, n_s, dtype=torch.float64, device=device).index_add(
            0, edge_index[1], a[edge_index[0]] * d[:, groups])
        assert torch.allclose(fn(a, d), expect, rtol=0, atol=1e-13)
    assert torch.autograd.gradcheck(fn, (a, d), fast_mode=fast_mode)
    assert torch.autograd.gradgradcheck(fn, (a, d), fast_mode=fast_mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_fast_message_sums_gradients():
    """The fused Ar message sums against the dense sum, and every first and second derivative."""
    pytest.importorskip("triton")
    _check_message_sums("cuda")


def _needs_interpreter():
    """Skip unless Triton's interpreter is on (chosen by conftest.py on machines without CUDA)."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")


def test_fast_message_sums_gradients_interpreted():
    """The same under Triton's interpreter."""
    _needs_interpreter()
    _check_message_sums("cpu", fast_mode=True)


def test_fast_path_training_interpreted(monkeypatch):
    """Under Triton's interpreter, force training through the fused sums (A basis, Ar and Bchi
    messages) gives the reference's energies, forces and weight gradients."""
    _needs_interpreter()
    import xnn.gnn.fast.cace as fast
    monkeypatch.setattr(fast, "supported", lambda device, dtype: True)
    torch.manual_seed(6)
    model = _build(num_mp=2, max_l=2, max_nu=2)
    res = {}
    for use_fast in (False, True):
        model.set_use_fast(use_fast).train()
        model.zero_grad(set_to_none=True)
        out = ForceStressOutput(model).train()(_graph(n=5, seed=3))
        assert model.edge_sums.fast_active == use_fast
        (out["energy"].pow(2).sum() + out["forces"].pow(2).sum()).backward()
        res[use_fast] = {"energy": out["energy"].detach(), "forces": out["forces"].detach()}
        res[use_fast].update({name: p.grad.detach().clone() for name, p in model.named_parameters()
                              if p.grad is not None})
    assert res[False].keys() == res[True].keys()
    for name, ref in res[False].items():
        err = (res[True][name] - ref).abs().max() / ref.abs().max().clamp_min(1e-30)
        assert err < 1e-11, (name, float(err))


@pytest.mark.parametrize("num_mp", [1, 2])
def test_scriptable_and_lammps_export(tmp_path, num_mp):
    """The TorchScript core equals the eager model, and the LAMMPS export gives its energy and forces."""
    from xnn.common.deploy import export_to_lammps
    model = _build(num_mp=num_mp).eval()
    g = _graph(n=7, periodic=True, seed=2)
    scripted = torch.jit.script(model)
    d = (scripted.node_energy(g.atomic_numbers, g.edge_index, g.edge_vectors())
         - model.node_energy(g.atomic_numbers, g.edge_index, g.edge_vectors()))
    assert d.abs().max() < 1e-12
    path = str(tmp_path / "cace_lammps.pt")
    export_to_lammps(model, 4.5, path)
    out = torch.jit.load(path)(g.pos, g.edge_index, g.cell_shifts, g.atomic_numbers, g.cell[0])
    ref = ForceStressOutput(model)(g)
    assert abs(float(out["total_energy"]) - float(ref["energy"])) < 1e-10
    assert (out["forces"] - ref["forces"].detach()).abs().max() < 1e-10
