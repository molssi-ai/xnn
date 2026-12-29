"""Tests of the Cormorant potential (gnn): the SO(3) building blocks, the equations, symmetries, options,
deployment and configuration, and the optional fidelity to the authors' code."""

import math
import os

import numpy as np
import pytest
import torch

from xnn.common.config import from_dict
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, available_models, build_model
from xnn.common.models.constants import exact_float64_constants
from xnn.gnn.models.cormorant import (
    ClebschGordanProducts,
    Cormorant,
    RadialTrig,
    SoftCutoff,
    SolidHarmonics,
    clebsch_gordan,
    clebsch_gordan_matrix,
)

VARIANTS = [{}, {"input_featurization": "mpnn"}, {"readout": "pmlp"}, {"radial_pairing": "frequencies"},
            {"cutoff_types": ["soft", "hard"], "hard_cutoff": 2.5}, {"input_featurization": "mpnn", "hard_cutoff": 2.0},
            {"cutoff_types": ["learn_rad", "learn_width"]}, {"l_max": 1, "sh_l_max": 2}]


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _structure(n=5, seed=0, spread=2.6):
    rng = np.random.default_rng(seed)
    pos = []
    while len(pos) < n:
        p = rng.uniform(0, spread, 3)
        if all(np.linalg.norm(p - q) > 0.9 for q in pos):
            pos.append(p)
    return {"pos": np.array(pos), "atomic_numbers": ([1, 6, 8, 7] * n)[:n]}


def _graph(n=5, cutoff=6.0, seed=0, periodic=False, cell=5.0):
    s = _structure(n, seed)
    if periodic:
        s["cell"] = np.eye(3) * cell
        s["pbc"] = [True, True, True]
    return structure_to_graph(s, cutoff)


def _small(seed=0, **kw):
    """A small Cormorant with every parameter moved off its initial value."""
    torch.manual_seed(seed)
    kw.setdefault("n_features", 3)
    kw.setdefault("n_interactions", 2)
    kw.setdefault("l_max", 2)
    kw.setdefault("sh_l_max", 2)
    kw.setdefault("max_frequency", 1)
    kw.setdefault("max_power", 2)
    kw.setdefault("cutoff", 6.0)
    kw.setdefault("species", [1, 6, 7, 8])
    kw.setdefault("hidden", 8)
    kw.setdefault("pmlp_features", 4)
    model = Cormorant(**kw)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("frequencies", "phases")):
                p.add_(0.1 * torch.randn(p.shape, generator=g))
            elif name.endswith("radius"):
                p.add_(1.0 + 0.2 * torch.rand(p.shape, generator=g))
            elif name.endswith("width"):
                p.mul_(1.0 + torch.rand(p.shape, generator=g))
            elif "atom_ref" not in name:
                p.add_(0.2 * torch.randn(p.shape, generator=g) * max(float(p.abs().max()), 0.1))
        model.atom_ref.weight.uniform_(-0.5, 0.5)
    return model


def _rotation(seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return torch.tensor(q)


# SO(3) building blocks

def test_registered():
    assert "cormorant" in available_models()


def test_clebsch_gordan_values_and_unitarity():
    assert clebsch_gordan(1, 1, 1, -1, 0, 0) == pytest.approx(1 / math.sqrt(3), abs=1e-15)
    assert clebsch_gordan(1, 0, 1, 0, 2, 0) == pytest.approx(math.sqrt(2 / 3), abs=1e-15)
    assert clebsch_gordan(1, 1, 1, 0, 1, 1) == pytest.approx(1 / math.sqrt(2), abs=1e-15)
    assert clebsch_gordan(2, 1, 1, 1, 1, 1) == 0.0 and clebsch_gordan(1, 1, 1, 1, 3, 2) == 0.0
    for l1 in range(4):
        for l2 in range(4):
            m = clebsch_gordan_matrix(l1, l2)
            assert torch.allclose(m @ m.T, torch.eye(m.shape[0]), atol=1e-14)
            for L in range(abs(l1 - l2), l1 + l2 + 1):
                for M in range(-L, L + 1):
                    for m1 in range(-l1, l1 + 1):
                        m2 = M - m1
                        if abs(m2) <= l2:
                            swap = (-1) ** (l1 + l2 - L) * clebsch_gordan(l2, m2, l1, m1, L, M)
                            assert clebsch_gordan(l1, m1, l2, m2, L, M) == pytest.approx(swap, abs=1e-14)


def test_solid_harmonics_closed_forms_and_addition_theorem():
    sh = SolidHarmonics(3)
    v = torch.randn(7, 3)
    x, y, z = v.unbind(-1)
    Y = sh(v)
    assert torch.allclose(Y[0], torch.ones(7, 1, dtype=torch.complex128))
    s2 = math.sqrt(2)
    expect = torch.stack([torch.complex(x, y) / s2, torch.complex(z, 0 * z), -torch.complex(x, -y) / s2], -1)
    assert torch.allclose(Y[1], expect, atol=1e-14)
    # sum_m (-1)^m Y_m(a) Y_-m(b) = |a|^l |b|^l P_l(cos)
    a, b = torch.randn(5, 3), torch.randn(5, 3)
    Ya, Yb = sh(a), sh(b)
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    legendre = [torch.ones_like(cos), cos, (3 * cos ** 2 - 1) / 2, (5 * cos ** 3 - 3 * cos) / 2]
    for l in range(4):
        sign = torch.tensor([(-1.0) ** m for m in range(-l, l + 1)])
        pair = (Ya[l] * Yb[l].flip(-1) * sign).sum(-1)
        expect = (a.norm(dim=-1) * b.norm(dim=-1)) ** l * legendre[l]
        assert torch.allclose(pair.real, expect, atol=1e-12) and pair.imag.abs().max() < 1e-12


def test_channelwise_product_is_covariant():
    """CG(D a, D b) = D CG(a, b) with the D matrices read off the solid harmonics."""
    sh = SolidHarmonics(2)
    cg = ClebschGordanProducts(2)
    R = _rotation(3)
    pts = torch.randn(9, 3)
    # D^l(R) from Y(R r) = D Y(r), solved on many points
    Ys, Yr = sh(pts), sh(pts @ R.T)
    D = [torch.linalg.lstsq(Ys[l], Yr[l]).solution.T for l in range(3)]
    a = [torch.randn(2, 4, 2 * l + 1, dtype=torch.complex128) for l in range(3)]
    b = [torch.randn(2, 4, 2 * l + 1, dtype=torch.complex128) for l in range(3)]
    rot = lambda parts: [p @ D[l].T for l, p in enumerate(parts)]  # noqa: E731
    lhs = cg.channelwise(rot(a), rot(b), 2)
    rhs = rot(cg.channelwise(a, b, 2))
    for x, y in zip(lhs, rhs):
        assert torch.allclose(x, y, atol=1e-12)
    # a lower output degree keeps the leading blocks of each part
    low = cg.channelwise(a, b, 1)
    assert len(low) == 2 and torch.equal(low[1], cg.channelwise(a, b, 2)[1])


def test_radial_functions_and_pairings():
    rad = RadialTrig(max_frequency=1, max_power=1)
    r = torch.tensor([0.7, 1.3])
    assert rad.frequencies.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert rad.phases.tolist() == pytest.approx([math.pi / 2, 0.0, math.pi / 2, math.pi / 2])
    trig = torch.stack([torch.ones_like(r), torch.sin(2 * math.pi * r), torch.ones_like(r),
                        torch.cos(2 * math.pi * r)], -1)
    z = rad(r)
    assert z.shape == (2, 4)
    assert torch.allclose(z, torch.complex(trig, trig / r[:, None]), atol=1e-14)
    paper = RadialTrig(max_frequency=1, max_power=1, pairing="frequencies")
    z = paper(r)
    powers = torch.stack([torch.ones_like(r), 1 / r], -1)
    re = (trig[:, :2, None] * powers[:, None]).flatten(1)
    im = (trig[:, 2:, None] * powers[:, None]).flatten(1)
    assert torch.allclose(z, torch.complex(re, im), atol=1e-14)
    with pytest.raises(ValueError, match="pairing"):
        RadialTrig(pairing="trig")


def test_soft_cutoff_forms():
    r = torch.tensor([0.0, 1.0, 2.0, 3.0])
    sig = SoftCutoff(2, 1.5, 0.3, True, True, True, 0.0)
    assert torch.allclose(sig(r)[:, 0], torch.sigmoid(-(r - 1.5) / 0.3))
    both = SoftCutoff(2, 1.5, 0.3, False, False, True, 2.5)
    assert torch.allclose(both(r)[:, 1], torch.sigmoid(-(r - 1.5) / 0.3) * (r < 2.5))
    hard = SoftCutoff(2, 1.5, 0.3, False, False, False, 2.5)
    assert hard(r)[:, 0].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert isinstance(sig.radius, torch.nn.Parameter) and not isinstance(both.radius, torch.nn.Parameter)


# the equations, through an independent dense evaluation

def _dense_reference(model: Cormorant, g, cutoff):
    """Cormorant energy of one structure from scalar CG coefficients and explicit pair loops within ``cutoff``."""
    pos, Z = g.pos, g.atomic_numbers
    n = pos.shape[0]
    C, Lm, Ls = model.n_features, model.l_max, model.sh_l_max
    feat = model._input_features(Z)
    rij = pos[:, None] - pos[None, :]
    if model.input_featurization == "linear":
        y = model.embedding(feat, torch.zeros(0), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    else:
        mp = model.embedding
        agg = torch.zeros_like(feat)
        for i in range(n):
            for j in range(n):
                r = rij[i, j].norm()
                if i != j and r >= cutoff:
                    continue
                mask = torch.sigmoid(-(r - mp.soft) / mp.width) * float(r < mp.hard)
                R = mp.filter.bias if i == j else mp.filter(mp.radial.real_features(r[None]))[0]
                agg[i] = agg[i] + mask * R * feat[j]
        y = mp.mlp(torch.cat([agg, feat], -1))
    F = [torch.view_as_complex(y.view(n, C, 2)).unsqueeze(-1)]
    sh = SolidHarmonics(Ls)

    def Y(i, j):
        return [p[0] for p in sh(rij[i, j][None])]

    def cgprod(a, b, Lout):
        """Channel-wise product of two lists of parts (C, 2l+1), output degree Lout blocks in (l1, l2) order."""
        blocks = []
        for l1 in range(len(a)):
            for l2 in range(len(b)):
                if not abs(l1 - l2) <= Lout <= l1 + l2:
                    continue
                out = torch.zeros(C, 2 * Lout + 1, dtype=torch.complex128)
                for M in range(-Lout, Lout + 1):
                    for m1 in range(-l1, l1 + 1):
                        m2 = M - m1
                        if abs(m2) <= l2:
                            c = clebsch_gordan(l1, m1, l2, m2, Lout, M)
                            out[:, M + Lout] += c * a[l1][:, m1 + l1] * b[l2][:, m2 + l2]
                blocks.append(out)
        return blocks

    def pair(a, b, l):
        return sum(((-1) ** m) * a[:, m + l] * b[:, -m + l] for m in range(-l, l + 1))

    gprev = None
    levels = []
    for layer in model.layers:
        gnew = {}
        for i in range(n):
            for j in range(n):
                r = rij[i, j].norm()
                if i != j and r >= cutoff:
                    continue
                dot = torch.cat([pair(F[l][i], F[l][j], l) for l in range(len(F))])
                zero = torch.zeros(layer.radial.n_complex, dtype=torch.complex128)
                rad = layer.radial(r[None])[0] if i != j else zero
                mask = layer.cutoff(r[None])[0]
                gnew[i, j] = []
                for l, mix in enumerate(layer.edge_mix):
                    x = ([gprev[i, j][l]] if gprev is not None else []) + ([dot] if l < len(F) else []) + [rad]
                    gnew[i, j].append(torch.view_as_complex(mix.weight) @ torch.cat(x) * mask)
        newF = []
        for L in range(Lm + 1):
            per_atom = []
            for i in range(n):
                acc = None
                for j in range(n):
                    if (i, j) not in gnew:
                        continue
                    Yij = Y(i, j)
                    G = [gnew[i, j][l][:, None] * Yij[l][None] for l in range(Ls + 1)]
                    term = torch.cat(cgprod(G, [f[j] for f in F], L), 0)
                    acc = term if acc is None else acc + term
                x = [acc]
                if L < len(F):
                    x.append(F[L][i])
                sq = cgprod([f[i] for f in F], [f[i] for f in F], L)
                if sq:
                    x.append(torch.cat(sq, 0))
                per_atom.append(torch.view_as_complex(layer.vertex_mix[L].weight) @ torch.cat(x, 0))
            newF.append(torch.stack(per_atom))
        F, gprev = newF, gnew
        levels.append(F)
    xs = [torch.view_as_real(torch.cat([lv[0][:, :, 0] for lv in levels], -1))]
    for l in range(Lm + 1):
        for lv in levels:
            z = torch.stack([pair(lv[l][i], lv[l][i], l) for i in range(n)]).real
            p = (lv[l].abs() ** 2).sum(-1)
            xs.append(torch.stack([z, p], -1))
    x = torch.cat(xs, 1).flatten(1)
    if model.readout_type == "linear":
        e = x @ model.readout.linear.weight[0] + model.readout.linear.bias[0] / n
        return (model.energy_scale * e + model.energy_shift + model.atom_ref(Z).squeeze(-1)).sum()
    h = model.readout.atom(x).sum(0)
    return model.energy_scale * model.readout.structure(h)[0] + (model.energy_shift
                                                                 + model.atom_ref(Z).squeeze(-1)).sum()


@pytest.mark.parametrize("kw", VARIANTS)
def test_forward_matches_equations(kw):
    model = _small(**kw).eval()
    g = _graph(n=4, cutoff=2.2)
    e = model(g)["energy"][0]
    assert float(abs(e - _dense_reference(model, g, 2.2))) < 1e-11 * max(1.0, float(abs(e)))


# symmetries and physics

@pytest.mark.parametrize("kw", [{}, {"input_featurization": "mpnn", "readout": "pmlp"}])
def test_rotation_translation_permutation_invariance(kw):
    model = _small(**kw).eval()
    s = _structure(5, seed=2)
    e0 = model(structure_to_graph(s, 6.0))["energy"]
    R = _rotation(1).numpy()
    rot = dict(s, pos=s["pos"] @ R.T + np.array([0.3, -1.2, 2.0]))
    assert torch.allclose(model(structure_to_graph(rot, 6.0))["energy"], e0, atol=1e-10)
    perm = np.random.default_rng(0).permutation(5)
    sp = {"pos": s["pos"][perm], "atomic_numbers": [s["atomic_numbers"][k] for k in perm]}
    assert torch.allclose(model(structure_to_graph(sp, 6.0))["energy"], e0, atol=1e-10)


@pytest.mark.parametrize("kw", [{}, {"input_featurization": "mpnn", "readout": "pmlp", "hard_cutoff": 3.5}])
def test_forces_are_minus_gradient_and_rotate(kw):
    model = ForceStressOutput(_small(**kw)).eval()
    s = _structure(4, seed=3)
    g = structure_to_graph(s, 6.0)
    out = model(g)
    h, fd = 1e-6, torch.zeros(4, 3)
    for a in range(4):
        for c in range(3):
            ep = dict(s, pos=s["pos"].copy())
            em = dict(s, pos=s["pos"].copy())
            ep["pos"][a, c] += h
            em["pos"][a, c] -= h
            e_p = model(structure_to_graph(ep, 6.0))["energy"]
            e_m = model(structure_to_graph(em, 6.0))["energy"]
            fd[a, c] = -(e_p - e_m) / (2 * h)
    assert torch.allclose(out["forces"], fd, atol=1e-6 * max(1.0, float(out["forces"].abs().max())))
    R = _rotation(5)
    out_r = model(structure_to_graph(dict(s, pos=s["pos"] @ R.numpy().T), 6.0))
    assert torch.allclose(out_r["forces"], out["forces"] @ R.T, atol=1e-10)


def test_second_derivatives_for_force_training():
    model = _small()
    g = _graph(n=4)
    pos = g.pos.clone().requires_grad_(True)
    g2 = structure_to_graph({"pos": pos, "atomic_numbers": g.atomic_numbers}, 6.0)
    e = model(g2)["energy"].sum()
    (f,) = torch.autograd.grad(e, pos, create_graph=True)
    loss = (f ** 2).sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(x).all() for x in grads)


def test_self_pair_and_isolated_atom():
    model = _small().eval()
    lone = structure_to_graph({"pos": np.zeros((1, 3)), "atomic_numbers": [8]}, 6.0)
    out = ForceStressOutput(model)(lone)
    assert torch.isfinite(out["energy"]).all() and out["forces"].abs().max() == 0
    # an isolated atom sees its cutoff radius only through the self pair (mask at r = 0)
    with torch.no_grad():
        model.layers[0].cutoff.radius.add_(0.3)
    assert abs(float(model(lone)["energy"] - out["energy"])) > 1e-8


def test_batching_and_bias_per_structure():
    model = _small().eval()
    graphs = [structure_to_graph(_structure(n, seed=n), 6.0) for n in (3, 5)]
    out = model(collate(graphs))
    for b, gr in enumerate(graphs):
        assert abs(float(out["energy"][b] - model(gr)["energy"][0])) < 1e-12
    assert torch.allclose(out["node_energy"].sum(), out["energy"].sum())


def test_periodic_stress():
    model = ForceStressOutput(_small(), compute_stress=True).eval()
    out = model(_graph(n=4, periodic=True, cell=4.0))
    assert out["stress"].shape == (1, 3, 3) and torch.isfinite(out["stress"]).all()


def test_float32_matches_float64_and_exact_constants():
    model = _small().eval()
    g = _graph()
    e64 = float(model(g)["energy"])
    m32 = _small().eval().float()
    g32 = structure_to_graph({"pos": g.pos.float(), "atomic_numbers": g.atomic_numbers}, 6.0)
    e32 = float(m32(g32)["energy"])
    assert abs(e32 - e64) < 1e-4 * max(1.0, abs(e64))
    back = m32.double()
    exact = clebsch_gordan_matrix(2, 2).flatten()
    cg = back.layers[0].cg
    start = cg.offsets[2 * (cg.l_max + 1) + 2]
    assert torch.equal(cg.coefficients[start:start + exact.numel()], exact)
    assert exact_float64_constants(back) == 0


# options

def test_defaults_and_paper_options():
    m = Cormorant()
    assert m.n_features == 10 and m.n_interactions == 4 and m.l_max == 3 and m.num_scalars == 200
    assert m.layers[1].vertex_mix[0].weight.shape == (10, 90, 2) and m.layers[0].edge_mix[0].weight.shape == (10, 26, 2)
    assert m.layers[1].edge_mix[3].weight.shape == (10, 66, 2) and m.readout.linear.weight.shape == (1, 400)
    assert float(m.layers[0].vertex_mix[0].weight.abs().max()) <= 10 / 30
    p = Cormorant(n_features=16, gain=5.0, fan="in_out", radial_pairing="frequencies")
    assert float(p.layers[1].vertex_mix[0].weight.abs().max()) <= 5 / (16 * 9 + 16)
    q = Cormorant(input_featurization="mpnn", readout="pmlp")
    assert q.embedding.mlp[0].weight.shape == (256, 30) and q.readout.atom[0].weight.shape == (256, 400)


def test_invalid_options():
    for kw, msg in (({"cutoff_types": ["sharp"]}, "cutoff_types"), ({"fan": "out"}, "fan"),
                    ({"input_featurization": "mlp"}, "input_featurization"), ({"readout": "sum"}, "readout"),
                    ({"l_max": 3, "sh_l_max": 2}, "sh_l_max")):
        with pytest.raises(ValueError, match=msg):
            Cormorant(**kw)
    with pytest.raises(ValueError, match="species"):
        _small(species=[1, 6])(_graph())


# deployment

@pytest.mark.parametrize("kw", [{}, {"input_featurization": "mpnn"}])
def test_scriptable_and_lammps_export(tmp_path, kw):
    from xnn.common.deploy import export_to_lammps

    model = _small(**kw).eval()
    g = _graph(n=4, periodic=True)
    scripted = torch.jit.script(model)
    args = (g.atomic_numbers, g.edge_index, g.edge_vectors())
    assert torch.allclose(scripted.node_energy(*args), model.node_energy(*args), rtol=1e-14, atol=1e-12)
    assert scripted.representation(*args).shape == (4, model.node_feature_dim)
    path = str(tmp_path / "cormorant_lammps.pt")
    export_to_lammps(model, 6.0, path)
    exported = torch.jit.load(path)
    ref = ForceStressOutput(model)(g)
    for _ in range(4):                                     # TorchScript optimizes the later calls
        out = exported(g.pos, g.edge_index, g.cell_shifts, g.atomic_numbers, g.cell[0])
        assert abs(float(out["total_energy"]) - float(ref["energy"])) < 1e-10
        assert (out["forces"] - ref["forces"].detach()).abs().max() < 1e-10


def test_products_of_the_export_equal_the_eager_ones():
    from unittest import mock

    from xnn.gnn.models.cormorant import _matmul, _times

    generator = torch.Generator().manual_seed(0)
    a, b = (torch.randn(3, 4, 4, dtype=torch.complex128, generator=generator) for _ in range(2))
    pairs = [(_times, a, b), (_times, a, b.real), (_matmul, a, b)]
    eager = [f(x, y) for f, x, y in pairs]
    with mock.patch("torch.jit.is_scripting", return_value=True):
        for (f, x, y), expected in zip(pairs, eager):
            assert torch.allclose(f(x, y), expected, rtol=1e-14, atol=1e-14)


def test_pmlp_readout_has_no_per_atom_energy():
    model = _small(readout="pmlp").eval()
    g = _graph()
    with pytest.raises(RuntimeError, match="pmlp"):
        model.node_energy(g.atomic_numbers, g.edge_index, g.edge_vectors())
    out = ForceStressOutput(model)(collate([g, _graph(seed=4)]))
    assert out["energy"].shape == (2,) and "node_energy" not in out


def test_energy_standardization_and_reference_energies():
    assert float(Cormorant(atomic_energies=[-0.5, -37.8, -54.6, -75.0, -99.7]).atom_ref.weight[6, 0]) == -37.8
    model = _small()
    model.set_atomic_energies([1, 6, 7, 8], [-0.5, -37.8, -54.6, -75.0])
    g = _graph()
    e = float(model(g)["energy"])
    model.set_energy_scale_shift(2.0, 0.25)
    ref = float(model.atom_ref(g.atomic_numbers).sum())
    assert float(model(g)["energy"]) == pytest.approx(2 * (e - ref) + ref + 0.25 * 5, abs=1e-10)
    with pytest.raises(ValueError, match="atomic energies"):
        model.set_atomic_energies([1, 6], [0.0])


# configuration

def test_from_config_extras():
    cfg = from_dict({"model": {
        "name": "cormorant", "cutoff": 5.0, "n_features": 4, "n_interactions": 2,
        "extra": {"l_max": 2, "sh_l_max": 2, "max_frequency": 2, "max_power": 1, "radial_pairing": "frequencies",
                  "cutoff_types": "soft", "soft_cutoff": 2.0, "soft_width": 0.3, "hard_cutoff": 2.5,
                  "charge_power": 1, "charge_scale": 10.0, "gain": 2.0, "fan": "in_out",
                  "input_featurization": "mpnn", "readout": "pmlp",
                  "hidden": 16, "pmlp_features": 8, "activation": "silu", "energy_shift": -1.0,
                  "energy_scale": 0.5, "species": [1, 6, 8], "atomic_energies": [-0.5, -37.8, -75.0]}}})
    m = build_model(cfg.model)
    assert m.cutoff == 5.0 and m.l_max == 2 and m.charge_scale == 10.0 and m.cutoff_types == ["soft"]
    assert m.layers[0].radial.pairing == "frequencies" and m.layers[0].cutoff.hard == 0.0
    assert m.embedding.hard == 2.5 and m.embedding.soft == 2.0 and m.readout.atom[2].weight.shape == (8, 16)
    assert float(m.atom_ref.weight[8, 0]) == pytest.approx(-75.0)
    assert m(_graph(n=3))["energy"].shape == (1,)


def test_shipped_config_is_the_defaults():
    """configs/model/cormorant.yaml lists every option at the constructor's default."""
    import yaml

    path = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "model", "cormorant.yaml")
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    m = build_model(from_dict({"model": raw}).model)
    d = Cormorant()
    assert set(m.state_dict()) == set(d.state_dict())
    assert all(m.state_dict()[k].shape == v.shape for k, v in d.state_dict().items())
    assert m.cutoff == d.cutoff and m.charge_scale == d.charge_scale and m.cutoff_types == d.cutoff_types


def test_reference_key_translation():
    cfg = from_dict({"model": {"name": "cormorant", "num_cg_levels": 2, "num_channels": 6, "maxl": 2, "max_sh": 2,
                               "level_gain": 3.0, "soft_cut_rad": 1.5, "soft_cut_width": 0.1, "hard_cut_rad": 2.0,
                               "cutoff_type": ["learn", "hard"], "input": "mpnn", "top": "pmlp"}})
    assert cfg.model.n_interactions == 2 and cfg.model.n_features == 6
    m = build_model(cfg.model)
    assert m.l_max == 2 and m.layers[0].cutoff.hard == 2.0 and m.input_featurization == "mpnn"
    assert m.readout_type == "pmlp" and float(m.layers[0].cutoff.radius[0]) == pytest.approx(1.5)


# fidelity to the authors' code (optional)

def _fidelity(dtype):
    import subprocess
    import sys

    from cormorant_fidelity import reference_available

    if not reference_available():
        pytest.skip("the Cormorant reference code is not installed")
    script = os.path.join(os.path.dirname(__file__), "cormorant_fidelity.py")
    res = subprocess.run([sys.executable, script, dtype], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    return float(res.stdout.strip().splitlines()[-1])


def test_fidelity_vs_reference_float64():
    """Transplanted weights give the reference energies at the float64 floor (a layout or convention error
    would show as O(1)); forces agree with the reference's finite differences."""
    assert _fidelity("float64") < 1e-12


def test_fidelity_vs_reference_float32():
    """The same in float32, within 1e-5 or a few times the reference's own float32 error."""
    assert _fidelity("float32") <= 1.0


# fast path (the coupling kernel of the vertex networks)

FAST_VARIANTS = [{}, {"input_featurization": "mpnn", "readout": "pmlp"}, {"l_max": 1, "sh_l_max": 2}]


def _dense_couple(K, P, F, coupling):
    """The coupling map applied entry by entry from its tables (no Triton)."""
    sources = [K.permute(1, 0, 2), P, F]
    starts, _, out_off, out_stride, seg, off, _, w = (t.cpu().tolist() for t in coupling.tables(
        False, K.device, K.real.dtype))
    columns = []
    for j in range(len(out_off)):
        terms = [w[k] * sources[seg[k]][:, :, off[k]] for k in range(starts[j], starts[j + 1])]
        columns.append(torch.stack(terms).sum(0) if terms else torch.zeros_like(F[:, :, 0]))
    order = sorted(range(len(out_off) * coupling.n_channels),
                   key=lambda q: out_off[q // coupling.n_channels] + (q % coupling.n_channels) *
                   out_stride[q // coupling.n_channels])
    flat = torch.stack(columns, -1).transpose(1, 2).reshape(F.shape[0], -1)       # (N, (row, channel))
    return flat[:, order]


def _fast_outputs(model, graph, use_fast, training=False):
    model.set_use_fast(use_fast)
    out = ForceStressOutput(model, compute_stress=graph.cell is not None).train(training)(graph)
    assert all(layer.fast_active == use_fast for layer in model.layers)
    return {k: out[k].detach().double() for k in ("energy", "forces", "stress") if out.get(k) is not None}


def _training_gradients(model, graph, use_fast):
    """The weight gradients of an energy and force loss (forces with create_graph)."""
    model.set_use_fast(use_fast)
    model.zero_grad(set_to_none=True)
    out = ForceStressOutput(model).train()(graph)
    (out["energy"].pow(2).sum() + out["forces"].pow(2).sum()).backward()
    return {name: p.grad.detach().double().clone() for name, p in model.named_parameters() if p.grad is not None}


def _compare(ref, fast, tol):
    assert ref.keys() == fast.keys()
    for key, r in ref.items():
        err = (fast[key] - r).abs().max() / r.abs().max().clamp_min(1e-30)
        assert err < tol, (key, float(err))


@pytest.mark.parametrize("kw", FAST_VARIANTS)
def test_coupling_tables_give_the_reference(monkeypatch, kw):
    """The fast vertex network with the coupling map applied as a dense matrix is the reference."""
    import xnn.gnn.fast.cormorant as fast
    import xnn.gnn.models.cormorant as mod

    monkeypatch.setattr(fast, "supported", lambda device, dtype: True)
    import sys
    import types
    stub = types.ModuleType("xnn.gnn.fast.cormorant_kernels")
    stub.couple = _dense_couple
    monkeypatch.setitem(sys.modules, "xnn.gnn.fast.cormorant_kernels", stub)
    model = _small(**kw).eval()
    graph = collate([_graph(n=5, seed=1, periodic=True, cell=4.5), _graph(n=4, seed=2)])
    _compare(_fast_outputs(model, graph, False), _fast_outputs(model, graph, True), 1e-12)
    for layer in model.layers:
        assert layer.__dict__["_coupling"].n_out == sum(m.weight.shape[1] * (2 * L + 1)
                                                        for L, m in enumerate(layer.vertex_mix))
    assert mod.CGLayer.fast_supported(model.layers[0], torch.device("cpu"), torch.float64)


@pytest.fixture
def interpreted(monkeypatch):
    """The coupling kernel under Triton's interpreter (chosen by conftest.py on machines without CUDA), on CPU
    tensors, with the fast path offered on CPUs."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    pytest.importorskip("triton")
    import xnn.gnn.fast.cormorant as fast
    monkeypatch.setattr(fast, "supported", lambda device, dtype: True)


def test_fast_support_needs_cuda():
    from xnn.gnn.fast.cormorant import supported
    assert not supported(torch.device("cpu"), torch.float64)
    m = _small()
    m(_graph())
    assert not any(layer.fast_active for layer in m.layers)
    with pytest.raises(ValueError):
        m.set_use_fast("sometimes")


def _check_kernel_gradients(device, fast_mode=False):
    """The coupling map against its dense matrix, its first and second derivatives, and no atoms."""
    from xnn.gnn.fast.cormorant import CouplingMap
    from xnn.gnn.fast.cormorant_kernels import couple

    coupling = CouplingMap(3, 2, 1, 2)
    gen = torch.Generator().manual_seed(0)
    k1, k2, k3 = coupling.segment_sizes

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=gen).to(device).requires_grad_(True)

    K, P, F = rand(3, 5, k1), rand(5, 3, k2), rand(5, 3, k3)
    y = couple(K, P, F, coupling)
    dense = _dense_couple(*(t.detach().cpu() for t in (K, P, F)), coupling)
    assert torch.allclose(y.detach().cpu(), dense, atol=1e-13)
    assert torch.autograd.gradcheck(lambda *t: couple(*t, coupling), (K, P, F), fast_mode=fast_mode)
    assert torch.autograd.gradgradcheck(lambda *t: couple(*t, coupling), (K, P, F), fast_mode=fast_mode)
    assert couple(K[:, :0], P[:0], F[:0], coupling).shape == (0, coupling.n_out)


def test_fast_kernel_gradients_interpreted(interpreted):
    """The coupling kernel and its first and second derivatives under the Triton interpreter."""
    _check_kernel_gradients("cpu", fast_mode=True)


def test_fast_path_parity_interpreted(interpreted):
    """The whole model with the coupling kernel on a CPU (the interpreter) and the reference."""
    model = _small(n_interactions=1, l_max=1, sh_l_max=1).eval()
    graph = _graph(n=3, seed=1)
    _compare(_fast_outputs(model, graph, False), _fast_outputs(model, graph, True), 1e-12)


def test_fast_path_training_interpreted(interpreted):
    """Force training through the coupling kernel gives the reference's weight gradients (interpreter)."""
    model = _small(n_interactions=1, l_max=1, sh_l_max=1)
    graph = _graph(n=3, seed=3)
    _compare(_training_gradients(model, graph, False), _training_gradients(model, graph, True), 1e-11)


def _cuda_batch(dtype):
    batch = collate([_graph(n=12, seed=1, periodic=True, cell=5.0), _graph(n=8, seed=2)]).to("cuda")
    batch.pos = batch.pos.to(dtype)
    batch.cell = batch.cell.to(dtype)
    return batch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_fast_kernel_gradients():
    pytest.importorskip("triton")
    _check_kernel_gradients("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kw", FAST_VARIANTS)
def test_fast_path_parity(dtype, kw):
    """The coupling kernel gives the reference energies, forces and stress."""
    pytest.importorskip("triton")
    model = _small(n_features=8, n_interactions=3, l_max=3, sh_l_max=3, **{k: v for k, v in kw.items()
                                                                           if k not in ("l_max", "sh_l_max")})
    model = model.to("cuda", dtype).eval()
    batch = _cuda_batch(dtype)
    _compare(_fast_outputs(model, batch, False), _fast_outputs(model, batch, True),
             1e-11 if dtype == torch.float64 else 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fast_path_training(dtype):
    """Force training through the coupling kernel gives the reference's weight gradients."""
    pytest.importorskip("triton")
    model = _small(n_features=8, n_interactions=3, l_max=3, sh_l_max=3).to("cuda", dtype)
    ref = _training_gradients(model, _cuda_batch(dtype), False)
    fast = _training_gradients(model, _cuda_batch(dtype), True)
    _compare(ref, fast, 1e-10 if dtype == torch.float64 else 1e-3)


# captured evaluations (CUDA graphs)

def test_neighbor_slots_with_a_fixed_width():
    """A fixed width gives the automatic table padded with empty slots, or leaves out the neighbors beyond it."""
    from xnn.gnn.models.cormorant import neighbor_slots

    g = _graph(n=5, cutoff=6.0)
    src, dst, vec = g.edge_index[0], g.edge_index[1], g.edge_vectors()
    atoms, v, edge = neighbor_slots(src, dst, vec, 5)
    wide = neighbor_slots(src, dst, vec, 5, atoms.shape[1] + 2)
    assert torch.equal(wide[0][:, :atoms.shape[1]], atoms) and torch.equal(wide[1][:, :atoms.shape[1]], v)
    assert not wide[2][:, atoms.shape[1]:].any()
    narrow = neighbor_slots(src, dst, vec, 5, 3)
    assert narrow[0].shape == (5, 3) and torch.equal(narrow[1], v[:, :3]) and torch.equal(narrow[2], edge[:, :3])


def test_padded_inputs_give_the_ordinary_results():
    """On the CPU (no capture): a batch padded by the inert structure, with the planned table width, gives the
    ordinary energies and forces of the real atoms; the planner checks the elements and combines the plans of a
    training batch."""
    from xnn.common.deploy import GraphedEvaluation
    from xnn.common.train.graphed import combine

    model = _small(cutoff=4.0).eval()
    wrapped = ForceStressOutput(model).eval()
    graphed = GraphedEvaluation(wrapped, slack=8)
    for seed in (0, 1):
        g = structure_to_graph(_structure(4, seed), 4.0)
        padded = graphed._pad(g)
        assert padded.index_sizes["slots"] >= 4
        ref, out = wrapped(g), wrapped(padded)
        assert torch.allclose(out["energy"][:1], ref["energy"], rtol=0, atol=1e-12)
        assert torch.allclose(out["forces"][:4], ref["forces"], rtol=0, atol=1e-12)
    planner = model.index_planner()
    with pytest.raises(ValueError, match="species"):
        planner(structure_to_graph({"pos": np.zeros((1, 3)), "atomic_numbers": [9]}, 4.0))
    graphs = [structure_to_graph(_structure(n, n), 4.0) for n in (3, 5)]
    for gr in graphs:
        gr.index_plan = planner(gr)
    plan = combine(planner, graphs)
    assert planner.sizes(plan)["slots"] == max(planner.sizes(gr.index_plan)["slots"] for gr in graphs)
    assert planner.pad(plan, planner.sizes(plan), 0) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_graph_replays_equal_ordinary_evaluations(dtype):
    """Energies and forces along a sequence of inputs (the steps of a trajectory, a larger structure, which
    captures again, and a two-structure batch) equal the ordinary evaluation's."""
    from xnn.common.deploy import GraphedEvaluation

    model = _small(n_features=6, n_interactions=3, l_max=3, sh_l_max=3).to("cuda", dtype).eval()
    wrapped = ForceStressOutput(model).eval()
    graphed = GraphedEvaluation(wrapped, trial=0, max_ms=None)
    rng = np.random.default_rng(0)
    base = _structure(6, 0)
    inputs = [[{**base, "pos": base["pos"] + 0.02 * rng.standard_normal((6, 3))}] for _ in range(5)]
    inputs += [[_structure(9, 4)], [_structure(5, 6), _structure(4, 7)]]
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    captured = 0
    for structures in inputs:
        g = collate([structure_to_graph(s, model.cutoff) for s in structures]).to("cuda")
        g.pos = g.pos.to(dtype)
        ref = wrapped(g)
        out = graphed(g)
        captured += graphed.graph is not None
        for key in ("energy", "forces"):
            r = ref[key].detach()
            assert (out[key] - r).abs().max() <= tol * max(float(r.abs().max()), 1.0), key
    assert captured > 0
