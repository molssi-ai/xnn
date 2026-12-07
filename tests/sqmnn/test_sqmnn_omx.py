"""OM2, OM3, ODM2 and ODM3: registration, invariances, derivatives, open shells and parameter training."""
import numpy as np
import pytest
import torch

from xnn.common.config.schema import ModelConfig
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, build_model
from xnn.sqmnn.common import omx_tables
from xnn.sqmnn.models import ODM2, ODM3, OM2, OM3, omx
from xnn.sqmnn.models.omx import ALL_KEYS, HARTREE, _one_center_pattern, sp_dipole_length

WATER = ([8, 1, 1], [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
FORMALDEHYDE = ([6, 8, 1, 1], [[0.0, 0.0, 0.0], [0.02, 0.01, 1.21], [0.0, 0.94, -0.58], [0.03, -0.94, -0.56]])
FLUOROMETHANOL = ([6, 9, 8, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.38], [1.35, 0.0, -0.45], [-0.52, 0.9, -0.36],
                                       [-0.52, -0.9, -0.36], [1.7, 0.85, -0.1]])


def _graph(z, pos, charge=0.0, mult=None):
    s = {"pos": torch.as_tensor(np.asarray(pos, dtype=np.float64)), "atomic_numbers": np.asarray(z),
         "total_charge": float(charge)}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    return structure_to_graph(s, 0.1)


def _rotation(seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_registration_and_config():
    """The four methods are registered and read their options from a model config."""
    for name, cls in (("om2", OM2), ("om3", OM3), ("odm2", ODM2), ("odm3", ODM3)):
        model = build_model(ModelConfig(name=name, cutoff=0.1, extra={"trainable": ["beta_s"], "max_iter": 50}))
        assert isinstance(model, cls) and "beta_s" in model.params and model.max_iter == 50
    assert OM2().d3 is None and ODM2().d3 is not None and ODM3(dispersion=False).d3 is None
    assert OM3(dispersion={"s8": 0.5, "a1": 0.6, "a2": 3.0}).d3 is not None
    with pytest.raises(ValueError):
        OM2(dispersion=True)
    with pytest.raises(ValueError):
        OM2(dispersion={"s10": 1.0})
    with pytest.raises(ValueError):
        OM2(trainable=["nope"])
    with pytest.raises(ValueError):
        OM2(response="sometimes")
    assert not OM2(response="never")._use_response() and OM2(response="always")._use_response()
    with torch.no_grad():
        assert not OM2(response="always")._use_response()
    assert set(OM2(trainable=["all"]).params) == set(omx_tables.KEYS) | {"gss", "gsp", "gpp", "gp2", "hsp"}
    with pytest.raises(ValueError):
        OM2()(_graph([6, 17], [[0, 0, 0], [0, 0, 1.8]]))


def test_one_center_pattern():
    """The one-center integrals hold the five MNDO values and (pp'|pp') = (G_pp - G_p2) / 2."""
    pat = _one_center_pattern()
    g = np.array([1.0, 2.0, 7.0, 3.0, 5.0])
    W = np.einsum("g,gijkl->ijkl", g, pat)
    assert W[0, 0, 0, 0] == 1.0 and W[0, 0, 2, 2] == 2.0 and W[3, 3, 3, 3] == 7.0 and W[1, 1, 2, 2] == 3.0
    assert W[0, 1, 0, 1] == W[1, 0, 0, 1] == 5.0 and W[1, 2, 1, 2] == W[2, 1, 1, 2] == 2.0
    assert np.allclose(W, W.transpose(1, 0, 2, 3)) and np.allclose(W, W.transpose(2, 3, 0, 1))


def test_tables_are_held_in_double_precision():
    """The parameter and basis buffers hold the tabulated values exactly."""
    model = OM2()
    for z, (a, s, p) in omx_tables.BASIS.items():
        assert model.basis_table[0, z, :3].tolist() == list(a) and model.basis_table[1, z, :3].tolist() == list(s)
        assert model.basis_table[2, z, :len(p)].tolist() == list(p)
        assert model.element_table[:, z].tolist() == list(omx_tables.PARAMETERS["om2"][z] + omx_tables.ONE_CENTER[z])


def test_sp_dipole_length_of_one_primitive():
    """<s|x|p_x> of one normalized primitive of exponent a is 1 / (2 sqrt(a))."""
    a = torch.tensor([[0.8]], dtype=torch.float64)
    d = float(sp_dipole_length(a, torch.ones_like(a), torch.ones_like(a))[0])
    assert d == pytest.approx(1.0 / (2.0 * np.sqrt(0.8)), rel=1e-14)


@pytest.mark.parametrize("cls", [OM2, OM3, ODM2, ODM3])
def test_rotation_translation_invariance(cls):
    """Energies, charges and the dipole length do not depend on the frame."""
    z, pos = FLUOROMETHANOL
    model = cls(tol_density=1e-11, tol_energy=1e-11)
    a = model(_graph(z, pos))
    moved = np.asarray(pos) @ _rotation(3).T + np.array([1.0, -2.0, 0.5])
    b = model(_graph(z, moved))
    assert float(a["energy"][0]) == pytest.approx(float(b["energy"][0]), abs=1e-8)
    assert torch.allclose(a["charges"], b["charges"], atol=1e-8)
    assert float(a["dipole"].norm()) == pytest.approx(float(b["dipole"].norm()), abs=1e-8)
    assert bool(a["scf_converged"].all())
    assert float(a["charges"].sum()) == pytest.approx(0.0, abs=1e-10)


def test_om3_is_om2_without_second_order_terms():
    """OM2 with its second-order factors set to zero is OM3's Hamiltonian with OM2's other parameters."""
    z, pos = FORMALDEHYDE
    om2 = OM2(tol_density=1e-11, tol_energy=1e-11)
    for name in ("f2", "g2"):
        om2.element_table[ALL_KEYS.index(name)] = 0.0
    om2.second_order = False
    off = om2(_graph(z, pos))["energy"]
    om2.second_order = True
    on = om2(_graph(z, pos))["energy"]
    assert float(off[0]) == pytest.approx(float(on[0]), abs=1e-10)
    assert float(OM2()(_graph(z, pos))["energy"][0]) != pytest.approx(float(off[0]), abs=1e-3)


@pytest.mark.parametrize("cls", [OM2, ODM3])
def test_forces_match_finite_differences(cls):
    """Forces are the negative gradient of the energy (central differences, step 1e-5 Angstrom)."""
    z, pos = FORMALDEHYDE
    model = cls(tol_density=1e-12, tol_energy=1e-12)
    out = ForceStressOutput(model)(_graph(z, pos))
    forces = out["forces"].detach().numpy()
    h = 1e-5
    for atom, axis in ((0, 2), (1, 0), (3, 1)):
        e = []
        for sign in (1, -1):
            p = np.array(pos, dtype=np.float64)
            p[atom, axis] += sign * h
            e.append(float(model(_graph(z, p))["energy"][0]))
        assert forces[atom, axis] == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=2e-6)


def test_open_shells_charges_and_batches():
    """Open shells run unrestricted; a batch of open and closed shells gives each structure its own result."""
    model = OM2(tol_density=1e-11, tol_energy=1e-11)
    o2 = _graph([8, 8], [[0, 0, 0], [0, 0, 1.21]], mult=3)
    oh = _graph([8, 1], [[0, 0, 0], [0, 0, 0.97]], charge=-1)
    h2 = _graph([1, 1], [[0, 0, 0], [0, 0, 0.74]])
    single = [float(model(g)["energy"][0]) for g in (o2, oh, h2)]
    both = model(collate([o2, oh, h2]))
    assert np.allclose(both["energy"].detach().numpy(), single, atol=1e-8)
    assert float(both["charges"][2:4].sum()) == pytest.approx(-1.0, abs=1e-10)
    restricted = OM2(unrestricted=True, tol_density=1e-11, tol_energy=1e-11)(h2)
    assert float(restricted["energy"][0]) == pytest.approx(single[2], abs=1e-8)
    assert float(both["ionization_potential"][2]) > 10.0


def test_dispersion_and_energy_terms():
    """ODM2's energy is its SCF energy plus D3T; the SCF energy is electronic plus core-core."""
    z, pos = WATER
    out = ODM2()(_graph(z, pos))
    assert float(out["energy"][0]) == pytest.approx(float(out["scf_energy"][0] + out["dispersion_energy"][0]),
                                                    abs=1e-10)
    assert float(out["dispersion_energy"][0]) < 0.0
    assert float(out["scf_energy"][0]) == pytest.approx(
        float(out["electronic_energy"][0] + out["core_core_energy"][0]), abs=1e-10)
    assert float(out["node_energy"].sum()) == pytest.approx(float(out["energy"][0]), abs=1e-9)


def test_parameter_gradients_with_response():
    """Trained parameters get gradients of the energy and, with the density response, of the forces."""
    z, pos = WATER
    model = OM2(trainable=["beta_s", "f1", "gss"], tol_density=1e-11, tol_energy=1e-11).train()
    out = ForceStressOutput(model)(_graph(z, pos))
    loss = out["energy"].sum() + (out["forces"] ** 2).sum()
    loss.backward()
    for name in ("beta_s", "f1", "gss"):
        g = model.params[name].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g[[1, 8]].abs().sum()) > 0.0
    # the energy gradient matches a finite difference of the parameter
    model.eval()
    base = model.params["beta_s"].detach().clone()
    h = 1e-4
    vals = []
    for sign in (1, -1):
        with torch.no_grad():
            model.params["beta_s"].copy_(base)
            model.params["beta_s"][8] += sign * h
        vals.append(float(model(_graph(z, pos))["energy"][0]))
    with torch.no_grad():
        model.params["beta_s"].copy_(base)
    e = model(_graph(z, pos))["energy"].sum()
    (grad,) = torch.autograd.grad(e, model.params["beta_s"])
    assert float(grad[8]) == pytest.approx((vals[0] - vals[1]) / (2 * h), rel=1e-5)


def test_hydrogen_only_and_units():
    """A molecule of hydrogens only (one orbital per atom) is bound."""
    out = OM2(tol_density=1e-11)(_graph([1, 1], [[0, 0, 0], [0, 0, 0.74]]))
    assert float(out["energy"][0]) / HARTREE < -0.5 and bool(out["scf_converged"][0])
    assert float(out["dipole"].norm()) == pytest.approx(0.0, abs=1e-10)


def test_fidelity_vs_sparrow():
    """SCF energies equal those of SCINE Sparrow's OMx methods to round-off (float64 positions)."""
    from sqmnn_omx_fidelity import compare
    for row in compare():
        assert row["converged"] and abs(row["deviation"]) < 5e-13 * abs(row["reference"]), row


def test_fidelity_vs_sparrow_float32_positions():
    """With float32 positions the deviation from Sparrow is the rounding of the coordinates."""
    from sqmnn_omx_fidelity import compare
    for row in compare(torch.float32):
        assert row["converged"] and abs(row["deviation"]) < 1e-7 * abs(row["reference"]), row


def test_grouped_repulsion_equals_padded(monkeypatch):
    """Pairs evaluated by hydrogen/heavy groups give the energy and forces of one padded group."""
    from xnn.sqmnn.models import omx
    z, pos = FLUOROMETHANOL
    model = OM2(tol_density=1e-12, tol_energy=1e-12)
    padded = ForceStressOutput(model)(_graph(z, pos))
    monkeypatch.setattr(omx, "_ONE_GROUP_PAIRS", 0)
    grouped = ForceStressOutput(model)(_graph(z, pos))
    assert float(grouped["energy"][0]) == pytest.approx(float(padded["energy"][0]), abs=1e-11)
    assert torch.allclose(grouped["forces"], padded["forces"], atol=1e-10)


def test_sp_overlaps_match_shell_integrals():
    """The closed-form s/p overlaps equal the Obara-Saika shell integrals, valence and core."""
    from xnn.sqmnn.models.gaussian import primitive_norm, shell_pair_integrals
    from xnn.sqmnn.models.omx import _sp_overlaps, _sp_s_overlaps
    g = torch.Generator().manual_seed(0)
    ra, rb = torch.randn(5, 3, generator=g, dtype=torch.float64), torch.randn(5, 3, generator=g, dtype=torch.float64)
    aA, aB = 0.2 + torch.rand(5, 3, generator=g, dtype=torch.float64), 0.2 + torch.rand(5, 3, generator=g,
                                                                                       dtype=torch.float64)
    cs, cp, cb, cq = (torch.randn(5, 3, generator=g, dtype=torch.float64) for _ in range(4))

    def shell(c1, l1, c2, l2):
        return shell_pair_integrals(ra, rb, aA, c1, l1, aB, c2, l2, multipoles=False)[0]
    ref = torch.cat([torch.cat([shell(cs, 0, cb, 0), shell(cs, 0, cq, 1)], -1),
                     torch.cat([shell(cp, 1, cb, 0), shell(cp, 1, cq, 1)], -1)], -2)
    wA = (cs * primitive_norm(aA, 0), cp * primitive_norm(aA, 1))
    new = _sp_overlaps(rb - ra, aA, *wA, aB, cb * primitive_norm(aB, 0), cq * primitive_norm(aB, 1),
                       torch.eye(3, dtype=torch.float64))
    assert torch.allclose(new, ref, rtol=1e-13, atol=1e-15)
    core = _sp_s_overlaps(rb - ra, aA, *wA, aB, cb * primitive_norm(aB, 0))
    assert torch.allclose(core, ref[:, :, 0], rtol=1e-13, atol=1e-15)


def test_ase_calculator_and_checkpoint(tmp_path):
    """The model runs as an ASE calculator, and a saved model (trained parameters included) loads back."""
    from ase import Atoms

    from xnn.common.config import from_dict
    from xnn.common.deploy import XNNCalculator
    from xnn.common.models import from_pretrained, save_pretrained

    z, pos = WATER
    cfg = from_dict({"model": {"name": "odm2", "cutoff": 0.1, "extra": {"trainable": ["beta_s"]}}})
    model = build_model(cfg.model)
    with torch.no_grad():
        model.params["beta_s"][8] += 0.1
    atoms = Atoms(numbers=z, positions=pos)
    atoms.calc = XNNCalculator(ForceStressOutput(model).eval(), cutoff=model.cutoff)
    out = ForceStressOutput(model)(_graph(z, pos))
    assert abs(atoms.get_potential_energy() - float(out["energy"][0])) < 1e-8
    assert np.allclose(atoms.get_forces(), out["forces"].detach().numpy(), atol=1e-8)
    loaded = from_pretrained(save_pretrained(model, tmp_path / "odm2", config=cfg), wrap=False)
    assert float(loaded(_graph(z, pos))["energy"][0]) == pytest.approx(float(out["energy"][0]), abs=1e-9)


@pytest.mark.parametrize("cls, options", [(OM2, {}), (OM3, {}), (ODM2, {}), (OM2, {"trainable": ["f2"]})])
def test_torchscript_export_matches_eager(tmp_path, cls, options):
    """The exported TorchScript potential and its core called as plain Python give the eager model's energy,
    forces and charges, for neutral molecules, an anion and a radical."""
    from xnn.common.deploy import export_torchscript_potential
    from xnn.common.deploy.torchscript import build_neighbor_list_ts
    model = cls(tol_density=1e-11, tol_energy=1e-11, **options)
    if options:
        with torch.no_grad():
            model.params["f2"][6] += 0.05
    eager = ForceStressOutput(model).eval()
    core = model.export_core()
    zero, no = torch.zeros(3, 3, dtype=torch.float64), torch.zeros(3, dtype=torch.bool)
    empty = torch.zeros(2, 0, dtype=torch.long)
    hydroxide = ([8, 1], [[0.0, 0.0, 0.0], [0.0, 0.1, 0.97]])
    methyl = ([6, 1, 1, 1], [[0.0, 0.0, 0.0], [1.08, 0.0, 0.02], [-0.54, 0.93, -0.01], [-0.54, -0.93, 0.03]])
    for (z, pos), charge, mult in ((FORMALDEHYDE, 0.0, None), (FLUOROMETHANOL, 0.0, 1.0), (hydroxide, -1.0, None),
                                   (methyl, 0.0, 2.0)):
        ref = eager(collate([_graph(z, pos, charge=charge, mult=mult)]))
        zt, p = torch.tensor(z), torch.as_tensor(np.asarray(pos, dtype=np.float64))
        _, node, q = core.node_features_energy_charges(zt, empty, p[:0], p, zero, no, charge,
                                                        0.0 if mult is None else mult)
        assert float(node.sum()) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
        torch.testing.assert_close(q, ref["charges"], rtol=0.0, atol=1e-9)
        path = export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / "m.pt"), total_charge=charge,
                                            spin_multiplicity=0.0 if mult is None else mult)
        scripted = torch.jit.load(path)
        with torch.jit.optimized_execution(False):
            out = scripted(p, zt)
            assert float(out["energy"]) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
            torch.testing.assert_close(out["forces"], ref["forces"], rtol=0.0, atol=1e-8)
            torch.testing.assert_close(out["charges"], ref["charges"], rtol=0.0, atol=1e-9)
    with torch.jit.optimized_execution(False):
        with pytest.raises(Exception, match="periodic"):
            scripted(p, zt, torch.eye(3, dtype=torch.float64) * 20.0, torch.tensor([True, True, False]))
        ei, cs = build_neighbor_list_ts(p, 10.0, zero, no)
        pair = scripted.forward_lammps(p, ei, cs, zt, zero)
    assert float(pair["energy"]) == pytest.approx(float(out["energy"]), abs=1e-9)
    with pytest.raises(ValueError, match="no parameters"):
        core.node_features_energy_charges(torch.tensor([14, 1]), empty, p[:0], p[:2], zero, no, 0.0, 0.0)
    with pytest.raises(ValueError, match="periodic"):
        core.node_features_energy_charges(zt, empty, p[:0], p, torch.eye(3, dtype=torch.float64) * 20.0,
                                          torch.ones(3, dtype=torch.bool), 0.0, 0.0)


def test_torchscript_export_grouped_repulsion(monkeypatch):
    """The export's pair integrals by hydrogen/heavy groups give the eager energy of one padded group."""
    from xnn.sqmnn.models import omx
    z, pos = FLUOROMETHANOL
    model = OM2(tol_density=1e-11, tol_energy=1e-11)
    ref = float(model(_graph(z, pos))["energy"][0])
    monkeypatch.setattr(omx, "_ONE_GROUP_PAIRS", 0)
    p = torch.as_tensor(np.asarray(pos, dtype=np.float64))
    _, node, _ = model.export_core().node_features_energy_charges(
        torch.tensor(z), torch.zeros(2, 0, dtype=torch.long), p[:0], p, torch.zeros(3, 3, dtype=torch.float64),
        torch.zeros(3, dtype=torch.bool), 0.0, 0.0)
    assert float(node.sum()) == pytest.approx(ref, abs=1e-9)


def test_isolated_atom_energies():
    """The hydrogen atom and the quartet nitrogen atom have the energy of the isolated atom (their heat of
    formation is the atom's own), and the reference energies of C, O and F follow Hund's rule."""
    from xnn.sqmnn.common import elements as el
    for z, mult in ((1, 2), (7, 4)):
        out = OM2(tol_density=1e-11, tol_energy=1e-11)(_graph([z], [[0.0, 0.0, 0.0]], mult=mult))
        assert float(out["atomization_energy"][0]) == pytest.approx(0.0, abs=1e-8)
        assert float(out["heat_of_formation"][0]) == pytest.approx(el.ATOM_HEAT[z], abs=1e-6)
    q = OM3()._element_quantities([6, 8, 9])
    for i, (ns, npe) in enumerate(((2, 2), (2, 4), (2, 5))):
        hpp = 0.5 * (q["gpp"][i] - q["gp2"][i])
        exchange = {2: -1.0, 4: -1.0, 5: 0.0}[npe]
        ref = (ns * q["uss"][i] + npe * q["upp"][i] + q["gss"][i] + ns * npe * q["gsp"][i] - npe * q["hsp"][i]
               + 0.5 * npe * (npe - 1) * q["gp2"][i] + exchange * hpp)
        assert float(q["eisol"][i]) == pytest.approx(float(ref), rel=1e-14)


def test_atomization_energy_and_heat_of_formation():
    """The atomization energy is the isolated atoms' energy minus the total energy; OM2 and OM3 add the atoms'
    heats of formation to its negative, ODM2 and ODM3 give no heat of formation."""
    from xnn.sqmnn.common import elements as el
    from xnn.sqmnn.models.omx import EV_TO_KCAL
    z, pos = FORMALDEHYDE
    for cls in (OM2, OM3, ODM2, ODM3):
        model = cls()
        out = model(collate([_graph(z, pos), _graph(*WATER)]))
        q = model._element_quantities(sorted(set(z)))
        eisol = {v: float(q["eisol"][i]) * HARTREE for i, v in enumerate(sorted(set(z)))}
        ref = sum(eisol[v] for v in z) - float(out["energy"][0])
        assert float(out["atomization_energy"][0]) == pytest.approx(ref, abs=1e-9)
        assert 9.0 < float(out["atomization_energy"][1]) < 10.6
        if model.heats_of_formation:
            heat = sum(el.ATOM_HEAT[v] for v in z) - ref * EV_TO_KCAL
            assert float(out["heat_of_formation"][0]) == pytest.approx(heat, abs=1e-7)
        else:
            assert "heat_of_formation" not in out


def test_fast_path_selection(monkeypatch):
    """The SCF graphs serve GPU batches on the fast path (by the policy's size under "auto"), never CPU batches."""
    from xnn.sqmnn.models import omx
    z, batch, cuda = torch.tensor([8, 1, 1, 1, 1]), torch.tensor([0, 0, 0, 1, 1]), torch.device("cuda")
    assert OM2(use_fast=True)._graph_cache(torch.device("cpu"), z, batch, 2) == (None, ())
    assert OM2(use_fast=False)._graph_cache(cuda, z, batch, 2) == (None, ())
    model = OM2(use_fast=True)
    assert model._graph_cache(cuda, z, batch, 2) == (model._scf_graphs, ((8, 1, 1, 1, 1), (0, 0, 0, 1, 1), 2))
    seen = []
    monkeypatch.setattr(omx.AUTO_POLICY, "decide", lambda device, dtype, n: seen.append(n) or n < 4)
    model = OM2().eval()
    assert model._graph_cache(cuda, z, batch, 2) == (None, ())
    assert model._graph_cache(cuda, z[3:], batch[3:], 1)[0] is model._scf_graphs and seen == [6, 2]
    with pytest.raises(ValueError, match="use_fast"):
        OM2(use_fast="sometimes")


def test_fast_path_plans_and_matrix_graphs(monkeypatch):
    """The fast path's plans and graph bookkeeping (graphs stood in for by the launched functions on the CPU) give
    the reference energies and forces, with the pair groups made once per composition and graphs of the matrix
    build and of the outputs."""
    from xnn.sqmnn.models import omx

    class Graph:
        def __init__(self, fn, inputs):
            self.fn, self.wants_second = fn, True

        def capture_second(self):
            self.wants_second = False
            return True

    monkeypatch.setattr(omx, "GraphedFunction", Graph)
    monkeypatch.setattr(omx, "replay", lambda graph, inputs: graph.fn(*inputs))
    syncs = iter([True] + [False] * 20)
    monkeypatch.setattr(omx, "synchronizes", lambda work: (work(), next(syncs))[1])
    monkeypatch.setattr(omx, "_ONE_GROUP_PAIRS", 0)
    ref = OM2(use_fast=False, tol_density=1e-11, tol_energy=1e-11)
    model = OM2(use_fast=True, tol_density=1e-11, tol_energy=1e-11)
    room = iter([True] * 12 + [False] * 40)
    monkeypatch.setattr(model._scf_graphs, "room", lambda: next(room))
    monkeypatch.setattr(model._scf_graphs, "charged", lambda work, owner=None: work())
    monkeypatch.setattr(model, "_graph_cache", lambda device, z, batch, n: (
        model._scf_graphs, omx._composition(z, batch) + (n,)))
    model._scf_graphs.capacity = 1
    for z, pos in (FLUOROMETHANOL, FORMALDEHYDE, FLUOROMETHANOL):
        expected = ForceStressOutput(ref)(_graph(z, pos))
        for _ in range(5):
            out = ForceStressOutput(model)(_graph(z, pos))
            assert float(out["energy"][0]) == pytest.approx(float(expected["energy"][0]), abs=1e-10)
            assert torch.allclose(out["forces"], expected["forces"], atol=1e-9)
        assert len(model._plans) == 1
    plan = next(iter(model._plans.values()))
    assert plan.uses == 5 and len(plan.groups) == 4 and sum(int(g.numel()) for g in plan.groups) == 15
    assert any(g is False for g in plan.graphs.values()) or any(isinstance(g, Graph) for g in plan.graphs.values())
    assert any(kind[0] == "outputs" and isinstance(g, Graph) for kind, g in plan.graphs.items())


def test_host_restarts_match_device_restarts(monkeypatch):
    """Further cold starts moved to the host (small batches on a GPU) give the open shell the same result."""
    from xnn.sqmnn.models import nddo
    methyl = ([6, 1, 1, 1], [[0.0, 0.0, 0.0], [1.08, 0.0, 0.02], [-0.54, 0.93, -0.01], [-0.54, -0.93, 0.03]])
    assert not nddo._host_restarts(torch.zeros(1, 7, 7, dtype=torch.float64), 2)
    with torch.no_grad():
        ref = OM2()(_graph(*methyl, mult=2.0))
        runs = []
        monkeypatch.setattr(nddo, "_host_restarts", lambda H, n: runs.append(n) or True)
        out = OM2()(_graph(*methyl, mult=2.0))
    assert runs == [2]
    torch.testing.assert_close(out["energy"], ref["energy"], rtol=0.0, atol=1e-10)
    torch.testing.assert_close(out["charges"], ref["charges"], rtol=0.0, atol=1e-10)


def test_on_device_keeps_layout_and_bond_order():
    """The device copy of a layout, its tensors and bond-order pairs keeps every value and flag."""
    from xnn.sqmnn.models.bond_order import BondOrder
    from xnn.sqmnn.models.nddo import _on_device, _result_on
    from xnn.sqmnn.models.scf import Layout, SCFResult
    layout = Layout(1, 5, 4, torch.zeros(2, dtype=torch.long), torch.tensor([[0, 1, 2, 3], [4, 5, 5, 5]]),
                    torch.tensor([0]), torch.tensor([1]), torch.ones(1, 5, dtype=torch.bool), 7)
    layout.padded_pairs = True
    bo = BondOrder(torch.tensor([0]), torch.tensor([1]), torch.tensor([0]), torch.arange(16), torch.arange(33),
                   torch.ones(1, 4, 4), torch.tensor([0.5]), torch.tensor([0.1]), torch.tensor([0.2]), 1, 5, 4, True)
    moved, tensors, bo2 = _on_device(torch.device("cpu"), layout, [torch.ones(3)], bo)
    assert (moved.n_struct, moved.n_basis, moved.k, moved.group_min_pairs) == (1, 5, 4, 7)
    assert moved.padded_pairs and not moved.fixed
    assert torch.equal(moved.ao, layout.ao) and torch.equal(tensors[0], torch.ones(3))
    assert all(torch.equal(a, b) for a, b in zip(bo2.tensors(), bo.tensors()))
    assert (bo2.n_struct, bo2.n_basis, bo2.k, bo2.masked) == (1, 5, 4, True)
    assert _on_device(torch.device("cpu"), layout, [], None)[2] is None
    z = torch.zeros(1, 1, 2, 2)
    r = _result_on(torch.device("cpu"), SCFResult(z, z, z[..., 0], z[..., 0], 3, torch.ones(1, dtype=torch.bool),
                                                   torch.zeros(1)))
    assert r.iterations == 3 and torch.equal(r.densities, z)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fermi_section_search_matches_bisection(dtype):
    """The section search for the Fermi level gives the occupations of a full bisection, holding the electrons."""
    from xnn.sqmnn.models.scf import _fermi_occupations_at
    gen = torch.Generator().manual_seed(3)
    eps = (8.0 * torch.randn(2, 3, 25, generator=gen, dtype=torch.float64)).sort(-1).values.to(dtype)
    n_occ = torch.tensor([[4, 12, 24], [1, 13, 7]])
    kt = torch.tensor([0.001, 1.0, 5.0], dtype=dtype)
    for weight in (1.0, 2.0):
        target = n_occ.to(dtype) * weight
        lo, hi = eps.amin(-1) - 50.0 * kt - 1.0, eps.amax(-1) + 50.0 * kt + 1.0
        for _ in range(100):
            mu = 0.5 * (lo + hi)
            more = (weight * torch.sigmoid((mu.unsqueeze(-1) - eps) / kt[None, :, None])).sum(-1) > target
            lo, hi = torch.where(more, lo, mu), torch.where(more, mu, hi)
        ref = weight * torch.sigmoid(((0.5 * (lo + hi)).unsqueeze(-1) - eps) / kt[None, :, None])
        occ = _fermi_occupations_at(eps, n_occ, weight, kt)
        torch.testing.assert_close(occ, ref, rtol=0.0, atol=1e-12 if dtype == torch.float64 else 1e-6)
        torch.testing.assert_close(occ.sum(-1), target, rtol=0.0, atol=1e-9 if dtype == torch.float64 else 1e-4)


def _build_inputs(model, graph):
    from xnn.sqmnn.common.elements import MAX_Z
    from xnn.sqmnn.models import omx
    from xnn.sqmnn.models.core import make_plan
    z = graph.atomic_numbers.long()
    uz = sorted(set(z.tolist()))
    q = model._element_quantities(uz)
    lookup = torch.full((MAX_Z + 1,), -1, dtype=torch.long)
    lookup[torch.tensor(uz)] = torch.arange(len(uz))
    ea, _, k, _, _, layout, has, valid = make_plan(z, graph.batch, graph.num_graphs, lookup, q["n_orb"], -1)
    return omx.omx_element_terms(q), layout, graph.pos.double() / omx.BOHR, ea, has, valid, k


@pytest.mark.parametrize("cls", [OM2, OM3, ODM2])
def test_host_build_matches_torch_build(cls):
    """The NumPy build gives the matrices of the PyTorch build, padded and in pair groups, for batches and H2."""
    from xnn.sqmnn.models import omx, omx_host
    water = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    big = (FLUOROMETHANOL[0] + water[0] + [8], FLUOROMETHANOL[1] + [[x, y + 2.9, zz] for x, y, zz in water[1]]
           + [[0.3, -2.7, 0.4]])
    shifted = [[1.03 * x + 3.1, 1.03 * y - 0.4, 1.03 * zz + 2.0] for x, y, zz in big[1]]
    graphs = [collate([_graph(*FLUOROMETHANOL)]), collate([_graph(*big), _graph(big[0], shifted)]),
              collate([_graph([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])])]
    model = cls(dispersion=False)
    c = omx.omx_constants(torch.device("cpu"), torch.float64)
    with torch.no_grad():
        for g in graphs:
            el, layout, pos, ea, has, valid, k = _build_inputs(model, g)
            for one_group in (omx._ONE_GROUP_PAIRS, 0):
                ref = omx.omx_pair_matrices(el, c, layout, pos, ea, has, valid, k, model.second_order, one_group)
                host = omx_host.pair_matrices(el, layout, pos, ea, has, valid, k, model.second_order, one_group)
                for a, b in zip(ref, host):
                    torch.testing.assert_close(b, a, rtol=1e-13, atol=1e-13 * float(a.abs().max()))


def test_host_build_in_forward(monkeypatch):
    """A cold-start energy built on the host gives the energies and charges of the PyTorch build."""
    from xnn.common.models import cpu_extension
    from xnn.sqmnn.models import omx_host
    monkeypatch.setattr(cpu_extension, "_ENABLED", False)
    ion = _graph(*FLUOROMETHANOL, charge=1.0, mult=2.0)
    graphs = [_graph(*FLUOROMETHANOL), collate([_graph(*FLUOROMETHANOL), ion])]
    used = []
    host_build = omx_host.pair_matrices
    monkeypatch.setattr(omx_host, "pair_matrices", lambda *a: used.append(1) or host_build(*a))
    for g in graphs:
        with torch.no_grad():
            monkeypatch.setattr(omx_host, "fits", lambda *a: True)
            host = OM2()(g)
            monkeypatch.setattr(omx_host, "fits", lambda *a: False)
            ref = OM2()(g)
        for key in ("energy", "charges", "homo_energy"):
            torch.testing.assert_close(host[key], ref[key], rtol=0.0, atol=1e-9)
    assert len(used) == 2


def test_host_build_gate(monkeypatch):
    """The host build takes CPU batches without gradients up to the pair bound of the thread count."""
    from xnn.sqmnn.models import omx_host
    pos = torch.zeros(3, 3)
    assert not omx_host.fits(pos, 10, True)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    assert omx_host.fits(pos, omx_host.HOST_BUILD_PAIRS, False)
    assert not omx_host.fits(pos, omx_host.HOST_BUILD_PAIRS + 1, False)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    assert omx_host.fits(pos, omx_host.HOST_BUILD_PAIRS_THREADED, False)
    assert not omx_host.fits(pos, omx_host.HOST_BUILD_PAIRS_THREADED + 1, False)
    with torch.no_grad():
        ref = OM2()(_graph(*FLUOROMETHANOL))
    monkeypatch.setattr(omx_host, "pair_matrices", None)               # a gradient build never reaches the host
    g = _graph(*FLUOROMETHANOL)
    g.pos.requires_grad_(True)
    out = OM2()(g)
    assert out["energy"].requires_grad
    torch.testing.assert_close(out["energy"].detach(), ref["energy"], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("ts", [[0.0, 0.3, 5.0, 11.99], [12.0, 30.0, 400.0], [0.01, 13.0, 2.5, 80.0]])
def test_host_boys_values(ts):
    """The host Boys functions follow the PyTorch ones below, above and across the table's limit."""
    from xnn.sqmnn.models import gaussian_coulomb as gc
    from xnn.sqmnn.models import omx_host
    t = torch.tensor(ts, dtype=torch.float64)
    table = gc._boys_table(4 + gc._TABLE_TERMS - 1, torch.float64, torch.device("cpu"))
    ref = gc._boys_values(t, 4, table)
    host = omx_host._boys(t.numpy(), 4, table.numpy())
    torch.testing.assert_close(torch.from_numpy(host), ref, rtol=1e-14, atol=1e-16)


def test_element_set_kept_while_no_parameter_gradient():
    """The element quantities of a batch are reused while no parameter gradient is taken and rebuilt after a
    change of a parameter; while parameter gradients are taken the trained ones are taken anew."""
    model = OM2(trainable=["beta_s"]).eval()
    g = _graph(*FLUOROMETHANOL)
    uz = [1, 6, 8, 9]
    with torch.no_grad():
        first = model(g)["energy"]
        q, kept = model._element_set(uz)
        assert model(g)["energy"].equal(first) and model._element_set(uz)[0] is q
        model.params["beta_s"].mul_(1.01)
        changed = model(g)["energy"]
        assert not changed.equal(first) and model._element_set(uz)[0] is not q
    out = model(g)
    assert out["energy"].requires_grad and torch.allclose(out["energy"], changed, rtol=0.0, atol=1e-10)
    q, extra = model._element_set(uz)
    assert q["beta_s"].requires_grad and not q["uss"].requires_grad and set(extra) == {"basis_terms", "d_sp"}
    sup = list(model.supported)
    sets = [[z for i, z in enumerate(sup) if mask >> i & 1] for mask in range(1, 2 ** len(sup))]
    assert len(sets) > 16
    with torch.no_grad():
        for uz in sets:
            model._element_set(uz)
    assert len(model._element_sets) <= 16


@pytest.mark.parametrize("trained", [["beta_s"], ["zeta", "beta_s"]])
def test_element_set_in_training_keeps_the_untrained_quantities(trained):
    """In training the quantities of the untrained parameters are kept across steps, and the basis terms where no
    trained parameter enters them; the parameter gradients of an energy and force loss after an update are those
    of a model without kept quantities."""
    model = OM2(trainable=trained).train()
    f = ForceStressOutput(model).train()
    g = _graph(*FLUOROMETHANOL)

    def grads():
        out = f(g)
        loss = out["energy"].square().sum() + out["forces"].square().sum()
        return torch.autograd.grad(loss, [model.params[name] for name in trained])
    first = grads()
    with torch.no_grad():
        model.params["beta_s"].mul_(1.01)
    kept = grads()
    assert len(model._element_sets) == 1
    model._element_sets.clear()
    fresh = grads()
    for a, b, c in zip(first, kept, fresh):
        assert not torch.equal(a, b) and torch.allclose(b, c, rtol=1e-12, atol=0.0)
    q, extra = model._element_set([1, 6, 8, 9])
    assert all(q[name].requires_grad for name in trained) and not q["gss"].requires_grad
    assert set(extra) == (set() if "zeta" in trained else {"basis_terms", "d_sp"})
    terms, ref = omx._terms(q, extra), omx.omx_element_terms(q)
    assert sorted(terms) == sorted(ref) and all(torch.equal(terms[name], ref[name]) for name in ref)
    assert terms["table"].requires_grad


@pytest.mark.parametrize("trainable", [[], ["beta_s"]])
def test_element_quantities_in_float64_for_a_float32_model(trainable):
    """A model whose tables and parameters were cast to float32 still takes its element quantities in float64,
    the dtype it computes in, and keeps the gradients of the trained parameters."""
    model = OM2(dispersion=False, trainable=trainable).to(torch.float32)
    q = model._element_quantities([1, 6, 8])
    assert all(v.dtype == torch.float64 for v in q.values() if v.is_floating_point())
    assert q["beta_s"].requires_grad == bool(trainable)


def test_graphed_block_without_room_for_second_derivatives(monkeypatch):
    """A graphed block replays its first-derivative graphs and drops the wish for second-derivative graphs when
    the graphs have no room left, keeping the eager path for those."""
    class Graph:
        def __init__(self, fn, inputs):
            self.fn, self.wants_second = fn, True

    monkeypatch.setattr(omx, "GraphedFunction", Graph)
    monkeypatch.setattr(omx, "replay", lambda graph, inputs: graph.fn(*inputs))
    monkeypatch.setattr(omx, "synchronizes", lambda work: (work(), False)[1])
    model = OM2(use_fast=True)
    room = iter([True, False])
    monkeypatch.setattr(model._scf_graphs, "room", lambda: next(room))
    monkeypatch.setattr(model._scf_graphs, "charged", lambda work, owner=None: work())
    plan = omx._Plan((), None)
    plan.uses = omx.CAPTURE_AFTER + 1
    x = torch.arange(3.0, dtype=torch.float64).requires_grad_(True)
    out = model._graphed(plan, ("block",), lambda v: (2.0 * v, v.sum()), [x])
    graph = plan.graphs[("block", True)]
    assert isinstance(graph, Graph) and not graph.wants_second
    assert torch.equal(out[0], 2.0 * x) and float(out[1]) == 3.0


@pytest.mark.parametrize("cls", [ODM2, ODM3])
def test_odm_d3_tables_are_float64_under_a_float32_default(cls):
    """ODM2 and ODM3 build their D3T tables in float64 whatever the default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ref = cls()
        torch.set_default_dtype(torch.float32)
        model = cls()
    finally:
        torch.set_default_dtype(previous)
    for (name, a), (_, b) in zip(model.d3.named_buffers(), ref.d3.named_buffers()):
        assert a.dtype == b.dtype and torch.equal(a, b), name
