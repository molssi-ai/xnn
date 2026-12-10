"""The stability check of SCF solutions (``scf_stability``): the orbital-Hessian products and their lowest
eigenvalue against autograd, saddle points followed to the lower solutions (closed and open shells), batches, forces,
the TorchScript export and the option."""
import inspect

import numpy as np
import pytest
import torch

from xnn.common.config import from_dict
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, build_model
from xnn.sqmnn.models import OM2, PM3, PM7, nddo, scf

TIGHT = {"tol_density": 1e-10, "tol_energy": 1e-11, "reuse_density": False}
WIDE = [[0.0, 0], [1.0, 80], [2.0, 25], [0.5, 40], [4.0, 80], [8.0, 150], [12.0, 200]]
# the first default start alone: from it planar AlH3 settles on a saddle point (the further default starts can reach
# either state there, depending on round-off)
FIRST = [[0.5, 4]]
# planar AlH3 whose SCF settles on a saddle point, and one of slightly shorter bonds where it does not
ALH3_SADDLE = ([13, 1, 1, 1], [[0.0, 0.0, 0.0], [-0.79265, 1.37291, 0.0], [-0.79265, -1.37291, 0.0],
                               [1.5853, 0.0, 0.0]])
ALH3 = ([13, 1, 1, 1], [[0.0, 0.0, 0.0], [1.5805, -0.00038, 0.0], [-0.79058, -1.36856, 0.0],
                        [-0.78992, 1.36894, 0.0]])
AL = ([13], [[0.0, 0.0, 0.0]])
WATER = ([8, 1, 1], [[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]])
VINYL = ([6, 6, 1, 1, 1], [[0.0, 0.0, 0.0], [1.315, 0.0, 0.01], [-0.56, 0.93, 0.0], [-0.55, -0.94, 0.02],
                           [2.02, 0.86, -0.01]])
CYANOACETYLENE = ([1, 6, 6, 6, 7], [[0.03, 0.0, -1.062], [0.0, 0.0, 0.0], [0.0, 0.01, 1.205], [0.0, 0.015, 2.58],
                                    [-0.02, 0.0, 3.74]])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _graph(system, mult=None, pos=None):
    z, p = system
    s = {"pos": torch.tensor(p if pos is None else pos, dtype=torch.float64), "atomic_numbers": np.asarray(z),
         "total_charge": 0.0}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    return structure_to_graph(s, 0.1)


def _heat(model, systems):
    with torch.no_grad():
        return model(collate([_graph(s) for s in systems]))["heat_of_formation"].detach()


def _captured(monkeypatch, model, system, mult=None):
    """The inputs of the model's first SCF run (as :func:`~xnn.sqmnn.models.scf.scf_solve` names them) and its
    result."""
    seen = {}
    solve = scf.scf_solve
    names = inspect.signature(solve).parameters

    def spy(*args, **kwargs):
        if not seen:                                # the first run: the whole batch
            seen.update(dict(zip(names, args)), **kwargs)
        return solve(*args, **kwargs)

    monkeypatch.setattr(scf, "scf_solve", spy)
    with torch.no_grad():
        model(collate([_graph(system, mult)]))
    monkeypatch.setattr(scf, "scf_solve", solve)
    return seen, model.last_scf


def _rotation_energy(seen, result, unrestricted):
    """The energy of the orbitals ``C exp(K - K^T)`` as a function of the rotations ``K`` (S, B, n, n)."""
    occupations = result.occupations
    pairs = scf.rotation_mask(result, unrestricted)

    def energy(K):
        K = torch.where(pairs, K, torch.zeros_like(K))
        C = result.orbitals @ torch.linalg.matrix_exp(K - K.transpose(-1, -2))
        P = scf.density(C, occupations, C.shape[-1])
        return scf._fock_energy(seen["layout"], seen["H"], seen["W1"], seen["W2"], P, unrestricted,
                                seen.get("bond_order"))[1].sum()

    return energy, pairs


def _bond_order_model():
    terms = {"C-C": [11.0, 0.9, 1.8, 1.0, 1.5], "C-N": [-8.0, 1.5, 3.0, 1.0, 1.5]}
    return PM7(yne_switch="off", bond_order_terms=terms, **TIGHT)


@pytest.mark.parametrize("case", ["closed", "open", "bond_order"])
def test_hessian_products_and_lowest_eigenvalue_match_autograd(monkeypatch, case):
    """The orbital-Hessian products are the autograd Hessian of the energy of the rotated orbitals (restricted,
    unrestricted, with the bond-order term), and the Davidson eigenvalue is the Hessian's lowest."""
    model, system, mult = {"closed": (PM3(**TIGHT), WATER, None), "open": (PM3(**TIGHT), VINYL, 2),
                           "bond_order": (_bond_order_model(), CYANOACETYLENE, None)}[case]
    seen, result = _captured(monkeypatch, model, system, mult)
    uhf = result.densities.shape[0] == 2
    if case == "bond_order":
        assert seen["bond_order"] is not None
    energy, pairs = _rotation_energy(seen, result, uhf)
    K0 = torch.zeros_like(result.orbitals)
    C, P = result.orbitals, result.densities
    F = scf._fock_energy(seen["layout"], seen["H"], seen["W1"], seen["W2"], P, uhf, seen.get("bond_order"))[0]
    F_mo = C.transpose(-1, -2) @ F @ C
    idx = pairs.reshape(-1).nonzero().squeeze(-1)

    def flat(k):
        return energy(torch.zeros(K0.numel()).index_copy(0, idx, k).reshape(K0.shape))

    lowest = float(torch.linalg.eigvalsh(torch.autograd.functional.hessian(flat, torch.zeros(idx.numel())))[0])
    gen = torch.Generator().manual_seed(0)
    n = K0.shape[-1]
    # the block of the occupied-virtual pairs, and the whole matrix
    for o, first in (scf.rotation_block(result, uhf), (n, 0)):
        block = pairs[..., :o, first:]
        args = (seen["layout"], seen["W1"], seen["W2"], C, F_mo, block, uhf, seen.get("bond_order"),
                scf.total_density(P))
        for _ in range(2):
            v = torch.where(pairs, torch.randn(K0.shape, generator=gen), torch.zeros_like(K0))
            _, ref = torch.autograd.functional.hvp(energy, K0, v)
            got = scf.hessian_product(*args, v[..., :o, first:], first)
            assert torch.allclose(got, torch.where(block, ref[..., :o, first:], torch.zeros_like(got)), rtol=0.0,
                                  atol=1e-8)
        theta, x = scf.lowest_rotation(*args, first, residual=1e-7)
        assert abs(float(theta[0]) - lowest) < 1e-6
        assert abs(float(scf._dot(x, x)[0]) - 1.0) < 1e-10


def test_saddle_points_are_followed_to_the_lower_solutions(monkeypatch):
    """The SCF of planar AlH3 from the first default start settles on a saddle point (a negative orbital-Hessian
    eigenvalue); the check reaches the ground state of the wide starts, a minimum, and leaves solutions without
    negative eigenvalues unchanged."""
    plain = _heat(PM3(scf_starts=FIRST, **TIGHT), [ALH3_SADDLE])
    wide = _heat(PM3(restart_gap=float("inf"), scf_starts=WIDE, **TIGHT), [ALH3_SADDLE])
    checked = _heat(PM3(scf_stability=True, scf_starts=FIRST, **TIGHT), [ALH3_SADDLE])
    assert float(plain[0] - wide[0]) > 150.0
    assert abs(float(checked[0] - wide[0])) < 1e-6
    minimum = _heat(PM3(**TIGHT), [ALH3])
    assert abs(float(_heat(PM3(scf_stability=True, **TIGHT), [ALH3])[0] - minimum[0])) < 1e-9
    seen, result = _captured(monkeypatch, PM3(scf_stability=True, **TIGHT), ALH3_SADDLE)
    F = scf._fock_energy(seen["layout"], seen["H"], seen["W1"], seen["W2"], result.densities, False, None)[0]
    C = result.orbitals
    o, first = scf.rotation_block(result, False)
    theta, _ = scf.lowest_rotation(seen["layout"], seen["W1"], seen["W2"], C, C.transpose(-1, -2) @ F @ C,
                                   scf.rotation_mask(result, False)[..., :o, first:], False, None,
                                   scf.total_density(result.densities), first)
    assert float(theta[0]) > 1.0


def test_open_shell_saddle_with_degenerate_orbitals():
    """The aluminium atom's default solution (a doublet with degenerate p orbitals, whose rotations among them are
    zero modes) is a saddle point; the check reaches the lower state."""
    plain = PM3(**TIGHT)
    with torch.no_grad():
        h0 = plain(_graph(AL, 2))["heat_of_formation"]
        h1 = PM3(scf_stability=True, **TIGHT)(_graph(AL, 2))["heat_of_formation"]
    assert float(h0 - h1) > 40.0


def test_unrestricted_closed_shells_break_spin_symmetry():
    """With ``unrestricted``, the equal-spin solution of stretched H2 is a saddle point; the check reaches the
    spin-polarized solution, and the restricted form stays restricted."""
    stretched = ([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    with torch.no_grad():
        plain = PM3(unrestricted=True, **TIGHT)
        h0 = float(plain(_graph(stretched, 1))["heat_of_formation"])
        checked = PM3(unrestricted=True, scf_stability=True, **TIGHT)
        h1 = float(checked(_graph(stretched, 1))["heat_of_formation"])
        P = checked.last_scf.densities
        restricted = PM3(scf_stability=True, **TIGHT)
        h2 = float(restricted(_graph(stretched, 1))["heat_of_formation"])
    assert h0 - h1 > 50.0 and float((P[0] - P[1]).abs().max()) > 0.9
    assert abs(h2 - h0) < 1e-6 and restricted.last_scf.densities.shape[0] == 1


def test_batches_and_short_subspaces_match_single_structures(monkeypatch):
    """A batch gets each structure's own result, also with a Davidson subspace short enough to restart."""
    systems = [ALH3_SADDLE, WATER, ALH3]
    model = PM3(scf_stability=True, **TIGHT)
    single = torch.cat([_heat(model, [s]) for s in systems])
    assert torch.allclose(_heat(model, systems), single, rtol=0.0, atol=1e-6)
    lowest = scf.lowest_rotation
    monkeypatch.setattr(scf, "lowest_rotation", lambda *a, **k: lowest(*a, subspace=3, **k))
    assert torch.allclose(_heat(model, systems), single, rtol=0.0, atol=1e-6)


def test_forces_of_the_followed_solution():
    """The forces of the followed solution are those of the same state reached by the wide starts."""
    g = _graph(ALH3_SADDLE)
    out = ForceStressOutput(PM3(scf_stability=True, **TIGHT))(g)
    ref = ForceStressOutput(PM3(restart_gap=float("inf"), scf_starts=WIDE, **TIGHT))(g)
    assert abs(float(out["energy"].sum() - ref["energy"].sum())) < 1e-8
    assert torch.allclose(out["forces"], ref["forces"], rtol=0.0, atol=1e-6)


def test_structures_without_rotations_or_line_steps(monkeypatch):
    """Structures without a virtual orbital, fractional occupations and an empty line search leave the result
    unchanged."""
    He = ([2], [[0.0, 0.0, 0.0]])
    assert float(_heat(PM3(scf_stability=True, **TIGHT), [He])) == float(_heat(PM3(**TIGHT), [He]))
    seen, result = _captured(monkeypatch, PM3(**TIGHT), WATER)
    occupations = result.occupations.clone()
    occupations[0, 0, 4] = 1.0
    occupations[0, 0, 5] = 1.0
    fractional = result._replace(occupations=occupations)
    assert not bool(scf.rotation_mask(fractional, False).any())
    assert scf.stabilize(seen["layout"], seen["H"], seen["W1"], seen["W2"], fractional, seen["n_alpha"],
                         seen["n_beta"], False, 300, 1e-9, 1e-10) is fractional
    # occupied orbitals out of aufbau order: the whole matrix is the block
    occupations = result.occupations.flip(-1)
    assert scf.rotation_block(result._replace(occupations=occupations), False) == (occupations.shape[-1], 0)
    plain = _heat(PM3(**TIGHT), [ALH3_SADDLE])
    stabilize = scf.stabilize
    monkeypatch.setattr(nddo, "stabilize", lambda *a, **k: stabilize(*a, steps=0, **k))
    assert float(_heat(PM3(scf_stability=True, **TIGHT), [ALH3_SADDLE])) == float(plain)


def test_each_start_is_followed_before_the_lowest_is_kept():
    """Every start's solution is followed before the lowest is kept, so further starts (a hot one, search starts)
    never give a higher solution."""
    checked = _heat(PM3(scf_stability=True, **TIGHT), [ALH3_SADDLE, VINYL])
    more = PM3(scf_stability=True, scf_starts=[[0.5, 4], [1.0, 80], [2.0, 25], [8.0, 10]], search_starts=2, **TIGHT)
    assert bool((_heat(more, [ALH3_SADDLE, VINYL]) <= checked + 1e-6).all())


def test_unconverged_runs_are_followed(monkeypatch):
    """A run stopped near a saddle point before it converged is followed from its last orbitals to the converged
    lower solution."""
    one = {"scf_starts": [[0.0, 0]], **TIGHT}
    followed = _heat(PM3(scf_stability=True, **one), [ALH3_SADDLE])
    run_scf = nddo.run_scf
    monkeypatch.setattr(nddo, "run_scf", lambda *a, **k: (lambda r: r._replace(
        converged=torch.zeros_like(r.converged)))(run_scf(*a, **k)))
    model = PM3(scf_stability=True, **one)
    assert abs(float(_heat(model, [ALH3_SADDLE]) - followed)) < 1e-6 and bool(model.last_scf.converged.all())


def test_warm_starts_continue_from_the_followed_solution(monkeypatch):
    """The check runs on cold starts only; a warm start at a nearby geometry continues from the followed solution."""
    tight = {k: v for k, v in TIGHT.items() if k != "reuse_density"}
    model = PM3(scf_stability=True, **tight)
    z, pos = ALH3_SADDLE
    moved = (z, (np.asarray(pos) + 0.002).tolist())
    cold = float(_heat(model, [ALH3_SADDLE]))
    calls = []
    stabilize = nddo.stabilize
    monkeypatch.setattr(nddo, "stabilize", lambda *a, **k: calls.append(1) or stabilize(*a, **k))
    warm = float(_heat(model, [moved]))
    assert not calls
    fresh = float(_heat(PM3(scf_stability=True, **TIGHT), [moved]))
    assert calls and abs(warm - fresh) < 1e-5 and abs(warm - cold) < 1.0


def test_descent_lowers_the_energy_or_leaves_the_orbitals(monkeypatch):
    """The descent steps lower the energy of rotated orbitals towards the minimum, stop at a stationary point, and
    leave the orbitals where no step lowers the energy."""
    seen, result = _captured(monkeypatch, PM3(**TIGHT), WATER)
    pairs = scf.rotation_mask(result, False)
    args = (seen["layout"], seen["H"], seen["W1"], seen["W2"])

    def energy(C):
        P = scf.density(C, result.occupations, C.shape[-1])
        return float(scf._fock_energy(*args, P, False, None)[1].sum())

    gen = torch.Generator().manual_seed(1)
    kick = torch.where(pairs, 0.1 * torch.randn(pairs.shape, generator=gen), torch.zeros(pairs.shape))
    C0 = scf._rotated(result.orbitals, kick)
    C1 = scf.descend(*args, C0, result.occupations, pairs, False, None, 10)
    assert energy(result.orbitals) <= energy(C1) < energy(C0)
    assert energy(C1) - energy(result.orbitals) < 1e-3 * (energy(C0) - energy(result.orbitals))
    assert torch.equal(scf.descend(*args, result.orbitals, result.occupations, pairs, False, None, 10),
                       result.orbitals)
    fock_energy = scf._fock_energy
    calls = []

    def higher(*a):
        F, e = fock_energy(*a)
        calls.append(1)
        return F, (e if len(calls) % 9 == 1 else e + 1.0)

    monkeypatch.setattr(scf, "_fock_energy", higher)
    assert torch.equal(scf.descend(*args, C0, result.occupations, pairs, False, None, 10), C0)


def test_stability_export(tmp_path):
    """The exported TorchScript potential with ``scf_stability`` gives the eager model's followed energy and
    forces, and its core run eagerly gives the same energies."""
    from xnn.common.deploy import export_torchscript_potential
    z, pos = ALH3_SADDLE
    model = PM3(scf_stability=True, tol_density=1e-10, tol_energy=1e-11).eval()
    path = export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / "m.pt"))
    scripted = torch.jit.load(path)
    eager = ForceStressOutput(PM3(scf_stability=True, **TIGHT)).eval()
    with torch.jit.optimized_execution(False):
        out = scripted(torch.tensor(pos), torch.tensor(z))
    ref = eager(_graph(ALH3_SADDLE))
    assert abs(float(out["energy"]) - float(ref["energy"].sum())) < 1e-8
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-6, rtol=0.0)
    core = model.export_core()
    _, node_energy, _ = core.node_features_energy_charges(
        torch.tensor(z), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 3)), torch.tensor(pos),
        torch.zeros((3, 3)), torch.zeros(3, dtype=torch.bool), 0.0, 1.0)
    assert abs(float(node_energy.sum()) - float(ref["energy"].sum())) < 1e-8


def test_omx_stability_and_export(tmp_path):
    """OM2 with ``unrestricted`` reaches the spin-polarized solution of stretched H2, and its TorchScript export
    and eager core give the same energy and forces."""
    from xnn.common.deploy import export_torchscript_potential
    z, pos = stretched = ([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    tight = {"tol_density": 1e-10, "tol_energy": 1e-11}
    with torch.no_grad():
        e0 = float(OM2(unrestricted=True, **tight)(_graph(stretched, 1))["energy"].sum())
    model = OM2(unrestricted=True, scf_stability=True, **tight).eval()
    ref = ForceStressOutput(OM2(unrestricted=True, scf_stability=True, **tight)).eval()(_graph(stretched, 1))
    assert e0 - float(ref["energy"].sum()) > 2.0
    scripted = torch.jit.load(export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / "m.pt")))
    with torch.jit.optimized_execution(False):
        out = scripted(torch.tensor(pos), torch.tensor(z))
    assert abs(float(out["energy"]) - float(ref["energy"].sum())) < 1e-8
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-6, rtol=0.0)
    _, node_energy, _ = model.export_core().node_features_energy_charges(
        torch.tensor(z), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 3)), torch.tensor(pos),
        torch.zeros((3, 3)), torch.zeros(3, dtype=torch.bool), 0.0, 1.0)
    assert abs(float(node_energy.detach().sum()) - float(ref["energy"].sum())) < 1e-8


def test_scf_stability_option():
    """The option builds from a config and is off by default, for PM3 to PM7 and the OMx methods."""
    assert not PM7().scf_stability and not OM2().scf_stability
    for name in ("pm3", "om2"):
        assert build_model(from_dict({"model": {"name": name, "scf_stability": True}}).model).scf_stability


def test_stability_check_of_a_spin_without_virtual_orbitals():
    """The check with the quasi-Newton rotations handles a spin whose orbitals are all occupied (the doublet Cl2-)
    and gives the heat of the Fock-matrix DIIS."""
    g = structure_to_graph({"pos": torch.tensor([[0.0, 0.0, 0.0], [2.65, 0.0, 0.0]], dtype=torch.float64),
                            "atomic_numbers": np.asarray([17, 17]), "total_charge": -1.0,
                            "spin_multiplicity": 2.0}, 0.1)
    heats = [float(PM3(scf_stability=True, scf_rotations=r, **TIGHT)(collate([g]))["heat_of_formation"].sum())
             for r in ("quasi_newton", "fock_diis")]
    assert abs(heats[0] - heats[1]) < 1e-6
