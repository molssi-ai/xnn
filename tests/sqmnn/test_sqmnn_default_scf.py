"""The default SCF convergence of the PM methods: MOPAC's default energy criterion, a density threshold that keeps the
forces close to a tightly converged SCF, the safeguards without a density threshold, tighter thresholds for Hessians,
and the round-off settings of the tests."""
import numpy as np
import pytest
import torch

from xnn.common.config import from_dict
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.registry import prepare_model
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models import OM2, PM3, PM6, PM6ORG, PM7, nddo

FORMAMIDE = ([[0.0, 0.42, 0.0], [1.22, 0.38, 0.0], [-0.76, -0.71, 0.0], [-0.52, 1.39, 0.0], [-1.77, -0.66, 0.0],
              [-0.29, -1.60, 0.0]], [6, 8, 7, 1, 1, 1])
WATER_DIMER = ([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49], [2.85, 0.1, 0.1], [3.3, 0.8, 0.55],
                [3.3, -0.7, 0.5]], [8, 1, 1, 8, 1, 1])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _graph(pos, z):
    return structure_to_graph({"pos": torch.tensor(pos), "atomic_numbers": np.asarray(z)}, 0.1)


@pytest.mark.default_scf
@pytest.mark.parametrize("cls", [PM3, PM6, PM6ORG, PM7])
def test_pm_defaults_follow_mopac(cls):
    """PM models converge by default to MOPAC's energy criterion (1e-4 kcal/mol) and a density change of 1e-5, 1e-4
    for closed shells (1e-5 for all with unrestricted or a given threshold)."""
    model = cls()
    assert model.tol_energy == pytest.approx(1e-4 / EV_TO_KCAL, rel=1e-15)
    assert (model.tol_density, model.closed_tol_density) == (1e-5, 1e-4)
    assert cls(unrestricted=True).closed_tol_density == 0.0 and cls(tol_density=1e-5).closed_tol_density == 0.0
    assert cls(tol_density="auto").closed_tol_density == 1e-4
    with pytest.raises(ValueError):
        cls(tol_density="tight")
    assert model._scf_tolerances() == (model.tol_density, model.tol_energy)
    assert model.scf_starts == "auto" and model.scf_rotations == "auto"
    tight = cls(tol_density=1e-9, tol_energy=1e-10)
    assert (tight.tol_density, tight.tol_energy) == (1e-9, 1e-10)


@pytest.mark.default_scf
def test_omx_convergence_unchanged():
    """The OMx methods keep converging to round-off by default."""
    model = OM2()
    assert (model.tol_density, model.tol_energy) == (1e-9, 1e-10)


@pytest.mark.default_scf
def test_config_records_the_scf_defaults():
    """A PM build from a config records the SCF thresholds it used, and given ones are kept."""
    _, cfg = prepare_model(from_dict({"model": {"name": "pm7"}}).model)
    assert cfg.extra["tol_density"] == "auto"
    assert cfg.extra["tol_energy"] == nddo.SCF_TOL_ENERGY
    assert cfg.extra["scf_starts"] == "auto" and cfg.extra["scf_rotations"] == "auto"
    model, cfg = prepare_model(from_dict({"model": {"name": "pm6", "tol_density": 1e-8, "tol_energy": 1e-9}}).model)
    assert (model.tol_density, model.tol_energy) == (1e-8, 1e-9)
    assert (cfg.extra["tol_density"], cfg.extra["tol_energy"]) == (1e-8, 1e-9)


@pytest.mark.default_scf
def test_hessians_converge_tightly():
    """With the density following the positions and gradients on, the SCF converges at least to round-off."""
    model = PM7()
    model.position_response = True
    with torch.enable_grad():
        assert model._scf_tolerances() == (nddo.TIGHT_TOL_DENSITY, nddo.TIGHT_TOL_ENERGY)
    with torch.no_grad():
        assert model._scf_tolerances() == (model.tol_density, model.tol_energy)
    tighter = PM7(tol_density=1e-12, tol_energy=1e-13, position_response=True)
    with torch.enable_grad():
        assert tighter._scf_tolerances() == (1e-12, 1e-13)


@pytest.mark.default_scf
@pytest.mark.parametrize("cls", [PM6, PM7])
def test_default_convergence_close_to_tight(cls):
    """Energies and forces at the default convergence stay within MOPAC's default criterion of the tight SCF,
    in no more iterations."""
    graph = collate([_graph(*FORMAMIDE), _graph(*WATER_DIMER)])
    results = {}
    for label, kw in (("default", {}), ("tight", {"tol_density": 1e-9, "tol_energy": 1e-10})):
        model = cls(reuse_density=False, **kw)
        out = ForceStressOutput(model)(graph)
        results[label] = (out["energy"].detach(), out["forces"].detach(), int(model.last_scf.iterations))
    (e, f, n), (e_t, f_t, n_t) = results["default"], results["tight"]
    assert n <= n_t
    assert (e - e_t).abs().max() * EV_TO_KCAL < 1e-4
    assert (f - f_t).abs().max() * EV_TO_KCAL < 0.02


def test_safeguards_keep_their_default_scale():
    """Without a density criterion the orbital gradient stays below 0.1 eV and a float32 SCF keeps the 1e-5 density
    change; finite criteria set both as given."""
    from xnn.sqmnn.models.scf import float32_tolerance
    from xnn.sqmnn.models.scf_host import DENSITY_GUARD, gradient_tolerance
    inf = float("inf")
    assert gradient_tolerance(inf, False) == pytest.approx(1e4 * DENSITY_GUARD) and DENSITY_GUARD == 1e-5
    assert gradient_tolerance(1e-9, False) == pytest.approx(1e-5) and gradient_tolerance(1e-4, False) == 1.0
    assert gradient_tolerance(inf, True) == pytest.approx(4e-4)
    H = torch.diag(torch.tensor([-20.0, 1.0]))
    assert float32_tolerance(H, inf) == DENSITY_GUARD and float32_tolerance(H, 1e-9) == pytest.approx(
        0.4 * 1.1920928955078125e-07 * 20.0)
    assert float32_tolerance(torch.zeros(0, 0), inf) == DENSITY_GUARD


@pytest.mark.default_scf
@pytest.mark.parametrize("host", [True, False])
def test_energy_criterion_alone_keeps_the_gradient_guard(monkeypatch, host):
    """Without a density threshold the SCF converges on the energy change, on the NumPy host loop and the PyTorch
    one, in the iterations of a loose density threshold (1e-4)."""
    from xnn.sqmnn.models import scf_host
    monkeypatch.setattr(scf_host, "fits", lambda H: host)
    graph = collate([_graph(*FORMAMIDE), _graph(*WATER_DIMER)])
    model = PM7(reuse_density=False, tol_density=float("inf"))
    model(graph)
    result = model.last_scf
    assert bool(result.converged.all())
    loose = PM7(reuse_density=False, tol_density=1e-4)
    loose(graph)
    assert loose.last_scf.iterations == result.iterations


@pytest.mark.default_scf
def test_default_convergence_exports(tmp_path):
    """The exported TorchScript potential at the default convergence, and without a density threshold, gives the
    eager model's energy and forces within MOPAC's default criterion."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = WATER_DIMER
    ref = ForceStressOutput(PM7(reuse_density=False, tol_density=1e-9, tol_energy=1e-10)).eval()(_graph(pos, z))
    for kw in ({}, {"tol_density": float("inf")}):
        model = PM7(reuse_density=False, **kw).eval()
        path = export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / f"m{len(kw)}.pt"))
        scripted = torch.jit.load(path)
        with torch.jit.optimized_execution(False):
            out = scripted(torch.tensor(pos), torch.tensor(z))
        assert abs(float(out["energy"]) - float(ref["energy"].sum())) * EV_TO_KCAL < 1e-4
        assert (out["forces"] - ref["forces"]).abs().max() * EV_TO_KCAL < 0.02


def test_loose_rows_mark_the_closed_shells():
    """The closed-shell density threshold holds for structures with as many electrons of each spin."""
    from xnn.sqmnn.models.scf import loose_rows
    H = torch.zeros(3, 2, 2)
    n_occ = torch.tensor([[3, 4, 2], [3, 3, 2]])
    assert loose_rows(n_occ, True, 0.0, H) is None
    assert loose_rows(n_occ, True, 1e-4, H).tolist() == [1e-4, 0.0, 1e-4]
    assert loose_rows(n_occ[:1], False, 1e-4, H).tolist() == [1e-4, 1e-4, 1e-4]


@pytest.mark.default_scf
@pytest.mark.parametrize("loop", ["host", "torch", "cpp"])
def test_closed_shells_stop_at_their_threshold(monkeypatch, loop):
    """Closed shells stop at the looser density threshold, open shells at 1e-5, on every loop, and a closed shell
    gives the result it gets alone in a batch with an open shell."""
    from xnn.common.models import cpu_extension
    from xnn.sqmnn.models import scf_cpp, scf_host
    monkeypatch.setattr(scf_host, "fits", lambda H: loop != "torch")
    if loop == "cpp":
        monkeypatch.setattr(cpu_extension, "_ENABLED", True)
        if not scf_cpp.available():
            pytest.skip("the C++ kernels do not build here")
    else:
        monkeypatch.setattr(scf_cpp, "supports", lambda layout, H: False)
    methyl = structure_to_graph({"pos": torch.tensor([[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.94, 0.0],
                                                      [-0.54, -0.94, 0.0]]),
                                 "atomic_numbers": np.asarray([6, 1, 1, 1]), "spin_multiplicity": 2.0}, 0.1)
    closed = collate([_graph(*FORMAMIDE)])
    iterations = {}
    for kw in ({}, {"tol_density": 1e-5}):
        model = PM7(reuse_density=False, **kw)
        alone = model(closed)["heat_of_formation"]
        iterations[len(kw)] = int(model.last_scf.iterations)
        mixed = model(collate([_graph(*FORMAMIDE), methyl]))["heat_of_formation"]
        torch.testing.assert_close(mixed[:1], alone, rtol=0.0, atol=1e-9)
        assert bool(model.last_scf.converged.all())
    assert iterations[0] <= iterations[1]


def test_hessians_have_no_closed_shell_threshold():
    """A Hessian converges every structure to the tight thresholds."""
    model = PM7(position_response=True)
    with torch.enable_grad():
        assert model._closed_tolerance() == 0.0
    with torch.no_grad():
        assert model._closed_tolerance() == model.closed_tol_density


@pytest.mark.parametrize("cls", [PM3, PM6ORG])
def test_annealed_start_reaches_the_plain_solution(cls):
    """The short annealing of the default first start converges to the solution of a plain aufbau start."""
    graph = collate([_graph(*FORMAMIDE), _graph(*WATER_DIMER)])
    energies = []
    for first in (nddo.SCF_STARTS[0], (0.0, 0)):
        model = cls(reuse_density=False, scf_starts=(first,) + nddo.SCF_STARTS[1:])
        energies.append(model(graph)["energy"])
        assert bool(model.last_scf.converged.all())
    torch.testing.assert_close(energies[0], energies[1], rtol=0.0, atol=1e-9)


def test_semiempirical_tests_converge_to_round_off():
    """Tests of the semiempirical package build PM models converged to round-off unless marked default_scf."""
    assert (nddo.SCF_TOL_DENSITY, nddo.SCF_TOL_ENERGY) == (nddo.TIGHT_TOL_DENSITY, nddo.TIGHT_TOL_ENERGY)
    assert nddo.SCF_TOL_DENSITY_CLOSED == nddo.TIGHT_TOL_DENSITY
    assert (PM7().tol_density, PM7().tol_energy) == (1e-9, 1e-10)
