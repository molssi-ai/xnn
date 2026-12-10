"""The quasi-Newton form of the rotated SCF iterations (``scf_rotations="quasi_newton"``): the solutions of the DIIS
on the Fock matrices on the PyTorch and host loops, for open shells, mixed batches, warm starts and the TorchScript
export, and the Pulay extrapolation of the rotations."""
import numpy as np
import pytest
import torch

from xnn.common.config import from_dict
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, build_model
from xnn.sqmnn.models import OM2, PM3, PM7, nddo, scf, scf_cpp, scf_host

TIGHT = {"tol_density": 1e-9, "tol_energy": 1e-10, "reuse_density": False}


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _alkane(n):
    """A zigzag n-alkane: positions (Angstrom) and atomic numbers."""
    pos, z = [], []
    for i in range(n):
        y = 0.43 if i % 2 else -0.43
        pos.append([1.26 * i, y, 0.0])
        z.append(6)
        for s in (1.0, -1.0):
            pos.append([1.26 * i, y + (0.51 if i % 2 else -0.51), 0.89 * s])
            z.append(1)
    pos += [[-1.07, -0.8, 0.0], [1.26 * (n - 1) + 1.07, 0.43 if (n - 1) % 2 else -0.43, 0.0]]
    z += [1, 1]
    return np.array(pos), z


def _graph(pos, z, charge=0.0, mult=None):
    s = {"pos": torch.tensor(pos), "atomic_numbers": np.asarray(z), "total_charge": float(charge)}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    return structure_to_graph(s, 0.1)


def _solve(monkeypatch, cls, graphs, mode, host, **options):
    """Energies and forces of the batch of ``graphs``, every basis rotating near convergence, on the host loop
    or the PyTorch one, and the count of quasi-Newton rotations."""
    calls = []
    rotation = scf.quasi_newton_rotation
    with monkeypatch.context() as m:
        m.setattr(scf, "PSEUDO_MIN_BASIS", 0)
        m.setattr(scf_host, "fits", lambda H: host)
        m.setattr(scf, "quasi_newton_rotation", lambda *a, **k: calls.append(1) or rotation(*a, **k))
        out = ForceStressOutput(cls(scf_rotations=mode, **{**TIGHT, **options}))(collate(graphs))
    return out, len(calls)


def _same(out, ref):
    assert torch.allclose(out["energy"], ref["energy"], rtol=0.0, atol=1e-8)
    assert torch.allclose(out["forces"], ref["forces"], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("cls", [PM3, PM7])
def test_quasi_newton_matches_fock_diis(monkeypatch, cls, host):
    """The quasi-Newton rotations converge to the solution of the Fock-matrix DIIS on both loops."""
    graphs = [_graph(*_alkane(12))]
    ref, n_ref = _solve(monkeypatch, cls, graphs, "fock_diis", host)
    out, n = _solve(monkeypatch, cls, graphs, "quasi_newton", host)
    assert n_ref == 0 and n > 2
    _same(out, ref)


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("charge, mult, unrestricted", [(1.0, 2.0, False), (0.0, None, True)])
def test_quasi_newton_open_shells(monkeypatch, host, charge, mult, unrestricted):
    """Unrestricted runs, with occupied counts that differ between the spins or not, reach the same solution."""
    graphs = [_graph(*_alkane(10), charge=charge, mult=mult)]
    ref, _ = _solve(monkeypatch, PM7, graphs, "fock_diis", host, unrestricted=unrestricted)
    out, n = _solve(monkeypatch, PM7, graphs, "quasi_newton", host, unrestricted=unrestricted)
    assert n > 2
    _same(out, ref)


@pytest.mark.parametrize("host", [False, True])
def test_quasi_newton_mixed_batch(monkeypatch, host):
    """A batch of molecules with different occupied counts (the masked form) gives each one's solution."""
    graphs = [_graph(*_alkane(9)), _graph(*_alkane(11))]
    ref, _ = _solve(monkeypatch, PM7, graphs, "fock_diis", host)
    out, n = _solve(monkeypatch, PM7, graphs, "quasi_newton", host)
    assert n > 2
    _same(out, ref)


class _Refused:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the C++ loop has no quasi-Newton form")


@pytest.mark.parametrize("host", [False, True])
def test_quasi_newton_batch_of_one_formula(monkeypatch, host):
    """Structures that share their occupied counts (one rotation block) and converge at different iterations get
    their own solutions and orthonormal orbitals that diagonalize their Fock matrices."""
    pos, z = _alkane(9)
    bent = pos + 0.05 * np.sin(np.arange(pos.size)).reshape(pos.shape)
    graphs = [_graph(pos, z), _graph(bent, z)]
    ref, _ = _solve(monkeypatch, PM7, graphs, "fock_diis", host)
    out, n = _solve(monkeypatch, PM7, graphs, "quasi_newton", host)
    assert n > 2
    _same(out, ref)


def test_quasi_newton_runs_on_the_host_loop_where_kernels_would(monkeypatch):
    """With the C++ kernels available the quasi-Newton iterations still run on the NumPy host loop."""
    monkeypatch.setattr(scf_cpp, "supports", lambda layout, H: True)
    monkeypatch.setattr(scf_cpp, "CppLoop", _Refused)
    out, n = _solve(monkeypatch, PM7, [_graph(*_alkane(8))], "quasi_newton", True)
    assert n > 2 and torch.isfinite(out["energy"]).all()


def test_first_start_anneals_per_structure(monkeypatch):
    """With the default starts on a CPU a large structure that takes the quasi-Newton rotations anneals its first
    start over two iterations and smaller ones over four, in a batch as alone, with the heats they get alone."""
    small, mid, large = _graph(*_alkane(2)), _graph(*_alkane(19)), _graph(*_alkane(25))   # 14, 116, 152 functions
    first = []
    run = nddo.run_scf
    def spy(*args, **kwargs):
        if not first or first[-1] is None:
            schedule = kwargs.get("schedule")
            first.append(kwargs["smear_steps"] if schedule is None else schedule[1].tolist())
        return run(*args, **kwargs)
    monkeypatch.setattr(nddo, "run_scf", spy)
    heats = []
    for graphs in ([small], [mid], [large], [small, mid, large]):
        first.append(None)
        heats.append(ForceStressOutput(PM7(**TIGHT))(collate(graphs))["heat_of_formation"])
    assert [f for f in first if f is not None] == [4, 4, 2, [4, 4, 2]]
    assert torch.allclose(heats[3], torch.cat(heats[:3]), rtol=0.0, atol=1e-7)


class _Chosen(Exception):
    pass


def _chosen(*args, **kwargs):
    raise _Chosen


def test_kernels_still_run_below_the_rotations(monkeypatch):
    """With the quasi-Newton default on a CPU the C++ kernels still run molecules too small to rotate."""
    monkeypatch.setattr(scf_cpp, "supports", lambda layout, H: True)
    monkeypatch.setattr(scf_cpp, "CppLoop", _chosen)
    with pytest.raises(_Chosen):
        PM7(reuse_density=False)(collate([_graph(*_alkane(1))]))


def test_quasi_newton_warm_orbitals(monkeypatch):
    """A warm start that rotates the previous orbitals from its first iteration reaches the cold solution."""
    monkeypatch.setattr(scf, "WARM_ORBITALS", {"cpu": True, "cuda": True})
    monkeypatch.setattr(scf, "PSEUDO_MIN_BASIS", 0)
    monkeypatch.setattr(scf_host, "fits", lambda H: False)
    pos, z = _alkane(10)
    energies = []
    orbital_energies = scf.orbital_energies
    monkeypatch.setattr(scf, "orbital_energies", lambda F, C: energies.append(1) or orbital_energies(F, C))
    warm = PM7(scf_rotations="quasi_newton", tol_density=1e-9, tol_energy=1e-10)
    warm(collate([_graph(pos, z)]))
    moved = pos + 0.01 * np.cos(np.arange(pos.size)).reshape(pos.shape)
    out = warm(collate([_graph(moved, z)]))
    assert energies and warm.last_scf.iterations < 15
    ref = PM7(**TIGHT)(collate([_graph(moved, z)]))
    assert torch.allclose(out["energy"], ref["energy"], rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("mode, table", [("fock_diis", "PSEUDO_THRESHOLD"), ("quasi_newton", "QUASI_NEWTON_THRESHOLD")])
def test_rotation_threshold(monkeypatch, mode, table):
    """The quasi-Newton rotations start at their own density change by default."""
    seen = []
    solve = scf.scf_solve
    monkeypatch.setattr(scf, "scf_solve", lambda *a, **k: seen.append(a[15]) or solve(*a, **k))
    PM7(scf_rotations=mode, **TIGHT)(collate([_graph(*_alkane(4))]))
    assert seen and set(seen) == {getattr(scf, table)["cpu"]}
    assert scf.QUASI_NEWTON_THRESHOLD["cpu"] > scf.PSEUDO_THRESHOLD["cpu"]


def test_rotation_diis_steps():
    """The first two steps are plain, later ones Pulay's per structure, the history is capped and a failed
    solve takes the plain step."""
    torch.manual_seed(0)
    gap = [torch.rand(1, 3, 2, 4) + 1.0]
    G = [[torch.randn(1, 3, 2, 4)] for _ in range(4)]
    h = scf.RotationDIIS(2)
    h.reset_rows(torch.tensor([True, False, False]))     # nothing to restart before the first step
    assert not h.started()
    assert torch.equal(h.step(G[0], gap)[0], G[0][0] / gap[0])
    assert h.started()
    X1 = h.Xk[0].clone()
    assert torch.allclose(h.step(G[1], gap)[0], G[1][0] / gap[0])
    X2 = h.Xk[0].clone()
    K = h.step(G[2], gap)[0]
    for b in range(3):
        E = torch.stack([G[1][0][:, b].reshape(-1), G[2][0][:, b].reshape(-1)])
        y = torch.linalg.solve(E @ E.T, torch.ones(2, dtype=E.dtype))
        c = y / y.sum()
        target = c[0] * (X1[:, b] + G[1][0][:, b] / gap[0][:, b]) + c[1] * (X2[:, b] + G[2][0][:, b] / gap[0][:, b])
        assert torch.allclose(K[:, b], target - X2[:, b], atol=1e-10)
    X3 = h.Xk[0].clone()
    original = torch.linalg.solve_ex
    try:
        torch.linalg.solve_ex = lambda A, B: (torch.zeros_like(B), torch.ones(B.shape[0], dtype=torch.int32))
        K = h.step(G[3], gap)[0]
    finally:
        torch.linalg.solve_ex = original
    assert len(h.G) == 2
    assert torch.allclose(K, G[3][0] / gap[0]) and torch.allclose(h.Xk[0], X3 + K)
    h.reset()
    assert not h.started() and not h.G


def test_diagonalization_restarts_the_rotations(monkeypatch):
    """A diagonalization after quasi-Newton rotations clears their history and the Fock-matrix DIIS."""
    resets = []
    reset = scf.RotationDIIS.reset
    monkeypatch.setattr(scf.RotationDIIS, "reset", lambda self: resets.append(self.started()) or reset(self))
    flagged = scf.quasi_newton_rotation

    def near_degenerate(*args, **kwargs):
        C, flag, grad = flagged(*args, **kwargs)
        return C, torch.ones_like(flag), grad
    monkeypatch.setattr(scf, "quasi_newton_rotation", near_degenerate)
    for host in (False, True):
        resets.clear()
        with monkeypatch.context() as m:
            m.setattr(scf, "PSEUDO_MIN_BASIS", 0)
            m.setattr(scf_host, "fits", lambda H, host=host: host)
            out = PM7(scf_rotations="quasi_newton", **TIGHT)(collate([_graph(*_alkane(8))]))
        assert any(resets) and torch.isfinite(out["energy"]).all()


@pytest.mark.parametrize("options", [{"scf_rotations": "quasi_newton"}, {}])
def test_quasi_newton_export(tmp_path, options):
    """The exported TorchScript potential with the quasi-Newton rotations (given, or by default on a CPU) gives the
    eager model's energy and forces, cold and warm, and its core run eagerly gives the same energies."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = _alkane(28)
    model = PM7(tol_density=1e-9, tol_energy=1e-10, **options).eval()
    path = export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / "m.pt"))
    scripted = torch.jit.load(path)
    eager = ForceStressOutput(PM7(**TIGHT)).eval()
    with torch.jit.optimized_execution(False):
        for step in range(2):
            p = torch.tensor(pos + 0.01 * step)
            out = scripted(p, torch.tensor(z))
            ref = eager(_graph(p.numpy(), z))
            assert abs(float(out["energy"]) - float(ref["energy"].sum())) < 1e-8
            assert torch.allclose(out["forces"], ref["forces"], atol=1e-6, rtol=0.0)
    core = model.export_core()
    for step in range(2):
        p = torch.tensor(pos + 0.01 * step)
        _, node_energy, _ = core.node_features_energy_charges(
            torch.tensor(z), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 3)), p, torch.zeros((3, 3)),
            torch.zeros(3, dtype=torch.bool), 0.0, 1.0)
        ref = PM7(**TIGHT)(_graph(p.numpy(), z))["node_energy"].detach()
        # the atom energies are first order in the density's residual, their sum second order
        assert abs(float(node_energy.sum() - ref.sum())) < 1e-9
        assert torch.allclose(node_energy, ref, rtol=0.0, atol=1e-6)


def test_scf_rotations_option():
    """The option builds from a config, defaults to the quasi-Newton steps on a CPU and the Fock-matrix DIIS on a
    GPU (the OMx methods always the latter), and rejects unknown values."""
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    assert PM7().scf_rotations == "auto" and PM7()._quasi_newton(cpu) and not PM7()._quasi_newton(gpu)
    assert OM2().scf_rotations == "fock_diis" and not OM2()._quasi_newton(cpu)
    built = build_model(from_dict({"model": {"name": "pm7", "scf_rotations": "quasi_newton"}}).model)
    assert built.scf_rotations == "quasi_newton" and built._quasi_newton(gpu)
    assert not PM7(scf_rotations="fock_diis")._quasi_newton(cpu)
    with pytest.raises(ValueError, match="scf_rotations"):
        PM7(scf_rotations="newton")
    with pytest.raises(ValueError, match="scf_starts"):
        PM7(scf_starts="hot")
