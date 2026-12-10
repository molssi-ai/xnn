"""NDDO and OMx semiempirical methods (sqmnn): the SCF iterations in C++ (the optional CPU kernels).

The C++ loop computes what the NumPy host loop and the launched PyTorch loop compute, stage by stage and to
convergence: closed shells, an unrestricted open shell, batches whose structures converge apart, d orbitals, the
ghost atoms of a bucket, pairs grouped by orbital counts, bases on both sides of its matrix-product limits, float64
and float32, smeared iterations, orbital rotations and the bond-order term. Its stages run queued, one call of the
kernel per iteration; ``scf_solve`` selects it where the kernels are on and build, and the host loop otherwise.
"""
import functools
import types

import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, cpu_extension
from xnn.sqmnn.models import OM2, PM6, PM7, nddo, scf, scf_cpp, scf_host
from xnn.sqmnn.models.bond_order import fock_host

WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])
FORMAMIDE = (np.array([[0, 0.42, 0], [1.2, 0.5, 0.02], [-0.72, -0.73, 0], [-0.55, 1.36, 0.01],
                       [-1.73, -0.69, 0.05], [-0.27, -1.63, -0.03]]), [6, 8, 7, 1, 1, 1])
METHYL = (np.array([[0, 0, 0.02], [1.08, 0, 0], [-0.54, 0.94, 0.01], [-0.55, -0.93, 0]]), [6, 1, 1, 1])
H2S = (np.array([[0.0, 0.0, 0.1], [0.0, 0.97, -0.83], [0.03, -0.96, -0.84]]), [16, 1, 1])
CH3CL = (np.array([[0, 0, 0.0], [0, 0, 1.78], [1.03, 0, -0.36], [-0.52, 0.89, -0.37], [-0.51, -0.9, -0.35]]),
         [6, 17, 1, 1, 1])
CARBON = (np.zeros((1, 3)), [6])
# bond-order terms of the C-N bond of formamide: its bond index inside the window, and far below it
BOND_ORDER = {"window": {"C-N": [5.0, 0.9, 1.6]}, "plateau": {"C-N": [5.0, 3.0, 3.5]}}


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def cpp(monkeypatch):
    """The C++ kernels turned on (the tests are skipped where they do not build)."""
    monkeypatch.setattr(cpu_extension, "_ENABLED", True)
    if not scf_cpp.available():
        pytest.skip("the C++ kernels do not build here")


def _graph(pos, z, mult=None):
    s = {"pos": torch.as_tensor(np.asarray(pos, dtype=np.float64)), "atomic_numbers": np.asarray(z),
         "total_charge": 0.0}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    return structure_to_graph(s, 0.1)


def _row(system, count):
    """``count`` copies of a molecule in a row."""
    pos, z = system
    return np.concatenate([pos + np.array([4.0 * i, 0.3 * i, 0.1 * i]) for i in range(count)]), z * count


def _case(name):
    """The model and the batch of a named case."""
    cold = dict(reuse_density=False)
    return {
        "pm7-water": lambda: (PM7(**cold), _graph(*WATER)),
        "pm7-formamide": lambda: (PM7(**cold), _graph(*FORMAMIDE)),
        "om2-water": lambda: (OM2(), _graph(*WATER)),
        "om2-formamide": lambda: (OM2(), _graph(*FORMAMIDE)),
        "pm6-methyl": lambda: (PM6(unrestricted=True, **cold), _graph(*METHYL, mult=2.0)),
        "om2-methyl": lambda: (OM2(), _graph(*METHYL, mult=2.0)),
        "pm6-batch": lambda: (PM6(unrestricted=True, **cold), collate([_graph(*FORMAMIDE),
                                                                         _graph(*METHYL, mult=2.0)])),
        "om2-batch": lambda: (OM2(), collate([_graph(*WATER), _graph(*FORMAMIDE)])),
        "pm6-d": lambda: (PM6(**cold), collate([_graph(*CH3CL), _graph(*H2S), _graph(*WATER)])),
        "pm6-bucket": lambda: (PM6(**cold), collate([_graph(*FORMAMIDE), _graph(*WATER)])),
        "pm6-atom": lambda: (PM6(unrestricted=True, **cold), collate([_graph(*CARBON, mult=3.0), _graph(*WATER)])),
        "pm7-grouped": lambda: (PM7(**cold), _graph(*_row(FORMAMIDE, 5))),
        "om2-row": lambda: (OM2(), _graph(*_row(FORMAMIDE, 3))),
        "pm7-window": lambda: (PM7(yne_switch="off", bond_order_terms=BOND_ORDER["window"], **cold),
                               _graph(*FORMAMIDE)),
        "pm7-plateau": lambda: (PM7(yne_switch="off", bond_order_terms=BOND_ORDER["plateau"], **cold),
                                _graph(*FORMAMIDE)),
        "pm7-window-open": lambda: (PM7(unrestricted=True, yne_switch="off",
                                        bond_order_terms=BOND_ORDER["window"], **cold),
                                    collate([_graph(*FORMAMIDE), _graph(*METHYL, mult=2.0)])),
    }[name]()


@functools.lru_cache(maxsize=None)
def _inputs(name):
    """The inputs of the SCF of a case (its first run), the integrals packed: layout, core Hamiltonian, one- and
    two-center integrals, electrons of each spin, whether unrestricted, the initial density; and the pairs of
    the bond-order term (or ``None``)."""
    model, graph = _case(name)
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return scf.run_scf(*args, **kwargs)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(nddo, "run_scf", record)
        if name == "pm6-bucket":
            m.setitem(nddo.BUCKETS, "cpu", True)
        if name == "pm7-grouped":
            # pairs in groups whatever the thread count
            m.setattr(scf, "group_min_pairs", lambda device: 0)
        model(graph)
    args, kwargs = calls[0]
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = args[:8]
    return ((layout, H.detach(), scf.pack_one_center(W1.detach()), scf.pack_pairs(layout, W2.detach()), n_alpha,
             n_beta, uhf, guess), kwargs.get("bond_order"))


def _as(inputs, dtype):
    """The inputs of an SCF with the matrices in ``dtype``."""
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = inputs
    W1 = {key: w.to(dtype) for key, w in W1.items() if key != "closed"}
    W2 = [(ka, kb, maps, Wc.to(dtype), Wx.to(dtype)) for ka, kb, maps, Wc, Wx in W2]
    return layout, H.to(dtype), W1, W2, n_alpha, n_beta, uhf, guess.to(dtype)


def _loops(inputs, diis_size=8, bond_order=None):
    """The starting densities and the C++, NumPy and launched loops of an SCF."""
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = inputs
    P, n_occ, weight, filled, blocks = scf.scf_start(guess, n_alpha, n_beta, uhf, None)
    filled, blocks = scf._fixed_shapes(layout, H, filled, blocks)
    args = (layout, H, W1, W2, n_occ, weight, uhf, diis_size, filled, blocks)
    return (P, scf_cpp.CppLoop(*args, bond_order), scf_host.HostLoop(*args, bond_order),
            scf.SCFLoop(*args, False, bond_order))


def _solve(monkeypatch, inputs, path, smear=(0.0, 0), tol=(1e-10, 1e-11), min_basis=10 ** 6, bond_order=None):
    """``scf_solve`` on the C++ loop (``"cpp"``), the NumPy loop (``"host"``) or the launched one (``"torch"``),
    and the type of the loop it ran."""
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = inputs
    made = []
    solve = scf.solve_scf
    with monkeypatch.context() as m:
        m.setattr(cpu_extension, "_ENABLED", path == "cpp")
        if path == "torch":
            m.setattr(scf_host, "HOST_SCF_ELEMENTS", 0)
        m.setattr(scf, "solve_scf", lambda loop, *args: made.append(type(loop)) or solve(loop, *args))
        result = scf.scf_solve(layout, H, W1, W2, n_alpha, n_beta, uhf, guess, 300, tol[0], tol[1], 8, smear[0],
                               smear[1], None, 0.05, min_basis, None, None, bond_order)
    return result, made[0]


def _assert_same(got, ref, energy, density, orbital):
    """Two SCF results agree: relative energies, densities and orbital energies (eV) within the tolerances."""
    assert bool(got.converged.all()) and bool(ref.converged.all())
    assert got.electronic.dtype == ref.electronic.dtype
    assert float(((got.electronic - ref.electronic) / ref.electronic).abs().max()) < energy
    assert float((got.densities - ref.densities).abs().max()) < density
    assert float((got.energies - ref.energies).abs().max()) < orbital
    assert torch.equal(got.occupations, ref.occupations)


CASES = ["pm7-water", "pm7-formamide", "om2-water", "om2-formamide", "pm6-methyl", "om2-methyl", "pm6-batch",
         "om2-batch"]


@pytest.mark.parametrize("name", ["pm6-batch", "om2-batch", "om2-methyl", "pm7-grouped"])
def test_stages_match_host_and_launched_loops(cpp, name):
    """Every stage of the C++ loop (Fock matrices with DIIS past its ring, smeared and aufbau occupations,
    densities, changes, commit, orbital rotations) gives the numbers of the NumPy loop at round-off, and the
    launched loop's: batches with and without an open shell, an open shell alone, a basis above the limits of
    the plain matrix products."""
    inputs, _ = _inputs(name)
    P, loop, host, ref = _loops(inputs, diis_size=4)
    for lp in (loop, host, ref):
        lp.start(P)
        lp.settle(False, 1e-9, 1e-10)
    for it in range(8):
        for lp in (loop, host, ref):
            lp.fock_step()
            lp.diagonalize()
            lp.occupy(0.3 if it < 2 else 0.0)
        assert np.allclose(loop.Fx, host.Fx, rtol=0.0, atol=1e-9), it
        assert np.allclose(loop.P_new, host.P_new, rtol=0.0, atol=1e-10), it
        assert np.allclose(loop.occ_new, host.occ_new, rtol=0.0, atol=1e-11), it
        assert np.allclose(loop.e_old, host.e_old, rtol=1e-12, atol=0.0), it
        assert torch.allclose(torch.from_numpy(loop.Fx), ref.Fx, rtol=0.0, atol=1e-9), it
        assert torch.allclose(torch.from_numpy(loop.P_new), ref.P_new, rtol=0.0, atol=1e-9), it
        # the energy change carries the round-off of the energies
        for a, b, c in zip(loop.changes(), host.changes(), ref.changes()):
            assert a == pytest.approx(b, rel=1e-6, abs=1e-9) and a == pytest.approx(c, rel=1e-6, abs=1e-9), it
        for lp in (loop, host, ref):
            lp.commit()
        assert torch.allclose(loop.P, host.P, rtol=0.0, atol=1e-10) and torch.equal(loop.active, host.active)
        assert np.array_equal(loop.C.numpy(), loop.C_new) and np.array_equal(loop.occ, loop.occ_new)
        assert torch.allclose(loop.dG, host.dG, rtol=1e-6, atol=1e-9)
        assert torch.allclose(loop.dE, host.dE, rtol=1e-6, atol=1e-9)
        assert torch.allclose(loop.P, ref.P, rtol=0.0, atol=1e-9) and torch.equal(loop.active, ref.active)
    # orbital rotations of the previous orbitals
    for lp in (loop, host, ref):
        lp.fock_step()
        lp.rotate_step()
    assert np.allclose(loop.P_new, host.P_new, rtol=0.0, atol=1e-10)
    assert torch.allclose(torch.from_numpy(loop.P_new), ref.P_new, rtol=0.0, atol=1e-9)
    assert torch.equal(loop.flag, host.flag) and torch.equal(host.flag, ref.flag)
    for a, b in zip(loop.changes(), host.changes()):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("min_basis", [10 ** 6, 0])
@pytest.mark.parametrize("smear", [(0.0, 0), (2.0, 5)])
@pytest.mark.parametrize("name", CASES)
def test_scf_matches_host_and_launched_loops(cpp, monkeypatch, name, smear, min_basis):
    """The SCF in C++ takes the iterations of the NumPy loop and gives its energies, densities and orbital
    energies at round-off, and the launched loop's: PM6, PM7 and OM2, closed shells, an unrestricted open shell,
    batches of two structures; with and without smeared iterations, with full diagonalizations and with orbital
    rotations near convergence."""
    inputs, _ = _inputs(name)
    got, made = _solve(monkeypatch, inputs, "cpp", smear, min_basis=min_basis)
    host, made_host = _solve(monkeypatch, inputs, "host", smear, min_basis=min_basis)
    ref, made_ref = _solve(monkeypatch, inputs, "torch", smear, min_basis=min_basis)
    assert (made, made_host, made_ref) == (scf_cpp.CppLoop, scf_host.HostLoop, scf.SCFLoop)
    assert got.iterations == host.iterations and abs(got.iterations - ref.iterations) <= 2
    _assert_same(got, host, 1e-13, 1e-11, 1e-10)
    _assert_same(got, ref, 1e-13, 1e-11, 1e-10)


@pytest.mark.parametrize("name", ["pm7-water", "om2-formamide", "pm6-methyl", "om2-batch"])
def test_float32_matches_host_and_launched_loops(cpp, monkeypatch, name):
    """In float32 the stages of the C++ loop give the NumPy and launched loops' numbers at float32 round-off
    (which the extrapolations of the later iterations amplify, in each loop its own), and the SCF their
    solution within its tolerances."""
    inputs = _as(_inputs(name)[0], torch.float32)
    P, loop, host, ref = _loops(inputs)
    for lp in (loop, host, ref):
        lp.start(P)
        lp.settle(False, 1e-5, 1e-4)
    for it in range(4):
        for lp in (loop, host, ref):
            lp.fock_step()
            lp.diagonalize()
            lp.occupy(0.3 if it < 2 else 0.0)
            lp.commit()
        assert loop.P.dtype == loop.C.dtype == loop.dP.dtype == torch.float32
        scale = float(np.abs(host.Fx).max())
        matrix = 2e-6 if it == 0 else 1e-3
        assert np.allclose(loop.Fx, host.Fx, rtol=0.0, atol=matrix * scale), it
        assert torch.allclose(torch.from_numpy(loop.Fx), ref.Fx, rtol=0.0, atol=matrix * scale), it
        assert torch.allclose(loop.P, host.P, rtol=0.0, atol=2e-4), it
        assert torch.allclose(loop.P, ref.P, rtol=0.0, atol=2e-4), it
    got, made = _solve(monkeypatch, inputs, "cpp", tol=(1e-5, 1e-4))
    assert made is scf_cpp.CppLoop and got.densities.dtype == torch.float32
    for path in ("host", "torch"):
        _assert_same(got, _solve(monkeypatch, inputs, path, tol=(1e-5, 1e-4))[0], 5e-6, 2e-4, 5e-3)


@pytest.mark.parametrize("name", ["pm6-d", "pm6-bucket", "pm6-atom", "pm7-grouped", "om2-row"])
def test_scf_matches_on_other_layouts(cpp, monkeypatch, name):
    """The same agreement with d orbitals (atom blocks of nine), with the ghost atoms of a bucket, with a triplet
    atom (no pairs of its own) beside a molecule, with the pairs grouped by orbital counts in a basis above the
    limits of the plain matrix products (orbital rotations from the host's basis size on) and between those
    limits."""
    inputs, _ = _inputs(name)
    layout, H = inputs[0], inputs[1]
    assert {"pm6-d": layout.k == 9, "pm6-bucket": layout.fixed, "pm6-atom": layout.pair_a.shape[0] == 3,
            "pm7-grouped": not layout.padded_pairs and H.shape[-1] > 64, "om2-row": 28 < H.shape[-1] <= 56}[name]
    min_basis = scf._pseudo_min_basis(H)
    got, made = _solve(monkeypatch, inputs, "cpp", (2.0, 5), min_basis=min_basis)
    host, _ = _solve(monkeypatch, inputs, "host", (2.0, 5), min_basis=min_basis)
    ref, _ = _solve(monkeypatch, inputs, "torch", (2.0, 5), min_basis=min_basis)
    assert made is scf_cpp.CppLoop
    assert got.iterations == host.iterations and abs(got.iterations - ref.iterations) <= 2
    _assert_same(got, host, 1e-13, 1e-11, 1e-10)
    _assert_same(got, ref, 1e-13, 1e-11, 1e-10)


@pytest.mark.parametrize("name", ["pm7-window", "pm7-plateau", "pm7-window-open"])
def test_bond_order_term_matches_host_loop(cpp, monkeypatch, name):
    """With the bond-order term (its Fock matrices between the kernel's Fock matrices and their extrapolation,
    or its energy alone on a plateau of the step) the SCF in C++ is that of the NumPy loop, closed shell and
    unrestricted."""
    inputs, bond_order = _inputs(name)
    assert bond_order is not None
    got, made = _solve(monkeypatch, inputs, "cpp", bond_order=bond_order)
    host, _ = _solve(monkeypatch, inputs, "host", bond_order=bond_order)
    ref, _ = _solve(monkeypatch, inputs, "torch", bond_order=bond_order)
    assert made is scf_cpp.CppLoop and got.iterations == host.iterations
    _assert_same(got, host, 1e-13, 1e-11, 1e-10)
    _assert_same(got, ref, 1e-13, 1e-11, 1e-10)
    term = fock_host(bond_order, got.densities.sum(0))[0]
    assert (term is None) == (name == "pm7-plateau")


def test_converged_structures_keep_their_state(cpp):
    """In a batch a structure stops at its own convergence, as in the NumPy loop: the others go on with
    diagonalizations of their own, and a structure marked as stagnant takes a plain step."""
    inputs, _ = _inputs("om2-batch")
    P, loop, host, _ = _loops(inputs)
    for lp in (loop, host):
        lp.start(P)
        lp.settle(True, 1e-6, 1e-7)
    kept = None
    for _ in range(40):
        for lp in (loop, host):
            lp.fock_step()
            lp.diagonalize()
            lp.occupy()
            lp.commit()
        assert torch.equal(loop.active, host.active) and np.array_equal(loop.stuck, host.stuck)
        assert torch.allclose(loop.P, host.P, rtol=0.0, atol=1e-10)
        assert torch.allclose(loop.dP, host.dP, rtol=1e-6, atol=1e-12)
        if kept is None and bool(loop.active.any()) and not bool(loop.active.all()):
            first = int((~loop.active).nonzero()[0])
            kept = loop.P[:, first].clone()
        if not bool(loop.active.any()):
            break
    assert kept is not None and not bool(loop.active.any()) and torch.equal(loop.P[:, first], kept)
    # nothing moves once every structure stopped
    before = loop.P.clone()
    for lp in (loop, host):
        lp.fock_step()
        lp.diagonalize()
        lp.occupy()
        lp.commit()
    assert torch.equal(loop.P, before) and loop.changes() == host.changes() == [0.0, 0.0, 0.0]
    # a stagnant structure: its own Fock matrix in place of the extrapolation
    for lp in (loop, host):
        lp.start(P)
        for _ in range(3):
            lp.fock_step()
            lp.diagonalize()
            lp.occupy()
            lp.commit()
        lp.stuck[0] = True
        lp.fock_step()
    assert np.array_equal(loop.Fx[:, 0], loop.F[:, 0]) and not np.array_equal(loop.Fx[:, 1], loop.F[:, 1])
    assert np.allclose(loop.Fx, host.Fx, rtol=0.0, atol=1e-10)


def test_changes_keep_a_nan(cpp):
    """A Fock matrix that is not a number shows in the changes, as in the NumPy loop (no run converges on it)."""
    layout, H, *rest = _inputs("pm7-water")[0]
    H = H.clone()
    H[0, 1, 2] = float("nan")
    P, loop, host, _ = _loops((layout, H, *rest))
    for lp in (loop, host):
        lp.start(P)
        lp.settle(False, 1e-9, 1e-10)
        lp.fock_step()
    assert np.isnan(loop.changes()[2]) and np.isnan(host.changes()[2])
    assert bool(torch.isnan(loop.dG).all()) and bool(torch.isnan(loop.dE).all())


def test_stages_run_queued_in_one_call(cpp):
    """The stages called wait for :meth:`occupy` or a read of the state and run in order in one call of the
    kernel, so an iteration of the SCF is one call; a restart of the DIIS history and new tolerances run what
    waits first."""
    inputs, _ = _inputs("pm7-formamide")
    P, loop, host, _ = _loops(inputs)
    runs = []
    lib = loop._lib
    spied = {name: getattr(lib, name) for name in scf_cpp._FUNCTIONS}
    spied["run"] = lambda state, queue, kt: runs.append((queue, kt)) or lib.run(state, queue, kt)
    loop._lib = types.SimpleNamespace(**spied)
    fock, diagonalize, occupy, commit = scf_cpp._FOCK, scf_cpp._DIAGONALIZE, scf_cpp._OCCUPY, scf_cpp._COMMIT
    for lp in (loop, host):
        lp.start(P)
        lp.settle(False, 1e-9, 1e-10)
        lp.fock_step()
        lp.diagonalize()
    assert runs == []
    for lp in (loop, host):
        lp.occupy(0.5)
    assert runs == [(fock | diagonalize << 3 | occupy << 6, 0.5)]
    assert loop.changes() == pytest.approx(host.changes(), rel=1e-9) and len(runs) == 1
    for lp in (loop, host):
        lp.commit()
        lp.fock_step()
        lp.diagonalize()
        lp.occupy()
        lp.commit()
    assert runs[1:] == [(commit | fock << 3 | diagonalize << 6 | occupy << 9, 0.0)]
    # a read runs the commit that waits
    assert torch.allclose(loop.P, host.P, rtol=0.0, atol=1e-11) and runs[2:] == [(commit, 0.0)]
    for lp in (loop, host):
        lp.fock_step()
        lp.diis.reset()
        lp.fock_step()
        lp.settle(True, 1e-9, 1e-10)
    assert runs[3:] == [(fock, 0.0), (fock, 0.0)]
    assert np.allclose(loop.Fx, host.Fx, rtol=0.0, atol=1e-10) and np.array_equal(loop.settling, host.settling)
    # more stages than a queue holds
    for lp in (loop, host):
        for _ in range(20):
            lp.commit()
    assert runs[5:] == [(sum(commit << 3 * i for i in range(16)), 0.0)]
    assert torch.equal(loop.active, host.active) and len(runs) == 7
    assert not hasattr(loop, "missing")
    # the iterations of an SCF: one call each, and the last commit at the first read
    del runs[:]
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = inputs
    _, n_occ, weight, filled, blocks = scf.scf_start(guess, n_alpha, n_beta, uhf, None)
    loop.start(P)
    result = scf.solve_scf(loop, layout, H, W1, W2, n_occ, weight, uhf, 8, filled, blocks, 300, 1e-10, 1e-11, 0.0,
                           0, 0.0)
    assert bool(result.converged.all()) and len(runs) == result.iterations + 1


def test_scf_solve_selects_the_kernels_where_they_are_on(cpp, monkeypatch):
    """``scf_solve`` runs the C++ loop where the kernels are on, build and take the matrices (float32 and
    float64, atom blocks up to nine orbitals), the NumPy loop otherwise, and the launched loop where the host
    does not fit as before."""
    inputs, _ = _inputs("om2-formamide")
    layout, H = inputs[0], inputs[1]
    assert scf_cpp.supports(layout, H) and scf_cpp.supports(layout, H.float())
    assert not scf_cpp.supports(layout, H.to(torch.float16))
    assert not scf_cpp.supports(types.SimpleNamespace(k=16), H)
    assert _solve(monkeypatch, inputs, "cpp")[1] is scf_cpp.CppLoop
    assert _solve(monkeypatch, _as(inputs, torch.float32), "cpp", tol=(1e-5, 1e-4))[1] is scf_cpp.CppLoop
    assert _solve(monkeypatch, inputs, "host")[1] is scf_host.HostLoop
    assert _solve(monkeypatch, inputs, "torch")[1] is scf.SCFLoop
    with monkeypatch.context() as m:
        m.setattr(cpu_extension, "_ENABLED", False)
        assert not scf_cpp.available() and not scf_cpp.supports(layout, H)
    with monkeypatch.context() as m:
        # kernels that do not build
        m.setattr(scf_cpp, "_module", lambda: None)
        assert not scf_cpp.supports(layout, H)
        m.setattr(cpu_extension, "_ENABLED", True)
        made = []
        solve = scf.solve_scf
        m.setattr(scf, "solve_scf", lambda loop, *args: made.append(type(loop)) or solve(loop, *args))
        scf.scf_solve(*inputs, 300, 1e-9, 1e-10, 8, 0.0, 0, None, 0.05, 10 ** 6)
        assert made == [scf_host.HostLoop]
    with pytest.raises(RuntimeError, match="float32 or float64"):
        _loops(_as(inputs, torch.float16))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name", ["om2-water", "pm6-batch", "pm7-grouped"])
def test_fock_energy_of_the_kernel_matches_pytorch(cpp, name, dtype):
    """The kernel's Fock matrices and electronic energies of a density are those of the PyTorch formulas."""
    inputs = _as(_inputs(name)[0], dtype)
    layout, H, W1, W2, _, _, uhf, _ = inputs
    P, loop, _, _ = _loops(inputs)
    loop.start(P)
    F, e_el = loop.fock_energy()
    F_ref, e_ref = scf._fock_energy(layout, H, W1, W2, P, uhf, None)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert F.dtype == dtype and e_el.dtype == dtype and F.shape == F_ref.shape
    assert float((F - F_ref).abs().max()) < tol * float(F_ref.abs().max())
    assert float(((e_el - e_ref) / e_ref).abs().max()) < tol


@pytest.mark.parametrize("name", ["om2-water", "pm6-batch"])
def test_fock_matrices_in_the_kernel_without_gradients(cpp, monkeypatch, name):
    """``fock_matrices`` of integrals and densities without gradients comes from the kernel, equal to the
    PyTorch form; with gradients it stays differentiable."""
    model, graph = _case(name)
    calls = []
    monkeypatch.setattr(nddo, "run_scf", lambda *args, **kwargs: calls.append(args) or scf.run_scf(*args, **kwargs))
    model(graph)
    layout, H, W1, W2, _, _, uhf = calls[0][:7]
    H, W1, W2, P = H.detach(), W1.detach(), W2.detach(), model.last_scf.densities
    used = []
    kernel = scf_cpp.fock_matrices
    monkeypatch.setattr(scf_cpp, "fock_matrices", lambda *args: used.append(1) or kernel(*args))
    F = scf.fock_matrices(layout, H, W1, W2, P, uhf)
    ref = scf._fock(layout, H, scf.pack_one_center(W1), scf.pack_pairs(layout, W2), P, uhf)
    assert used == [1] and float((F - ref).abs().max()) < 1e-12 * float(ref.abs().max())
    F = scf.fock_matrices(layout, H, W1.requires_grad_(), W2, P, uhf)
    assert used == [1] and F.requires_grad and torch.equal(F.detach(), ref)


@pytest.mark.parametrize("name", ["om2-water", "pm7-water"])
def test_plans_kept_per_composition_on_the_cpu(name):
    """On the CPU a model keeps the plan of a composition (its index maps) for the next calls: new positions
    reuse it, another composition adds one, and the energies are those of a new model."""
    model, graph = _case(name)
    model(graph)
    (key,) = list(model._plans)
    assert key[0] == "cpu"
    plan = model._plans[key]
    pos, z = WATER if name.endswith("water") else FORMAMIDE
    moved = _graph(pos + 0.02, z)
    energy = model(moved)["energy"]
    assert list(model._plans) == [key] and model._plans[key] is plan
    assert torch.allclose(energy, _case(name)[0](moved)["energy"], rtol=0.0, atol=1e-10)
    model(_graph(*METHYL, mult=2.0))
    assert len(model._plans) == 2


@pytest.mark.parametrize("cls,system,mult", [(PM7, FORMAMIDE, None), (OM2, WATER, None), (OM2, METHYL, 2.0)])
def test_kernels_give_the_model_outputs(cpp, monkeypatch, cls, system, mult):
    """A model's energy and forces with the SCF iterations in C++ are those with the NumPy loop."""
    outs = []
    for on in (False, True):
        monkeypatch.setattr(cpu_extension, "_ENABLED", on)
        model = ForceStressOutput(cls(tol_density=1e-11, tol_energy=1e-12))
        outs.append(model(_graph(*system, mult=mult)))
    assert torch.allclose(outs[1]["energy"].detach(), outs[0]["energy"].detach(), rtol=0.0, atol=1e-9)
    assert torch.allclose(outs[1]["forces"].detach(), outs[0]["forces"].detach(), rtol=0.0, atol=1e-7)


def test_degenerate_aufbau_fills_the_same_orbitals_in_a_batch(cpp, monkeypatch):
    """In the C++ loop too FCCH's first unsmeared iterations fill the same orbital of a degenerate pair alone and
    padded in a batch (the occupations and densities of the kernel's iteration again, with the new orbitals)."""
    from test_sqmnn_scf import FCCH, FORMAMIDE, WATER, _scf_inputs
    from test_sqmnn_scf import _graph as graph_of
    found, loops = [], []
    canonical = scf.canonical_orbitals
    monkeypatch.setattr(scf, "canonical_orbitals",
                        lambda *a: (lambda out: found.append(out is not None) or out)(canonical(*a)))
    solve = scf.solve_scf
    monkeypatch.setattr(scf, "solve_scf", lambda loop, *a: loops.append(type(loop)) or solve(loop, *a))

    def run(molecules):
        layout, H, W1, W2, n_alpha, n_beta, uhf, guess = _scf_inputs(monkeypatch, collate([graph_of(*m)
                                                                                            for m in molecules]))
        return scf.scf_solve(layout, H, W1, W2, n_alpha, n_beta, uhf, guess, 4, 1e-10, 1e-11, 8, 0.0, 0, None, 0.0,
                             10, patience=0).densities

    alone = run([FCCH])
    batch = run([FORMAMIDE, WATER, FCCH])
    n = alone.shape[-1]
    assert any(found) and set(loops) == {scf_cpp.CppLoop}
    assert torch.allclose(batch[:, 2, :n, :n], alone[:, 0], rtol=0.0, atol=1e-12)


def test_batched_structures_take_their_own_steps(cpp, monkeypatch):
    """In the C++ loop too each structure of a batch takes the steps it takes alone (rotations by its own density
    change and basis size, some structures rotating while the others diagonalize): the same iterations and
    solution as its own run."""
    from test_sqmnn_scf import FCCH, FORMAMIDE, WATER, _scf_inputs
    from test_sqmnn_scf import _graph as graph_of
    molecules = [FORMAMIDE, WATER, FCCH]
    calls, holds, loops = [], [], []
    hold = scf_cpp.CppLoop.hold
    monkeypatch.setattr(scf_cpp.CppLoop, "hold", lambda self: holds.append(1) or hold(self))

    def run(picked):
        layout, H, W1, W2, n_alpha, n_beta, uhf, guess = _scf_inputs(monkeypatch, collate([graph_of(*molecules[i])
                                                                                            for i in picked]))
        del calls[:]
        with monkeypatch.context() as m:
            iterate, solve = scf._iterate, scf.solve_scf
            m.setattr(scf, "_iterate", lambda *a, **k: (lambda out: calls.append(out) or out)(iterate(*a, **k)))
            m.setattr(scf, "solve_scf", lambda loop, *a: loops.append(type(loop)) or solve(loop, *a))
            result = scf.scf_solve(layout, H, W1, W2, n_alpha, n_beta, uhf, guess, 300, 1e-10, 1e-11, 8, 2.0, 5,
                                   None, 0.2, 10, patience=2, shift=1.0)
        return result, [sum(x) for x in zip(*(out[2] for out in calls))]

    batch, used = run([0, 1, 2])
    assert bool(batch.converged.all()) and len(holds) > 0 and loops[-1] is scf_cpp.CppLoop
    for i in range(3):
        alone, used_alone = run([i])
        n = alone.densities.shape[-1]
        assert int(used[i]) == int(used_alone[0]) and loops[-1] is scf_cpp.CppLoop
        assert torch.allclose(batch.densities[:, i, :n, :n], alone.densities[:, 0], rtol=0.0, atol=1e-9)
        assert torch.allclose(batch.electronic[i], alone.electronic[0], rtol=0.0, atol=1e-8)
