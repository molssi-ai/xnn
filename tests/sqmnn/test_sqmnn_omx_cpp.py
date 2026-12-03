"""Tests of the optional C++ form of the OMx matrix build (xnn.sqmnn.models.omx_cpp)."""
import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import cpu_extension
from xnn.sqmnn.common.elements import MAX_Z
from xnn.sqmnn.models import ODM2, ODM3, OM2, OM3, omx, omx_cpp, omx_host
from xnn.sqmnn.models import gaussian_coulomb as gc
from xnn.sqmnn.models.core import make_plan

FLUOROMETHANOL = ([6, 9, 8, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.38], [1.35, 0.0, -0.45], [-0.52, 0.9, -0.36],
                                       [-0.52, -0.9, -0.36], [1.7, 0.85, -0.1]])
STRETCHED = (FLUOROMETHANOL[0], [[1.07 * x + 3.0, 1.07 * y - 0.5, 1.07 * z + 2.2] for x, y, z in FLUOROMETHANOL[1]])
H2 = ([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
HYDROGENS = ([1, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74], [1.9, 0.2, 0.1], [2.0, 0.3, 0.9]])
HEAVY = ([6, 8, 7, 9], [[0.0, 0.0, 0.0], [0.02, 0.01, 1.21], [1.3, 0.2, -0.6], [-1.1, 0.8, -0.7]])
HYDROGEN_FIRST = ([1, 8, 1, 6], [[0.96, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.24, 0.93, 0.0], [0.1, -0.2, 1.43]])


def _graph(z, pos, charge=0.0, mult=None):
    s = {"pos": torch.as_tensor(np.asarray(pos, dtype=np.float64)), "atomic_numbers": np.asarray(z),
         "total_charge": float(charge)}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    return structure_to_graph(s, 0.1)


def _build_inputs(model, graph, dtype=torch.float64):
    z = graph.atomic_numbers.long()
    uz = sorted(set(z.tolist()))
    q = model._element_quantities(uz)
    lookup = torch.full((MAX_Z + 1,), -1, dtype=torch.long)
    lookup[torch.tensor(uz)] = torch.arange(len(uz))
    ea, _, k, _, _, layout, has, valid = make_plan(z, graph.batch, graph.num_graphs, lookup, q["n_orb"], -1)
    el = {name: t.to(dtype) for name, t in omx.omx_element_terms(q).items()}
    return el, layout, (graph.pos.double() / omx.BOHR).to(dtype), ea, has, valid, k


@pytest.fixture
def backend(monkeypatch):
    """The C++ kernels turned on for one test, which is skipped where they do not build."""
    monkeypatch.setattr(cpu_extension, "_ENABLED", True)
    if not omx_cpp.available():
        pytest.skip("the C++ kernels do not build here")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("cls", [OM2, OM3, ODM2, ODM3])
def test_cpp_build_matches_host_and_torch_builds(backend, cls, dtype):
    """The C++ build gives the matrices of the NumPy and PyTorch builds: a molecule, a batch with a stretched copy,
    H2, a single atom without pairs, hydrogens only, heavy atoms only and a hydrogen listed before its heavy atom."""
    graphs = [collate([_graph(*FLUOROMETHANOL)]), collate([_graph(*FLUOROMETHANOL), _graph(*STRETCHED), _graph(*H2)]),
              collate([_graph(*H2)]), collate([_graph([8], [[0.0, 0.0, 0.0]])]), collate([_graph(*HYDROGENS)]),
              collate([_graph(*HEAVY)]), collate([_graph(*HYDROGEN_FIRST)])]
    model = cls(dispersion=False)
    c = omx.omx_constants(torch.device("cpu"), dtype)
    tol = 1e-13 if dtype == torch.float64 else 2e-6
    with torch.no_grad():
        for g in graphs:
            el, layout, pos, ea, has, valid, k = _build_inputs(model, g, dtype)
            second = model.second_order
            ref = omx.omx_pair_matrices(el, c, layout, pos, ea, has, valid, k, second, omx._ONE_GROUP_PAIRS)
            host = omx_host.pair_matrices(el, layout, pos, ea, has, valid, k, second, 0)
            fast = omx_cpp.pair_matrices(el, layout, pos, ea, has, valid, k, second, 0)
            for a, b, x in zip(ref, host, fast):
                assert x.dtype == dtype and x.shape == a.shape
                atol = tol * float(a.abs().max()) if a.numel() else 0.0
                torch.testing.assert_close(x, a, rtol=tol, atol=atol)
                torch.testing.assert_close(x.double(), b.double(), rtol=tol, atol=atol)


@pytest.mark.parametrize("ts", [[0.0, 0.3, 5.0, 11.99], [12.0, 30.0, 400.0], [0.01, 13.0, 2.5, 80.0]])
def test_cpp_boys_values(backend, ts):
    """The Boys functions of the kernel follow the PyTorch and NumPy ones below, above and across the table's
    limit, in both precisions."""
    t = torch.tensor(ts, dtype=torch.float64)
    table = gc._boys_table(4 + gc._TABLE_TERMS - 1, torch.float64, torch.device("cpu"))
    fast = omx_cpp.boys(t, 4)
    torch.testing.assert_close(fast, gc._boys_values(t, 4, table), rtol=1e-14, atol=1e-16)
    torch.testing.assert_close(fast, torch.from_numpy(omx_host._boys(t.numpy(), 4, table.numpy())), rtol=1e-14,
                               atol=1e-16)
    single = gc._boys_values(t.float(), 4, gc._boys_table(4 + gc._TABLE_TERMS - 1, torch.float32, torch.device("cpu")))
    torch.testing.assert_close(omx_cpp.boys(t.float(), 4), single, rtol=1e-5, atol=1e-8)


def test_cpp_erf_branch_at_round_off(backend):
    """Above the table's limit ``F_0`` from the C++ erf stays within a few units of round-off of the PyTorch
    value."""
    t = torch.linspace(12.0, 60.0, 2001, dtype=torch.float64)
    table = gc._boys_table(gc._TABLE_TERMS - 1, torch.float64, torch.device("cpu"))
    torch.testing.assert_close(omx_cpp.boys(t, 0), gc._boys_values(t, 0, table), rtol=1e-15, atol=0.0)


def test_cpp_build_in_forward(backend, monkeypatch):
    """With the kernels on a cold-start energy takes the C++ build and equals the energy with them off."""
    ion = _graph(*FLUOROMETHANOL, charge=1.0, mult=2.0)
    graphs = [_graph(*FLUOROMETHANOL), collate([_graph(*FLUOROMETHANOL), ion])]
    used = []
    cpp_build = omx_cpp.pair_matrices
    monkeypatch.setattr(omx_cpp, "pair_matrices", lambda *a: used.append(1) or cpp_build(*a))
    for g in graphs:
        with torch.no_grad():
            fast = OM2()(g)
            assert len(used) == 1
            monkeypatch.setattr(cpu_extension, "_ENABLED", False)
            ref = OM2()(g)
            assert len(used) == 1
            monkeypatch.setattr(cpu_extension, "_ENABLED", True)
        used.clear()
        torch.testing.assert_close(fast["energy"], ref["energy"], rtol=1e-12, atol=0.0)
        for key in ("charges", "homo_energy"):
            torch.testing.assert_close(fast[key], ref[key], rtol=0.0, atol=1e-10)


def test_cpp_build_takes_one_floating_type(backend):
    """Terms and positions of different floating types go to the NumPy build."""
    with torch.no_grad():
        el, layout, pos, ea, has, valid, k = _build_inputs(OM2(dispersion=False), collate([_graph(*FLUOROMETHANOL)]))
        host = omx_host.pair_matrices(el, layout, pos.float(), ea, has, valid, k, True, 0)
        mixed = omx_cpp.pair_matrices(el, layout, pos.float(), ea, has, valid, k, True, 0)
    for a, b in zip(host, mixed):
        assert torch.equal(a, b)


@pytest.mark.parametrize("failing_build", [False, True])
def test_cpp_fallback_to_host_build(monkeypatch, failing_build):
    """With the kernels off, or where they do not build, the NumPy build runs: called directly and in a model."""
    monkeypatch.setattr(cpu_extension, "_ENABLED", failing_build)
    if failing_build:
        monkeypatch.setattr(cpu_extension, "load", lambda *a: None)
    assert not omx_cpp.available()
    assert omx_cpp.boys(torch.zeros(1, dtype=torch.float64), 0) is None
    used = []
    host_build = omx_host.pair_matrices
    monkeypatch.setattr(omx_host, "pair_matrices", lambda *a: used.append(1) or host_build(*a))
    g = collate([_graph(*FLUOROMETHANOL)])
    with torch.no_grad():
        el, layout, pos, ea, has, valid, k = _build_inputs(OM3(dispersion=False), g)
        host = host_build(el, layout, pos, ea, has, valid, k, False, 0)
        out = omx_cpp.pair_matrices(el, layout, pos, ea, has, valid, k, False, 0)
        assert len(used) == 1
        OM3()(g)
        assert len(used) == 2
    for a, b in zip(host, out):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_cpp_tables(dtype):
    """The kernel's tables: the Boys table, the recursion of three orders and the slots of the terms."""
    tables = omx_cpp._tables(dtype)
    assert len(tables) == 19 and tables[0].dtype == dtype and tables[0].shape[1] == 4 + gc._TABLE_TERMS
    steps = {order: omx_host._hermite_plan(order)[0] for order in (0, 2, 4)}
    assert [tuple(t.shape) for t in tables[1:7]] == [(len(steps[0]), 4), (1,), (len(steps[2]), 4), (10,),
                                                     (len(steps[4]), 4), (35,)]
    n = len(gc.TERMS)
    assert [t.numel() for t in tables[7:16]] == [n, 1, 1, n, n, n, n, n * n, n * n]
    # every slot of a bra-ket size lies in the recursion of its order
    for slots, order in zip(tables[8:16:2], (0, 2, 2, 4)):
        assert int(slots.max()) < order + 1 + len(steps[order])
    assert tables[16].tolist() == [pair for pair, _, _ in gc.TERMS]
    assert tables[18].dtype == dtype and tables[18].shape == (4, 4)
