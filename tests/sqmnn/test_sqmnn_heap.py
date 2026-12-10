"""Large CPU evaluations keep freed memory in the heap: the allocator settings, their scope over an evaluation with
its forces, and unchanged results."""
import ctypes
import sys
import threading
import types

import numpy as np
import pytest
import torch
from torch import nn

from xnn.common.data import structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.sqmnn.models import PM7, heap, release_memory

WATER = ([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]], [8, 1, 1])


class _Libc:
    """Records the allocator settings and whether they are those of the scope."""

    def __init__(self):
        self.calls, self.inside = [], False

    def malloc_trim(self, pad):
        self.calls.append(("trim", pad.value))
        return 1

    def mallopt(self, option, value):
        self.calls.append((option.value, value.value))
        if option.value == heap._M_MMAP_MAX:
            self.inside = value.value == 0
        return 1


@pytest.fixture
def libc(monkeypatch):
    fake = _Libc()
    monkeypatch.setitem(heap._STATE, "libc", fake)
    monkeypatch.setitem(heap._STATE, "depth", 0)
    return fake


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _graph(pos, z):
    return structure_to_graph({"pos": torch.tensor(pos), "atomic_numbers": np.asarray(z)}, 0.1)


def test_scope_sets_and_restores_once(libc):
    """Nested scopes set the allocator once and restore glibc's own values when the outermost one closes."""
    with heap.keep_freed_memory():
        assert libc.calls == list(heap._INSIDE)
        with heap.keep_freed_memory():
            assert libc.calls == list(heap._INSIDE)
        assert libc.inside
    assert libc.calls == list(heap._INSIDE) + list(heap._AFTER)
    assert not libc.inside and heap._STATE["depth"] == 0


def test_scope_restores_after_an_error(libc):
    """An error inside the scope still restores the allocator."""
    with pytest.raises(RuntimeError), heap.keep_freed_memory():
        raise RuntimeError("inside")
    assert not libc.inside and heap._STATE["depth"] == 0


def test_scope_is_shared_by_threads(libc):
    """Concurrent evaluations share one setting: it stays until the last of them leaves."""
    entered, release = threading.Barrier(3), threading.Event()

    def work():
        with heap.keep_freed_memory():
            entered.wait()
            release.wait()

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    entered.wait()
    assert heap._STATE["depth"] == 2 and libc.inside
    release.set()
    for t in threads:
        t.join()
    assert libc.calls == list(heap._INSIDE) + list(heap._AFTER)


def test_scope_off_and_other_libraries(libc, monkeypatch):
    """Off, or with a C library that is not glibc, the allocator is left alone."""
    with heap.keep_freed_memory(False):
        pass
    monkeypatch.setitem(heap._STATE, "libc", False)
    with heap.keep_freed_memory():
        pass
    assert libc.calls == []


def test_glibc_detection(monkeypatch):
    """glibc is found where it runs, and a library without its functions is left alone."""
    monkeypatch.setitem(heap._STATE, "libc", None)
    found = heap._glibc()
    if sys.platform.startswith("linux") and found:
        assert hasattr(found, "mallopt")
    monkeypatch.setitem(heap._STATE, "libc", None)

    def missing(_):
        raise OSError("no library")

    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert heap._glibc() is False


def test_real_allocator_keeps_results():
    """With the real allocator, an evaluation in the scope gives the same energy and forces as outside it."""
    model = ForceStressOutput(PM7(reuse_density=False).eval())
    outside = model(_graph(*WATER))
    with heap.keep_freed_memory():
        inside = model(_graph(*WATER))
    assert heap._STATE["depth"] == 0
    torch.testing.assert_close(inside["energy"], outside["energy"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(inside["forces"], outside["forces"], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("min_atoms, used", [(3, True), (4, False)])
def test_pm_evaluation_keeps_memory_with_its_forces(libc, monkeypatch, min_atoms, used):
    """A PM evaluation of at least MIN_ATOMS atoms on a CPU runs in the scope, its force pass included."""
    monkeypatch.setattr(heap, "MIN_ATOMS", min_atoms)
    seen = []
    g = _graph(*WATER)
    g.pos.requires_grad_(True)
    g.pos.register_hook(lambda grad: seen.append(libc.inside))
    out = ForceStressOutput(PM7(reuse_density=False).eval())(g)
    assert out["forces"].shape == (3, 3) and seen == [used]
    assert libc.calls == (list(heap._INSIDE) + list(heap._AFTER) if used else [])
    assert not libc.inside


def test_wrapper_without_a_scope():
    """A model without an evaluation scope runs as before."""

    class Harmonic(nn.Module):
        def forward(self, data):
            return {"energy": (data.pos ** 2).sum().reshape(1)}

    g = _graph(*WATER)
    out = ForceStressOutput(Harmonic())(g)
    torch.testing.assert_close(out["forces"], -2.0 * g.pos.detach())


def test_pm6ml_scope_is_that_of_pm6(libc, monkeypatch):
    """PM6-ML evaluations take the scope of their PM6 part."""
    hybnn = pytest.importorskip("xnn.hybnn.models")
    monkeypatch.setattr(heap, "MIN_ATOMS", 3)
    owner = types.SimpleNamespace(model=types.SimpleNamespace(pm6=PM7()))
    with hybnn.PM6ML.evaluation_scope(owner, _graph(*WATER)):
        assert libc.inside
    assert not libc.inside


def test_release_memory(libc, monkeypatch):
    """The kept memory goes back to the system outside an evaluation's scope, never inside it."""
    with heap.keep_freed_memory():
        assert not release_memory()
    assert release_memory()
    assert libc.calls[-1] == ("trim", 0)
    monkeypatch.setitem(heap._STATE, "libc", False)
    assert not release_memory()


def test_release_memory_with_the_real_allocator(monkeypatch):
    """With the real C library, giving memory back runs and leaves the scope closed."""
    monkeypatch.setitem(heap._STATE, "libc", None)
    assert isinstance(release_memory(), bool) and heap._STATE["depth"] == 0
