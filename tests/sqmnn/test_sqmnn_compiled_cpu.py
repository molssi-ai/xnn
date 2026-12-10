"""The compiled CPU path of the NDDO methods: the fixed-shape forms it compiles, its numbers against the PyTorch
functions, when a model takes it, and the switch that turns it on for one evaluation."""
import types

import numpy as np
import pytest
import torch

from xnn.common.data import structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.sqmnn.models import PM3, PM7, compiled_cpu, integrals

WATER = ([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]], [8, 1, 1])
FORMAMIDE = ([[0.0, 0.42, 0.0], [1.22, 0.38, 0.0], [-0.76, -0.71, 0.0], [-0.52, 1.39, 0.0], [-1.77, -0.66, 0.0],
              [-0.29, -1.60, 0.0]], [6, 8, 7, 1, 1, 1])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _graph(pos, z):
    return structure_to_graph({"pos": torch.tensor(pos), "atomic_numbers": np.asarray(z)}, 0.1)


def _energy_forces(model, graph):
    out = ForceStressOutput(model.eval()).eval()(graph)
    return out["energy"].detach(), out["forces"].detach()


def test_fixed_shape_b_integrals_match():
    """The fixed-shape form of the auxiliary B integrals (taken while compiling) equals the CPU form."""
    t = torch.tensor([0.0, 0.3, -2.5, 5.9, 6.0, -7.5, 14.0, 1e-3], requires_grad=True)
    order = torch.tensor([79, 79, 79, 12, 79, 6, 79, 79])
    c = integrals.constants(t.device, t.dtype)
    for o in (None, order):
        cpu = integrals._b_integrals(t, 9, o, c)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.compiler, "is_compiling", lambda: True)
            fixed = integrals._b_integrals(t, 9, o, c)
        torch.testing.assert_close(fixed, cpu, rtol=1e-13, atol=1e-13)
        g_cpu, = torch.autograd.grad(cpu.sum(), t)
        g_fixed, = torch.autograd.grad(fixed.sum(), t)
        torch.testing.assert_close(g_fixed, g_cpu, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_fixed_shape_forms_give_the_same_model(cls, monkeypatch):
    """Energies and forces of the fixed-shape integral forms equal those of the CPU forms."""
    graph = _graph(*FORMAMIDE)
    e, f = _energy_forces(cls(reuse_density=False, use_fast=False), graph)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    e_fixed, f_fixed = _energy_forces(cls(reuse_density=False, use_fast=False), graph)
    torch.testing.assert_close(e_fixed, e, rtol=0.0, atol=1e-10)
    torch.testing.assert_close(f_fixed, f, rtol=0.0, atol=1e-9)


@pytest.mark.skipif(not compiled_cpu.available(), reason="torch.compile produces no CPU code here")
def test_compiled_equals_reference():
    """The compiled integrals and Fock build give the energies and forces of the PyTorch functions."""
    graph = _graph(*WATER)
    e, f = _energy_forces(PM7(reuse_density=False, use_fast=False), graph)
    model = PM7(reuse_density=False, use_fast=True)
    seen = []
    pair = compiled_cpu.pair_kernel

    def watched(*key):
        seen.append(compiled_cpu.active())
        return pair(*key)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiled_cpu, "pair_kernel", watched)
        e_c, f_c = _energy_forces(model, graph)
    assert seen and all(seen)
    assert not compiled_cpu.active()
    torch.testing.assert_close(e_c, e, rtol=0.0, atol=1e-10)
    torch.testing.assert_close(f_c, f, rtol=0.0, atol=1e-9)


def test_compiled_path_policy(monkeypatch):
    """The compiled path runs on a CPU for evaluations only; ``"auto"`` waits for large, repeated compositions
    and more than one thread."""
    monkeypatch.setattr(compiled_cpu, "available", lambda: True)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    model = PM7(use_fast=True).eval()
    holder = types.SimpleNamespace(uses=0)
    assert model._compiled_now(holder, cpu, 3)
    assert not model._compiled_now(holder, cuda, 3)
    model.use_fast = False
    assert not model._compiled_now(holder, cpu, 3000)
    model.use_fast = True
    model.position_response = True
    assert not model._compiled_now(holder, cpu, 3000)
    model.position_response = False
    model.train()
    assert not model._compiled_now(holder, cpu, 3000)
    model.eval()
    model.use_fast = "auto"
    assert not model._compiled_now(holder, cpu, compiled_cpu.MIN_ATOMS - 1)
    assert holder.uses == 0
    for _ in range(compiled_cpu.COMPILE_AFTER):
        assert not model._compiled_now(holder, cpu, compiled_cpu.MIN_ATOMS)
    assert model._compiled_now(holder, cpu, compiled_cpu.MIN_ATOMS)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    assert not model._compiled_now(holder, cpu, compiled_cpu.MIN_ATOMS)
    model.use_fast = True
    assert model._compiled_now(holder, cpu, 3)
    model.use_fast = "auto"
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(compiled_cpu, "available", lambda: False)
    assert not model._compiled_now(holder, cpu, compiled_cpu.MIN_ATOMS)


def test_switch_is_restored_after_an_evaluation(monkeypatch):
    """An evaluation leaves the thread's switch as it found it, also when it raises."""
    model = PM7(use_fast=False).eval()
    graph = _graph(*WATER)
    assert not compiled_cpu.active()
    previous = compiled_cpu.activate(True)
    assert previous is False and compiled_cpu.active()
    model(graph)
    assert compiled_cpu.active()
    compiled_cpu.activate(False)

    def failing(data):
        compiled_cpu.activate(True)
        raise RuntimeError("stop")

    monkeypatch.setattr(model, "_evaluate", failing)
    with pytest.raises(RuntimeError, match="stop"):
        model(graph)
    assert not compiled_cpu.active()


def test_compiled_functions_and_availability(monkeypatch):
    """The compiled functions wrap the integral kernel per orbital counts and the Fock build per pair groups, each
    with its own code; a failing compiler or an unsupported Python leaves the PyTorch functions."""
    from xnn.sqmnn.models import scf, twocenter
    wrapped, calls = [], []
    monkeypatch.setattr(compiled_cpu.torch, "compile", lambda fn, fullgraph: wrapped.append((fn, fullgraph)) or fn)
    monkeypatch.setattr(twocenter, "pair_kernel", lambda *a: calls.append(a[6:]) or "pairs")
    monkeypatch.setattr(scf, "two_electron_blocks", lambda *a: calls.append(a) or "fock")
    compiled_cpu._pair_kernel.cache_clear()
    compiled_cpu._two_electron.cache_clear()
    try:
        pair = compiled_cpu.pair_kernel(4, 1, False, True)
        assert pair is compiled_cpu.pair_kernel(4, 1, False, True)
        other = compiled_cpu.pair_kernel(4, 4, False, True)
        assert pair.__code__ is not other.__code__ and pair.__code__.co_name == "pair_kernel_4_1_0_1"
        assert pair({}, {}, {}, None, None, None) == "pairs" and calls == [(4, 1, False, True, None)]
        groups = [(4, 1, {}, None, None), (1, 1, {}, None, None)]
        fock = compiled_cpu.two_electron(groups, True, False, True)
        assert fock is compiled_cpu.two_electron(list(groups), True, False, True)
        assert fock.__code__.co_name == "two_electron_4x1_1x1_101"
        assert fock is not compiled_cpu.two_electron(groups[:1], True, False, True)
        assert fock(*range(12)) == "fock" and calls[-1] == tuple(range(12))
        assert all(f for _, f in wrapped) and len(wrapped) == 4
    finally:
        compiled_cpu._pair_kernel.cache_clear()
        compiled_cpu._two_electron.cache_clear()

    def broken(fn, dynamic):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(compiled_cpu.torch, "compile", broken)
    assert compiled_cpu.available.__wrapped__() is False
    monkeypatch.setattr(compiled_cpu, "sys", types.SimpleNamespace(version_info=(3, 13)))
    assert compiled_cpu.available.__wrapped__() is False
