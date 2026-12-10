"""The ``pure_float32`` option of the semiempirical models: every step of a float32 model in float32.

Each family (NDDO, OMx, GFN-xTB, DFTB) is run under the float64 guard on its reference and CPU fast paths, in its
training double backward and as a TorchScript export, and compared with the float64 model. The NumPy host code,
which the guard does not see, is traced for float64 arrays.
"""
import sys

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64, float64_ops
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, hessian
from xnn.common.models.base import set_pure_float32
from xnn.sqmnn.models import ODM2, ODM3, OM2, OM3, PM3, PM6, PM6ORG, PM7, omx_cpp, omx_host, scf, scf_cpp, scf_host

EPS = float(torch.finfo(torch.float32).eps)
# tables made once from host data are float64 before their cast
CONSTANTS = ("aten.lift_fresh",)
WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])
FORMAMIDE = (np.array([[0, 0.42, 0], [1.2, 0.5, 0.02], [-0.72, -0.73, 0], [-0.55, 1.36, 0.01],
                       [-1.73, -0.69, 0.05], [-0.27, -1.63, -0.03]]), [6, 8, 7, 1, 1, 1])
METHYL = (np.array([[0.0, 0.0, 0.05], [1.08, 0.0, 0.0], [-0.54, 0.935, 0.0], [-0.54, -0.935, 0.02]]), [6, 1, 1, 1])
NDDO_METHODS = (PM3, PM6, PM6ORG, PM7)
OMX_METHODS = (OM2, OM3, ODM2, ODM3)


@pytest.fixture(autouse=True, params=[torch.float64, torch.float32], ids=["default64", "default32"])
def _default_dtype(request):
    """Both default dtypes: an integer tensor times a Python float takes the default one."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield
    torch.set_default_dtype(prev)


def _graph(pos, z, dtype=torch.float32, charge=0.0, mult=None, cell=None, cutoff=0.1):
    s = {"pos": torch.as_tensor(np.asarray(pos), dtype=dtype), "atomic_numbers": np.asarray(z),
         "total_charge": float(charge)}
    if mult is not None:
        s["spin_multiplicity"] = float(mult)
    if cell is not None:
        s["cell"] = torch.as_tensor(np.asarray(cell), dtype=dtype)
        s["pbc"] = torch.tensor([True, True, True])
    return structure_to_graph(s, cutoff)


def _batch(*graphs):
    return collate(list(graphs))


def numpy_float64(fn, *args, roots=("/xnn/sqmnn/", "/xnn/hybnn/"), **kwargs):
    """Run ``fn`` and return its result and the ``(file, function, name)`` of the float64 NumPy values bound to
    locals of the host code under ``roots`` (the part of a model the tensor guard does not see)."""
    found = set()

    def local(frame, event, arg):
        if event in ("line", "return"):
            for name, v in frame.f_locals.items():
                if isinstance(v, (np.ndarray, np.floating)) and v.dtype == np.float64:
                    found.add((frame.f_code.co_filename.rsplit("/", 1)[-1], frame.f_code.co_name, name))
        return local

    def tracer(frame, event, arg):
        return local if any(r in frame.f_code.co_filename for r in roots) else None

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = fn(*args, **kwargs)
    finally:
        sys.settrace(previous)
    return result, sorted(found)


def _pure(model):
    return ForceStressOutput(set_pure_float32(model.float()), compute_stress=False)


def _check_float32(out):
    for key, v in out.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            assert v.dtype == torch.float32, key


def _magnitude(out) -> float:
    """The terms the heat of formation is the small difference of: electronic and core-core energies (eV)."""
    return float(out["electronic_energy"].abs().max() + out["core_core_energy"].abs().max())


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls", NDDO_METHODS)
def test_nddo_runs_in_float32(cls, use_fast):
    """A pure float32 NDDO model makes no float64 tensor or host array, cold or warm, forces included."""
    wrapped = _pure(cls(use_fast=use_fast))
    pos, z = FORMAMIDE
    assert_no_float64(wrapped, _graph(pos, z), allow=CONSTANTS)
    # with the constant tables in place, a cold start once more
    wrapped.model._warm.clear()
    out, found = numpy_float64(assert_no_float64, wrapped, _graph(pos, z))
    assert not found
    _check_float32(out)
    assert bool(out["scf_converged"].all()) and wrapped.model.last_scf.iterations < 40
    # a warm start from the kept density, with every table in place
    warm = assert_no_float64(wrapped, _graph(pos + 0.01, z))
    _check_float32(warm)
    assert wrapped.model.computes_in_float64 is False and wrapped._model_dtype() == torch.float32


@pytest.mark.parametrize("cls", NDDO_METHODS)
def test_nddo_float32_matches_float64(cls):
    """Pure float32 energies and forces agree with the float64 model to the round-off of the terms summed: the
    heat of formation is the difference of electronic and core-core energies, each held to a few ``eps``."""
    pos, z = FORMAMIDE
    ref = ForceStressOutput(cls(), compute_stress=False)(_graph(pos, z, torch.float64))
    out = _pure(cls())(_graph(pos, z))
    tol = 2.0 * EPS * _magnitude(ref)
    assert abs(float(out["energy"]) - float(ref["energy"])) < tol
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol
    assert float((out["charges"].double() - ref["charges"]).abs().max()) < 1e-5


def test_nddo_float32_batch_with_an_open_shell():
    """A batch of a closed and an open shell (restricted and unrestricted runs, further cold starts) stays in
    float32 and agrees with float64."""
    graphs = lambda dtype: _batch(_graph(*WATER, dtype), _graph(*METHYL, dtype, mult=2))  # noqa: E731
    ref = ForceStressOutput(PM6(), compute_stress=False)(graphs(torch.float64))
    wrapped = _pure(PM6())
    assert_no_float64(wrapped, graphs(torch.float32), allow=CONSTANTS)
    wrapped.model._warm.clear()
    out, found = numpy_float64(assert_no_float64, wrapped, graphs(torch.float32))
    assert not found and bool(out["scf_converged"].all())
    tol = 2.0 * EPS * _magnitude(ref)
    assert float((out["energy"].double() - ref["energy"]).abs().max()) < tol
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol


def test_nddo_float32_training_double_backward():
    """The force loss of a trainable pure float32 model backpropagates in float32 (the density response
    included), to the float64 parameter gradient within the float32 round-off of the response."""
    pos, z = WATER

    def gradient(model, dtype, guard):
        wrapped = ForceStressOutput(model, compute_stress=False)
        model.train()
        wrapped(_graph(pos, z, dtype))           # the constant tables
        g = _graph(pos, z, dtype)

        def step():
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, model.params["BETAS"])[0].detach()
        return (assert_no_float64(step) if guard else step()).double()

    ref = gradient(PM6(trainable=["BETAS"]), torch.float64, False)
    got = gradient(set_pure_float32(PM6(trainable=["BETAS"]).float()), torch.float32, True)
    assert float(ref.abs().max()) > 1e-3
    torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("cls", (PM6ORG, PM7))
def test_nddo_float32_export(cls, tmp_path):
    """The TorchScript export of a pure float32 model computes in float32 and agrees with the eager model."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = FORMAMIDE
    eager = _pure(cls(reuse_density=False))(_graph(pos, z))
    path = export_torchscript_potential(set_pure_float32(cls().float()).eval(), cutoff=10.0,
                                        path=str(tmp_path / "pure.pt"))
    scripted = torch.jit.load(path)
    x, zz = torch.tensor(pos, dtype=torch.float32), torch.tensor(z)
    with torch.jit.optimized_execution(False):
        out = assert_no_float64(scripted, x, zz)
        assert_no_float64(scripted, x + 0.01, zz)                   # the warm start
        # the guard sees the operations of a scripted module: the default export computes in float64
        default = export_torchscript_potential(cls().float().eval(), cutoff=10.0, path=str(tmp_path / "default.pt"))
        assert float64_ops(torch.jit.load(default), x, zz)[1]
    assert out["energy"].dtype == out["forces"].dtype == torch.float32
    tol = 2.0 * EPS * _magnitude(eager)
    assert abs(float(out["energy"]) - float(eager["energy"])) < tol
    assert float((out["forces"] - eager["forces"]).abs().max()) < tol


ALH3_SADDLE = (np.array([[0.0, 0.0, 0.0], [-0.79265, 1.37291, 0.0], [-0.79265, -1.37291, 0.0], [1.5853, 0.0, 0.0]]),
               [13, 1, 1, 1])
STRETCHED_H2 = (np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]]), [1, 1])


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls, options, system", [(PM3, {"reuse_density": False, "scf_starts": [[0.5, 4]]},
                                                   ALH3_SADDLE),
                                                  (OM2, {"unrestricted": True}, STRETCHED_H2)],
                         ids=["pm3-alh3", "om2-h2"])
def test_stability_runs_in_float32(cls, options, system, use_fast, tmp_path):
    """``scf_stability`` follows the saddle point in float32: no float64 tensor or host array, and the energy and
    forces of the float64 model's followed solution, also in the TorchScript export."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = system
    ref = ForceStressOutput(cls(scf_stability=True, **options), compute_stress=False)(_graph(pos, z, torch.float64))
    plain = ForceStressOutput(cls(**options), compute_stress=False)(_graph(pos, z, torch.float64))
    wrapped = _pure(cls(scf_stability=True, use_fast=use_fast, **options))
    wrapped(_graph(pos, z))                      # tables made once in float64 and cast
    out, found = numpy_float64(assert_no_float64, wrapped, _graph(pos, z))
    assert not found
    _check_float32(out)
    tol = 2.0 * EPS * _magnitude(ref)
    assert float(plain["energy"].sum() - ref["energy"].sum()) > 1.0
    assert abs(float(out["energy"].sum() - ref["energy"].sum())) < tol
    assert float((out["forces"] - ref["forces"]).abs().max()) < tol
    if use_fast:
        return
    model = set_pure_float32(cls(scf_stability=True, **options).float()).eval()
    scripted = torch.jit.load(export_torchscript_potential(model, cutoff=10.0, path=str(tmp_path / "pure.pt")))
    with torch.jit.optimized_execution(False):
        exported = assert_no_float64(scripted, torch.tensor(pos, dtype=torch.float32), torch.tensor(z))
    assert abs(float(exported["energy"]) - float(ref["energy"].sum())) < tol


def test_float32_tolerance_of_padded_batches():
    """The float32 density tolerance comes from the real elements of the core Hamiltonian, not the padding: water
    in a batch with a larger molecule gets the forces it gets alone."""
    H = torch.zeros(2, 3, 3)
    H[0] = torch.diag(torch.tensor([-50.0, -20.0, 1.0e4]))
    H[1] = torch.diag(torch.tensor([-100.0, -30.0, 5.0]))
    assert scf.float32_tolerance(H, 1e-9) == 0.4 * EPS * 100.0
    wpos, wz = WATER
    ref = ForceStressOutput(PM3(), compute_stress=False)(_graph(wpos, wz, torch.float64))["forces"]
    alone = _pure(PM3())(_graph(wpos, wz))["forces"]
    batch = _pure(PM3())(_batch(_graph(*FORMAMIDE), _graph(wpos, wz)))["forces"][-3:]
    # far above the float32 round-off of the forces, far below the error of a tolerance taken from the padding
    for forces in (alone, batch):
        assert float((forces.double() - ref).abs().max()) < 1e-4


def test_nddo_option_can_be_switched():
    """Switching the option drops the kept float64 state; switched off, the model gives its float64 numbers."""
    pos, z = WATER
    model = PM7().float()
    before = model(_graph(pos, z))
    assert before["energy"].dtype == torch.float64 and model.computes_in_float64
    set_pure_float32(model)
    assert model(_graph(pos, z))["energy"].dtype == torch.float32 and model._state_dtype == torch.float32
    set_pure_float32(model, False)
    after = model(_graph(pos, z))
    assert torch.equal(after["energy"], before["energy"])
    # a float64 model is unchanged by the option
    double = set_pure_float32(PM7())
    assert double.work_dtype() == torch.float64
    assert double(_graph(pos, z, torch.float64))["energy"].dtype == torch.float64


@pytest.mark.parametrize("trainable", [(), ("ZS", "ALPB")])
def test_nddo_float32_cast_derives_in_float64(trainable):
    """By default a model cast to float32 derives its element quantities and core parameters in float64, from
    its float32 values: the numbers of the float64 model with those values."""
    from xnn.sqmnn.models.nddo import _tensor_leaves
    single = PM6(trainable=trainable).float()
    double = PM6(trainable=trainable)
    with torch.no_grad():
        for name, t in list(single.named_parameters()) + list(single.named_buffers()):
            dict(list(double.named_parameters()) + list(double.named_buffers()))[name].copy_(t.double())
    got, want = single._element_quantities([1, 6, 8]), double._element_quantities([1, 6, 8])
    for (path, a), (_, b) in zip(_tensor_leaves(got), _tensor_leaves(want)):
        if a.is_floating_point():
            assert a.dtype == torch.float64 and torch.equal(a, b), path
    for name, a in single.core_parameters().items():
        assert a.dtype == torch.float64 and torch.equal(a, double.core_parameters()[name]), name
    pos, z = FORMAMIDE
    pos = pos.astype(np.float32)
    torch.testing.assert_close(single(_graph(pos, z))["energy"], double(_graph(pos, z, torch.float64))["energy"],
                               rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("pure", [False, True])
def test_given_core_parameters_take_the_work_dtype(pure):
    """Core parameters given in place of the model's (the inputs of a training graph) come back in the dtype
    the model computes in."""
    model = PM6().float()
    if pure:
        set_pure_float32(model)
    given = {"ALP": model.element_parameter("ALP") + 0.5, "PAR": model.global_parameters() + 0.5,
             "ALPB": model.pair_parameter("ALPB") + 0.5}
    out = model.core_parameters(given)
    for name, table in given.items():
        assert out[name].dtype == model.work_dtype() and torch.equal(out[name], table.to(out[name].dtype)), name
    assert out["XFAC"].dtype == model.work_dtype()


def test_scf_float32_thresholds():
    """Float32 iterations use the float32 round-off levels: density, orbital gradient, energy and response."""
    H = torch.zeros(1, 2, 2, dtype=torch.float32)
    H[0, 0, 0] = -100.0
    assert scf.float32_tolerance(H, 1e-9) == pytest.approx(0.4 * EPS * 100.0)
    assert scf.float32_tolerance(H, 1e-3) == 1e-3 and scf.float32_tolerance(H[:0], 1e-9) == 1e-9
    assert scf_host.gradient_tolerance(1e-9, False) == pytest.approx(1e-5)
    assert scf_host.gradient_tolerance(1e-5, True) == pytest.approx(4e-4)
    assert scf_host.energy_round_off(False) == 3.552713678800501e-15
    assert scf_host.energy_round_off(True) == pytest.approx(16 * EPS)


def test_pure_float32_passes_over_the_cpp_kernels(monkeypatch):
    """The C++ kernels sum in float64, so a pure float32 model never asks for them."""
    def supports(*args):
        raise AssertionError("asked for the C++ kernels")
    monkeypatch.setattr(scf_cpp, "supports", supports)
    out = set_pure_float32(PM6().float())(_graph(*WATER))
    assert out["energy"].dtype == torch.float32


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls", OMX_METHODS)
def test_omx_runs_in_float32(cls, use_fast, monkeypatch):
    """A pure float32 OMx model makes no float64 tensor or host array: forces, the dispersion term of ODMx and
    the matrix build on the host of an evaluation without gradients included."""
    wrapped = _pure(cls(use_fast=use_fast))
    pos, z = FORMAMIDE
    wrapped(_graph(pos, z))                      # the Boys function table, made once in float64 and cast
    out, found = numpy_float64(assert_no_float64, wrapped, _graph(pos, z))
    assert not found
    _check_float32(out)
    assert bool(out["scf_converged"].all()) and wrapped.model.last_scf.iterations < 40
    assert wrapped.model.computes_in_float64 is False and wrapped._model_dtype() == torch.float32
    built = []
    host = omx_host.pair_matrices
    monkeypatch.setattr(omx_host, "pair_matrices", lambda *a: built.append(1) or host(*a))
    monkeypatch.setattr(omx_cpp, "available", lambda: pytest.fail("asked for the C++ kernels"))
    with torch.no_grad():
        wrapped.model(_graph(pos, z))            # the tables of the host build
        plain, found = numpy_float64(assert_no_float64, wrapped.model, _graph(pos, z))
    assert built and not found
    assert abs(float(plain["energy"]) - float(out["energy"])) < 2.0 * EPS * _magnitude(out)


@pytest.mark.parametrize("cls", OMX_METHODS)
def test_omx_float32_matches_float64(cls):
    """Pure float32 OMx energies and forces agree with the float64 model to the round-off of the electronic and
    core-core energies, whose difference the energy is."""
    pos, z = FORMAMIDE
    ref = ForceStressOutput(cls(), compute_stress=False)(_graph(pos, z, torch.float64))
    out = _pure(cls())(_graph(pos, z))
    tol = 2.0 * EPS * _magnitude(ref)
    assert abs(float(out["energy"]) - float(ref["energy"])) < tol
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol
    assert float((out["charges"].double() - ref["charges"]).abs().max()) < 1e-5


def test_omx_float32_training_double_backward():
    """The force loss of a trainable pure float32 OMx model backpropagates in float32, to the float64 parameter
    gradient within the float32 round-off of the density response."""
    pos, z = WATER

    def gradient(model, dtype, guard):
        wrapped = ForceStressOutput(model, compute_stress=False)
        model.train()
        wrapped(_graph(pos, z, dtype))           # the Boys function table
        g = _graph(pos, z, dtype)

        def step():
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, model.params["beta_s"])[0].detach()
        return (assert_no_float64(step) if guard else step()).double()

    ref = gradient(OM2(trainable=["beta_s"]), torch.float64, False)
    got = gradient(set_pure_float32(OM2(trainable=["beta_s"]).float()), torch.float32, True)
    assert float(ref.abs().max()) > 1e-3
    torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("cls", (OM3, ODM2))
def test_omx_float32_export(cls, tmp_path):
    """The TorchScript export of a pure float32 OMx model computes in float32 and agrees with the eager model."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = FORMAMIDE
    eager = _pure(cls())(_graph(pos, z))
    path = export_torchscript_potential(set_pure_float32(cls().float()).eval(), cutoff=10.0,
                                        path=str(tmp_path / "pure.pt"))
    scripted = torch.jit.load(path)
    x, zz = torch.tensor(pos, dtype=torch.float32), torch.tensor(z)
    with torch.jit.optimized_execution(False):
        scripted(x, zz)                          # the Boys function table
        out = assert_no_float64(scripted, x + 0.01, zz)
        out = assert_no_float64(scripted, x, zz)
    assert out["energy"].dtype == out["forces"].dtype == torch.float32
    tol = 2.0 * EPS * _magnitude(eager)
    assert abs(float(out["energy"]) - float(eager["energy"])) < tol
    assert float((out["forces"] - eager["forces"]).abs().max()) < tol


def test_omx_option_can_be_switched():
    """Switching the option drops the kept float64 element quantities; switched off, the float64 numbers return."""
    pos, z = WATER
    model = ODM2().float()
    before = model(_graph(pos, z))
    assert before["energy"].dtype == torch.float64 and model.computes_in_float64
    set_pure_float32(model)
    assert model(_graph(pos, z))["energy"].dtype == torch.float32
    set_pure_float32(model, False)
    assert torch.equal(model(_graph(pos, z))["energy"], before["energy"])


@pytest.mark.parametrize("cls", (PM7, OM2))
def test_float32_hessians(cls):
    """The Hessian of a pure float32 model is float32, made without a float64 tensor, and agrees with float64 to
    the round-off of the second derivatives of its energy terms."""
    pos, z = WATER
    (ref,) = hessian(cls(), _graph(pos, z, torch.float64))
    model = set_pure_float32(cls().float())
    hessian(model, _graph(pos, z))                   # the constant tables
    (H,) = assert_no_float64(hessian, model, _graph(pos, z))
    assert H.dtype == torch.float32
    assert float((H.double() - ref).abs().max()) < 1e-3 * float(ref.abs().max())


def test_float32_power_series_of_the_b_integrals():
    """The power terms of the B integrals on the GPU route stay finite in float32 and sum to the float64 series."""
    from xnn.sqmnn.models import integrals
    t = torch.linspace(-5.99, 5.99, 101, dtype=torch.float64)
    k64, ref = integrals._power_terms(t, integrals.constants(t.device, torch.float64))
    k32, got = integrals._power_terms(t.float(), integrals.constants(t.device, torch.float32))
    assert got.dtype == torch.float32 and bool(torch.isfinite(got).all()) and got.shape[-1] == 34
    j = torch.arange(6).unsqueeze(-1)

    def series(k, terms):
        weight = torch.where((j + k.long()) % 2 == 0, 2.0 / (j + k + 1), torch.zeros_like(j + k))
        return (terms.unsqueeze(-2) * weight).sum(-1)

    exact, single = series(k64, ref), series(k32, got)
    assert float(((single.double() - exact) / exact.abs().clamp_min(1.0)).abs().max()) < 8 * EPS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls", NDDO_METHODS)
def test_nddo_float32_on_a_gpu(cls, use_fast):
    """A pure float32 NDDO model moved to a GPU makes no float64 tensor and agrees with the float64 model."""
    pos, z = FORMAMIDE
    ref = ForceStressOutput(cls(), compute_stress=False)(_graph(pos, z, torch.float64))
    wrapped = _pure(cls(use_fast=use_fast)).to("cuda")
    graph = _graph(pos, z).to("cuda")
    wrapped(graph)                               # the constant tables
    out = assert_no_float64(wrapped, graph)
    _check_float32(out)
    tol = 2.0 * EPS * _magnitude(ref)
    assert abs(float(out["energy"]) - float(ref["energy"])) < tol
    assert float((out["forces"].double().cpu() - ref["forces"]).abs().max()) < tol
