"""GDML and sGDML compute in float64 only: casts and ``pure_float32`` warn and leave the model in float64."""
import warnings

import numpy as np
import pytest
import torch

from test_sgdml import FID, _graphs
from xnn.common.config import from_dict
from xnn.common.data import collate
from xnn.common.models import ForceStressOutput, build_model
from xnn.common.models.base import is_pure_float32, set_pure_float32
from xnn.krnn.common.sgdml_fit import fit_sgdml
from xnn.krnn.models import GDML, SGDML, Float64OnlyWarning


@pytest.fixture(scope="module")
def data():
    return FID.dataset(80, 5)


@pytest.fixture(scope="module")
def fitted(data):
    return fit_sgdml(SGDML(data["z"].tolist(), sigma=4.0), _graphs(data, range(20)))


def _outputs(model, data):
    out = ForceStressOutput(model)(collate(_graphs(data, [70, 71], labels=False)))
    return out["energy"].detach(), out["forces"].detach()


def _floating(model):
    return {b.dtype for b in model.buffers() if b.is_floating_point()}


def test_casts_warn_and_keep_float64(fitted, data):
    """A cast to float32 or float16 warns and changes nothing; device moves and float64 casts do not warn."""
    ref = _outputs(fitted, data)
    for cast in (lambda m: m.float(), lambda m: m.half(), lambda m: m.to(torch.float32)):
        with pytest.warns(Float64OnlyWarning, match="float64 only"):
            cast(fitted)
        assert _floating(fitted) == {torch.float64}
    with warnings.catch_warnings():
        warnings.simplefilter("error", Float64OnlyWarning)
        fitted.double()
        fitted.to("cpu")
        e, f = _outputs(fitted, data)
    assert torch.equal(e, ref[0]) and torch.equal(f, ref[1])


@pytest.mark.parametrize("cls", [SGDML, GDML])
def test_pure_float32_warns_and_stays_off(cls, data):
    """Turning pure_float32 on warns and leaves it off; turning it off is silent."""
    model = fit_sgdml(cls(data["z"].tolist(), sigma=4.0), _graphs(data, range(10)))
    ref = _outputs(model, data)
    with pytest.warns(Float64OnlyWarning, match="pure float32"):
        set_pure_float32(model)
    assert model.pure_float32 is False and not is_pure_float32(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Float64OnlyWarning)
        set_pure_float32(model, False)
    e, f = _outputs(model, data)
    assert torch.equal(e, ref[0]) and torch.equal(f, ref[1])


def test_config_builds_float64_models(tmp_path, fitted, data):
    """Models built from a config, also from a model file under a float32 default dtype, are float64; the
    pure_float32 key warns."""
    extra = {"species": data["z"].tolist(), "sigma": 4.0}
    with pytest.warns(Float64OnlyWarning):
        model = build_model(from_dict({"model": {"name": "sgdml", "cutoff": 1.0,
                                                 "extra": dict(extra, pure_float32=True)}}).model)
    assert _floating(model) == {torch.float64} and not is_pure_float32(model)
    path = tmp_path / "m.npz"
    np.savez(path, z=data["z"], R_desc=fitted.train_desc.numpy().T, R_d_desc_alpha=fitted.train_weights.numpy(),
             sig=fitted.sigma, std=float(fitted.std), c=float(fitted.c), perms=fitted.perms.numpy())
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Float64OnlyWarning)
            loaded = build_model(from_dict({"model": {"name": "sgdml", "extra": {"model_file": str(path)}}}).model)
    finally:
        torch.set_default_dtype(previous)
    assert _floating(loaded) == {torch.float64}
    e, f = _outputs(loaded, data)
    ref = _outputs(fitted, data)
    assert torch.equal(e, ref[0]) and torch.equal(f, ref[1])


def test_ase_calculator_passes_float64_positions(fitted, data):
    """The ASE calculator reads float64 as the model's dtype."""
    pytest.importorskip("ase")
    from ase import Atoms

    from xnn.common.deploy import XNNCalculator

    atoms = Atoms(numbers=data["z"], positions=data["R"][74])
    atoms.calc = XNNCalculator(ForceStressOutput(fitted), cutoff=1.0)
    assert atoms.calc.dtype == torch.float64
    out = ForceStressOutput(fitted)(collate(_graphs(data, [74], labels=False)))
    assert atoms.get_potential_energy() == pytest.approx(out["energy"].item(), rel=1e-12)
