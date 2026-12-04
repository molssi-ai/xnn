"""The loss options of :func:`weighted_loss`: total energies, absolute and norm errors, counts and roots."""
import math

import numpy as np
import pytest
import torch

from xnn.common.config.schema import Config, OptimConfig
from xnn.common.data import AtomicDataset, collate
from xnn.common.train import weighted_loss
from xnn.common.train.losses import check_loss_form
from xnn.common.train.trainer import _finish, _Sums


@pytest.fixture(autouse=True)
def _pinned_dtype():
    """Pin the default dtype, and restore whatever the session had."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def _batch(sizes=(3, 6), extra=None, seed=0):
    """Structures of the given sizes with energy and force labels, plus per-structure extra keys."""
    rng = np.random.default_rng(seed)
    structs = []
    for i, n in enumerate(sizes):
        s = {"atomic_numbers": np.array([8] + [1] * (n - 1)),
             "pos": rng.normal(scale=1.5, size=(n, 3)),
             "cell": None, "pbc": np.zeros(3, bool),
             "energy": float(rng.normal()),
             "forces": rng.normal(size=(n, 3))}
        s.update((extra or {}).get(i, {}))
        structs.append({k: v for k, v in s.items() if v is not None})
    ds = AtomicDataset(structs, 5.0)
    return collate([ds[i] for i in range(len(structs))])


def _pred(batch, seed=1, stress=False):
    """Predictions offset from the targets, so every term is non-zero."""
    g = torch.Generator().manual_seed(seed)
    pred = {"energy": batch.energy + torch.randn(batch.energy.shape, generator=g),
            "forces": batch.forces + torch.randn(batch.forces.shape, generator=g)}
    if stress:
        batch.stress = torch.randn(batch.num_graphs, 3, 3, generator=g)
        pred["stress"] = batch.stress + torch.randn(batch.stress.shape, generator=g)
    for key in ("dipole", "charges"):
        if getattr(batch, key, None) is not None:
            pred[key] = getattr(batch, key) + torch.randn(getattr(batch, key).shape, generator=g)
    if getattr(batch, "dipole", None) is not None:
        pred["latent_forces"] = torch.randn(batch.forces.shape, generator=g)
    return pred


def _labelled(sizes=(3, 6), seed=0):
    """A batch with dipole and charge labels too."""
    rng = np.random.default_rng(seed + 10)
    return _batch(sizes, extra={i: {"dipole": rng.normal(size=3), "charges": rng.normal(size=n)}
                                for i, n in enumerate(sizes)}, seed=seed)


OTHER_TERMS = dict(dipole_weight=0.5, les_dipole_weight=0.0, charge_weight=2.0, latent_force_weight=0.7)


def test_explicit_defaults_are_the_default_loss():
    """The default options give the loss without options, bitwise, in every term."""
    b = _labelled()
    pred = _pred(b, stress=True)
    ref_counts, counts = {}, {}
    ref, ref_logs = weighted_loss(pred, b, 1.0, 10.0, 2.0, counts=ref_counts, **OTHER_TERMS)
    got, logs = weighted_loss(pred, b, 1.0, 10.0, 2.0, loss_energy="per_atom", loss_error="squared",
                              loss_average="weights", loss_root=False, counts=counts, **OTHER_TERMS)
    assert torch.equal(got, ref) and logs == ref_logs and counts == ref_counts
    assert {"dipole_mse", "charge_mse", "latent_force_dir"} <= logs.keys()


def test_total_energy():
    """loss_energy='total' compares total energies."""
    b = _batch()
    pred = _pred(b)
    _, logs = weighted_loss(pred, b, 1.0, 0.0, 0.0, loss_energy="total")
    assert logs["energy_mse"] == pytest.approx(float(((pred["energy"] - b.energy) ** 2).mean()), rel=1e-12)


def test_absolute_error():
    """loss_error='absolute' averages the absolute error of every component."""
    b = _batch()
    pred = _pred(b, stress=True)
    _, logs = weighted_loss(pred, b, 1.0, 1.0, 1.0, loss_error="absolute")
    de = (pred["energy"] - b.energy) / b.n_atoms
    assert logs["energy_mse"] == pytest.approx(float(de.abs().mean()), rel=1e-12)
    assert logs["force_mse"] == pytest.approx(float((pred["forces"] - b.forces).abs().mean()), rel=1e-12)
    assert logs["stress_mse"] == pytest.approx(float((pred["stress"] - b.stress).abs().mean()), rel=1e-12)


def test_norm_error():
    """loss_error='norm' averages the length of every force vector and stress tensor."""
    b = _batch(extra={1: {"weight": 2.0}})
    pred = _pred(b, stress=True)
    _, logs = weighted_loss(pred, b, 1.0, 1.0, 1.0, loss_error="norm")
    u = torch.tensor([1.0] * 3 + [2.0] * 6)
    f_norm = (pred["forces"] - b.forces).norm(dim=1)
    assert logs["force_mse"] == pytest.approx(float((u * f_norm).sum() / u.sum()), rel=1e-12)
    s_norm = (pred["stress"] - b.stress).flatten(1).norm(dim=1)
    assert logs["stress_mse"] == pytest.approx(float((s_norm * torch.tensor([1.0, 2.0])).sum() / 3), rel=1e-12)


def test_norm_and_root_have_finite_gradients_at_zero():
    """A zero residual gives a zero, not NaN, gradient under the norm and the root."""
    b = _batch()
    forces = b.forces.clone().requires_grad_(True)
    energy = b.energy.clone().requires_grad_(True)
    loss, _ = weighted_loss({"energy": energy, "forces": forces}, b, 1.0, 1.0, 0.0,
                            loss_error="norm", loss_root=True)
    loss.backward()
    assert float(loss) == 0.0
    assert torch.equal(forces.grad, torch.zeros_like(forces)) and torch.equal(energy.grad, torch.zeros_like(energy))


def test_count_average_is_mace():
    """loss_average='count' divides the weighted sums by the numbers of structures and atoms."""
    b = _batch(extra={0: {"weight": 3.0, "energy_weight": 0.5, "force_weight": 2.0}})
    pred = _pred(b)
    _, logs = weighted_loss(pred, b, 1.0, 1.0, 0.0, loss_average="count")
    de = ((pred["energy"] - b.energy) / b.n_atoms) ** 2
    assert logs["energy_mse"] == pytest.approx(float((torch.tensor([1.5, 1.0]) * de).mean()), rel=1e-12)
    df = (pred["forces"] - b.forces) ** 2
    u = torch.tensor([6.0] * 3 + [1.0] * 6)
    assert logs["force_mse"] == pytest.approx(float((u[:, None] * df).mean()), rel=1e-12)


def test_count_average_with_unit_weights_is_the_default():
    """With all weights 1 both averages agree."""
    b = _batch()
    pred = _pred(b, stress=True)
    ref, _ = weighted_loss(pred, b, 1.0, 10.0, 1.0)
    got, _ = weighted_loss(pred, b, 1.0, 10.0, 1.0, loss_average="count")
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=0)


def test_count_skips_missing_labels_and_keeps_zero_weights():
    """Unlabelled structures leave the count; weight-0 ones stay in it."""
    b = _batch(sizes=(3, 4, 6), extra={0: {"energy": None, "forces": None}, 1: {"weight": 0.0}})
    pred = _pred(b)
    _, logs = weighted_loss(pred, b, 1.0, 1.0, 0.0, loss_average="count")
    de = ((pred["energy"][2] - b.energy[2]) / 6) ** 2
    assert logs["energy_mse"] == pytest.approx(float(de) / 2, rel=1e-12)
    df = ((pred["forces"][7:] - b.forces[7:]) ** 2).sum()
    assert logs["force_mse"] == pytest.approx(float(df) / (3 * 10), rel=1e-12)
    zero = _batch(extra={0: {"weight": 0.0}, 1: {"weight": 0.0}})
    loss, logs = weighted_loss(_pred(zero), zero, 1.0, 1.0, 0.0, loss_average="count")
    assert logs["energy_mse"] == 0.0 and logs["force_mse"] == 0.0 and float(loss) == 0.0


def test_root_takes_the_square_root_of_the_terms():
    """loss_root sums the roots of the terms; logs keep the means."""
    b = _batch()
    pred = _pred(b, stress=True)
    _, ref = weighted_loss(pred, b, 1.0, 10.0, 2.0)
    parts = {}
    loss, logs = weighted_loss(pred, b, 1.0, 10.0, 2.0, loss_root=True, parts=parts)
    assert {k: logs[k] for k in ref if k != "loss"} == {k: ref[k] for k in ref if k != "loss"}
    expect = math.sqrt(ref["energy_mse"]) + 10 * math.sqrt(ref["force_mse"]) + 2 * math.sqrt(ref["stress_mse"])
    assert float(loss) == pytest.approx(expect, rel=1e-12)
    assert float(parts["force_mse"]) == pytest.approx(10 * math.sqrt(ref["force_mse"]), rel=1e-12)


def test_spookynet_loss():
    """Total energies, roots and force_weight = 1/N_b give SpookyNet's loss (force and dipole weights times sqrt 3)."""
    sizes = (3, 6)
    rng = np.random.default_rng(3)
    b = _batch(sizes, extra={i: {"force_weight": 1.0 / n, "dipole": rng.normal(size=3)} for i, n in enumerate(sizes)})
    pred = _pred(b)
    pred.pop("latent_forces")
    a_e, a_f, a_mu = 1.0, 100.0, 10.0
    loss, _ = weighted_loss(pred, b, a_e, a_f * math.sqrt(3.0), 0.0, dipole_weight=a_mu * math.sqrt(3.0),
                            loss_energy="total", loss_root=True)
    l_e = torch.sqrt(((pred["energy"] - b.energy) ** 2).mean())
    sq = ((pred["forces"] - b.forces) ** 2).sum(1)
    l_f = torch.sqrt(sum(sq[b.batch == k].sum() / n for k, n in enumerate(sizes)) / len(sizes))
    l_mu = torch.sqrt(((pred["dipole"] - b.dipole) ** 2).sum(1).mean())
    assert float(loss) == pytest.approx(float(a_e * l_e + a_f * l_f + a_mu * l_mu), rel=1e-12)


def test_root_covers_every_squared_error_but_not_the_latent_direction():
    """loss_root takes the root of the dipole and charge terms too, and leaves 1 - cos alone."""
    b = _labelled()
    pred = _pred(b)
    _, ref = weighted_loss(pred, b, 1.0, 1.0, 0.0, **OTHER_TERMS)
    parts = {}
    weighted_loss(pred, b, 1.0, 1.0, 0.0, loss_root=True, parts=parts, **OTHER_TERMS)
    assert float(parts["dipole_mse"]) == pytest.approx(0.5 * math.sqrt(ref["dipole_mse"]), rel=1e-12)
    assert float(parts["charge_mse"]) == pytest.approx(2.0 * math.sqrt(ref["charge_mse"]), rel=1e-12)
    assert float(parts["latent_force_dir"]) == pytest.approx(0.7 * ref["latent_force_dir"], rel=1e-12)


def test_gemnet_loss():
    """Total energies and norm errors give GemNet's loss."""
    b = _batch()
    pred = _pred(b)
    rho = 0.999
    loss, _ = weighted_loss(pred, b, 1.0 - rho, rho, 0.0, loss_energy="total", loss_error="norm")
    expect = (1 - rho) * (pred["energy"] - b.energy).abs().mean() + rho * (pred["forces"] - b.forces).norm(dim=1).mean()
    assert float(loss) == pytest.approx(float(expect), rel=1e-12)


@pytest.mark.parametrize("form", [dict(loss_average="count"), dict(loss_error="norm", loss_root=True),
                                  dict(loss_energy="total", loss_error="absolute")])
def test_sync_free_path_matches(form):
    """sync=False gives the same loss, logs and counts as the ordinary path."""
    b = _batch(extra={0: {"weight": 2.0}})
    pred = _pred(b, stress=True)
    counts, free_counts = {}, {}
    ref, logs = weighted_loss(pred, b, 1.0, 10.0, 1.0, counts=counts, **form)
    got, free = weighted_loss(pred, b, 1.0, 10.0, 1.0, counts=free_counts, sync=False, **form)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=0)
    for k in counts:
        assert float(free[k]) == pytest.approx(logs[k], rel=1e-12)
        assert float(free_counts[k][0]) == pytest.approx(counts[k][0], rel=1e-12)


def test_count_average_per_head():
    """Each head counts its own structures."""
    b = _batch(sizes=(3, 4, 6), extra={0: {"weight": 2.0}})
    b.head = torch.tensor([0, 1, 0])
    pred = _pred(b)
    counts = {}
    _, logs = weighted_loss(pred, b, 1.0, 1.0, 0.0, loss_average="count", head_names=["a", "b"], counts=counts)
    de = ((pred["energy"] - b.energy) / b.n_atoms) ** 2
    assert logs["a/energy_mse"] == pytest.approx(float(2 * de[0] + de[2]) / 2, rel=1e-12)
    assert logs["b/energy_mse"] == pytest.approx(float(de[1]), rel=1e-12)
    assert counts["a/energy_mse"][0] == 2 and counts["a/force_mse"][0] == 9 and counts["b/force_mse"][0] == 4


def test_finish_roots_dataset_means():
    """With root, the dataset loss sums the roots of the dataset-level means."""
    acc = _Sums()
    acc.add({"energy_mse": 4.0, "h/force_mse": 1.0, "dipole_mse": 9.0, "latent_force_dir": 0.5},
            {"energy_mse": (1.0, 2.0), "h/force_mse": (3.0, 1.0), "dipole_mse": (1.0, 1.0),
             "latent_force_dir": (1.0, 1.0)})
    acc.add({"energy_mse": 16.0, "h/force_mse": 25.0, "dipole_mse": 9.0, "latent_force_dir": 0.5},
            {"energy_mse": (1.0, 2.0), "h/force_mse": (1.0, 1.0), "dipole_mse": (1.0, 1.0),
             "latent_force_dir": (1.0, 1.0)})
    out = _finish(acc, False, None, root=True)
    assert out["energy_mse"] == 10.0 and out["h/force_mse"] == 7.0
    assert out["loss"] == pytest.approx(2 * math.sqrt(10.0) + math.sqrt(7.0) + 3.0 + 0.5, rel=1e-12)
    assert out["h/loss"] == pytest.approx(math.sqrt(7.0), rel=1e-12)
    assert _finish(acc, False, None)["loss"] == pytest.approx(20.0 + 7.0 + 9.0 + 0.5, rel=1e-12)


def test_invalid_options_raise():
    """Unknown values and Huber tails with another error are refused, in the loss and in the config."""
    with pytest.raises(ValueError, match="loss_error"):
        check_loss_form(error="cubic")
    with pytest.raises(ValueError, match="huber_delta"):
        check_loss_form(error="norm", huber=True)
    b = _batch()
    with pytest.raises(ValueError, match="loss_average"):
        weighted_loss(_pred(b), b, 1.0, 1.0, 0.0, loss_average="mean")
    with pytest.raises(ValueError, match="loss_energy"):
        Config(optim=OptimConfig(loss_energy="cohesive"))
    with pytest.raises(ValueError, match="huber_delta"):
        Config(optim=OptimConfig(loss_error="absolute", huber_delta_forces=0.1))
    Config(optim=OptimConfig(loss_error="absolute", loss_average="count", loss_root=True))
